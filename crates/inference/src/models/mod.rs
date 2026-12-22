//! Model architectures behind one [`Model`] trait.
//!
//! The trait and what every architecture reports are here; the buffers a
//! pass works in are in [`scratch`], and the registry that picks an
//! architecture from a file's metadata is in [`registry`].

pub mod lfm3;
pub(crate) mod meta;
pub mod qwen3;
pub mod qwen3moe;
mod registry;
mod scratch;

pub use registry::{load, load_file, load_on, load_on_file, load_traced, load_traced_file};
pub use scratch::Scratch;

use std::path::Path;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::ops::placement::Device;
use crate::weights::ModelSource;

/// What callers need to know about a loaded model, whatever its architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Architecture name, as in `general.architecture`.
    pub architecture: String,
    /// Number of rows of logits per position.
    pub vocab_size: usize,
    /// Context length the model was trained for.
    pub max_context: usize,
    /// The end-of-sequence token id the file declares, if any.
    ///
    /// `None` for a file without tokenizer metadata, such as the test
    /// fixtures. Callers stop generating on this token, so a new
    /// architecture does not need its stop token added to a list.
    pub eos_token: Option<u32>,
}

/// The `tokenizer.ggml.eos_token_id` of a model file.
///
/// Read here rather than in each architecture: the token is a property of the
/// model's tokenizer, not of its layers. GGUF writes it as a `u32`.
fn eos_token(src: &impl ModelSource) -> Option<u32> {
    src.require::<u64>("tokenizer.ggml.eos_token_id")
        .ok()
        .and_then(|id| u32::try_from(id).ok())
}

/// A loaded model of any architecture, used through `Arc<dyn Model>` so that
/// callers pick the architecture at run time from the file.
pub trait Model: Send + Sync {
    /// Loads this architecture from any source of metadata and weights.
    ///
    /// `where Self: Sized` keeps `Model` usable as `Arc<dyn Model>`: a
    /// constructor, and a method generic over the source, stay off the
    /// vtable. [`load`] is still the registry, because it has to pick the
    /// architecture before it knows the type.
    fn from_source(src: &impl ModelSource) -> Result<Self>
    where
        Self: Sized;

    /// Loads this architecture from a GGUF file.
    ///
    /// Provided: every architecture opens the file the same way.
    fn load(path: impl AsRef<Path>) -> Result<Self>
    where
        Self: Sized,
    {
        Self::from_source(&GgufFile::open(path)?)
    }

    /// Moves whatever of this architecture can run on `device` there.
    ///
    /// Required rather than provided, deliberately. Each architecture has a
    /// different set of blocks and only it knows which of them a device can
    /// take: LFM3's layers are a `Mixer` enum where a convolution has no
    /// attention to place at all. A default of "place nothing" would let a new
    /// architecture compile and silently run on the host, which is the failure
    /// llama.cpp avoids by making `load_arch_tensors` a pure virtual.
    ///
    /// Blocks whose weights the device's kernels cannot read stay on the host;
    /// see [`ops::placement::Placement::place`](crate::ops::placement::Placement::place).
    /// Called by [`load_on`] while the model is still owned, before it is
    /// shared as `Arc<dyn Model>`.
    ///
    /// `max_positions` is the context length the session will use. A backend
    /// that keeps the KV cache in device memory has to allocate it here, and
    /// it costs 288 KiB a position for Qwen3-4B, so the model's trained
    /// maximum is not a usable default: at 40960 positions that is 11 GiB for
    /// a session that may only need a few hundred.
    ///
    /// Takes the device **by value**: the model keeps it, because
    /// [`new_scratch`](Model::new_scratch) allocates a forward pass's buffers
    /// wherever the model's operators ended up, and a caller that wanted to
    /// describe the device does so before loading onto it.
    fn place(&mut self, device: Device, max_positions: usize) -> Result<()>;

    /// Whether every operation of a step runs on the device this model was
    /// placed on.
    ///
    /// `false` by default, and by default truthfully: an architecture that
    /// only places its LM head runs the other 542 operations of a token on the
    /// host. The distinction is worth reporting rather than inferring, both to
    /// a user who asked for `--device cuda` and to a test that would otherwise
    /// pass by comparing the host path against itself.
    fn fully_on_device(&self) -> bool {
        false
    }

    /// Architecture name, vocabulary size, context length and EOS token.
    fn info(&self) -> &ModelInfo;

    /// What each layer keeps per sequence.
    fn cache_specs(&self) -> &[LayerCacheSpec];

    /// An empty cache for `capacity` tokens.
    fn new_cache(&self, capacity: usize) -> Cache {
        Cache::new(self.cache_specs(), capacity)
    }

    /// Buffers for one [`forward`](Model::forward) over at most
    /// `max_positions` positions, on the device this model was placed on.
    ///
    /// Fallible because a device allocation is: a session that asks for more
    /// context than the GPU has memory for is told here rather than part-way
    /// through a token.
    fn new_scratch(&self, max_positions: usize) -> Result<Scratch>;

    /// Runs the token at `cache.len()`, writes its `vocab_size` logits, and
    /// advances the cache by one.
    ///
    /// Returns an error only for a failure of the device a block runs on;
    /// the arithmetic itself cannot fail. On error the cache has not been
    /// advanced for this token, but see [`forward`](Model::forward) for what
    /// that means part-way through a sequence.
    fn step(
        &self,
        token: u32,
        cache: &mut Cache,
        s: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()>;

    /// Runs `tokens` through the model, continuing after the tokens already in
    /// `cache`, and appends them to the cache.
    ///
    /// Returns the logits of every input position, row-major
    /// `[tokens.len()][vocab_size]`.
    ///
    /// An invalid token or a cache too small to hold the sequence is
    /// reported before any layer runs, leaving the cache untouched. A device
    /// failure part-way cannot be: a step changes cache and mixer state in
    /// place, so the tokens before the failing one stay in the cache, and
    /// the caller has to drop the sequence rather than retry it.
    ///
    /// Provided: it drives [`step`](Model::step), so the rules a forward pass
    /// obeys are written once. An architecture implements `step` and
    /// `new_scratch` and inherits this.
    fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>> {
        let vocab_size = self.info().vocab_size;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab_size) {
            return Err(Error::InvalidToken(t));
        }
        // Checked before any layer runs: a mixer may change state in place,
        // so a failure partway would leave it ahead of the token count.
        cache.reserve(tokens.len())?;

        let mut logits = vec![0.0; tokens.len() * vocab_size];
        let mut s = self.new_scratch(cache.len() + tokens.len())?;
        // Tokens are processed one at a time. For a causal model this gives the
        // same result as processing them together; batching prefill is a speed
        // optimisation for later.
        // Run the steps on a rayon worker, so the many small parallel calls
        // inside each step fork from the pool instead of each being injected
        // into it from outside.
        rayon::scope(|_| -> Result<()> {
            for (&token, out) in tokens.iter().zip(logits.chunks_exact_mut(vocab_size)) {
                self.step(token, cache, &mut s, out)?;
            }
            Ok(())
        })?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::weights::{Tensor, Value};

    /// A source with metadata only; the EOS token is read from metadata.
    struct Source(HashMap<&'static str, Value>);

    impl ModelSource for Source {
        fn metadata(&self, key: &str) -> Option<&Value> {
            self.0.get(key)
        }

        fn tensor(&self, _name: &str) -> Result<Option<&Tensor>> {
            Ok(None)
        }
    }

    #[test]
    fn eos_token_comes_from_metadata() {
        let src = Source(HashMap::from([(
            "tokenizer.ggml.eos_token_id",
            Value::U32(124900),
        )]));
        assert_eq!(eos_token(&src), Some(124900));
    }

    #[test]
    fn eos_token_is_none_without_tokenizer_metadata() {
        assert_eq!(eos_token(&Source(HashMap::new())), None);
    }
}

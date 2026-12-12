//! Model architectures behind one [`Model`] trait, and [`load`], which picks
//! the architecture from the model's metadata.

pub mod lfm3;
pub(crate) mod meta;
pub mod qwen3;

use std::path::Path;
use std::sync::Arc;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::weights::ModelSource;

use lfm3::Lfm3;
use qwen3::Qwen3;

/// What callers need to know about a loaded model, whatever its architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Architecture name, as in `general.architecture`.
    pub architecture: String,
    /// Number of rows of logits per position.
    pub vocab_size: usize,
    /// Context length the model was trained for.
    pub max_context: usize,
}

/// A loaded model of any architecture, used through `Arc<dyn Model>` so that
/// callers pick the architecture at run time from the file.
pub trait Model: Send + Sync {
    /// Architecture name, vocabulary size and context length.
    fn info(&self) -> &ModelInfo;

    /// What each layer keeps per sequence.
    fn cache_specs(&self) -> &[LayerCacheSpec];

    /// An empty cache for `capacity` tokens.
    fn new_cache(&self, capacity: usize) -> Cache {
        Cache::new(self.cache_specs(), capacity)
    }

    /// Runs `tokens` through the model, continuing after the tokens already in
    /// `cache`, and appends them to the cache.
    ///
    /// Returns the logits of every input position, row-major
    /// `[tokens.len()][vocab_size]`. Nothing is added to the cache on error.
    fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>>;
}

/// How an architecture runs a forward pass: it owns its scratch buffers and
/// steps one token at a time. [`Model::forward`] is then one line,
/// delegating to [`StepModel::forward_steps`].
///
/// This is separate from [`Model`] because callers hold `Arc<dyn Model>`, and
/// an associated type would stop `Model` being dyn-compatible. Keeping the
/// driver here means the rules a forward pass must obey — rejecting
/// out-of-range tokens, reserving cache room before any layer runs, and
/// running the steps on a rayon worker — are written once.
pub(crate) trait StepModel: Model {
    /// The buffers one call to [`Model::forward`] needs. Each architecture
    /// holds a [`crate::layers::Scratch`] and adds what its own mixers need.
    ///
    /// `Send` because the steps run inside a `rayon::scope`.
    type Scratch: Send;

    /// Buffers for attending over at most `max_positions` positions.
    fn new_scratch(&self, max_positions: usize) -> Self::Scratch;

    /// Runs the token at `cache.len()`, writes its `vocab_size` logits, and
    /// advances the cache by one.
    fn step(&self, token: u32, cache: &mut Cache, s: &mut Self::Scratch, logits: &mut [f32]);

    /// The body of [`Model::forward`], shared by every architecture.
    fn forward_steps(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>> {
        let vocab_size = self.info().vocab_size;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab_size) {
            return Err(Error::InvalidToken(t));
        }
        // Checked before any layer runs: a mixer may change state in place,
        // so a failure partway would leave it ahead of the token count.
        cache.reserve(tokens.len())?;

        let mut logits = vec![0.0; tokens.len() * vocab_size];
        let mut s = self.new_scratch(cache.len() + tokens.len());
        // Tokens are processed one at a time. For a causal model this gives the
        // same result as processing them together; batching prefill is a speed
        // optimisation for later.
        // Run the steps on a rayon worker, so the many small parallel calls
        // inside each step fork from the pool instead of each being injected
        // into it from outside.
        rayon::scope(|_| {
            for (&token, out) in tokens.iter().zip(logits.chunks_exact_mut(vocab_size)) {
                self.step(token, cache, &mut s, out);
            }
        });
        Ok(logits)
    }
}

/// Loads a model from any source, choosing the architecture from
/// `general.architecture`.
///
/// This is the registry of architectures. It is a function rather than a
/// trait method because constructors are not object-safe.
pub fn load(src: &impl ModelSource) -> Result<Arc<dyn Model>> {
    let arch: &str = src.require("general.architecture")?;
    match arch {
        "qwen3" => Ok(Arc::new(Qwen3::from_source(src)?)),
        "lfm3" => Ok(Arc::new(Lfm3::from_source(src)?)),
        _ => Err(Error::UnsupportedArchitecture(arch.into())),
    }
}

/// Loads a model from a GGUF file. See [`load`].
pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<dyn Model>> {
    load(&GgufFile::open(path)?)
}

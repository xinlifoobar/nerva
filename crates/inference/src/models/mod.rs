//! Model architectures behind one [`Model`] trait, and [`load`], which picks
//! the architecture from the model's metadata.

pub mod lfm3;
pub(crate) mod meta;
pub mod qwen3;
pub mod qwen3moe;

use std::path::Path;
use std::sync::Arc;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::weights::ModelSource;

use lfm3::Lfm3;
use qwen3::Qwen3;
use qwen3moe::Qwen3Moe;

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

    /// Architecture name, vocabulary size, context length and EOS token.
    fn info(&self) -> &ModelInfo;

    /// What each layer keeps per sequence.
    fn cache_specs(&self) -> &[LayerCacheSpec];

    /// An empty cache for `capacity` tokens.
    fn new_cache(&self, capacity: usize) -> Cache {
        Cache::new(self.cache_specs(), capacity)
    }

    /// Buffers for one [`forward`](Model::forward) over at most
    /// `max_positions` positions.
    fn new_scratch(&self, max_positions: usize) -> Scratch;

    /// Runs the token at `cache.len()`, writes its `vocab_size` logits, and
    /// advances the cache by one.
    fn step(&self, token: u32, cache: &mut Cache, s: &mut Scratch, logits: &mut [f32]);

    /// Runs `tokens` through the model, continuing after the tokens already in
    /// `cache`, and appends them to the cache.
    ///
    /// Returns the logits of every input position, row-major
    /// `[tokens.len()][vocab_size]`. Nothing is added to the cache on error.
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

/// The buffers one [`Model::forward`] needs, allocated once per call.
///
/// Every architecture uses the first group. The mixer buffers after it stay
/// empty unless an architecture asks for them with [`Scratch::with_head_gate`]
/// or [`Scratch::with_short_conv`], so a model allocates only what its own
/// layers touch.
///
/// The fields are the crate's own, which is why `Model` can only be
/// implemented here; [`load`] is the registry of architectures.
pub struct Scratch {
    /// The residual stream.
    pub(crate) x: Vec<f32>,
    /// A normalised copy of `x`, the input of a block.
    pub(crate) xn: Vec<f32>,
    /// The output of a block, before it is added back into `x`.
    pub(crate) out: Vec<f32>,
    /// Queries, `[n_heads][head_dim]`.
    pub(crate) q: Vec<f32>,
    /// Keys of this position, `[n_kv_heads][head_dim]`.
    pub(crate) k: Vec<f32>,
    /// Values of this position, `[n_kv_heads][head_dim]`.
    pub(crate) v: Vec<f32>,
    /// Attention output, `[n_heads][head_dim]`.
    pub(crate) attn: Vec<f32>,
    /// One row of scores per query head.
    pub(crate) scores: Vec<f32>,
    /// The feed-forward gate branch: one for a dense layer, one segment per
    /// chosen expert for an MoE layer.
    pub(crate) gate: Vec<f32>,
    /// The feed-forward up branch, sized like `gate`.
    pub(crate) up: Vec<f32>,
    /// One output gate per query head; empty unless the architecture gates
    /// attention heads.
    pub(crate) head_gate: Vec<f32>,
    /// A short convolution's input projection, B, C and x; empty unless the
    /// architecture has convolution layers.
    pub(crate) bcx: Vec<f32>,
    /// A short convolution's output, one value per channel; empty unless the
    /// architecture has convolution layers.
    pub(crate) conv: Vec<f32>,
    /// One router score per expert, then its softmax in place; empty unless
    /// the architecture has MoE layers.
    pub(crate) probs: Vec<f32>,
    /// The experts this token runs, best first.
    pub(crate) chosen: Vec<usize>,
    /// Their gate weights, in the same order.
    pub(crate) weights: Vec<f32>,
    /// Each chosen expert's output, `[n_experts_used][hidden_size]`, before
    /// they are combined.
    pub(crate) expert_out: Vec<f32>,
}

impl Scratch {
    /// Buffers for a model of these widths, attending over at most
    /// `max_positions` positions.
    pub fn new(
        hidden_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        max_positions: usize,
    ) -> Self {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        Scratch {
            x: vec![0.0; hidden_size],
            xn: vec![0.0; hidden_size],
            out: vec![0.0; hidden_size],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim],
            // One row of `max_positions` scores per query head.
            scores: vec![0.0; n_heads * max_positions],
            gate: vec![0.0; intermediate_size],
            up: vec![0.0; intermediate_size],
            head_gate: Vec::new(),
            bcx: Vec::new(),
            conv: Vec::new(),
            probs: Vec::new(),
            chosen: Vec::new(),
            weights: Vec::new(),
            expert_out: Vec::new(),
        }
    }

    /// Adds room for one attention output gate per query head.
    pub fn with_head_gate(mut self, n_heads: usize) -> Self {
        self.head_gate = vec![0.0; n_heads];
        self
    }

    /// Adds room for a short convolution over `channels` channels.
    pub fn with_short_conv(mut self, channels: usize) -> Self {
        self.bcx = vec![0.0; 3 * channels];
        self.conv = vec![0.0; channels];
        self
    }

    /// Adds room for a Mixture-of-Experts feed-forward block: the router's
    /// scores and the chosen experts' outputs.
    ///
    /// An expert is the same gated block a dense layer has, so the chosen
    /// experts' branches go in `gate` and `up`, one segment each; a model
    /// with MoE layers asks [`Scratch::new`] for no dense width and calls
    /// this instead.
    pub fn with_moe(
        mut self,
        hidden_size: usize,
        n_experts: usize,
        n_experts_used: usize,
        expert_ff_size: usize,
    ) -> Self {
        self.probs = vec![0.0; n_experts];
        self.chosen = vec![0; n_experts_used];
        self.weights = vec![0.0; n_experts_used];
        self.gate = vec![0.0; n_experts_used * expert_ff_size];
        self.up = vec![0.0; n_experts_used * expert_ff_size];
        self.expert_out = vec![0.0; n_experts_used * hidden_size];
        self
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
        "qwen3moe" => Ok(Arc::new(Qwen3Moe::from_source(src)?)),
        "lfm3" => Ok(Arc::new(Lfm3::from_source(src)?)),
        _ => Err(Error::UnsupportedArchitecture(arch.into())),
    }
}

/// Loads a model from a GGUF file. See [`load`].
pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<dyn Model>> {
    load(&GgufFile::open(path)?)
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

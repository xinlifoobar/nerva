//! Qwen3 dense models: hyperparameters and forward pass.

use std::path::Path;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::Result;
use crate::gguf::GgufFile;
use crate::layers::{self, Ffn, Matrix, Scratch, add, matvec, matvecs};
use crate::models::meta::{Meta, check_grouping};
use crate::models::{Model, ModelInfo, StepModel};
use crate::ops::cpu;
use crate::weights::ModelSource;

/// Hyperparameters of a Qwen3 dense model, read from a [`ModelSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Width of the feed-forward hidden layer.
    pub intermediate_size: usize,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of key/value heads (grouped-query attention).
    pub n_kv_heads: usize,
    /// Size of one attention head.
    pub head_dim: usize,
    /// Number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// Context length the model was trained for.
    pub max_context: usize,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// Epsilon used by every RMSNorm.
    pub rms_norm_eps: f32,
}

impl Qwen3Config {
    /// Reads the configuration from a model's metadata.
    pub fn from_source(src: &impl ModelSource) -> Result<Self> {
        let meta = Meta::new(src, "qwen3")?;

        let n_heads = meta.int("attention.head_count")?;
        let n_kv_heads = meta.int("attention.head_count_kv")?;
        check_grouping(n_heads, n_kv_heads)?;

        Ok(Qwen3Config {
            n_layers: meta.int("block_count")?,
            hidden_size: meta.int("embedding_length")?,
            intermediate_size: meta.int("feed_forward_length")?,
            n_heads,
            n_kv_heads,
            head_dim: meta.head_dim()?,
            vocab_size: meta.vocab_size()?,
            max_context: meta.int("context_length")?,
            rope_theta: meta.float("rope.freq_base")?,
            rms_norm_eps: meta.float("attention.layer_norm_rms_epsilon")?,
        })
    }
}

#[derive(Debug)]
struct Layer {
    attn_norm: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o: Matrix,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

/// A loaded Qwen3 dense model. Weight matrices stay where the source keeps
/// them (for GGUF, the memory-mapped file); only the small norm vectors are
/// copied out.
pub struct Qwen3 {
    config: Qwen3Config,
    info: ModelInfo,
    cache_specs: Vec<LayerCacheSpec>,
    embd: Matrix,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    output: Matrix,
}

impl Qwen3 {
    /// Loads a Qwen3 GGUF file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_source(&GgufFile::open(path)?)
    }

    /// Loads a Qwen3 model from any source of metadata and weights.
    pub fn from_source(src: &impl ModelSource) -> Result<Self> {
        let config = Qwen3Config::from_source(src)?;
        let c = &config;
        let h = c.hidden_size;
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;

        let layers = (0..c.n_layers)
            .map(|i| {
                let n = |s: &str| layers::blk(i, s);
                Ok(Layer {
                    attn_norm: layers::vector(src, &n("attn_norm"), h)?,
                    q: layers::matrix(src, &n("attn_q"), q_dim, h)?,
                    k: layers::matrix(src, &n("attn_k"), kv_dim, h)?,
                    v: layers::matrix(src, &n("attn_v"), kv_dim, h)?,
                    q_norm: layers::vector(src, &n("attn_q_norm"), c.head_dim)?,
                    k_norm: layers::vector(src, &n("attn_k_norm"), c.head_dim)?,
                    o: layers::matrix(src, &n("attn_output"), h, q_dim)?,
                    ffn_norm: layers::vector(src, &n("ffn_norm"), h)?,
                    ffn: Ffn::load(src, i, h, c.intermediate_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embd, output) = layers::lm_head(src, c.vocab_size, h)?;
        let output_norm = layers::vector(src, "output_norm.weight", h)?;

        let info = ModelInfo {
            architecture: "qwen3".into(),
            vocab_size: c.vocab_size,
            max_context: c.max_context,
        };
        let spec = LayerCacheSpec::Full {
            kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
        };
        let cache_specs = vec![spec; c.n_layers];
        Ok(Qwen3 {
            config,
            info,
            cache_specs,
            embd,
            layers,
            output_norm,
            output,
        })
    }

    /// The model's hyperparameters.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }
}

impl Model for Qwen3 {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn cache_specs(&self) -> &[LayerCacheSpec] {
        &self.cache_specs
    }

    fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>> {
        self.forward_steps(tokens, cache)
    }
}

impl StepModel for Qwen3 {
    /// Qwen3's layers need nothing beyond the shared buffers.
    type Scratch = Scratch;

    fn new_scratch(&self, max_positions: usize) -> Scratch {
        let c = &self.config;
        Scratch::new(
            c.hidden_size,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            c.intermediate_size,
            max_positions,
        )
    }

    fn step(&self, token: u32, cache: &mut Cache, s: &mut Scratch, logits: &mut [f32]) {
        let c = &self.config;
        let pos = cache.len();
        let eps = c.rms_norm_eps;

        layers::embed(&self.embd, token, &mut s.x);

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block.
            cpu::rms_norm(&s.x, &layer.attn_norm, eps, &mut s.xn);
            matvecs(
                &s.xn,
                [
                    (&layer.q, &mut s.q),
                    (&layer.k, &mut s.k),
                    (&layer.v, &mut s.v),
                ],
            );
            let hd = c.head_dim;
            layers::qk_norm_rope(&mut s.q, hd, &layer.q_norm, eps, pos, c.rope_theta, None);
            layers::qk_norm_rope(&mut s.k, hd, &layer.k_norm, eps, pos, c.rope_theta, None);
            // Every layer attends over every past position.
            layers::attend(cache, l, pos, 0, c.n_kv_heads, hd, s);
            matvec(&layer.o, &s.attn, &mut s.out);
            add(&mut s.x, &s.out);

            // Feed-forward block (SwiGLU).
            cpu::rms_norm(&s.x, &layer.ffn_norm, eps, &mut s.xn);
            layer.ffn.forward(&s.xn, &mut s.gate, &mut s.up, &mut s.out);
            add(&mut s.x, &s.out);
        }

        cpu::rms_norm(&s.x, &self.output_norm, eps, &mut s.xn);
        matvec(&self.output, &s.xn, logits);
        cache.advance(1);
    }
}

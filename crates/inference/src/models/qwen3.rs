//! Qwen3 dense models: hyperparameters and forward pass.

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::Result;
use crate::layers::{self, Ffn, add, matvec, matvecs};
use crate::load::{self, Matrix};
use crate::models::meta::{Meta, check_grouping};
use crate::models::{Model, ModelInfo, Scratch};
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
    /// The model's hyperparameters.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }
}

impl Model for Qwen3 {
    fn from_source(src: &impl ModelSource) -> Result<Self> {
        let config = Qwen3Config::from_source(src)?;
        let c = &config;
        let h = c.hidden_size;
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;

        let layers = (0..c.n_layers)
            .map(|i| {
                let n = |s: &str| load::blk(i, s);
                Ok(Layer {
                    attn_norm: load::vector(src, &n("attn_norm"), h)?,
                    q: load::matrix(src, &n("attn_q"), q_dim, h)?,
                    k: load::matrix(src, &n("attn_k"), kv_dim, h)?,
                    v: load::matrix(src, &n("attn_v"), kv_dim, h)?,
                    q_norm: load::vector(src, &n("attn_q_norm"), c.head_dim)?,
                    k_norm: load::vector(src, &n("attn_k_norm"), c.head_dim)?,
                    o: load::matrix(src, &n("attn_output"), h, q_dim)?,
                    ffn_norm: load::vector(src, &n("ffn_norm"), h)?,
                    ffn: Ffn::load(src, i, h, c.intermediate_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embd, output) = load::lm_head(src, c.vocab_size, h)?;
        let output_norm = load::vector(src, "output_norm.weight", h)?;

        let info = ModelInfo {
            architecture: "qwen3".into(),
            vocab_size: c.vocab_size,
            max_context: c.max_context,
            eos_token: super::eos_token(src),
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

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn cache_specs(&self) -> &[LayerCacheSpec] {
        &self.cache_specs
    }

    /// Qwen3's layers need nothing beyond the buffers every architecture uses.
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
                    (&layer.q, &mut s.attn.q),
                    (&layer.k, &mut s.attn.k),
                    (&layer.v, &mut s.attn.v),
                ],
            );
            let hd = c.head_dim;
            layers::qk_norm_rope(
                &mut s.attn.q,
                hd,
                &layer.q_norm,
                eps,
                pos,
                c.rope_theta,
                None,
            );
            layers::qk_norm_rope(
                &mut s.attn.k,
                hd,
                &layer.k_norm,
                eps,
                pos,
                c.rope_theta,
                None,
            );
            // Every layer attends over every past position.
            layers::attend(cache, l, pos, 0, c.n_kv_heads, hd, &mut s.attn);
            matvec(&layer.o, &s.attn.heads, &mut s.out);
            add(&mut s.x, &s.out);

            // Feed-forward block (SwiGLU).
            cpu::rms_norm(&s.x, &layer.ffn_norm, eps, &mut s.xn);
            layer.ffn.forward(&s.xn, &mut s.ffn, &mut s.out);
            add(&mut s.x, &s.out);
        }

        cpu::rms_norm(&s.x, &self.output_norm, eps, &mut s.xn);
        matvec(&self.output, &s.xn, logits);
        cache.advance(1);
    }
}

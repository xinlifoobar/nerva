//! Qwen3 Mixture-of-Experts models: hyperparameters and forward pass.
//!
//! The layers are Qwen3's, with the feed-forward block replaced by a router
//! and experts ([`crate::moe`]). Every layer is an MoE layer.

use std::sync::Arc;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::Result;
use crate::layers::{self, Matrix, add, matvec, matvecs};
use crate::models::meta::{Meta, check_grouping};
use crate::models::{Model, ModelInfo, Scratch};
use crate::moe::MoeFfn;
use crate::ops::cpu;
use crate::trace::RouteTrace;
use crate::weights::ModelSource;

/// Hyperparameters of a Qwen3 MoE model, read from a [`ModelSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3MoeConfig {
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Number of experts each layer has.
    pub n_experts: usize,
    /// Number of experts each token runs.
    pub n_experts_used: usize,
    /// Width of one expert's hidden layer.
    pub expert_ff_size: usize,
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

impl Qwen3MoeConfig {
    /// Reads the configuration from a model's metadata.
    pub fn from_source(src: &impl ModelSource) -> Result<Self> {
        let meta = Meta::new(src, "qwen3moe")?;

        let n_heads = meta.int("attention.head_count")?;
        let n_kv_heads = meta.int("attention.head_count_kv")?;
        check_grouping(n_heads, n_kv_heads)?;

        Ok(Qwen3MoeConfig {
            n_layers: meta.int("block_count")?,
            hidden_size: meta.int("embedding_length")?,
            n_experts: meta.int("expert_count")?,
            n_experts_used: meta.int("expert_used_count")?,
            expert_ff_size: meta.int("expert_feed_forward_length")?,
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
    ffn: MoeFfn,
}

/// A loaded Qwen3 MoE model. As with the dense model, weight matrices stay
/// where the source keeps them and only the norm vectors are copied out.
pub struct Qwen3Moe {
    config: Qwen3MoeConfig,
    info: ModelInfo,
    cache_specs: Vec<LayerCacheSpec>,
    embd: Matrix,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    output: Matrix,
    /// Where to record what each layer routed, if anybody asked.
    trace: Option<Arc<RouteTrace>>,
}

impl Qwen3Moe {
    /// The model's hyperparameters.
    pub fn config(&self) -> &Qwen3MoeConfig {
        &self.config
    }

    /// Records every layer's routing into `trace` as this model runs.
    ///
    /// The counts warm M4's expert cache, and the optional per-token detail
    /// shows how routing moves over a sequence. Size the trace from
    /// [`config`](Qwen3Moe::config): `n_layers` by `n_experts`.
    pub fn with_route_trace(mut self, trace: Arc<RouteTrace>) -> Self {
        self.trace = Some(trace);
        self
    }
}

impl Model for Qwen3Moe {
    fn from_source(src: &impl ModelSource) -> Result<Self> {
        let config = Qwen3MoeConfig::from_source(src)?;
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
                    ffn: MoeFfn::load(src, i, h, c.n_experts, c.n_experts_used, c.expert_ff_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embd, output) = layers::lm_head(src, c.vocab_size, h)?;
        let output_norm = layers::vector(src, "output_norm.weight", h)?;

        let info = ModelInfo {
            architecture: "qwen3moe".into(),
            vocab_size: c.vocab_size,
            max_context: c.max_context,
            eos_token: super::eos_token(src),
        };
        let spec = LayerCacheSpec::Full {
            kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
        };
        let cache_specs = vec![spec; c.n_layers];
        Ok(Qwen3Moe {
            config,
            info,
            cache_specs,
            embd,
            layers,
            output_norm,
            output,
            trace: None,
        })
    }

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn cache_specs(&self) -> &[LayerCacheSpec] {
        &self.cache_specs
    }

    /// Needs the MoE buffers on top of the shared ones. It has no dense
    /// feed-forward, so the intermediate width it asks for is zero.
    fn new_scratch(&self, max_positions: usize) -> Scratch {
        let c = &self.config;
        Scratch::new(
            c.hidden_size,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            0,
            max_positions,
        )
        .with_moe(
            c.hidden_size,
            c.n_experts,
            c.n_experts_used,
            c.expert_ff_size,
        )
    }

    fn step(&self, token: u32, cache: &mut Cache, s: &mut Scratch, logits: &mut [f32]) {
        let c = &self.config;
        let pos = cache.len();
        let eps = c.rms_norm_eps;

        layers::embed(&self.embd, token, &mut s.x);

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block, the same as the dense model's.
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
            layers::attend(cache, l, pos, 0, c.n_kv_heads, hd, &mut s.attn);
            matvec(&layer.o, &s.attn.heads, &mut s.out);
            add(&mut s.x, &s.out);

            // Feed-forward block: router and experts.
            cpu::rms_norm(&s.x, &layer.ffn_norm, eps, &mut s.xn);
            layer.ffn.forward(&s.xn, &mut s.ffn, &mut s.moe, &mut s.out);
            if let Some(trace) = &self.trace {
                // The buffers still hold this layer's choice, so recording
                // costs a read rather than a second pass through the router.
                let (experts, weights) = s.moe.routed();
                trace.record(l, pos, experts, weights);
            }
            add(&mut s.x, &s.out);
        }

        cpu::rms_norm(&s.x, &self.output_norm, eps, &mut s.xn);
        matvec(&self.output, &s.xn, logits);
        cache.advance(1);
    }
}

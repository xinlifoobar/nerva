//! Qwen3 Mixture-of-Experts models: hyperparameters and forward pass.
//!
//! The layers are Qwen3's, with the feed-forward block replaced by a router
//! and experts ([`crate::moe`]). Every layer is an MoE layer.

use std::sync::Arc;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::Result;
use crate::layers::{Attn, AttnConfig, Embedding, Norm, Pointwise, Projection};
use crate::load;
use crate::models::meta::{Meta, check_grouping};
use crate::models::{Model, ModelInfo, Scratch};
use crate::moe::MoeFfn;
use crate::ops::placement::Device;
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
    attn_norm: Norm,
    attn: Attn,
    ffn_norm: Norm,
    ffn: MoeFfn,
    /// The layer's two residual adds, as in the dense model.
    residual: Pointwise,
}

/// A loaded Qwen3 MoE model. As with the dense model, weight matrices stay
/// where the source keeps them and only the norm vectors are copied out.
pub struct Qwen3Moe {
    config: Qwen3MoeConfig,
    info: ModelInfo,
    cache_specs: Vec<LayerCacheSpec>,
    /// Where this model's operators run; only the head ever moves.
    device: Device,
    embd: Embedding,
    layers: Vec<Layer>,
    output_norm: Norm,
    output: Projection,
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
    /// Only the head is placed.
    ///
    /// The experts have no device kernel, so the step runs on the host and its
    /// buffers stay there; the head is still worth placing, and a placed
    /// projection given host buffers uploads per call. Placing the attention
    /// as well would not help — its output would have to come back for the
    /// router — and it is what [`fully_on_device`](Model::fully_on_device)
    /// reporting `false` means here.
    fn place(&mut self, device: Device, _max_positions: usize) -> Result<()> {
        self.output.place(&device)?;
        self.device = device;
        Ok(())
    }

    fn from_source(src: &impl ModelSource) -> Result<Self> {
        let config = Qwen3MoeConfig::from_source(src)?;
        let c = &config;
        let h = c.hidden_size;
        let attn = AttnConfig {
            hidden_size: h,
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            rope_theta: c.rope_theta,
            rms_norm_eps: c.rms_norm_eps,
        };

        let layers = (0..c.n_layers)
            .map(|i| {
                Ok(Layer {
                    attn_norm: Norm::new(
                        load::vector(src, &load::blk(i, "attn_norm"), h)?,
                        c.rms_norm_eps,
                    ),
                    attn: Attn::load(src, i, attn)?,
                    ffn_norm: Norm::new(
                        load::vector(src, &load::blk(i, "ffn_norm"), h)?,
                        c.rms_norm_eps,
                    ),
                    ffn: MoeFfn::load(src, i, h, c.n_experts, c.n_experts_used, c.expert_ff_size)?,
                    residual: Pointwise::add(h),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embd, output) = load::lm_head(src, c.vocab_size, h)?;
        let output_norm = Norm::new(load::vector(src, "output_norm.weight", h)?, c.rms_norm_eps);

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
            device: Device::Cpu,
            embd: Embedding::new(embd),
            layers,
            output_norm,
            output: Projection::one(output),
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
    fn new_scratch(&self, max_positions: usize) -> Result<Scratch> {
        let c = &self.config;
        Scratch::new(
            &Device::Cpu,
            c.hidden_size,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            0,
            c.vocab_size,
            max_positions,
        )?
        .with_moe(
            &Device::Cpu,
            c.hidden_size,
            c.n_experts,
            c.n_experts_used,
            c.expert_ff_size,
        )
    }

    fn step(
        &self,
        token: u32,
        cache: &mut Cache,
        s: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()> {
        let pos = cache.len();

        self.embd.run(token, &mut s.x)?;

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block.
            layer.attn_norm.run(&s.x, &mut s.xn)?;
            layer
                .attn
                .forward(l, pos, cache, &s.xn, &mut s.attn, &mut s.out)?;
            layer.residual.run(&mut s.x, &s.out)?;

            // Feed-forward block: router and experts.
            layer.ffn_norm.run(&s.x, &mut s.xn)?;
            layer
                .ffn
                .forward(&s.xn, &mut s.ffn, &mut s.moe, &mut s.out)?;
            if let Some(trace) = &self.trace {
                // The buffers still hold this layer's choice, so recording
                // costs a read rather than a second pass through the router.
                let (experts, weights) = s.moe.routed();
                trace.record(l, pos, experts, weights);
            }
            layer.residual.run(&mut s.x, &s.out)?;
        }

        self.output_norm.run(&s.x, &mut s.xn)?;
        self.output.run(&s.xn, &mut [&mut s.logits])?;
        s.logits.to_host(logits)?;
        cache.advance(1);
        Ok(())
    }
}

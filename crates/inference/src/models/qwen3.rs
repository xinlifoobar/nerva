//! Qwen3 dense models: hyperparameters and forward pass.

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::Result;
use crate::layers::{Attn, AttnConfig, Embedding, Ffn, Norm, Pointwise, Projection};
use crate::load;
use crate::models::meta::{Meta, check_grouping};
use crate::models::{Model, ModelInfo, Scratch};
use crate::ops::placement::Device;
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
    attn_norm: Norm,
    attn: Attn,
    ffn_norm: Norm,
    ffn: Ffn,
    /// The two residual adds of the layer. One operator, used twice: the
    /// arithmetic and the width are the same, and on a device it is the same
    /// compiled kernel either way.
    residual: Pointwise,
}

/// A loaded Qwen3 dense model. Weight matrices stay where the source keeps
/// them (for GGUF, the memory-mapped file) until [`place`](Model::place)
/// moves an operator's copy to a device; only the small norm vectors are
/// copied out.
pub struct Qwen3 {
    config: Qwen3Config,
    info: ModelInfo,
    cache_specs: Vec<LayerCacheSpec>,
    /// Where this model's operators run, and therefore where
    /// [`new_scratch`](Model::new_scratch) allocates. [`Device::Cpu`] until
    /// [`place`](Model::place) says otherwise.
    device: Device,
    embd: Embedding,
    layers: Vec<Layer>,
    output_norm: Norm,
    output: Projection,
}

impl Qwen3 {
    /// The model's hyperparameters.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// Sends every operator but the head back to the host, dropping whatever
    /// each had uploaded.
    ///
    /// Placing on [`Device::Cpu`] is how an operator is unplaced: the same
    /// call that moved it builds nothing and stores
    /// [`Placement::Host`](crate::ops::placement::Placement::Host).
    fn unplace_except_head(&mut self) -> Result<()> {
        let host = Device::Cpu;
        self.embd.place(&host)?;
        for layer in &mut self.layers {
            layer.attn_norm.place(&host)?;
            layer.attn.place(&host, 0)?;
            layer.ffn_norm.place(&host)?;
            layer.ffn.place(&host)?;
            layer.residual.place(&host)?;
        }
        self.output_norm.place(&host)
    }
}

impl Model for Qwen3 {
    /// Places every operator of every layer, then the final norm and the head.
    ///
    /// There is no second forward pass to build: [`step`](Model::step) names
    /// operators, and an operator that moved to the device is simply called
    /// there. An operator the device cannot take stays on the host, which for
    /// Qwen3 means one `Q4_0`-only kernel refusing a weight — and because the
    /// activations then have nowhere to go,
    /// [`fully_on_device`](Model::fully_on_device) is what
    /// [`new_scratch`](Model::new_scratch) reads to decide whether this
    /// model's buffers may live in VRAM at all.
    fn place(&mut self, device: Device, max_positions: usize) -> Result<()> {
        // The head first, so that a model whose step cannot be placed whole
        // still runs its largest mat-vec on the device -- which is what every
        // version before this one did.
        self.output.place(&device)?;
        self.embd.place(&device)?;
        for layer in &mut self.layers {
            layer.attn_norm.place(&device)?;
            layer.attn.place(&device, max_positions)?;
            layer.ffn_norm.place(&device)?;
            layer.ffn.place(&device)?;
            layer.residual.place(&device)?;
        }
        self.output_norm.place(&device)?;

        if !self.fully_on_device() {
            // A step is placed whole or not at all: its activations live in
            // one place, and an operator on the device reading a host buffer
            // is an error rather than a copy. So one weight the device cannot
            // unpack sends everything but the head back, where the head's own
            // per-call uploads still pay for themselves. The work done above
            // is not wasted effort to avoid: deciding earlier would mean a
            // second copy of which kernel reads which quantisation, and this
            // runs once per load.
            self.unplace_except_head()?;
        }
        self.device = device;
        Ok(())
    }

    fn from_source(src: &impl ModelSource) -> Result<Self> {
        let config = Qwen3Config::from_source(src)?;
        let c = &config;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps;
        let attn = AttnConfig {
            hidden_size: h,
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            rope_theta: c.rope_theta,
            rms_norm_eps: eps,
        };

        let layers = (0..c.n_layers)
            .map(|i| {
                Ok(Layer {
                    attn_norm: Norm::new(load::vector(src, &load::blk(i, "attn_norm"), h)?, eps),
                    attn: Attn::load(src, i, attn)?,
                    ffn_norm: Norm::new(load::vector(src, &load::blk(i, "ffn_norm"), h)?, eps),
                    ffn: Ffn::load(src, i, h, c.intermediate_size)?,
                    residual: Pointwise::add(h),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embd, output) = load::lm_head(src, c.vocab_size, h)?;
        let output_norm = Norm::new(load::vector(src, "output_norm.weight", h)?, eps);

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
            device: Device::Cpu,
            embd: Embedding::new(embd),
            layers,
            output_norm,
            output: Projection::one(output),
        })
    }

    /// Every operator of a step, not merely most of them.
    ///
    /// Asked by `new_scratch` before it allocates: a scratch in VRAM is only
    /// correct if nothing in the step reads it from the host, and one
    /// unplaced operator is enough to make that false.
    fn fully_on_device(&self) -> bool {
        self.embd.is_placed()
            && self.output_norm.is_placed()
            && self.output.is_placed()
            && self.layers.iter().all(|l| {
                l.attn_norm.is_placed()
                    && l.attn.is_placed()
                    && l.ffn_norm.is_placed()
                    && l.ffn.is_placed()
                    && l.residual.is_placed()
            })
    }

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn cache_specs(&self) -> &[LayerCacheSpec] {
        &self.cache_specs
    }

    /// Qwen3's layers need nothing beyond the buffers every architecture uses.
    ///
    /// Allocated on the device only when every operator went there; with one
    /// of them left on the host, the whole pass runs on the host, as it did
    /// before any of this was placed.
    fn new_scratch(&self, max_positions: usize) -> Result<Scratch> {
        let c = &self.config;
        let device = if self.fully_on_device() {
            &self.device
        } else {
            &Device::Cpu
        };
        Scratch::new(
            device,
            c.hidden_size,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            c.intermediate_size,
            c.vocab_size,
            max_positions,
        )
    }

    /// One token through the whole model, wherever its operators are.
    ///
    /// This is the only description of Qwen3's forward pass. The alternative
    /// — a second one written against device buffers, 351 lines for this
    /// architecture alone and one more per backend — is how the device path
    /// was first built; it could drift from this body and was caught only by a
    /// whole-model differential test. What replaced it is the buffers, which
    /// let the activations stay in VRAM between the calls below.
    ///
    /// On a device every call queues a launch and returns. Nothing drains the
    /// stream until the logits are read back at the end, which is the **one
    /// synchronise of a token**; the host `Cache` is not written on that path
    /// either, because each layer's attention keeps its own in VRAM and resets
    /// it at position zero.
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

            // Feed-forward block (SwiGLU).
            layer.ffn_norm.run(&s.x, &mut s.xn)?;
            layer.ffn.forward(&s.xn, &mut s.ffn, &mut s.out)?;
            layer.residual.run(&mut s.x, &s.out)?;
        }

        self.output_norm.run(&s.x, &mut s.xn)?;
        self.output.run(&s.xn, &mut [&mut s.logits])?;
        s.logits.to_host(logits)?;
        cache.advance(1);
        Ok(())
    }
}

//! Qwen3 dense models: hyperparameters and forward pass.

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::Result;
use crate::layers::{self, Attn, AttnConfig, Ffn, Head, add};
use crate::load::{self, Matrix};
use crate::models::meta::{Meta, check_grouping};
use crate::models::{Model, ModelInfo, Scratch};
use crate::ops::cpu;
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
    attn_norm: Vec<f32>,
    attn: Attn,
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
    output: Head,
    /// Every weight and every activation in device memory, built by
    /// [`place`](Model::place) when a CUDA device takes all of them.
    ///
    /// `None` means the host path runs: no device was given, or one of the
    /// weights has no kernel. See [`qwen3_cuda`](super::qwen3_cuda) on why
    /// that is all or nothing.
    #[cfg(feature = "cuda")]
    resident: Option<super::qwen3_cuda::Resident>,
}

impl Qwen3 {
    /// The model's hyperparameters.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }
}

impl Model for Qwen3 {
    fn place(&mut self, device: &Device, max_positions: usize) -> Result<()> {
        // The head's own placement first, so that a model whose resident path
        // cannot be built still runs its largest matvec on the device -- which
        // is what every version before this one did.
        self.output.place(device)?;

        #[cfg(feature = "cuda")]
        {
            let layers: Vec<_> = self
                .layers
                .iter()
                .map(|l| {
                    (
                        l.attn_norm.as_slice(),
                        &l.attn,
                        l.ffn_norm.as_slice(),
                        &l.ffn,
                    )
                })
                .collect();
            self.resident = super::qwen3_cuda::Resident::new(
                device,
                &self.config,
                &self.embd,
                &layers,
                &self.output_norm,
                &self.output,
                max_positions,
            )?;
        }
        let _ = max_positions;
        Ok(())
    }

    fn from_source(src: &impl ModelSource) -> Result<Self> {
        let config = Qwen3Config::from_source(src)?;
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
                    attn_norm: load::vector(src, &load::blk(i, "attn_norm"), h)?,
                    attn: Attn::load(src, i, attn)?,
                    ffn_norm: load::vector(src, &load::blk(i, "ffn_norm"), h)?,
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
            output: Head::new(output),
            #[cfg(feature = "cuda")]
            resident: None,
        })
    }

    fn fully_on_device(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.resident.is_some();
        #[cfg(not(feature = "cuda"))]
        false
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

    fn step(
        &self,
        token: u32,
        cache: &mut Cache,
        s: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()> {
        let c = &self.config;
        let pos = cache.len();
        let eps = c.rms_norm_eps;

        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.resident {
            // The host `Cache` is not written on this path: each layer's
            // `Attention` holds its own copy in VRAM, and `step` keeps the two
            // in step by resetting the device caches when `pos` is zero. The
            // host cache is still advanced below, because `pos` is read from
            // its length.
            gpu.step(token, pos, logits)?;
            cache.advance(1);
            return Ok(());
        }

        layers::embed(&self.embd, token, &mut s.x);

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block.
            cpu::rms_norm(&s.x, &layer.attn_norm, eps, &mut s.xn);
            layer
                .attn
                .forward(l, pos, cache, &s.xn, &mut s.attn, &mut s.out);
            add(&mut s.x, &s.out);

            // Feed-forward block (SwiGLU).
            cpu::rms_norm(&s.x, &layer.ffn_norm, eps, &mut s.xn);
            layer.ffn.forward(&s.xn, &mut s.ffn, &mut s.out);
            add(&mut s.x, &s.out);
        }

        cpu::rms_norm(&s.x, &self.output_norm, eps, &mut s.xn);
        self.output.matvec(&s.xn, logits)?;
        cache.advance(1);
        Ok(())
    }
}

//! LFM3 models: a hybrid of short convolutions, full attention and
//! sliding-window attention. See `docs/model-support.md` for the layer
//! formula and the GGUF layout.

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::layers::{self, Embedding, Ffn, Norm, Projection, add, matvec, matvecs};
use crate::load::{self, Matrix};
use crate::models::meta::{Meta, check_grouping, size};
use crate::models::{Model, ModelInfo, Scratch};
use crate::ops::cpu;
use crate::ops::placement::Device;
use crate::weights::ModelSource;

/// What a layer mixes tokens with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Short causal convolution.
    Conv,
    /// Attention over every past position, with partial RoPE.
    FullAttention,
    /// Attention over the last [`Lfm3Config::sliding_window`] positions.
    SlidingAttention,
}

/// Hyperparameters of an LFM3 model, read from a [`ModelSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm3Config {
    /// Kind of each layer; its length is the number of layers.
    pub layer_kinds: Vec<LayerKind>,
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Width of the feed-forward hidden layer.
    pub intermediate_size: usize,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of key/value heads of the attention layers.
    pub n_kv_heads: usize,
    /// Size of one attention head.
    pub head_dim: usize,
    /// Number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// Context length the model was trained for.
    pub max_context: usize,
    /// RoPE base frequency of full-attention layers.
    pub rope_theta: f32,
    /// RoPE base frequency of sliding-window layers.
    pub rope_theta_swa: f32,
    /// Positions a sliding-window layer reads, the current one included.
    pub sliding_window: usize,
    /// Taps of the short convolution, the current input included.
    pub conv_kernel: usize,
    /// Epsilon used by every RMSNorm.
    pub rms_norm_eps: f32,
}

impl Lfm3Config {
    /// Reads the configuration from a model's metadata.
    pub fn from_source(src: &impl ModelSource) -> Result<Self> {
        let meta = Meta::new(src, "lfm3")?;

        let n_layers = meta.int("block_count")?;
        let n_heads = meta.int("attention.head_count")?;
        // One entry per layer; 0 marks a convolution layer.
        let kv_heads = meta.ints("attention.head_count_kv")?;
        let sliding = meta.bools("attention.sliding_window_pattern")?;
        if kv_heads.len() != n_layers || sliding.len() != n_layers {
            return Err(Error::InvalidConfig(format!(
                "per-layer metadata must have {n_layers} entries"
            )));
        }
        let layer_kinds: Vec<LayerKind> = kv_heads
            .iter()
            .zip(&sliding)
            .map(|(&kv, &sliding)| match (kv, sliding) {
                (0, _) => LayerKind::Conv,
                (_, false) => LayerKind::FullAttention,
                (_, true) => LayerKind::SlidingAttention,
            })
            .collect();
        // Every attention layer must have the same number of KV heads, since
        // they share one set of shapes.
        let mut attn_kv = kv_heads.iter().copied().filter(|&kv| kv != 0);
        let n_kv_heads = size(
            meta.key("attention.head_count_kv"),
            attn_kv.next().unwrap_or(0),
        )?;
        if attn_kv.any(|kv| kv as usize != n_kv_heads) {
            return Err(Error::InvalidConfig(
                "attention layers must have equal KV head counts".into(),
            ));
        }
        check_grouping(n_heads, n_kv_heads)?;

        Ok(Lfm3Config {
            layer_kinds,
            hidden_size: meta.int("embedding_length")?,
            intermediate_size: meta.int("feed_forward_length")?,
            n_heads,
            n_kv_heads,
            head_dim: meta.head_dim()?,
            vocab_size: meta.vocab_size()?,
            max_context: meta.int("context_length")?,
            rope_theta: meta.float("rope.freq_base")?,
            rope_theta_swa: meta.float("rope.freq_base_swa")?,
            sliding_window: meta.int("attention.sliding_window")?,
            conv_kernel: meta.int("shortconv.l_cache")?,
            rms_norm_eps: meta.float("attention.layer_norm_rms_epsilon")?,
        })
    }
}

#[derive(Debug)]
struct Attention {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// One output gate per query head.
    gate: Matrix,
    o: Matrix,
}

#[derive(Debug)]
struct ShortConv {
    /// Projects to B, C and x, in that order.
    in_proj: Matrix,
    /// `[hidden][kernel]`.
    conv: Vec<f32>,
    out_proj: Matrix,
}

#[derive(Debug)]
enum Mixer {
    // Boxed: an attention mixer holds seven matrices, a convolution three.
    Attention(Box<Attention>),
    ShortConv(ShortConv),
}

#[derive(Debug)]
struct Layer {
    kind: LayerKind,
    attn_norm: Vec<f32>,
    mixer: Mixer,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
    post_ffw_norm: Vec<f32>,
}

/// A loaded LFM3 model. Weight matrices stay where the source keeps them;
/// norms, RoPE factors and convolution weights are copied out.
pub struct Lfm3 {
    config: Lfm3Config,
    info: ModelInfo,
    cache_specs: Vec<LayerCacheSpec>,
    /// Where this model's operators run; only the head ever moves.
    device: Device,
    embd: Embedding,
    /// Divides each RoPE angle of full-attention layers, `[head_dim / 2]`.
    /// GGUF writes partial RoPE this way: a huge factor means no rotation.
    rope_freqs: Vec<f32>,
    layers: Vec<Layer>,
    output_norm: Norm,
    output: Projection,
}

impl Lfm3 {
    /// The model's hyperparameters.
    pub fn config(&self) -> &Lfm3Config {
        &self.config
    }

    /// Attention of the token at `pos` over the positions its layer reads,
    /// from `s.xn` into `s.out`.
    fn attention(
        &self,
        l: usize,
        kind: LayerKind,
        a: &Attention,
        pos: usize,
        cache: &mut Cache,
        s: &mut Scratch,
    ) -> Result<()> {
        let c = &self.config;
        let hd = c.head_dim;
        let eps = c.rms_norm_eps;
        // Host slices throughout: this architecture's mixers have no device
        // kernel, so its buffers are allocated on the host and the accessors
        // only spell that out.
        matvecs(
            s.xn.host()?,
            [
                (&a.q, s.attn.q.host_mut()?),
                (&a.k, s.attn.k.host_mut()?),
                (&a.v, s.attn.v.host_mut()?),
                (&a.gate, &mut s.attn.head_gate),
            ],
        );
        // Full layers rotate only the pairs `rope_freqs` lets through, with
        // their own θ; sliding layers rotate every pair.
        let (theta, factors, start) = match kind {
            LayerKind::SlidingAttention => (
                c.rope_theta_swa,
                None,
                (pos + 1).saturating_sub(c.sliding_window),
            ),
            _ => (c.rope_theta, Some(&self.rope_freqs[..]), 0),
        };
        layers::qk_norm_rope(
            s.attn.q.host_mut()?,
            hd,
            &a.q_norm,
            eps,
            pos,
            theta,
            factors,
        );
        layers::qk_norm_rope(
            s.attn.k.host_mut()?,
            hd,
            &a.k_norm,
            eps,
            pos,
            theta,
            factors,
        );
        layers::attend(cache, l, pos, start, c.n_kv_heads, hd, &mut s.attn)?;
        layers::gate_heads(s.attn.heads.host_mut()?, &s.attn.head_gate);
        matvec(&a.o, s.attn.heads.host()?, s.out.host_mut()?);
        Ok(())
    }
}

/// The short convolution block of layer `l`, from `s.xn` into
/// `s.out`: `out_proj(C ⊙ conv(B ⊙ x))`.
fn short_conv(l: usize, conv: &ShortConv, cache: &mut Cache, s: &mut Scratch) -> Result<()> {
    matvec(&conv.in_proj, s.xn.host()?, &mut s.conv.bcx);
    let (b, rest) = s.conv.bcx.split_at_mut(s.xn.len());
    let (c, x) = rest.split_at(b.len());
    for (b, x) in b.iter_mut().zip(x) {
        *b *= x;
    }
    layers::short_conv(b, cache.conv_state_mut(l), &conv.conv, &mut s.conv.out);
    for (y, c) in s.conv.out.iter_mut().zip(c) {
        *y *= c;
    }
    matvec(&conv.out_proj, &s.conv.out, s.out.host_mut()?);
    Ok(())
}

impl Model for Lfm3 {
    /// Only the head is placed; see [`Qwen3Moe::place`](super::qwen3moe) for
    /// why an architecture whose mixers have no kernel still places that one.
    fn place(&mut self, device: Device, _max_positions: usize) -> Result<()> {
        self.output.place(&device)?;
        self.device = device;
        Ok(())
    }

    fn from_source(src: &impl ModelSource) -> Result<Self> {
        let config = Lfm3Config::from_source(src)?;
        let c = &config;
        let h = c.hidden_size;
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;

        let layers = c
            .layer_kinds
            .iter()
            .enumerate()
            .map(|(i, &kind)| {
                let n = |s: &str| load::blk(i, s);
                let mixer = match kind {
                    LayerKind::Conv => Mixer::ShortConv(ShortConv {
                        in_proj: load::matrix(src, &n("shortconv.in_proj"), 3 * h, h)?,
                        conv: load::floats(src, &n("shortconv.conv"), &[h, c.conv_kernel])?,
                        out_proj: load::matrix(src, &n("shortconv.out_proj"), h, h)?,
                    }),
                    LayerKind::FullAttention | LayerKind::SlidingAttention => {
                        Mixer::Attention(Box::new(Attention {
                            q: load::matrix(src, &n("attn_q"), q_dim, h)?,
                            k: load::matrix(src, &n("attn_k"), kv_dim, h)?,
                            v: load::matrix(src, &n("attn_v"), kv_dim, h)?,
                            q_norm: load::vector(src, &n("attn_q_norm"), c.head_dim)?,
                            k_norm: load::vector(src, &n("attn_k_norm"), c.head_dim)?,
                            gate: load::matrix(src, &n("attn_gate"), c.n_heads, h)?,
                            o: load::matrix(src, &n("attn_output"), h, q_dim)?,
                        }))
                    }
                };
                Ok(Layer {
                    kind,
                    attn_norm: load::vector(src, &n("attn_norm"), h)?,
                    mixer,
                    post_attention_norm: load::vector(src, &n("post_attention_norm"), h)?,
                    ffn_norm: load::vector(src, &n("ffn_norm"), h)?,
                    ffn: Ffn::load(src, i, h, c.intermediate_size)?,
                    post_ffw_norm: load::vector(src, &n("post_ffw_norm"), h)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embd, output) = load::lm_head(src, c.vocab_size, h)?;
        let output_norm = Norm::new(load::vector(src, "output_norm.weight", h)?, c.rms_norm_eps);
        let rope_freqs = load::vector(src, "rope_freqs.weight", c.head_dim / 2)?;

        let info = ModelInfo {
            architecture: "lfm3".into(),
            vocab_size: c.vocab_size,
            max_context: c.max_context,
            eos_token: super::eos_token(src),
        };
        let cache_specs = c
            .layer_kinds
            .iter()
            .map(|kind| match kind {
                LayerKind::Conv => LayerCacheSpec::Conv {
                    channels: h,
                    kernel: c.conv_kernel,
                },
                LayerKind::FullAttention => LayerCacheSpec::Full {
                    kv_heads: c.n_kv_heads,
                    head_dim: c.head_dim,
                },
                LayerKind::SlidingAttention => LayerCacheSpec::Sliding {
                    kv_heads: c.n_kv_heads,
                    head_dim: c.head_dim,
                    window: c.sliding_window,
                },
            })
            .collect();
        Ok(Lfm3 {
            config,
            info,
            cache_specs,
            device: Device::Cpu,
            embd: Embedding::new(embd),
            rope_freqs,
            layers,
            output_norm,
            output: Projection::one(output),
        })
    }

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn cache_specs(&self) -> &[LayerCacheSpec] {
        &self.cache_specs
    }

    fn new_scratch(&self, max_positions: usize) -> Result<Scratch> {
        let c = &self.config;
        Ok(Scratch::new(
            &Device::Cpu,
            c.hidden_size,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            c.intermediate_size,
            c.vocab_size,
            max_positions,
        )?
        // LFM3 gates each attention head and has short-convolution layers.
        .with_head_gate(c.n_heads)
        .with_short_conv(c.hidden_size))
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
        self.embd.run(token, &mut s.x)?;

        for (l, layer) in self.layers.iter().enumerate() {
            // Mixer block, with norms before and after.
            cpu::rms_norm(s.x.host()?, &layer.attn_norm, eps, s.xn.host_mut()?);
            match &layer.mixer {
                Mixer::Attention(a) => self.attention(l, layer.kind, a, pos, cache, s)?,
                Mixer::ShortConv(conv) => short_conv(l, conv, cache, s)?,
            }
            cpu::rms_norm_inplace(s.out.host_mut()?, &layer.post_attention_norm, eps);
            add(s.x.host_mut()?, s.out.host()?);

            // Feed-forward block (SwiGLU), with norms before and after.
            cpu::rms_norm(s.x.host()?, &layer.ffn_norm, eps, s.xn.host_mut()?);
            layer.ffn.forward(&s.xn, &mut s.ffn, &mut s.out)?;
            cpu::rms_norm_inplace(s.out.host_mut()?, &layer.post_ffw_norm, eps);
            add(s.x.host_mut()?, s.out.host()?);
        }

        self.output_norm.run(&s.x, &mut s.xn)?;
        self.output.run(&s.xn, &mut [&mut s.logits])?;
        s.logits.to_host(logits)?;
        cache.advance(1);
        Ok(())
    }
}

//! LFM3 models: a hybrid of short convolutions, full attention and
//! sliding-window attention. See `docs/model-support.md` for the layer
//! formula and the GGUF layout.

use std::path::Path;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::layers::{self, Ffn, Matrix, add, matvec, matvecs};
use crate::models::meta::{Meta, check_grouping, size};
use crate::models::{Model, ModelInfo, StepModel};
use crate::ops::cpu;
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
    embd: Matrix,
    /// Divides each RoPE angle of full-attention layers, `[head_dim / 2]`.
    /// GGUF writes partial RoPE this way: a huge factor means no rotation.
    rope_freqs: Vec<f32>,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    output: Matrix,
}

impl Lfm3 {
    /// Loads an LFM3 GGUF file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_source(&GgufFile::open(path)?)
    }

    /// Loads an LFM3 model from any source of metadata and weights.
    pub fn from_source(src: &impl ModelSource) -> Result<Self> {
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
                let n = |s: &str| layers::blk(i, s);
                let mixer = match kind {
                    LayerKind::Conv => Mixer::ShortConv(ShortConv {
                        in_proj: layers::matrix(src, &n("shortconv.in_proj"), 3 * h, h)?,
                        conv: layers::floats(src, &n("shortconv.conv"), &[h, c.conv_kernel])?,
                        out_proj: layers::matrix(src, &n("shortconv.out_proj"), h, h)?,
                    }),
                    LayerKind::FullAttention | LayerKind::SlidingAttention => {
                        Mixer::Attention(Box::new(Attention {
                            q: layers::matrix(src, &n("attn_q"), q_dim, h)?,
                            k: layers::matrix(src, &n("attn_k"), kv_dim, h)?,
                            v: layers::matrix(src, &n("attn_v"), kv_dim, h)?,
                            q_norm: layers::vector(src, &n("attn_q_norm"), c.head_dim)?,
                            k_norm: layers::vector(src, &n("attn_k_norm"), c.head_dim)?,
                            gate: layers::matrix(src, &n("attn_gate"), c.n_heads, h)?,
                            o: layers::matrix(src, &n("attn_output"), h, q_dim)?,
                        }))
                    }
                };
                Ok(Layer {
                    kind,
                    attn_norm: layers::vector(src, &n("attn_norm"), h)?,
                    mixer,
                    post_attention_norm: layers::vector(src, &n("post_attention_norm"), h)?,
                    ffn_norm: layers::vector(src, &n("ffn_norm"), h)?,
                    ffn: Ffn::load(src, i, h, c.intermediate_size)?,
                    post_ffw_norm: layers::vector(src, &n("post_ffw_norm"), h)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embd, output) = layers::lm_head(src, c.vocab_size, h)?;
        let output_norm = layers::vector(src, "output_norm.weight", h)?;
        let rope_freqs = layers::vector(src, "rope_freqs.weight", c.head_dim / 2)?;

        let info = ModelInfo {
            architecture: "lfm3".into(),
            vocab_size: c.vocab_size,
            max_context: c.max_context,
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
            embd,
            rope_freqs,
            layers,
            output_norm,
            output,
        })
    }

    /// The model's hyperparameters.
    pub fn config(&self) -> &Lfm3Config {
        &self.config
    }

    /// Attention of the token at `pos` over the positions its layer reads,
    /// from `s.shared.xn` into `s.shared.out`.
    fn attention(
        &self,
        l: usize,
        kind: LayerKind,
        a: &Attention,
        pos: usize,
        cache: &mut Cache,
        s: &mut Scratch,
    ) {
        let c = &self.config;
        let hd = c.head_dim;
        let eps = c.rms_norm_eps;
        matvecs(
            &s.shared.xn,
            [
                (&a.q, &mut s.shared.q),
                (&a.k, &mut s.shared.k),
                (&a.v, &mut s.shared.v),
                (&a.gate, &mut s.head_gate),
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
        layers::qk_norm_rope(&mut s.shared.q, hd, &a.q_norm, eps, pos, theta, factors);
        layers::qk_norm_rope(&mut s.shared.k, hd, &a.k_norm, eps, pos, theta, factors);
        layers::attend(cache, l, pos, start, c.n_kv_heads, hd, &mut s.shared);
        layers::gate_heads(&mut s.shared.attn, &s.head_gate);
        matvec(&a.o, &s.shared.attn, &mut s.shared.out);
    }
}

/// The short convolution block of layer `l`, from `s.shared.xn` into
/// `s.shared.out`: `out_proj(C ⊙ conv(B ⊙ x))`.
fn short_conv(l: usize, conv: &ShortConv, cache: &mut Cache, s: &mut Scratch) {
    matvec(&conv.in_proj, &s.shared.xn, &mut s.bcx);
    let (b, rest) = s.bcx.split_at_mut(s.shared.xn.len());
    let (c, x) = rest.split_at(b.len());
    for (b, x) in b.iter_mut().zip(x) {
        *b *= x;
    }
    layers::short_conv(b, cache.conv_state_mut(l), &conv.conv, &mut s.conv);
    for (y, c) in s.conv.iter_mut().zip(c) {
        *y *= c;
    }
    matvec(&conv.out_proj, &s.conv, &mut s.shared.out);
}

impl Model for Lfm3 {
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

impl StepModel for Lfm3 {
    type Scratch = Scratch;

    fn new_scratch(&self, max_positions: usize) -> Scratch {
        let c = &self.config;
        Scratch {
            shared: layers::Scratch::new(
                c.hidden_size,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
                c.intermediate_size,
                max_positions,
            ),
            head_gate: vec![0.0; c.n_heads],
            bcx: vec![0.0; 3 * c.hidden_size],
            conv: vec![0.0; c.hidden_size],
        }
    }

    fn step(&self, token: u32, cache: &mut Cache, s: &mut Scratch, logits: &mut [f32]) {
        let c = &self.config;
        let pos = cache.len();
        let eps = c.rms_norm_eps;
        layers::embed(&self.embd, token, &mut s.shared.x);

        for (l, layer) in self.layers.iter().enumerate() {
            // Mixer block, with norms before and after.
            cpu::rms_norm(&s.shared.x, &layer.attn_norm, eps, &mut s.shared.xn);
            match &layer.mixer {
                Mixer::Attention(a) => self.attention(l, layer.kind, a, pos, cache, s),
                Mixer::ShortConv(conv) => short_conv(l, conv, cache, s),
            }
            cpu::rms_norm_inplace(&mut s.shared.out, &layer.post_attention_norm, eps);
            add(&mut s.shared.x, &s.shared.out);

            // Feed-forward block (SwiGLU), with norms before and after.
            cpu::rms_norm(&s.shared.x, &layer.ffn_norm, eps, &mut s.shared.xn);
            layer.ffn.forward(
                &s.shared.xn,
                &mut s.shared.gate,
                &mut s.shared.up,
                &mut s.shared.out,
            );
            cpu::rms_norm_inplace(&mut s.shared.out, &layer.post_ffw_norm, eps);
            add(&mut s.shared.x, &s.shared.out);
        }

        cpu::rms_norm(&s.shared.x, &self.output_norm, eps, &mut s.shared.xn);
        matvec(&self.output, &s.shared.xn, logits);
        cache.advance(1);
    }
}

/// Per-call buffers: the ones every architecture needs, plus what LFM3's
/// attention gate and short convolutions need.
pub(crate) struct Scratch {
    shared: layers::Scratch,
    /// One output gate per query head.
    head_gate: Vec<f32>,
    /// The convolution's input projection: B, C and x.
    bcx: Vec<f32>,
    /// The convolution's output, one value per channel.
    conv: Vec<f32>,
}

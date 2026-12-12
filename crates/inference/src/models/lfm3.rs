//! LFM3 models: a hybrid of short convolutions, full attention and
//! sliding-window attention. See `docs/model-support.md` for the layer
//! formula and the GGUF layout.

use std::path::Path;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::layers::{self, Matrix, add, matvec, matvecs};
use crate::models::{Model, ModelInfo};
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
        let arch: &str = src.require("general.architecture")?;
        if arch != "lfm3" {
            return Err(Error::UnsupportedArchitecture(arch.into()));
        }
        let key = |k: &str| format!("{arch}.{k}");
        // Sizes must be non-zero and fit in usize, which the metadata format
        // may not require.
        let size = |k: &str, v: u64| -> Result<usize> {
            usize::try_from(v)
                .ok()
                .filter(|v| *v > 0)
                .ok_or_else(|| Error::MissingMetadata(key(k)))
        };
        let int = |k: &str| size(k, src.require(&key(k))?);
        let float = |k: &str| src.require::<f32>(&key(k));

        let n_layers = int("block_count")?;
        let n_heads = int("attention.head_count")?;
        // One entry per layer; 0 marks a convolution layer.
        let kv_heads: Vec<u64> = src.require(&key("attention.head_count_kv"))?;
        let sliding: Vec<bool> = src.require(&key("attention.sliding_window_pattern"))?;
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
        let n_kv_heads = size("attention.head_count_kv", attn_kv.next().unwrap_or(0))?;
        if attn_kv.any(|kv| kv as usize != n_kv_heads) {
            return Err(Error::InvalidConfig(
                "attention layers must have equal KV head counts".into(),
            ));
        }
        if n_heads % n_kv_heads != 0 {
            return Err(Error::InvalidConfig(format!(
                "{n_heads} query heads cannot be grouped over {n_kv_heads} KV heads"
            )));
        }
        let head_dim = int("attention.key_length")?;
        if head_dim % 2 != 0 || int("attention.value_length")? != head_dim {
            return Err(Error::InvalidConfig(
                "head size must be even and equal for keys and values".into(),
            ));
        }

        let embd = src
            .tensor("token_embd.weight")?
            .ok_or_else(|| Error::MissingTensor("token_embd.weight".into()))?;
        let vocab_size = match *embd.shape() {
            [vocab, _] => vocab,
            _ => {
                return Err(Error::InvalidConfig(
                    "token_embd.weight must be two-dimensional".into(),
                ));
            }
        };

        Ok(Lfm3Config {
            layer_kinds,
            hidden_size: int("embedding_length")?,
            intermediate_size: int("feed_forward_length")?,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_context: int("context_length")?,
            rope_theta: float("rope.freq_base")?,
            rope_theta_swa: float("rope.freq_base_swa")?,
            sliding_window: int("attention.sliding_window")?,
            conv_kernel: int("shortconv.l_cache")?,
            rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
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
    gate: Matrix,
    up: Matrix,
    down: Matrix,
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

        let matrix = |name: &str, rows: usize, cols: usize| src.require_tensor(name, &[rows, cols]);
        let vector = |name: &str, len: usize| layers::vector(src, name, len);

        let layers = c
            .layer_kinds
            .iter()
            .enumerate()
            .map(|(i, &kind)| {
                let n = |s: &str| format!("blk.{i}.{s}.weight");
                let mixer = match kind {
                    LayerKind::Conv => Mixer::ShortConv(ShortConv {
                        in_proj: matrix(&n("shortconv.in_proj"), 3 * h, h)?,
                        conv: layers::floats(src, &n("shortconv.conv"), &[h, c.conv_kernel])?,
                        out_proj: matrix(&n("shortconv.out_proj"), h, h)?,
                    }),
                    LayerKind::FullAttention | LayerKind::SlidingAttention => {
                        Mixer::Attention(Box::new(Attention {
                            q: matrix(&n("attn_q"), q_dim, h)?,
                            k: matrix(&n("attn_k"), kv_dim, h)?,
                            v: matrix(&n("attn_v"), kv_dim, h)?,
                            q_norm: vector(&n("attn_q_norm"), c.head_dim)?,
                            k_norm: vector(&n("attn_k_norm"), c.head_dim)?,
                            gate: matrix(&n("attn_gate"), c.n_heads, h)?,
                            o: matrix(&n("attn_output"), h, q_dim)?,
                        }))
                    }
                };
                Ok(Layer {
                    kind,
                    attn_norm: vector(&n("attn_norm"), h)?,
                    mixer,
                    post_attention_norm: vector(&n("post_attention_norm"), h)?,
                    ffn_norm: vector(&n("ffn_norm"), h)?,
                    gate: matrix(&n("ffn_gate"), c.intermediate_size, h)?,
                    up: matrix(&n("ffn_up"), c.intermediate_size, h)?,
                    down: matrix(&n("ffn_down"), h, c.intermediate_size)?,
                    post_ffw_norm: vector(&n("post_ffw_norm"), h)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let embd = matrix("token_embd.weight", c.vocab_size, h)?;
        // LFM3 ties the LM head to the embeddings; a file may still have one.
        let output = if src.tensor("output.weight")?.is_some() {
            matrix("output.weight", c.vocab_size, h)?
        } else {
            embd.clone()
        };
        let output_norm = vector("output_norm.weight", h)?;
        let rope_freqs = vector("rope_freqs.weight", c.head_dim / 2)?;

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

    fn step(&self, token: u32, cache: &mut Cache, s: &mut Scratch, logits: &mut [f32]) {
        let c = &self.config;
        let pos = cache.len();
        let eps = c.rms_norm_eps;
        layers::embed(&self.embd, token, &mut s.x);

        for (l, layer) in self.layers.iter().enumerate() {
            // Mixer block, with norms before and after.
            cpu::rms_norm(&s.x, &layer.attn_norm, eps, &mut s.xn);
            match &layer.mixer {
                Mixer::Attention(a) => self.attention(l, layer.kind, a, pos, cache, s),
                Mixer::ShortConv(conv) => short_conv(l, conv, cache, s),
            }
            cpu::rms_norm_inplace(&mut s.out, &layer.post_attention_norm, eps);
            add(&mut s.x, &s.out);

            // Feed-forward block (SwiGLU), with norms before and after.
            cpu::rms_norm(&s.x, &layer.ffn_norm, eps, &mut s.xn);
            matvecs(&s.xn, [(&layer.gate, &mut s.gate), (&layer.up, &mut s.up)]);
            layers::swiglu(&mut s.gate, &s.up);
            matvec(&layer.down, &s.gate, &mut s.out);
            cpu::rms_norm_inplace(&mut s.out, &layer.post_ffw_norm, eps);
            add(&mut s.x, &s.out);
        }

        cpu::rms_norm(&s.x, &self.output_norm, eps, &mut s.xn);
        matvec(&self.output, &s.xn, logits);
        cache.advance(1);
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
    ) {
        let c = &self.config;
        let hd = c.head_dim;
        matvecs(
            &s.xn,
            [
                (&a.q, &mut s.q),
                (&a.k, &mut s.k),
                (&a.v, &mut s.v),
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
        for head in s.q.chunks_exact_mut(hd) {
            cpu::rms_norm_inplace(head, &a.q_norm, c.rms_norm_eps);
            cpu::rope_neox_factors(head, pos, theta, factors);
        }
        for head in s.k.chunks_exact_mut(hd) {
            cpu::rms_norm_inplace(head, &a.k_norm, c.rms_norm_eps);
            cpu::rope_neox_factors(head, pos, theta, factors);
        }
        cache.write(l, pos, &s.k, &s.v);

        let (keys, values) = cache.layer_range(l, start, pos + 1);
        layers::attention(
            &s.q,
            keys,
            values,
            c.n_kv_heads,
            hd,
            pos + 1 - start,
            &mut s.scores,
            &mut s.attn,
        );
        layers::gate_heads(&mut s.attn, &s.head_gate);
        matvec(&a.o, &s.attn, &mut s.out);
    }
}

/// The short convolution block of layer `l`, from `s.xn` into `s.out`:
/// `out_proj(C ⊙ conv(B ⊙ x))`.
fn short_conv(l: usize, conv: &ShortConv, cache: &mut Cache, s: &mut Scratch) {
    matvec(&conv.in_proj, &s.xn, &mut s.bcx);
    let (b, rest) = s.bcx.split_at_mut(s.xn.len());
    let (c, x) = rest.split_at(b.len());
    for (b, x) in b.iter_mut().zip(x) {
        *b *= x;
    }
    layers::short_conv(b, cache.conv_state_mut(l), &conv.conv, &mut s.conv);
    for (y, c) in s.conv.iter_mut().zip(c) {
        *y *= c;
    }
    matvec(&conv.out_proj, &s.conv, &mut s.out);
}

impl Model for Lfm3 {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn cache_specs(&self) -> &[LayerCacheSpec] {
        &self.cache_specs
    }

    fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>> {
        let c = &self.config;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= c.vocab_size) {
            return Err(Error::InvalidToken(t));
        }
        // Checked before any layer runs: convolution state changes in place,
        // so a failure partway would leave it ahead of the token count.
        cache.reserve(tokens.len())?;

        let mut logits = vec![0.0; tokens.len() * c.vocab_size];
        let mut s = Scratch::new(c, cache.len() + tokens.len());
        // One token at a time, on a rayon worker, as in `Qwen3::forward`.
        rayon::scope(|_| {
            for (&token, out) in tokens.iter().zip(logits.chunks_exact_mut(c.vocab_size)) {
                self.step(token, cache, &mut s, out);
            }
        });
        Ok(logits)
    }
}

/// Per-call buffers, allocated once per [`Model::forward`].
struct Scratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    /// Output of the mixer or the FFN, before its post norm.
    out: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    head_gate: Vec<f32>,
    attn: Vec<f32>,
    scores: Vec<f32>,
    bcx: Vec<f32>,
    conv: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl Scratch {
    fn new(c: &Lfm3Config, max_positions: usize) -> Self {
        let kv_dim = c.n_kv_heads * c.head_dim;
        Scratch {
            x: vec![0.0; c.hidden_size],
            xn: vec![0.0; c.hidden_size],
            out: vec![0.0; c.hidden_size],
            q: vec![0.0; c.n_heads * c.head_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            head_gate: vec![0.0; c.n_heads],
            attn: vec![0.0; c.n_heads * c.head_dim],
            // One row of `max_positions` scores per query head.
            scores: vec![0.0; c.n_heads * max_positions],
            bcx: vec![0.0; 3 * c.hidden_size],
            conv: vec![0.0; c.hidden_size],
            gate: vec![0.0; c.intermediate_size],
            up: vec![0.0; c.intermediate_size],
        }
    }
}

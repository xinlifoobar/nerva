//! Qwen3 dense models: hyperparameters and forward pass.

use std::path::Path;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::layers::{self, Matrix, add, matvec, matvecs};
use crate::models::{Model, ModelInfo};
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
        let arch: &str = src.require("general.architecture")?;
        if arch != "qwen3" {
            return Err(Error::UnsupportedArchitecture(arch.into()));
        }

        // Model keys are prefixed with the architecture name. Sizes must also be
        // non-zero and fit in usize, which the metadata format may not require.
        let int = |key: &str| -> Result<usize> {
            let full = format!("{arch}.{key}");
            let v: u64 = src.require(&full)?;
            usize::try_from(v)
                .ok()
                .filter(|v| *v > 0)
                .ok_or(Error::MissingMetadata(full))
        };
        let float = |key: &str| src.require::<f32>(&format!("{arch}.{key}"));

        let n_heads = int("attention.head_count")?;
        let n_kv_heads = int("attention.head_count_kv")?;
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

        Ok(Qwen3Config {
            n_layers: int("block_count")?,
            hidden_size: int("embedding_length")?,
            intermediate_size: int("feed_forward_length")?,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_context: int("context_length")?,
            rope_theta: float("rope.freq_base")?,
            rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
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
    gate: Matrix,
    up: Matrix,
    down: Matrix,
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
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;

        let matrix = |name: &str, rows: usize, cols: usize| src.require_tensor(name, &[rows, cols]);
        let vector = |name: &str, len: usize| layers::vector(src, name, len);

        let layers = (0..c.n_layers)
            .map(|i| {
                let n = |s: &str| format!("blk.{i}.{s}.weight");
                Ok(Layer {
                    attn_norm: vector(&n("attn_norm"), c.hidden_size)?,
                    q: matrix(&n("attn_q"), q_dim, c.hidden_size)?,
                    k: matrix(&n("attn_k"), kv_dim, c.hidden_size)?,
                    v: matrix(&n("attn_v"), kv_dim, c.hidden_size)?,
                    q_norm: vector(&n("attn_q_norm"), c.head_dim)?,
                    k_norm: vector(&n("attn_k_norm"), c.head_dim)?,
                    o: matrix(&n("attn_output"), c.hidden_size, q_dim)?,
                    ffn_norm: vector(&n("ffn_norm"), c.hidden_size)?,
                    gate: matrix(&n("ffn_gate"), c.intermediate_size, c.hidden_size)?,
                    up: matrix(&n("ffn_up"), c.intermediate_size, c.hidden_size)?,
                    down: matrix(&n("ffn_down"), c.hidden_size, c.intermediate_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let embd = matrix("token_embd.weight", c.vocab_size, c.hidden_size)?;
        // Files for models with tied embeddings may have no separate LM head.
        let output = if src.tensor("output.weight")?.is_some() {
            matrix("output.weight", c.vocab_size, c.hidden_size)?
        } else {
            embd.clone()
        };
        let output_norm = vector("output_norm.weight", c.hidden_size)?;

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

    fn step(&self, token: u32, cache: &mut Cache, s: &mut Scratch, logits: &mut [f32]) {
        let c = &self.config;
        let pos = cache.len();
        let hd = c.head_dim;

        // `Tensor::new` checked that each row of `embd` (hidden_size elements)
        // is a whole number of blocks, so this cannot fail.
        let row_bytes = self
            .embd
            .dtype()
            .bytes_for(c.hidden_size)
            .expect("embedding rows are whole blocks");
        cpu::decode(
            self.embd.dtype(),
            &self.embd.bytes()[token as usize * row_bytes..],
            &mut s.x,
        );

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block.
            cpu::rms_norm(&s.x, &layer.attn_norm, c.rms_norm_eps, &mut s.xn);
            matvecs(
                &s.xn,
                [
                    (&layer.q, &mut s.q),
                    (&layer.k, &mut s.k),
                    (&layer.v, &mut s.v),
                ],
            );
            for head in s.q.chunks_exact_mut(hd) {
                cpu::rms_norm_inplace(head, &layer.q_norm, c.rms_norm_eps);
                cpu::rope_neox(head, pos, c.rope_theta);
            }
            for head in s.k.chunks_exact_mut(hd) {
                cpu::rms_norm_inplace(head, &layer.k_norm, c.rms_norm_eps);
                cpu::rope_neox(head, pos, c.rope_theta);
            }
            cache.write(l, pos, &s.k, &s.v);

            let (keys, values) = cache.layer(l, pos + 1);
            layers::attention(
                &s.q,
                keys,
                values,
                c.n_kv_heads,
                hd,
                pos + 1,
                &mut s.scores,
                &mut s.attn,
            );
            matvec(&layer.o, &s.attn, &mut s.xn);
            add(&mut s.x, &s.xn);

            // Feed-forward block (SwiGLU).
            cpu::rms_norm(&s.x, &layer.ffn_norm, c.rms_norm_eps, &mut s.xn);
            matvecs(&s.xn, [(&layer.gate, &mut s.gate), (&layer.up, &mut s.up)]);
            layers::swiglu(&mut s.gate, &s.up);
            matvec(&layer.down, &s.gate, &mut s.xn);
            add(&mut s.x, &s.xn);
        }

        cpu::rms_norm(&s.x, &self.output_norm, c.rms_norm_eps, &mut s.xn);
        matvec(&self.output, &s.xn, logits);
        cache.advance(1);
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
        let c = &self.config;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= c.vocab_size) {
            return Err(Error::InvalidToken(t));
        }
        cache.reserve(tokens.len())?;

        let mut logits = vec![0.0; tokens.len() * c.vocab_size];
        let mut s = Scratch::new(c, cache.len() + tokens.len());
        // Tokens are processed one at a time. For a causal model this gives the
        // same result as processing them together; batching prefill is a speed
        // optimisation for later.
        // Run the steps on a rayon worker, so the many small parallel calls
        // inside each step fork from the pool instead of each being injected
        // into it from outside.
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
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl Scratch {
    fn new(c: &Qwen3Config, max_positions: usize) -> Self {
        let kv_dim = c.n_kv_heads * c.head_dim;
        Scratch {
            x: vec![0.0; c.hidden_size],
            xn: vec![0.0; c.hidden_size],
            q: vec![0.0; c.n_heads * c.head_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; c.n_heads * c.head_dim],
            // One row of `max_positions` scores per query head.
            scores: vec![0.0; c.n_heads * max_positions],
            gate: vec![0.0; c.intermediate_size],
            up: vec![0.0; c.intermediate_size],
        }
    }
}

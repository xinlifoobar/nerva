//! Qwen3 dense model forward pass.

use std::path::Path;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::gguf::{GgufFile, TensorType};
use crate::kv_cache::KvCache;
use crate::ops::cpu;

/// A weight matrix inside the mapped file. Kept as an offset rather than a
/// slice so [`Model`] can own the file without borrowing from itself.
#[derive(Debug, Clone, Copy)]
struct Matrix {
    dtype: TensorType,
    rows: usize,
    cols: usize,
    offset: usize,
    size: usize,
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

/// A loaded Qwen3 dense model. Weights stay in the memory-mapped file;
/// only the small norm vectors are copied out.
pub struct Model {
    file: GgufFile,
    config: Config,
    embd: Matrix,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    output: Matrix,
}

impl Model {
    /// Loads a Qwen3 GGUF file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let config = Config::from_gguf(&file)?;
        let c = &config;
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;

        let matrix = |name: &str, rows: usize, cols: usize| matrix(&file, name, rows, cols);
        let vector = |name: &str, len: usize| vector(&file, name, len);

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
        // Models with tied embeddings (e.g. Qwen3-0.6B) have no separate LM head.
        let output = if file.tensor_info("output.weight").is_some() {
            matrix("output.weight", c.vocab_size, c.hidden_size)?
        } else {
            embd
        };
        let output_norm = vector("output_norm.weight", c.hidden_size)?;

        Ok(Model {
            file,
            config,
            embd,
            layers,
            output_norm,
            output,
        })
    }

    /// The model's hyperparameters.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Runs `tokens` through the model, continuing after the tokens already in
    /// `cache`, and appends them to the cache.
    ///
    /// Returns the logits of every input position, row-major
    /// `[tokens.len()][vocab_size]`. Nothing is added to the cache on error.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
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
        for (&token, out) in tokens.iter().zip(logits.chunks_exact_mut(c.vocab_size)) {
            self.step(token, cache, &mut s, out);
        }
        Ok(logits)
    }

    fn step(&self, token: u32, cache: &mut KvCache, s: &mut Scratch, logits: &mut [f32]) {
        let c = &self.config;
        let pos = cache.len();
        let hd = c.head_dim;
        let group = c.n_heads / c.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let row_bytes = self.embd.cols * self.embd.dtype.element_size();
        let embd = self.bytes(&self.embd);
        cpu::decode(
            self.embd.dtype,
            &embd[token as usize * row_bytes..],
            &mut s.x,
        );

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block.
            cpu::rms_norm(&s.x, &layer.attn_norm, c.rms_norm_eps, &mut s.xn);
            self.matvec(&layer.q, &s.xn, &mut s.q);
            self.matvec(&layer.k, &s.xn, &mut s.k);
            self.matvec(&layer.v, &s.xn, &mut s.v);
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
            let kv_stride = c.n_kv_heads * hd;
            for (h, (q, out)) in
                s.q.chunks_exact(hd)
                    .zip(s.attn.chunks_exact_mut(hd))
                    .enumerate()
            {
                let kv_off = (h / group) * hd;
                let scores = &mut s.scores[..=pos];
                for (t, score) in scores.iter_mut().enumerate() {
                    let k = &keys[t * kv_stride + kv_off..][..hd];
                    *score = cpu::dot(q, k) * scale;
                }
                cpu::softmax(scores);
                out.fill(0.0);
                for (t, &p) in scores.iter().enumerate() {
                    let v = &values[t * kv_stride + kv_off..][..hd];
                    for (o, v) in out.iter_mut().zip(v) {
                        *o += p * v;
                    }
                }
            }
            self.matvec(&layer.o, &s.attn, &mut s.xn);
            add(&mut s.x, &s.xn);

            // Feed-forward block (SwiGLU).
            cpu::rms_norm(&s.x, &layer.ffn_norm, c.rms_norm_eps, &mut s.xn);
            self.matvec(&layer.gate, &s.xn, &mut s.gate);
            self.matvec(&layer.up, &s.xn, &mut s.up);
            for (g, u) in s.gate.iter_mut().zip(&s.up) {
                *g = cpu::silu(*g) * u;
            }
            self.matvec(&layer.down, &s.gate, &mut s.xn);
            add(&mut s.x, &s.xn);
        }

        cpu::rms_norm(&s.x, &self.output_norm, c.rms_norm_eps, &mut s.xn);
        self.matvec(&self.output, &s.xn, logits);
        cache.advance(1);
    }

    fn bytes(&self, m: &Matrix) -> &[u8] {
        &self.file.bytes()[m.offset..m.offset + m.size]
    }

    fn matvec(&self, m: &Matrix, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!((m.rows, m.cols), (out.len(), x.len()));
        cpu::matvec(m.dtype, self.bytes(m), x, out);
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
    fn new(c: &Config, max_positions: usize) -> Self {
        let kv_dim = c.n_kv_heads * c.head_dim;
        Scratch {
            x: vec![0.0; c.hidden_size],
            xn: vec![0.0; c.hidden_size],
            q: vec![0.0; c.n_heads * c.head_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; c.n_heads * c.head_dim],
            scores: vec![0.0; max_positions],
            gate: vec![0.0; c.intermediate_size],
            up: vec![0.0; c.intermediate_size],
        }
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn shape_error(name: &str, expected: Vec<u64>, actual: &[u64]) -> Error {
    Error::ShapeMismatch {
        tensor: name.into(),
        expected,
        actual: actual.to_vec(),
    }
}

fn matrix(file: &GgufFile, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| Error::MissingTensor(name.into()))?;
    let expected = vec![cols as u64, rows as u64];
    if info.dims != expected {
        return Err(shape_error(name, expected, &info.dims));
    }
    Ok(Matrix {
        dtype: info.dtype,
        rows,
        cols,
        offset: info.offset,
        size: info.size,
    })
}

fn vector(file: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = file
        .tensor(name)
        .ok_or_else(|| Error::MissingTensor(name.into()))?;
    if t.dims != [len as u64] {
        return Err(shape_error(name, vec![len as u64], t.dims));
    }
    let mut out = vec![0.0; len];
    cpu::decode(t.dtype, t.data, &mut out);
    Ok(out)
}

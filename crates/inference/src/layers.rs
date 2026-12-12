//! Building blocks that model architectures share: attention over the
//! cache, the SwiGLU feed-forward, and weight helpers. Each architecture owns
//! its layer loop and calls these.

use rayon::prelude::*;

use crate::error::Result;
use crate::ops::cpu;
use crate::weights::{ModelSource, Tensor};

/// Weight matrices are [`Tensor`]s of shape `[rows, cols]`, checked on load.
pub(crate) type Matrix = Tensor;

/// `out = m · x`, checking the shapes in debug builds.
pub(crate) fn matvec(m: &Matrix, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(m.shape(), [out.len(), x.len()]);
    cpu::matvec(m.dtype(), m.bytes(), x, out);
}

/// [`cpu::matvecs`] over model matrices, checking their shapes.
pub(crate) fn matvecs<const N: usize>(x: &[f32], mats: [(&Matrix, &mut [f32]); N]) {
    let mut mats = mats.map(|(m, out)| {
        debug_assert_eq!(m.shape(), [out.len(), x.len()]);
        (m.dtype(), m.bytes(), out)
    });
    cpu::matvecs(x, &mut mats);
}

/// `x += y`, the residual connection.
pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Reads a 1-D tensor of `len` elements into a float vector.
pub(crate) fn vector(src: &impl ModelSource, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = src.require_tensor(name, &[len])?;
    let mut out = vec![0.0; len];
    cpu::decode(t.dtype(), t.bytes(), &mut out);
    Ok(out)
}

/// Scaled dot-product attention of one token over `n_positions` cached
/// positions, with grouped-query heads.
///
/// `q` and `out` hold every query head, `[n_heads][head_dim]`; `keys` and
/// `values` are `[position][kv_head][head_dim]`. `scores` holds one row of
/// equal length, at least `n_positions`, per query head.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    n_positions: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let hd = head_dim;
    let n_heads = q.len() / hd;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let kv_stride = n_kv_heads * hd;
    let n_scores = scores.len() / n_heads;
    // Heads are independent, so each runs as its own rayon task with its own
    // slice of the scores buffer.
    q.par_chunks_exact(hd)
        .zip(out.par_chunks_exact_mut(hd))
        .zip(scores.par_chunks_exact_mut(n_scores))
        .enumerate()
        .for_each(|(h, ((q, out), scores))| {
            let kv_off = (h / group) * hd;
            let scores = &mut scores[..n_positions];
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
        });
}

/// The SwiGLU gate, `gate = silu(gate) ⊙ up`, in place.
pub(crate) fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (g, u) in gate.iter_mut().zip(up) {
        *g = cpu::silu(*g) * u;
    }
}

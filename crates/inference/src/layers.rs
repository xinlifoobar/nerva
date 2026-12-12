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
    floats(src, name, &[len])
}

/// Reads a tensor of `shape` into a row-major float vector. For small
/// tensors the model reads element by element, such as norms and LFM3's
/// convolution weights.
pub(crate) fn floats(src: &impl ModelSource, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = src.require_tensor(name, shape)?;
    let mut out = vec![0.0; shape.iter().product()];
    cpu::decode(t.dtype(), t.bytes(), &mut out);
    Ok(out)
}

/// Decodes the embedding of `token`, row `token` of `embd`, into `out`.
pub(crate) fn embed(embd: &Matrix, token: u32, out: &mut [f32]) {
    // `Tensor::new` checked that each row of `embd` is a whole number of
    // blocks, and the model checked `embd`'s shape, so this cannot fail.
    let row_bytes = embd
        .dtype()
        .bytes_for(out.len())
        .expect("embedding rows are whole blocks");
    cpu::decode(
        embd.dtype(),
        &embd.bytes()[token as usize * row_bytes..],
        out,
    );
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

/// Scales each head of `heads` (`[n_heads][head_dim]`) by
/// `sigmoid(gate[head])`: the per-head output gate of LFM3's attention.
pub(crate) fn gate_heads(heads: &mut [f32], gate: &[f32]) {
    let head_dim = heads.len() / gate.len();
    for (head, &g) in heads.chunks_exact_mut(head_dim).zip(gate) {
        let g = cpu::sigmoid(g);
        for v in head {
            *v *= g;
        }
    }
}

/// One step of a causal depthwise convolution over channels, without bias.
///
/// `weight` is `[channel][kernel]` and `state` holds each channel's last
/// `kernel - 1` inputs, `[channel][kernel - 1]`, oldest first. The taps
/// line up as PyTorch's `Conv1d` with `kernel - 1` zeros of left padding
/// does: `weight[c][kernel - 1]` multiplies `x[c]`, and `weight[c][0]` the
/// oldest stored input. `state` then moves along by one input.
pub(crate) fn short_conv(x: &[f32], state: &mut [f32], weight: &[f32], out: &mut [f32]) {
    let kernel = weight.len() / x.len();
    let past = kernel - 1;
    debug_assert_eq!(state.len(), x.len() * past);
    for (c, (&x, out)) in x.iter().zip(out.iter_mut()).enumerate() {
        let w = &weight[c * kernel..][..kernel];
        let s = &mut state[c * past..][..past];
        let mut sum = w[past] * x;
        for (w, s) in w.iter().zip(s.iter()) {
            sum += w * s;
        }
        *out = sum;
        if past > 0 {
            s.copy_within(1.., 0);
            s[past - 1] = x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_heads_scales_each_head() {
        let mut heads = [1.0f32, 2.0, 3.0, 4.0];
        gate_heads(&mut heads, &[0.0, 2.0]);
        let g = cpu::sigmoid(2.0);
        assert_eq!(heads, [0.5, 1.0, 3.0 * g, 4.0 * g]);
    }

    /// Feeding inputs one at a time gives the same result as convolving the
    /// whole zero-padded sequence at once.
    #[test]
    fn short_conv_steps_match_full_convolution() {
        const CHANNELS: usize = 2;
        const KERNEL: usize = 3;
        let weight = [0.5f32, -1.0, 2.0, 0.25, 0.75, -0.5];
        let xs: [[f32; CHANNELS]; 4] = [[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0], [2.0, 1.0]];

        let mut state = [0.0; CHANNELS * (KERNEL - 1)];
        for (t, x) in xs.iter().enumerate() {
            let mut out = [0.0; CHANNELS];
            short_conv(x, &mut state, &weight, &mut out);
            for c in 0..CHANNELS {
                // y[t] = sum_j w[j] * x[t - (KERNEL - 1) + j], zero before t = 0.
                let expected: f32 = (0..KERNEL)
                    .filter_map(|j| {
                        let i = (t + j).checked_sub(KERNEL - 1)?;
                        Some(weight[c * KERNEL + j] * xs[i][c])
                    })
                    .sum();
                assert_eq!(out[c], expected, "step {t}, channel {c}");
            }
        }
        // The state holds the last two inputs, oldest first.
        assert_eq!(state, [-1.0, 2.0, 4.0, 1.0]);
    }
}

//! CPU kernels.
//!
//! The scalar loops here compute in `f32` and define the numerics that the
//! SIMD kernels in [`simd`] are tested against, so clarity wins over speed in
//! them. [`matvec`] and [`dot`] use the SIMD kernels where the CPU has them,
//! and `matvec` splits its rows across rayon's thread pool.

mod simd;

use half::{bf16, f16};
use rayon::prelude::*;

use crate::weights::TensorType;

/// Rows of a [`matvec`] per rayon task: enough work per task to hide the
/// scheduling cost, small enough to balance across cores.
const ROWS_PER_TASK: usize = 16;

/// Elements per quantised block, for both `Q8_0` and `Q4_0`.
const QK: usize = 32;
/// Bytes per `Q8_0` block: f16 scale and 32 `i8`s.
const Q8_0_BYTES: usize = 34;
/// Bytes per `Q4_0` block: f16 scale and 16 bytes of nibble pairs.
const Q4_0_BYTES: usize = 18;

/// Decodes `out.len()` little-endian elements of type `dtype` from `src` into
/// `f32`, dequantising block types.
///
/// # Panics
///
/// If `src` is shorter than `out.len()` elements, or `out.len()` is not a
/// whole number of blocks.
pub fn decode(dtype: TensorType, src: &[u8], out: &mut [f32]) {
    let n_bytes = dtype
        .bytes_for(out.len())
        .expect("output length must be a whole number of blocks");
    let src = &src[..n_bytes];
    match dtype {
        TensorType::F32 => {
            for (o, b) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*b);
            }
        }
        TensorType::F16 => {
            for (o, b) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = f16::from_le_bytes(*b).to_f32();
            }
        }
        TensorType::BF16 => {
            for (o, b) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = bf16::from_le_bytes(*b).to_f32();
            }
        }
        TensorType::Q8_0 => {
            for (o, b) in out
                .as_chunks_mut::<QK>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<Q8_0_BYTES>().0)
            {
                let d = block_scale(b);
                for (o, &q) in o.iter_mut().zip(&b[2..]) {
                    *o = d * f32::from(q as i8);
                }
            }
        }
        TensorType::Q4_0 => {
            for (o, b) in out
                .as_chunks_mut::<QK>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<Q4_0_BYTES>().0)
            {
                let d = block_scale(b);
                let (lo, hi) = o.split_at_mut(QK / 2);
                for ((lo, hi), &q) in lo.iter_mut().zip(hi).zip(&b[2..]) {
                    *lo = d * f32::from(i16::from(q & 0x0f) - 8);
                    *hi = d * f32::from(i16::from(q >> 4) - 8);
                }
            }
        }
    }
}

/// The f16 scale at the start of a quantised block.
fn block_scale(block: &[u8]) -> f32 {
    f16::from_le_bytes([block[0], block[1]]).to_f32()
}

/// Quantises `x` to `Q8_0` blocks in `out`, exactly as llama.cpp's
/// `quantize_row_q8_0_ref` does, so that quantised matmuls match it.
///
/// # Panics
///
/// If `x.len()` is not a whole number of blocks, or `out` is not exactly
/// the size of the result.
pub fn quantize_q8_0(x: &[f32], out: &mut [u8]) {
    assert_eq!(
        TensorType::Q8_0.bytes_for(x.len()),
        Some(out.len()),
        "Q8_0 output size"
    );
    for (b, x) in out
        .as_chunks_mut::<Q8_0_BYTES>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<QK>().0)
    {
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        // llama.cpp scales by the unrounded `1/d` but stores `d` as f16.
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        b[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for (q, v) in b[2..].iter_mut().zip(x) {
            // `round` rounds half away from zero, like C's `roundf`; the
            // value is within ±127, so the cast cannot saturate.
            *q = (v * id).round() as i8 as u8;
        }
    }
}

/// Matrix-vector product `out = W · x`, where `W` has `out.len()` rows of
/// `x.len()` elements each, stored row-major as raw `dtype` bytes in `w`.
///
/// For `Q8_0` and `Q4_0` weights, `x` is first quantised to `Q8_0` and each
/// block's dot product is computed in integers, as llama.cpp's CPU backend
/// does. That keeps our numerics comparable with llama.cpp's.
///
/// Rows are computed in parallel on the current rayon thread pool.
///
/// # Panics
///
/// If `w` is too short for the given shape, or `x.len()` is not a whole
/// number of blocks of `dtype`.
pub fn matvec(dtype: TensorType, w: &[u8], x: &[f32], out: &mut [f32]) {
    matvecs(x, &mut [(dtype, w, out)]);
}

/// [`matvec`] for several matrices that share the input `x`, each given as
/// `(dtype, w, out)`.
///
/// All their rows go into one parallel call. Each parallel call costs a
/// fork and a join across the pool, which for the small matrices of a
/// decode step is a large share of the work, so fusing e.g. the q, k and v
/// projections saves two of them.
///
/// # Panics
///
/// As [`matvec`], for any of the matrices.
pub fn matvecs(x: &[f32], mats: &mut [(TensorType, &[u8], &mut [f32])]) {
    let quantised = |dtype| matches!(dtype, TensorType::Q8_0 | TensorType::Q4_0);
    let mut xq = Vec::new();
    if mats.iter().any(|m| quantised(m.0)) {
        xq.resize(x.len() / QK * Q8_0_BYTES, 0);
        quantize_q8_0(x, &mut xq);
    }
    let xq = xq.as_chunks::<Q8_0_BYTES>().0;

    let mut tasks = Vec::new();
    for (dtype, w, out) in mats.iter_mut() {
        let row_bytes = dtype
            .bytes_for(x.len())
            .expect("row length must be a whole number of blocks");
        assert!(w.len() >= row_bytes * out.len(), "weight too small");
        let rows = out
            .chunks_mut(ROWS_PER_TASK)
            .zip(w.chunks(ROWS_PER_TASK * row_bytes));
        tasks.extend(rows.map(|(out, w)| (*dtype, row_bytes, out, w)));
    }

    tasks.into_par_iter().for_each_init(
        // Only float rows use this buffer; it grows on first use.
        Vec::new,
        |row: &mut Vec<f32>, (dtype, row_bytes, out, w)| {
            let rows = out.iter_mut().zip(w.chunks_exact(row_bytes));
            match dtype {
                TensorType::F32 | TensorType::F16 | TensorType::BF16 => {
                    row.resize(x.len(), 0.0);
                    for (o, wr) in rows {
                        decode(dtype, wr, row);
                        *o = dot(row, x);
                    }
                }
                TensorType::Q8_0 => rows.for_each(|(o, wr)| *o = simd::row_dot_q8_0(wr, xq)),
                TensorType::Q4_0 => rows.for_each(|(o, wr)| *o = simd::row_dot_q4_0(wr, xq)),
            }
        },
    );
}

/// Scalar dot product of a row of `Q8_0` blocks with the `Q8_0` blocks of `x`.
///
/// Keeps the operation order of llama.cpp's scalar `vec_dot_q8_0_q8_0`, which
/// multiplies the two scales together before the integer sum.
fn row_dot_q8_0(w: &[u8], x: &[[u8; Q8_0_BYTES]]) -> f32 {
    let mut sum = 0.0f32;
    for (wb, xb) in w.as_chunks::<Q8_0_BYTES>().0.iter().zip(x) {
        let (dw, dx) = (block_scale(wb), block_scale(xb));
        sum += block_dot_q8_0(&wb[2..], &xb[2..]) as f32 * (dw * dx);
    }
    sum
}

/// Scalar dot product of a row of `Q4_0` blocks with the `Q8_0` blocks of `x`.
///
/// Keeps the operation order of llama.cpp's scalar `vec_dot_q4_0_q8_0`, which
/// multiplies the integer sum by each scale in turn.
fn row_dot_q4_0(w: &[u8], x: &[[u8; Q8_0_BYTES]]) -> f32 {
    let mut sum = 0.0f32;
    for (wb, xb) in w.as_chunks::<Q4_0_BYTES>().0.iter().zip(x) {
        let (dw, dx) = (block_scale(wb), block_scale(xb));
        sum += block_dot_q4_0(&wb[2..], &xb[2..]) as f32 * dw * dx;
    }
    sum
}

/// Integer dot product of one `Q8_0` block's values with a `Q8_0` block's.
fn block_dot_q8_0(w: &[u8], x: &[u8]) -> i32 {
    w.iter()
        .zip(x)
        .map(|(&a, &b)| i32::from(a as i8) * i32::from(b as i8))
        .sum()
}

/// Integer dot product of one `Q4_0` block's values with a `Q8_0` block's.
fn block_dot_q4_0(w: &[u8], x: &[u8]) -> i32 {
    let (x_lo, x_hi) = x.split_at(QK / 2);
    w.iter()
        .zip(x_lo.iter().zip(x_hi))
        .map(|(&q, (&a, &b))| {
            (i32::from(q & 0x0f) - 8) * i32::from(a as i8)
                + (i32::from(q >> 4) - 8) * i32::from(b as i8)
        })
        .sum()
}

/// Dot product of two equal-length vectors, using SIMD where available.
///
/// # Panics
///
/// If the lengths differ.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    simd::dot(a, b)
}

/// Scalar reference for [`dot`].
fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// RMS normalisation: `out = x / sqrt(mean(x²) + eps) * weight`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_sq + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// In-place [`rms_norm`].
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_sq + eps).sqrt();
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * scale * w;
    }
}

/// Rotary position embedding for one head, NeoX ("rotate half") layout:
/// element `i` is paired with element `i + d/2`, rotated by
/// `pos * theta^(-2i/d)`. This is the layout Qwen3 uses.
pub fn rope_neox(head: &mut [f32], pos: usize, theta: f32) {
    rope_neox_factors(head, pos, theta, None);
}

/// [`rope_neox`] with an optional frequency factor per pair: the angle of
/// pair `i` is divided by `factors[i]`, as llama.cpp's `rope_freqs` tensor
/// does. A huge factor (LFM3 stores 1e30) leaves that pair unrotated, which
/// is how partial RoPE is written in GGUF.
pub fn rope_neox_factors(head: &mut [f32], pos: usize, theta: f32, factors: Option<&[f32]>) {
    let half = head.len() / 2;
    debug_assert!(factors.is_none_or(|f| f.len() == half));
    let d = head.len() as f64;
    for i in 0..half {
        // f64 for the angle keeps it accurate at long positions.
        let inv_freq = f64::from(theta).powf(-2.0 * i as f64 / d);
        let mut angle = pos as f64 * inv_freq;
        // Only divide when there are factors, so plain RoPE stays bit for bit
        // what it was.
        if let Some(f) = factors {
            angle /= f64::from(f[i]);
        }
        let (sin, cos) = angle.sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}

/// In-place numerically stable softmax.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Logistic sigmoid, `1 / (1 + e^-x)`.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU activation, `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn decodes_all_types() {
        let vals = [1.0f32, -2.5, 0.125];
        let mut out = [0.0; 3];

        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        decode(TensorType::F32, &f32_bytes, &mut out);
        assert_eq!(out, vals);

        let f16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect();
        decode(TensorType::F16, &f16_bytes, &mut out);
        assert_eq!(out, vals);

        let bf16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        decode(TensorType::BF16, &bf16_bytes, &mut out);
        assert_eq!(out, vals);
    }

    #[test]
    fn matvec_bf16() {
        // W = [[1, 2], [3, 4], [-1, 0.5]], x = [2, -1]
        let w: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5]
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        let mut out = [0.0; 3];
        matvec(TensorType::BF16, &w, &[2.0, -1.0], &mut out);
        assert_eq!(out, [0.0, 2.0, -2.5]);
    }

    /// A block: f16 scale `d`, then `qs`.
    fn block(d: f32, qs: &[u8]) -> Vec<u8> {
        let mut b = f16::from_f32(d).to_le_bytes().to_vec();
        b.extend_from_slice(qs);
        b
    }

    #[test]
    fn decodes_q8_0() {
        let qs: Vec<u8> = (0..32).map(|i| (i as i8 - 16) as u8).collect();
        let mut out = [0.0; 32];
        decode(TensorType::Q8_0, &block(0.5, &qs), &mut out);
        let expected: Vec<f32> = (0..32).map(|i| 0.5 * (i - 16) as f32).collect();
        assert_eq!(out[..], expected[..]);
    }

    #[test]
    fn decodes_q4_0_low_nibbles_first() {
        // Byte i holds element i in its low nibble and element i + 16 in its
        // high nibble.
        let qs: Vec<u8> = (0..16).map(|i| (15 - i) << 4 | i).collect();
        let mut out = [0.0; 32];
        decode(TensorType::Q4_0, &block(2.0, &qs), &mut out);
        let lo: Vec<f32> = (0..16).map(|i| 2.0 * (i - 8) as f32).collect();
        let hi: Vec<f32> = (0..16).map(|i| 2.0 * (7 - i) as f32).collect();
        assert_eq!(out[..16], lo[..]);
        assert_eq!(out[16..], hi[..]);
    }

    #[test]
    fn quantizes_q8_0() {
        let mut x = [0.0f32; 64];
        // amax 127 gives scale 1, so these values are exact.
        x[0] = 127.0;
        x[1] = -63.5; // Halves round away from zero.
        x[2] = 0.5;
        x[3] = -0.4;
        // Second block all zeros: scale 0, values 0.
        let mut q = [0xffu8; 68];
        quantize_q8_0(&x, &mut q);
        assert_eq!(q[..2], f16::from_f32(1.0).to_le_bytes());
        assert_eq!(q[2..6], [127, (-64i8) as u8, 1, 0]);
        assert!(q[6..34].iter().all(|&b| b == 0));
        assert!(q[34..].iter().all(|&b| b == 0));
    }

    /// Deterministic pseudo-random values in `[-1, 1)`.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn quantised_matvec_matches_dequantised_dot() {
        const COLS: usize = 96;
        const ROWS: usize = 3;
        let x = values(COLS, 1);
        let mut xq = vec![0u8; COLS / 32 * 34];
        quantize_q8_0(&x, &mut xq);
        let mut x_deq = vec![0.0; COLS];
        decode(TensorType::Q8_0, &xq, &mut x_deq);

        // Weights: random scales and values, built directly as blocks.
        let raw: Vec<u8> = values(ROWS * COLS, 2)
            .iter()
            .map(|v| (v * 127.0) as i8 as u8)
            .collect();
        let scales = values(ROWS * COLS / 32, 3);
        let q8: Vec<u8> = raw
            .chunks(32)
            .zip(&scales)
            .flat_map(|(qs, d)| block(*d, qs))
            .collect();
        let q4: Vec<u8> = raw
            .chunks(32)
            .zip(&scales)
            .flat_map(|(qs, d)| block(*d, &qs[..16]))
            .collect();

        for (dtype, w) in [(TensorType::Q8_0, q8), (TensorType::Q4_0, q4)] {
            let mut out = [0.0; ROWS];
            matvec(dtype, &w, &x, &mut out);
            let mut row = vec![0.0; COLS];
            for (r, o) in out.iter().enumerate() {
                let row_bytes = dtype.bytes_for(COLS).unwrap();
                decode(dtype, &w[r * row_bytes..], &mut row);
                let expected = dot(&row, &x_deq);
                assert!(
                    (o - expected).abs() <= 1e-4,
                    "{dtype:?} row {r}: {o} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn rms_norm_matches_formula() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32, 0.5, 2.0, 1.0];
        let mut out = [0.0; 4];
        rms_norm(&x, &w, 0.0, &mut out);
        let rms = (30.0f32 / 4.0).sqrt();
        let expected = [1.0 / rms, 1.0 / rms, 6.0 / rms, 4.0 / rms];
        assert!(close(&out, &expected, 1e-6));

        let mut y = x;
        rms_norm_inplace(&mut y, &w, 0.0);
        assert_eq!(y, out);
    }

    #[test]
    fn rope_is_identity_at_position_zero() {
        let mut h = [0.3f32, -1.0, 2.0, 0.5];
        rope_neox(&mut h, 0, 10_000.0);
        assert_eq!(h, [0.3, -1.0, 2.0, 0.5]);
    }

    #[test]
    fn rope_rotates_pairs() {
        // d = 4: pair (0, 2) uses inv_freq 1, pair (1, 3) uses theta^-0.5 = 0.01.
        let mut h = [1.0f32, 1.0, 0.0, 0.0];
        rope_neox(&mut h, 3, 10_000.0);
        let (s0, c0) = 3.0f32.sin_cos();
        let (s1, c1) = 0.03f32.sin_cos();
        assert!(close(&h, &[c0, c1, s0, s1], 1e-6));
        let norm = |a: f32, b: f32| (a * a + b * b).sqrt();
        assert!((norm(h[0], h[2]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rope_factors_scale_angles() {
        let h = [0.3f32, -1.0, 0.7, 2.0, 0.5, -0.2];
        // Factors of one change nothing.
        let mut plain = h;
        rope_neox(&mut plain, 5, 10_000.0);
        let mut ones = h;
        rope_neox_factors(&mut ones, 5, 10_000.0, Some(&[1.0; 3]));
        assert_eq!(plain, ones);

        // A factor of 2 halves the angle: same as half the position, as long
        // as positions are scaled for every pair.
        let mut half_pos = h;
        rope_neox(&mut half_pos, 2, 10_000.0);
        let mut twos = h;
        rope_neox_factors(&mut twos, 4, 10_000.0, Some(&[2.0; 3]));
        assert!(close(&half_pos, &twos, 1e-6));

        // 1e30 leaves a pair as it is; the others still rotate.
        let mut partial = h;
        rope_neox_factors(&mut partial, 5, 10_000.0, Some(&[1.0, 1e30, 1e30]));
        assert_eq!((partial[1], partial[4]), (h[1], h[4]));
        assert_eq!((partial[2], partial[5]), (h[2], h[5]));
        assert_eq!((partial[0], partial[3]), (plain[0], plain[3]));
    }

    #[test]
    fn softmax_sums_to_one_and_is_stable() {
        let mut x = [1000.0f32, 1001.0, 1002.0];
        softmax(&mut x);
        let e = [(-2.0f32).exp(), (-1.0f32).exp(), 1.0];
        let s: f32 = e.iter().sum();
        assert!(close(&x, &[e[0] / s, e[1] / s, e[2] / s], 1e-6));
    }

    /// Rows that don't fill the last rayon task still get computed, and
    /// every row matches the scalar reference.
    #[test]
    fn parallel_matvec_matches_scalar_rows() {
        const COLS: usize = 64;
        const ROWS: usize = 2 * ROWS_PER_TASK + 5;
        let x = values(COLS, 4);
        let mut xq = vec![0u8; COLS / QK * Q8_0_BYTES];
        quantize_q8_0(&x, &mut xq);
        let raw: Vec<u8> = values(ROWS * COLS, 5)
            .iter()
            .map(|v| (v * 127.0) as i8 as u8)
            .collect();
        let scales = values(ROWS * COLS / QK, 6);
        let q8: Vec<u8> = raw
            .chunks(QK)
            .zip(&scales)
            .flat_map(|(qs, d)| block(*d, qs))
            .collect();
        let q4: Vec<u8> = raw
            .chunks(QK)
            .zip(&scales)
            .flat_map(|(qs, d)| block(*d, &qs[..QK / 2]))
            .collect();
        let bf: Vec<u8> = values(ROWS * COLS, 7)
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();

        for (dtype, w) in [
            (TensorType::Q8_0, q8),
            (TensorType::Q4_0, q4),
            (TensorType::BF16, bf),
        ] {
            let mut out = [f32::NAN; ROWS];
            matvec(dtype, &w, &x, &mut out);
            let row_bytes = dtype.bytes_for(COLS).unwrap();
            for (r, (o, wr)) in out.iter().zip(w.chunks_exact(row_bytes)).enumerate() {
                let expected = match dtype {
                    TensorType::Q8_0 => row_dot_q8_0(wr, xq.as_chunks().0),
                    TensorType::Q4_0 => row_dot_q4_0(wr, xq.as_chunks().0),
                    _ => {
                        let mut row = [0.0; COLS];
                        decode(dtype, wr, &mut row);
                        scalar_dot(&row, &x)
                    }
                };
                assert!(
                    (o - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "{dtype:?} row {r}: {o} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn fused_matvecs_match_separate_calls() {
        const COLS: usize = 64;
        let x = values(COLS, 8);
        let q8: Vec<u8> = values(20 * COLS / QK, 9)
            .chunks(1)
            .zip(values(20 * COLS, 10).chunks(QK))
            .flat_map(|(d, qs)| {
                let qs: Vec<u8> = qs.iter().map(|v| (v * 127.0) as i8 as u8).collect();
                block(d[0], &qs)
            })
            .collect();
        let bf: Vec<u8> = values(3 * COLS, 11)
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();

        let (mut a, mut b) = ([0.0; 20], [0.0; 3]);
        matvec(TensorType::Q8_0, &q8, &x, &mut a);
        matvec(TensorType::BF16, &bf, &x, &mut b);
        let (mut fa, mut fb) = ([f32::NAN; 20], [f32::NAN; 3]);
        matvecs(
            &x,
            &mut [
                (TensorType::Q8_0, &q8, &mut fa),
                (TensorType::BF16, &bf, &mut fb),
            ],
        );
        assert_eq!((a, b), (fa, fb));
    }

    #[test]
    fn sigmoid_values() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((sigmoid(2.0) - 0.880_797).abs() < 1e-6);
        assert!((sigmoid(-2.0) - 0.119_203).abs() < 1e-6);
    }

    #[test]
    fn silu_values() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((silu(-1.0) + 0.268_941_4).abs() < 1e-6);
    }
}

//! Reference CPU kernels.
//!
//! These are straightforward scalar loops computing in `f32`. They define the
//! numerics that faster kernels are tested against, so clarity wins over speed
//! here.

use half::{bf16, f16};

use crate::weights::TensorType;

/// Decodes `out.len()` little-endian elements of type `dtype` from `src` into `f32`.
///
/// # Panics
///
/// If `src` is shorter than `out.len()` elements.
pub fn decode(dtype: TensorType, src: &[u8], out: &mut [f32]) {
    let src = &src[..out.len() * dtype.element_size()];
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
    }
}

/// Matrix-vector product `out = W · x`, where `W` has `out.len()` rows of
/// `x.len()` elements each, stored row-major as raw `dtype` bytes in `w`.
///
/// # Panics
///
/// If `w` is too short for the given shape.
pub fn matvec(dtype: TensorType, w: &[u8], x: &[f32], out: &mut [f32]) {
    let row_bytes = x.len() * dtype.element_size();
    assert!(w.len() >= row_bytes * out.len(), "weight too small");
    let mut row = vec![0.0f32; x.len()];
    for (o, wr) in out.iter_mut().zip(w.chunks_exact(row_bytes)) {
        decode(dtype, wr, &mut row);
        *o = dot(&row, x);
    }
}

/// Dot product of two equal-length vectors.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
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
    let half = head.len() / 2;
    let d = head.len() as f64;
    for i in 0..half {
        // f64 for the angle keeps it accurate at long positions.
        let inv_freq = f64::from(theta).powf(-2.0 * i as f64 / d);
        let (sin, cos) = (pos as f64 * inv_freq).sin_cos();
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
    fn softmax_sums_to_one_and_is_stable() {
        let mut x = [1000.0f32, 1001.0, 1002.0];
        softmax(&mut x);
        let e = [(-2.0f32).exp(), (-1.0f32).exp(), 1.0];
        let s: f32 = e.iter().sum();
        assert!(close(&x, &[e[0] / s, e[1] / s, e[2] / s], 1e-6));
    }

    #[test]
    fn silu_values() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((silu(-1.0) + 0.268_941_4).abs() < 1e-6);
    }
}

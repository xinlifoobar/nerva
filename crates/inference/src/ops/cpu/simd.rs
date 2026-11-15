//! SIMD versions of the hot dot products, chosen at run time.
//!
//! Each public function checks CPU support on every call and falls back to the
//! scalar reference in [`super`]. The check is a cached atomic load, which is
//! negligible next to a row of a few thousand elements, and keeping it next to
//! the `unsafe` call makes the call's safety local.
//!
//! The integer sum of each block is exact, as in the scalar kernels; only the
//! order in which the f32 block results are added differs. That is the same
//! difference as between llama.cpp's scalar and SIMD builds.

use super::{Q8_0_BYTES, QK};

/// Dot product of a row of `Q8_0` blocks with `Q8_0` blocks of `x`.
pub(super) fn row_dot_q8_0(w: &[u8], x: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        #[allow(unsafe_code)]
        // SAFETY: `has_avx2` checked every feature the function enables.
        return unsafe { x86::row_dot::<false>(w, x) };
    }
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    // SAFETY: NEON is part of the aarch64 baseline.
    return unsafe { neon::row_dot::<false>(w, x) };
    #[allow(unreachable_code)]
    super::row_dot_q8_0(w, x)
}

/// Dot product of a row of `Q4_0` blocks with `Q8_0` blocks of `x`.
pub(super) fn row_dot_q4_0(w: &[u8], x: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        #[allow(unsafe_code)]
        // SAFETY: `has_avx2` checked every feature the function enables.
        return unsafe { x86::row_dot::<true>(w, x) };
    }
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    // SAFETY: NEON is part of the aarch64 baseline.
    return unsafe { neon::row_dot::<true>(w, x) };
    #[allow(unreachable_code)]
    super::row_dot_q4_0(w, x)
}

/// Dot product of two equal-length f32 vectors.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        #[allow(unsafe_code)]
        // SAFETY: `has_avx2` checked every feature the function enables.
        return unsafe { x86::dot(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    // SAFETY: NEON is part of the aarch64 baseline.
    return unsafe { neon::dot(a, b) };
    #[allow(unreachable_code)]
    super::scalar_dot(a, b)
}

/// Whether the CPU has every feature the `x86` kernels enable.
#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

/// The number of whole blocks a weight row and `x` share, checking that both
/// hold that many.
fn n_blocks(w: &[u8], block_bytes: usize, x: &[u8]) -> usize {
    let n = w.len() / block_bytes;
    assert_eq!(w.len(), n * block_bytes, "weight row is not whole blocks");
    assert!(x.len() >= n * Q8_0_BYTES, "x has fewer blocks than the row");
    n
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{Q8_0_BYTES, QK, n_blocks};
    use crate::ops::cpu::Q4_0_BYTES;

    /// Row dot product for `Q4_0` (`Q4 = true`) or `Q8_0` weights, following
    /// llama.cpp's AVX2 `ggml_vec_dot_q{4,8}_0_q8_0`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn row_dot<const Q4: bool>(w: &[u8], x: &[u8]) -> f32 {
        let wb = if Q4 { Q4_0_BYTES } else { Q8_0_BYTES };
        let n = n_blocks(w, wb, x);
        let mut acc = _mm256_setzero_ps();
        for (wb, xb) in w
            .chunks_exact(wb)
            .zip(x.as_chunks::<Q8_0_BYTES>().0)
            .take(n)
        {
            let d = _mm256_set1_ps(scale_product(wb, xb));
            let qw = if Q4 {
                // Low nibbles are elements 0..16, high nibbles 16..32.
                let raw = load_128(&wb[2..]);
                let both = _mm256_set_m128i(_mm_srli_epi16::<4>(raw), raw);
                let nibbles = _mm256_and_si256(both, _mm256_set1_epi8(0x0f));
                _mm256_sub_epi8(nibbles, _mm256_set1_epi8(8))
            } else {
                load_256(&wb[2..])
            };
            let qx = load_256(&xb[2..]);
            acc = _mm256_fmadd_ps(d, mul_sum_i8(qw, qx), acc);
        }
        hsum(acc)
    }

    /// The product of the f16 scales at the start of two blocks, converted
    /// together with one F16C instruction. `half`'s conversion costs about
    /// as much as the rest of a block's work.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn scale_product(a: &[u8], b: &[u8]) -> f32 {
        let bits = i32::from(u16::from_le_bytes([a[0], a[1]]))
            | i32::from(u16::from_le_bytes([b[0], b[1]])) << 16;
        let s = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
        _mm_cvtss_f32(_mm_mul_ss(s, _mm_movehdup_ps(s)))
    }

    /// Sums of products of pairs of signed bytes, as 8 f32 lanes.
    ///
    /// `maddubs` multiplies unsigned by signed bytes, so the sign of `a` is
    /// moved onto `b` first. Neither operand is -128 here (`Q8_0` values are
    /// within ±127 and `Q4_0` within -8..=7), so the i16 pair sums, at most
    /// 2·127·127, cannot saturate.
    #[target_feature(enable = "avx2,fma,f16c")]
    fn mul_sum_i8(a: __m256i, b: __m256i) -> __m256 {
        let abs_a = _mm256_sign_epi8(a, a);
        let signed_b = _mm256_sign_epi8(b, a);
        let pairs = _mm256_maddubs_epi16(abs_a, signed_b);
        let quads = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
        _mm256_cvtepi32_ps(quads)
    }

    /// f32 dot product with four independent accumulators, so consecutive
    /// FMAs don't wait on each other.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [_mm256_setzero_ps(); 4];
        let (a32, a_tail) = a.as_chunks::<32>();
        let (b32, b_tail) = b.as_chunks::<32>();
        for (a, b) in a32.iter().zip(b32) {
            for (i, acc) in acc.iter_mut().enumerate() {
                let (a, b) = (load_ps(&a[i * 8..]), load_ps(&b[i * 8..]));
                *acc = _mm256_fmadd_ps(a, b, *acc);
            }
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        hsum(sum) + crate::ops::cpu::scalar_dot(a_tail, b_tail)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn load_128(b: &[u8]) -> __m128i {
        let b = &b[..QK / 2];
        #[allow(unsafe_code)]
        // SAFETY: `b` has 16 readable bytes and `loadu` allows any alignment.
        unsafe {
            _mm_loadu_si128(b.as_ptr().cast())
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn load_256(b: &[u8]) -> __m256i {
        let b = &b[..QK];
        #[allow(unsafe_code)]
        // SAFETY: `b` has 32 readable bytes and `loadu` allows any alignment.
        unsafe {
            _mm256_loadu_si256(b.as_ptr().cast())
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn load_ps(v: &[f32]) -> __m256 {
        let v = &v[..8];
        #[allow(unsafe_code)]
        // SAFETY: `v` has 8 readable f32s and `loadu` allows any alignment.
        unsafe {
            _mm256_loadu_ps(v.as_ptr())
        }
    }
}

/// NEON is part of the aarch64 baseline, so these need no run-time check,
/// but Rust still requires the `target_feature` attribute and an `unsafe` call.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{Q8_0_BYTES, QK, n_blocks};
    use crate::ops::cpu::{Q4_0_BYTES, block_scale};

    /// Row dot product for `Q4_0` (`Q4 = true`) or `Q8_0` weights.
    #[target_feature(enable = "neon")]
    pub(super) fn row_dot<const Q4: bool>(w: &[u8], x: &[u8]) -> f32 {
        let wb = if Q4 { Q4_0_BYTES } else { Q8_0_BYTES };
        let n = n_blocks(w, wb, x);
        let mut acc = vdupq_n_f32(0.0);
        for (wb, xb) in w
            .chunks_exact(wb)
            .zip(x.as_chunks::<Q8_0_BYTES>().0)
            .take(n)
        {
            let d = block_scale(wb) * block_scale(xb);
            let (w0, w1) = if Q4 {
                // Low nibbles are elements 0..16, high nibbles 16..32.
                let raw = load_u8(&wb[2..]);
                let lo = vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0f)));
                let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                (vsubq_s8(lo, vdupq_n_s8(8)), vsubq_s8(hi, vdupq_n_s8(8)))
            } else {
                (load_s8(&wb[2..]), load_s8(&wb[2 + QK / 2..]))
            };
            let (x0, x1) = (load_s8(&xb[2..]), load_s8(&xb[2 + QK / 2..]));
            let sum = vaddq_s32(mul_sum_i8(w0, x0), mul_sum_i8(w1, x1));
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(sum), d);
        }
        vaddvq_f32(acc)
    }

    /// Products of 16 signed byte pairs, summed into 4 i32 lanes. Each i16
    /// product is at most 127·127, so widening before adding cannot overflow.
    #[target_feature(enable = "neon")]
    fn mul_sum_i8(a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let hi = vmull_high_s8(a, b);
        vaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi))
    }

    #[target_feature(enable = "neon")]
    pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [vdupq_n_f32(0.0); 4];
        let (a16, a_tail) = a.as_chunks::<16>();
        let (b16, b_tail) = b.as_chunks::<16>();
        for (a, b) in a16.iter().zip(b16) {
            for (i, acc) in acc.iter_mut().enumerate() {
                *acc = vfmaq_f32(*acc, load_f32(&a[i * 4..]), load_f32(&b[i * 4..]));
            }
        }
        let sum = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
        vaddvq_f32(sum) + crate::ops::cpu::scalar_dot(a_tail, b_tail)
    }

    #[target_feature(enable = "neon")]
    fn load_u8(b: &[u8]) -> uint8x16_t {
        let b = &b[..16];
        #[allow(unsafe_code)]
        // SAFETY: `b` has 16 readable bytes; `vld1q` has no alignment requirement.
        unsafe {
            vld1q_u8(b.as_ptr())
        }
    }

    #[target_feature(enable = "neon")]
    fn load_s8(b: &[u8]) -> int8x16_t {
        vreinterpretq_s8_u8(load_u8(b))
    }

    #[target_feature(enable = "neon")]
    fn load_f32(v: &[f32]) -> float32x4_t {
        let v = &v[..4];
        #[allow(unsafe_code)]
        // SAFETY: `v` has 4 readable f32s; `vld1q` has no alignment requirement.
        unsafe {
            vld1q_f32(v.as_ptr())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cpu::{Q4_0_BYTES, quantize_q8_0};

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

    /// Random weight blocks: scale from `values`, then `qs_len` bytes.
    fn weight_blocks(n_blocks: usize, qs_len: usize, seed: u32) -> Vec<u8> {
        let raw = values(n_blocks * qs_len, seed);
        let scales = values(n_blocks, seed + 1);
        raw.chunks(qs_len)
            .zip(&scales)
            .flat_map(|(qs, d)| {
                let mut b = half::f16::from_f32(*d).to_le_bytes().to_vec();
                // Q8_0 values stay within ±127, as llama.cpp writes them.
                b.extend(qs.iter().map(|v| (v * 127.0) as i8 as u8));
                b
            })
            .collect()
    }

    fn assert_close(fast: f32, reference: f32, what: &str) {
        let tol = 1e-5 * reference.abs().max(1.0);
        assert!(
            (fast - reference).abs() <= tol,
            "{what}: {fast} vs {reference}"
        );
    }

    #[test]
    fn quantised_row_dots_match_scalar() {
        for n_blocks in [1, 3, 8, 37, 128] {
            let mut xq = vec![0u8; n_blocks * Q8_0_BYTES];
            quantize_q8_0(&values(n_blocks * QK, 7), &mut xq);
            let q8 = weight_blocks(n_blocks, QK, 11);
            let q4 = weight_blocks(n_blocks, Q4_0_BYTES - 2, 13);
            assert_close(
                row_dot_q8_0(&q8, &xq),
                crate::ops::cpu::row_dot_q8_0(&q8, &xq),
                &format!("Q8_0 x{n_blocks}"),
            );
            assert_close(
                row_dot_q4_0(&q4, &xq),
                crate::ops::cpu::row_dot_q4_0(&q4, &xq),
                &format!("Q4_0 x{n_blocks}"),
            );
        }
    }

    #[test]
    fn f32_dot_matches_scalar() {
        for n in [0, 1, 7, 8, 31, 32, 33, 100, 1024, 4099] {
            let (a, b) = (values(n, 1), values(n, 2));
            assert_close(
                dot(&a, &b),
                crate::ops::cpu::scalar_dot(&a, &b),
                &format!("len {n}"),
            );
        }
    }
}

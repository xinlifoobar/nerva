//! Numerical kernels.

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;

/// Inputs the kernel tests share, so that the CPU and GPU kernels are
/// compared on the same numbers.
///
/// Gated on `cuda` as well as `test`, because the GPU tests are its only
/// caller; `cpu`'s own tests predate it and keep their local copy.
#[cfg(all(test, feature = "cuda"))]
pub(crate) mod testing {
    /// `n` deterministic pseudo-random values in `[-1, 1)` from `seed`.
    pub(crate) fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }
}

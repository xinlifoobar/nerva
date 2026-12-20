//! Numerical kernels.
//!
//! The quantised block layout below is shared by the CPU and GPU kernels on
//! purpose: both decode the same GGUF bytes, and a kernel that disagreed with
//! the other about a block's size would be wrong in a way no test of one
//! backend alone would catch. `docs/inference-kernels.md` says how this
//! module is meant to grow.

pub(crate) mod buffer;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod placement;

// The quantised block layout, as llama.cpp defines it. These describe the
// bytes on disk, so they belong to neither backend.
//
// `weights::TensorType::block_size` and `block_bytes` are the run-time form of
// the same facts, read from a tensor's own dtype. They cannot replace these:
// they are not `const fn`, and the kernels need the values in array lengths
// and `as_chunks` turbofishes.

/// Elements per quantised block, for both `Q8_0` and `Q4_0`.
pub(crate) const QK: usize = 32;
/// Bytes per `Q8_0` block: f16 scale and 32 `i8`s.
pub(crate) const Q8_0_BYTES: usize = 34;
/// Bytes per `Q4_0` block: f16 scale and 16 bytes of nibble pairs.
pub(crate) const Q4_0_BYTES: usize = 18;

/// What the kernel tests share, so that a kernel and the reference it is
/// checked against see the same numbers and the same tolerance.
#[cfg(test)]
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

    /// Asserts `fast` is within `1e-5` relative of `reference`, with an
    /// absolute floor of the same so that a reference near zero does not make
    /// the bound impossible.
    ///
    /// No kernel here is bit-exact against its reference: the SIMD and GPU
    /// kernels sum a row's blocks in a different order, and NVRTC contracts
    /// the two scalings into an FMA. Only the order of the `f32` additions
    /// differs; each block's integer sum is exact in every kernel.
    pub(crate) fn assert_close(fast: f32, reference: f32, what: &str) {
        let tol = 1e-5 * reference.abs().max(1.0);
        assert!(
            (fast - reference).abs() <= tol,
            "{what}: {fast} vs {reference}"
        );
    }
}

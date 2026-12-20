//! RMSNorm and NeoX RoPE over the heads of a Q or K projection, on the GPU.
//!
//! This is what [`layers::qk_norm_rope`](crate::layers::qk_norm_rope) does to
//! every attention layer's Q and K before K is written to the cache: per head,
//! normalise the `head_dim` floats with that projection's own norm weight,
//! then rotate each NeoX pair by the token's position.
//!
//! One instance holds one norm weight, so a layer has two of them: `q_norm`
//! over `n_heads` heads and `k_norm` over `n_kv_heads`. The weight, the
//! epsilon and the RoPE base are fixed when the model loads; what varies per
//! token is the activation and the position.
//!
//! Only the no-frequency-factors case is implemented, which is the one Qwen3
//! needs. A model with a `rope_freqs` tensor stays on
//! [`cpu::rope_neox_factors`](crate::ops::cpu::rope_neox_factors).

use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{Cuda, err};
use crate::error::{Error, Result};
use crate::ops::cuda::block_threads;

/// The kernel's own source. The device-side helpers it calls are prepended
/// by [`Cuda::kernel`]; see `kernels/common.cu`.
const KERNEL: &str = include_str!("kernels/qk_norm_rope.cu");

/// Buffers a call writes through. Behind a lock for the reason
/// [`matvec::Matvec`](super::matvec::Matvec) gives: the model is shared as
/// `Arc<dyn Model>` while `step` takes `&self`, so two threads stepping the
/// same model would otherwise drive one stream through one set of buffers.
/// Uncontended in the single-sequence case, and a lock costs nothing beside a
/// kernel launch.
struct Io {
    /// The heads, in and out. The kernel rewrites them in place.
    heads: CudaSlice<f32>,
}

/// One projection's norm weight in device memory, with its kernel.
pub struct QkNormRope {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    /// The per-head-dim norm weight. Read-only, so it is not behind the lock.
    norm: CudaSlice<f32>,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
    theta: f32,
    /// Threads per block, from [`block_threads`].
    block: u32,
    io: Mutex<Io>,
}

/// Its shape and constants, which is what a caller can act on; the device
/// buffers have nothing readable to show. Written out because `CudaSlice` is
/// not `Debug`.
impl std::fmt::Debug for QkNormRope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QkNormRope")
            .field("n_heads", &self.n_heads)
            .field("head_dim", &self.head_dim)
            .field("eps", &self.eps)
            .field("theta", &self.theta)
            .finish_non_exhaustive()
    }
}

impl QkNormRope {
    /// Uploads `norm` to `cuda` and compiles the kernel for `n_heads` heads of
    /// `head_dim` each.
    ///
    /// Everything that can fail happens here rather than per token: the
    /// upload, the NVRTC compile and the device allocation.
    ///
    /// Fails if `head_dim` is not an even number of at least two, if `n_heads`
    /// is zero, if `norm` is not `head_dim` long, or if the device rejects the
    /// allocation or the compile.
    pub fn new(
        cuda: &Cuda,
        n_heads: usize,
        head_dim: usize,
        norm: &[f32],
        eps: f32,
        theta: f32,
    ) -> Result<Self> {
        // An odd `head_dim` would leave the CPU path's last element unrotated
        // but still counted in the mean square, which this kernel's
        // pair-per-thread shape cannot express. No RoPE model has one.
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(Error::Cuda(format!(
                "head_dim must be an even number of at least two, got {head_dim}"
            )));
        }
        if n_heads == 0 {
            return Err(Error::Cuda("a projection with no heads".into()));
        }
        if norm.len() != head_dim {
            return Err(Error::Cuda(format!(
                "the norm weight is {} long, a head_dim of {head_dim} needs that many",
                norm.len()
            )));
        }

        let stream = cuda.stream().clone();
        let kernel = cuda.kernel(KERNEL, "qk_norm_rope")?;
        let norm = stream.clone_htod(norm).map_err(err)?;
        let io = Io {
            heads: stream.alloc_zeros::<f32>(n_heads * head_dim).map_err(err)?,
        };
        Ok(Self {
            stream,
            kernel,
            norm,
            n_heads,
            head_dim,
            eps,
            theta,
            // One pair per thread: NeoX rotates `i` with `i + head_dim / 2`.
            block: block_threads(head_dim / 2),
            io: Mutex::new(io),
        })
    }

    /// Normalises and rotates `heads` in place, which must be exactly
    /// `n_heads * head_dim` long, for the token at `pos`.
    ///
    /// The result is not bit-identical to the CPU path: the mean square is
    /// folded pairwise across the block's threads instead of summed left to
    /// right, and NVRTC contracts the scalings into FMAs. The angles are
    /// computed in double on both sides, so they agree to the last bit before
    /// being rounded to `f32`.
    pub fn run(&self, heads: &mut [f32], pos: usize) -> Result<()> {
        if heads.len() != self.n_heads * self.head_dim {
            return Err(Error::Cuda(format!(
                "the projection is {} heads of {}, called with {} floats",
                self.n_heads,
                self.head_dim,
                heads.len()
            )));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the qk_norm_rope buffers are poisoned".into()))?;
        let io = &mut *io;

        self.stream.memcpy_htod(heads, &mut io.heads).map_err(err)?;
        self.run_dev(&mut io.heads, pos)?;

        self.stream.memcpy_dtoh(&io.heads, heads).map_err(err)?;
        // The copy is queued on the stream, so `heads` is only filled once the
        // stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }

    /// [`run`](Self::run) over a buffer that is already on the device: no
    /// copies, and **no synchronise**.
    ///
    /// This is the entry point a resident step uses. The launch is queued on
    /// the stream and the caller synchronises once, at the end of the token.
    ///
    /// `heads` is rewritten in place and must be exactly
    /// `n_heads * head_dim` long.
    pub fn run_dev(&self, heads: &mut CudaSlice<f32>, pos: usize) -> Result<()> {
        if heads.len() != self.n_heads * self.head_dim {
            return Err(Error::Cuda(format!(
                "the projection is {} heads of {}, called with {} floats",
                self.n_heads,
                self.head_dim,
                heads.len()
            )));
        }
        let head_dim = i32::try_from(self.head_dim)
            .map_err(|_| Error::Cuda(format!("a head_dim of {} is too large", self.head_dim)))?;
        let pos = i32::try_from(pos)
            .map_err(|_| Error::Cuda(format!("position {pos} is past what the kernel takes")))?;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(self.n_heads)
                    .map_err(|_| Error::Cuda(format!("{} heads is too many", self.n_heads)))?,
                1,
                1,
            ),
            block_dim: (self.block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(heads)
            .arg(&self.norm)
            .arg(&head_dim)
            .arg(&self.eps)
            .arg(&pos)
            .arg(&self.theta);
        // SAFETY: the kernel takes exactly these six parameters, in this order
        // and with these types: `heads` the `[n_heads, head_dim]` floats it
        // reads and rewrites, `norm` the `head_dim` floats it reads at `i` and
        // `i + head_dim/2`, then the scalars `head_dim`, `eps`, `pos` and
        // `theta`. `heads` was checked to be `n_heads * head_dim` long just
        // above and the grid is `n_heads` blocks, so the indexing stays inside
        // it, and `block_threads` gives a power of two no larger than the size
        // the kernel's reduction buffer is declared at.
        #[allow(unsafe_code)]
        unsafe {
            launch.launch(cfg).map_err(err)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers;
    use crate::ops::testing::values;

    /// Qwen3's RoPE base, so the angles under test are the ones a real model
    /// uses.
    const THETA: f32 = 1_000_000.0;
    /// Qwen3's RMSNorm epsilon.
    const EPS: f32 = 1e-6;

    /// The kernel against [`layers::qk_norm_rope`] on the same input, at a
    /// `head_dim` and head count a real model uses.
    fn agrees_at(n_heads: usize, head_dim: usize, pos: usize, seed: u32) {
        let norm = values(head_dim, seed ^ 0x9e37_79b9);
        let input = values(n_heads * head_dim, seed);

        let mut want = input.clone();
        layers::qk_norm_rope(&mut want, head_dim, &norm, EPS, pos, THETA, None);

        let cuda = Cuda::new(0).expect("device 0");
        let op = QkNormRope::new(&cuda, n_heads, head_dim, &norm, EPS, THETA).expect("upload");
        let mut got = input;
        op.run(&mut got, pos).expect("launch");

        // A kernel that wrote nothing back would agree with an all-zero
        // reference, so check the reference is actually doing something.
        assert!(
            want.iter().any(|v| v.abs() > 0.1),
            "degenerate reference at {n_heads}x{head_dim}"
        );
        // Not bit-exact: the mean square is folded pairwise across the block
        // rather than summed left to right, and NVRTC contracts the scalings
        // into FMAs. Relative, with a floor of one, as `ops::testing` uses.
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-5 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{n_heads}x{head_dim} differs at {i}: {g} vs {w} (tolerance {tol:e})"
            );
        }
    }

    /// Needs a GPU, so it is ignored like the other device tests. Run it with
    /// `cargo test -p inference --features cuda -- --ignored`.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_at_head_dim_128() {
        // Qwen3-0.6B's Q projection: 16 heads of 128.
        agrees_at(16, 128, 1234, 7);
    }

    /// A second shape, so an agreement that only holds because the block
    /// happens to be exactly the pair count shows up.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_at_other_shapes() {
        // head_dim 64: fewer pairs than a warp, so most lanes are masked.
        agrees_at(8, 64, 77, 3);
        // head_dim 256: two pairs per thread is not reached, but the block is
        // 128 rather than 64.
        agrees_at(4, 256, 4096, 5);
        // Position zero is RoPE's identity, which isolates the norm.
        agrees_at(2, 128, 0, 9);
    }

    /// Shapes are checked against the uploaded weight, not trusted.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_call_of_the_wrong_shape() {
        let (n_heads, head_dim) = (4, 128);
        let cuda = Cuda::new(0).expect("device 0");
        let op = QkNormRope::new(&cuda, n_heads, head_dim, &values(head_dim, 1), EPS, THETA)
            .expect("upload");
        let mut heads = values((n_heads + 1) * head_dim, 2);
        let e = op.run(&mut heads, 0).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// And the norm weight has to be one per head element, which is the shape
    /// mistake a caller passing a hidden-size weight would make.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_norm_weight_of_the_wrong_length() {
        let cuda = Cuda::new(0).expect("device 0");
        let e =
            QkNormRope::new(&cuda, 4, 128, &values(2048, 1), EPS, THETA).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }
}

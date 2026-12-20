//! RMS normalisation of one activation vector, on the GPU.
//!
//! This is what [`cpu::rms_norm`](crate::ops::cpu::rms_norm) does before every
//! projection in the model: Qwen3 normalises twice a layer and once more
//! before the LM head, so a 36-layer decode step runs 73 of these.
//!
//! One instance holds one norm weight, because that is what the model has:
//! `attn_norm` and `ffn_norm` per layer plus the final `output_norm`, each a
//! `hidden`-long vector fixed when the model loads. What varies per token is
//! the activation alone.

use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{Cuda, err};
use crate::error::{Error, Result};
use crate::ops::cuda::block_threads;

/// The kernel's own source. The device-side helpers it calls are prepended
/// by [`Cuda::kernel`]; see `kernels/common.cu`.
const KERNEL: &str = include_str!("kernels/rms_norm.cu");

/// Buffers a call writes through. Behind a lock for the reason
/// [`matvec::Matvec`](super::matvec::Matvec) gives: the model is shared as
/// `Arc<dyn Model>` while `step` takes `&self`, so two threads stepping the
/// same model would otherwise drive one stream through one set of buffers.
struct Io {
    /// The vector the kernel reads.
    x: CudaSlice<f32>,
    /// The normalised vector it writes.
    out: CudaSlice<f32>,
}

/// One norm weight in device memory, with its kernel.
pub struct RmsNorm {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    /// The per-element norm weight. Read-only, so it is not behind the lock.
    weight: CudaSlice<f32>,
    n: usize,
    eps: f32,
    /// Threads per block, from [`block_threads`].
    block: u32,
    io: Mutex<Io>,
}

/// Its shape and epsilon, which is what a caller can act on; the device
/// buffers have nothing readable to show. Written out because `CudaSlice` is
/// not `Debug`.
impl std::fmt::Debug for RmsNorm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RmsNorm")
            .field("n", &self.n)
            .field("eps", &self.eps)
            .finish_non_exhaustive()
    }
}

impl RmsNorm {
    /// Uploads `weight` to `cuda` and compiles the kernel for vectors of
    /// `weight.len()`.
    ///
    /// Everything that can fail happens here rather than per token: the
    /// upload, the NVRTC compile and the device allocation.
    ///
    /// Fails if `weight` is empty, or if the device rejects the allocation or
    /// the compile.
    pub fn new(cuda: &Cuda, weight: &[f32], eps: f32) -> Result<Self> {
        if weight.is_empty() {
            return Err(Error::Cuda("a norm weight of no elements".into()));
        }
        let n = weight.len();
        let stream = cuda.stream().clone();
        let kernel = cuda.kernel(KERNEL, "rms_norm")?;
        let weight = stream.clone_htod(weight).map_err(err)?;
        let io = Io {
            x: stream.alloc_zeros::<f32>(n).map_err(err)?,
            out: stream.alloc_zeros::<f32>(n).map_err(err)?,
        };
        Ok(Self {
            stream,
            kernel,
            weight,
            n,
            eps,
            // One element per thread per round; the kernel strides.
            block: block_threads(n),
            io: Mutex::new(io),
        })
    }

    /// `out = x / sqrt(mean(x^2) + eps) * weight`, both as long as the
    /// weight.
    ///
    /// Out of place, as [`cpu::rms_norm`](crate::ops::cpu::rms_norm) is and
    /// for the same reason: every call site in the model normalises into a
    /// scratch buffer and keeps the input for the residual that follows the
    /// block. The kernel also allows the two to alias, so the in-place form
    /// costs nothing extra once the activations live on the device.
    ///
    /// The result is not bit-identical to the CPU path: the mean square is
    /// folded pairwise across the block's threads instead of summed left to
    /// right, and NVRTC contracts the two scalings into an FMA.
    pub fn run(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.n || out.len() != self.n {
            return Err(Error::Cuda(format!(
                "the norm weight is {} long, called with {} in and {} out",
                self.n,
                x.len(),
                out.len()
            )));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the rms_norm buffers are poisoned".into()))?;
        let io = &mut *io;

        let Io {
            x: x_dev,
            out: out_dev,
        } = io;
        self.stream.memcpy_htod(x, x_dev).map_err(err)?;
        self.run_dev(x_dev, out_dev)?;

        self.stream.memcpy_dtoh(&io.out, out).map_err(err)?;
        // The copy is queued on the stream, so `out` is only filled once the
        // stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }

    /// [`run`](Self::run) over buffers that are already on the device: no
    /// copies, and **no synchronise**.
    ///
    /// This is the entry point a resident step uses. The launch is queued on
    /// the stream and the caller synchronises once, at the end of the token,
    /// which is what the per-call `synchronize()` in `run` costs and this does
    /// not. Nothing reads `out` until then.
    ///
    /// `x` and `out` may be the same buffer: see the kernel on why that is
    /// safe here. They must both be exactly as long as the weight.
    pub fn run_dev(&self, x: &CudaSlice<f32>, out: &mut CudaSlice<f32>) -> Result<()> {
        if x.len() != self.n || out.len() != self.n {
            return Err(Error::Cuda(format!(
                "the norm weight is {} long, called with {} in and {} out",
                self.n,
                x.len(),
                out.len()
            )));
        }
        let n = i32::try_from(self.n)
            .map_err(|_| Error::Cuda(format!("a vector of {} is too long", self.n)))?;
        let cfg = LaunchConfig {
            // One block, for the whole vector: see the kernel.
            grid_dim: (1, 1, 1),
            block_dim: (self.block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(x)
            .arg(&self.weight)
            .arg(out)
            .arg(&n)
            .arg(&self.eps);
        // SAFETY: the kernel takes exactly these five parameters, in this
        // order and with these types: `x` the `n` floats it reads, `weight`
        // the `n` floats it reads alongside them, `out` the `n` floats it
        // writes, then the scalars `n` and `eps`. Both caller buffers were
        // checked to be `n` long just above and the weight was uploaded at
        // `n`; the grid is one block and the loops are strided, so no index
        // leaves them, and `block_threads` gives a power of two no larger than
        // the size the kernel's reduction scratch is declared at.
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
    use crate::ops::cpu;
    use crate::ops::testing::values;

    /// Qwen3's RMSNorm epsilon.
    const EPS: f32 = 1e-6;

    /// The kernel against [`cpu::rms_norm`] on the same input.
    fn agrees_at(n: usize, seed: u32) {
        let weight = values(n, seed ^ 0x9e37_79b9);
        let input = values(n, seed);

        let mut want = vec![0.0; n];
        cpu::rms_norm(&input, &weight, EPS, &mut want);

        let cuda = Cuda::new(0).expect("device 0");
        let op = RmsNorm::new(&cuda, &weight, EPS).expect("upload");
        let mut got = vec![0.0; n];
        op.run(&input, &mut got).expect("launch");

        // A kernel that wrote nothing back would agree with an all-zero
        // reference, so check the reference is actually doing something.
        assert!(want.iter().any(|v| v.abs() > 0.1), "degenerate at {n}");
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-5 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{n} differs at {i}: {g} vs {w} (tolerance {tol:e})"
            );
        }
    }

    /// Needs a GPU, so it is ignored like the other device tests. Run it with
    /// `cargo test -p inference --features cuda -- --ignored`.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_at_model_hidden_sizes() {
        // Qwen3-0.6B, Qwen3-4B and Qwen3-8B's hidden sizes.
        agrees_at(1024, 7);
        agrees_at(2560, 11);
        agrees_at(4096, 13);
    }

    /// Lengths where the stride loop's tail is what gets it wrong: not a
    /// multiple of the block, and shorter than one block.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_at_awkward_lengths() {
        // 256 threads, so 2561 leaves one thread with an eleventh element.
        agrees_at(2561, 3);
        // Fewer elements than a warp: most lanes contribute a zero to the fold.
        agrees_at(7, 5);
        // Exactly one element per thread.
        agrees_at(256, 17);
    }

    /// Shapes are checked against the uploaded weight, not trusted.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_call_of_the_wrong_length() {
        let cuda = Cuda::new(0).expect("device 0");
        let op = RmsNorm::new(&cuda, &values(1024, 1), EPS).expect("upload");
        let mut out = vec![0.0; 1025];
        let e = op.run(&values(1025, 2), &mut out).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }
}

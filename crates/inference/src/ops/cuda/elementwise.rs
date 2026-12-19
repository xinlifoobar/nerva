//! The elementwise binary operations a decode step runs, on the GPU:
//! `a[i] = f(a[i], b[i])` over two equal-length vectors, in place in `a`.
//!
//! That is [`layers::add`](crate::layers::add)'s residual `x += y` and
//! [`layers::swiglu`](crate::layers::swiglu)'s `gate = silu(gate) ⊙ up`.
//! One type over both, because they differ in one line of device code
//! and in nothing else: same shape check, same launch geometry, same buffers,
//! same lock. Which one an instance is, is fixed at construction by picking
//! the entry point — see [`Elementwise::add`] and [`Elementwise::swiglu`].
//!
//! Nothing here holds a weight. What an instance holds is the pair of device
//! buffers and the compiled function, so that a call is two uploads, a launch
//! and a readback rather than four allocations.

use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{Cuda, err};
use crate::error::{Error, Result};

/// The kernel's own source, holding every entry point. The device-side
/// helpers are prepended by [`Cuda::kernel`]; see `kernels/common.cu`.
const KERNEL: &str = include_str!("kernels/elementwise.cu");

/// Threads per block. Flat, not from
/// [`block_threads`](crate::ops::cuda::block_threads): there is no reduction
/// here, so nothing bounds the block to a power of two or to `MAX_BLOCK`. See
/// the kernel for why 256.
const BLOCK: u32 = 256;

/// Buffers a call writes through. Behind a lock for the reason
/// [`matvec::Matvec`](super::matvec::Matvec) gives: the model is shared as
/// `Arc<dyn Model>` while `step` takes `&self`, so two threads stepping the
/// same model would otherwise drive one stream through one set of buffers.
struct Io {
    /// The vector the kernel rewrites in place: the residual, or the gate.
    a: CudaSlice<f32>,
    /// The vector it reads: the block's output, or the up projection.
    b: CudaSlice<f32>,
}

/// One elementwise operation at one length, with its kernel and buffers.
pub struct Elementwise {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    /// Which operation this is, for [`Debug`] and for error messages.
    name: &'static str,
    n: usize,
    /// Blocks in the grid: one thread per element.
    grid: u32,
    io: Mutex<Io>,
}

/// Its operation and length, which is what a caller can act on; the device
/// buffers have nothing readable to show. Written out because `CudaSlice` is
/// not `Debug`.
impl std::fmt::Debug for Elementwise {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Elementwise")
            .field("op", &self.name)
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl Elementwise {
    /// `x += y` over `n` elements: the residual connection.
    pub fn add(cuda: &Cuda, n: usize) -> Result<Self> {
        Self::new(cuda, "add", n)
    }

    /// `gate = silu(gate) ⊙ up` over `n` elements: the FFN gate.
    pub fn swiglu(cuda: &Cuda, n: usize) -> Result<Self> {
        Self::new(cuda, "swiglu", n)
    }

    /// Compiles `name` out of the shared source and allocates its buffers.
    ///
    /// Private because the entry point is not a caller's to choose: the
    /// constructors above are the operations this kernel has, and a name that
    /// is not one of them would fail at the compile rather than at a type.
    ///
    /// Fails if `n` is zero, or if the device rejects the allocation or the
    /// compile.
    fn new(cuda: &Cuda, name: &'static str, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(Error::Cuda(format!("{name} over no elements")));
        }
        let stream = cuda.stream().clone();
        let kernel = cuda.kernel(KERNEL, name)?;
        let io = Io {
            a: stream.alloc_zeros::<f32>(n).map_err(err)?,
            b: stream.alloc_zeros::<f32>(n).map_err(err)?,
        };
        let grid = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Cuda(format!("{n} elements needs more blocks than a grid has")))?;
        Ok(Self {
            stream,
            kernel,
            name,
            n,
            grid,
            io: Mutex::new(io),
        })
    }

    /// Applies the operation to `a` in place, reading `b`. Both must be
    /// exactly `n` long.
    ///
    /// `add`'s result is bit-identical to the CPU path: one `f32` addition per
    /// element, and there is no order for the order to differ in. `swiglu`'s
    /// is not: the device's `expf` and the host's `f32::exp` are each within
    /// an ulp or two of the true value, but not of the same one.
    pub fn run(&self, a: &mut [f32], b: &[f32]) -> Result<()> {
        if a.len() != self.n || b.len() != self.n {
            return Err(Error::Cuda(format!(
                "{} is over {} elements, called with {} and {}",
                self.name,
                self.n,
                a.len(),
                b.len()
            )));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda(format!("the {} buffers are poisoned", self.name)))?;
        let io = &mut *io;

        let Io { a: a_dev, b: b_dev } = io;
        self.stream.memcpy_htod(a, a_dev).map_err(err)?;
        self.stream.memcpy_htod(b, b_dev).map_err(err)?;
        self.run_dev(a_dev, b_dev)?;

        self.stream.memcpy_dtoh(&io.a, a).map_err(err)?;
        // The copy is queued on the stream, so `a` is only filled once the
        // stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }

    /// [`run`](Self::run) over buffers that are already on the device: no
    /// copies, and **no synchronise**.
    ///
    /// This is the entry point a resident step uses. The launch is queued on
    /// the stream and the caller synchronises once, at the end of the token.
    ///
    /// `a` is rewritten in place and must not be the same buffer as `b`; both
    /// are exactly `n` long.
    pub fn run_dev(&self, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<()> {
        if a.len() != self.n || b.len() != self.n {
            return Err(Error::Cuda(format!(
                "{} is over {} elements, called with {} and {}",
                self.name,
                self.n,
                a.len(),
                b.len()
            )));
        }
        let n = i32::try_from(self.n)
            .map_err(|_| Error::Cuda(format!("a vector of {} is too long", self.n)))?;
        let cfg = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch.arg(a).arg(b).arg(&n);
        // SAFETY: every entry point in `kernels/elementwise.cu` takes exactly
        // these three parameters, in this order and with these types: `a` the
        // `n` floats it reads and rewrites, `b` the `n` floats it reads, and
        // the scalar `n`. Both were checked to be `n` long just above, and the
        // kernel indexes at `blockIdx.x * blockDim.x + threadIdx.x` guarded by
        // `i < n`, so the grid covering more than `n` threads is handled
        // there. It uses no `__shared__`, hence the zero.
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

    /// Asserts a kernel's output is within f32 reordering of its reference,
    /// and that the reference is not degenerate — a kernel that wrote nothing
    /// back would otherwise agree with an all-zero expectation.
    fn close(name: &str, n: usize, got: &[f32], want: &[f32]) {
        assert!(
            want.iter().any(|v| v.abs() > 0.01),
            "degenerate {name} reference at {n}"
        );
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let tol = 1e-5 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{name} at {n} differs at {i}: {g} vs {w} (tolerance {tol:e})"
            );
        }
    }

    /// Both kernels against their CPU references at `n`.
    fn agrees_at(n: usize, seed: u32) {
        let a0 = values(n, seed);
        let b = values(n, seed ^ 0x9e37_79b9);
        let cuda = Cuda::new(0).expect("device 0");

        let mut want = a0.clone();
        layers::add(&mut want, &b);
        let mut got = a0.clone();
        Elementwise::add(&cuda, n)
            .expect("compile")
            .run(&mut got, &b)
            .expect("launch");
        close("add", n, &got, &want);

        let mut want = a0.clone();
        layers::swiglu(&mut want, &b);
        let mut got = a0;
        Elementwise::swiglu(&cuda, n)
            .expect("compile")
            .run(&mut got, &b)
            .expect("launch");
        close("swiglu", n, &got, &want);
    }

    /// Needs a GPU, so it is ignored like the other device tests. Run it with
    /// `cargo test -p inference --features cuda -- --ignored`.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_references_at_model_widths() {
        // Qwen3-4B's hidden size, where the residual is added, and its FFN
        // width, where the gate runs.
        agrees_at(2560, 7);
        agrees_at(9728, 11);
    }

    /// Lengths where the `i < n` guard is what gets it wrong: not a multiple
    /// of the block, and shorter than one block.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_references_at_awkward_lengths() {
        // One element into a second block.
        agrees_at(257, 3);
        // Fewer elements than a warp.
        agrees_at(5, 5);
        // Exactly one full block.
        agrees_at(256, 17);
    }

    /// Shapes are checked, not trusted.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_call_of_the_wrong_length() {
        let cuda = Cuda::new(0).expect("device 0");
        let op = Elementwise::add(&cuda, 1024).expect("compile");
        let mut a = values(1024, 1);
        let e = op.run(&mut a, &values(512, 2)).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// The two entry points are two kernels, not one looked up twice: a
    /// `swiglu` instance must not be running an add. This is what the compile
    /// cache's source-address key protects, from the other side.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn the_two_operations_differ() {
        let n = 64;
        let cuda = Cuda::new(0).expect("device 0");
        let a0 = values(n, 1);
        let b = values(n, 2);

        let mut added = a0.clone();
        Elementwise::add(&cuda, n)
            .expect("compile")
            .run(&mut added, &b)
            .expect("launch");
        let mut gated = a0;
        Elementwise::swiglu(&cuda, n)
            .expect("compile")
            .run(&mut gated, &b)
            .expect("launch");

        assert!(
            added.iter().zip(&gated).any(|(x, y)| (x - y).abs() > 1e-3),
            "add and swiglu produced the same output"
        );
    }
}

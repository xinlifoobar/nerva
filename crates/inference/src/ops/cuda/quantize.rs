//! Quantising an activation to `Q8_0` on the GPU, in the split layout
//! [`matvec`](super::matvec) reads.
//!
//! [`Matvec`](super::matvec::Matvec) quantises on the host, which is right
//! while a call starts from a host slice: it is two thousand bytes of work and
//! it happens next to the data. It stops being right the moment the
//! activation lives in VRAM, because then the host does not have it, and
//! copying it back to quantise is exactly the round trip residency exists to
//! remove.
//!
//! So this is not a faster quantiser — on its own it is far slower than
//! [`cpu::quantize_q8_0`](crate::ops::cpu::quantize_q8_0), and the bench says
//! by how much. It is the one that can run without the host holding the
//! vector.

use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{Cuda, err};
use crate::error::{Error, Result};
use crate::ops::QK;

/// The kernel's own source. The device-side helpers it calls are prepended
/// by [`Cuda::kernel`]; see `kernels/common.cu`.
const KERNEL: &str = include_str!("kernels/quantize.cu");

/// Threads per block. Flat, not from
/// [`block_threads`](crate::ops::cuda::block_threads): there is no reduction
/// across threads here, so nothing bounds the block to a power of two or to
/// `MAX_BLOCK`.
const BLOCK: u32 = 256;

/// Buffers a call writes through. Behind a lock for the reason
/// [`matvec::Matvec`](super::matvec::Matvec) gives: the model is shared as
/// `Arc<dyn Model>` while `step` takes `&self`, so two threads stepping the
/// same model would otherwise drive one stream through one set of buffers.
struct Io {
    /// The activation the kernel reads.
    x: CudaSlice<f32>,
    /// One f16 scale per block, device side.
    scale: CudaSlice<u16>,
    /// Eight 32-bit words of quants per block, device side.
    quant: CudaSlice<u32>,
}

/// A `Q8_0` activation quantiser for vectors of one length.
///
/// Holds the input buffer and the kernel; the outputs are the caller's, so
/// that the matvec can be handed the arrays it already has rather than
/// copying out of a pair owned here.
pub struct Quantize {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    n: usize,
    n_blocks: usize,
    /// Blocks in the grid: one thread per quantised block.
    grid: u32,
    io: Mutex<Io>,
}

/// Its shape, which is what a caller can act on; the device buffers have
/// nothing readable to show. Written out because `CudaSlice` is not `Debug`.
impl std::fmt::Debug for Quantize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Quantize")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl Quantize {
    /// Compiles the kernel for vectors of `n` and allocates its input buffer.
    ///
    /// Fails if `n` is not a whole number of blocks, if it is zero, or if the
    /// device rejects the allocation or the compile.
    pub fn new(cuda: &Cuda, n: usize) -> Result<Self> {
        if n == 0 || !n.is_multiple_of(QK) {
            return Err(Error::Cuda(format!(
                "a vector of {n} is not a positive whole number of {QK}-element blocks"
            )));
        }
        let n_blocks = n / QK;
        let stream = cuda.stream().clone();
        let kernel = cuda.kernel(KERNEL, "quantize_q8_0")?;
        let io = Io {
            x: stream.alloc_zeros::<f32>(n).map_err(err)?,
            scale: stream.alloc_zeros::<u16>(n_blocks).map_err(err)?,
            quant: stream.alloc_zeros::<u32>(n_blocks * QK / 4).map_err(err)?,
        };
        let grid = u32::try_from(n_blocks.div_ceil(BLOCK as usize)).map_err(|_| {
            Error::Cuda(format!("a vector of {n} needs more blocks than a grid has"))
        })?;
        Ok(Self {
            stream,
            kernel,
            n,
            n_blocks,
            grid,
            io: Mutex::new(io),
        })
    }

    /// Quantises `x` into `scale` (one f16 per block) and `quant` (eight
    /// 32-bit words per block), which is the layout
    /// [`matvec`](super::matvec)'s kernel loads.
    ///
    /// The bytes are the same ones
    /// [`cpu::quantize_q8_0`](crate::ops::cpu::quantize_q8_0) writes, split:
    /// the maximum is over the same 32 elements in either order, the scale
    /// goes through the same round-to-nearest-even f16 conversion, and the
    /// quants round half away from zero on both sides.
    pub fn run(&self, x: &[f32], scale: &mut [u16], quant: &mut [u32]) -> Result<()> {
        if x.len() != self.n
            || scale.len() != self.n_blocks
            || quant.len() != self.n_blocks * QK / 4
        {
            return Err(Error::Cuda(format!(
                "a vector of {} is {} blocks, called with {} floats, {} scales and {} words",
                self.n,
                self.n_blocks,
                x.len(),
                scale.len(),
                quant.len()
            )));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the quantise buffers are poisoned".into()))?;
        let io = &mut *io;

        let Io {
            x: x_dev,
            scale: scale_dev,
            quant: quant_dev,
        } = io;
        self.stream.memcpy_htod(x, x_dev).map_err(err)?;
        self.run_dev(x_dev, scale_dev, quant_dev)?;

        self.stream.memcpy_dtoh(&io.scale, scale).map_err(err)?;
        self.stream.memcpy_dtoh(&io.quant, quant).map_err(err)?;
        // The copies are queued on the stream, so the outputs are only filled
        // once the stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }

    /// [`run`](Self::run) over buffers that are already on the device: no
    /// copies, and **no synchronise**.
    ///
    /// This is the entry point that makes the kernel worth having. The
    /// outputs are the caller's, so they can be the very buffers
    /// [`Matvec::matvec_dev`](super::matvec::Matvec::matvec_dev) reads,
    /// and the quantised activation never leaves the device between the two
    /// launches.
    pub fn run_dev(
        &self,
        x: &CudaSlice<f32>,
        scale: &mut CudaSlice<u16>,
        quant: &mut CudaSlice<u32>,
    ) -> Result<()> {
        if x.len() != self.n
            || scale.len() != self.n_blocks
            || quant.len() != self.n_blocks * QK / 4
        {
            return Err(Error::Cuda(format!(
                "a vector of {} is {} blocks, called with {} floats, {} scales and {} words",
                self.n,
                self.n_blocks,
                x.len(),
                scale.len(),
                quant.len()
            )));
        }
        let n_blocks = i32::try_from(self.n_blocks)
            .map_err(|_| Error::Cuda(format!("{} blocks is too many", self.n_blocks)))?;
        let cfg = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch.arg(x).arg(scale).arg(quant).arg(&n_blocks);
        // SAFETY: the kernel takes exactly these four parameters, in this
        // order and with these types: `x` the `n` floats it reads, `scale`
        // the `n_blocks` halves it writes, `quant` the `n_blocks * 8` words
        // it writes, then the scalar `n_blocks`. All three were checked to be
        // those lengths just above, and the kernel indexes at
        // `blockIdx.x * blockDim.x + threadIdx.x` guarded by `b < n_blocks`,
        // so the grid covering more threads than blocks is handled there. It
        // uses no `__shared__`, hence the zero.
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
    use crate::ops::Q8_0_BYTES;
    use crate::ops::cpu;
    use crate::ops::cuda::matvec::split_blocks;
    use crate::ops::testing::values;

    /// The kernel against `cpu::quantize_q8_0` on the same input, split the
    /// same way the matvec splits its own.
    ///
    /// Equality, not a tolerance: these are the bytes a matvec multiplies, so
    /// a GPU that rounded differently from the host would silently be doing a
    /// different arithmetic rather than a slightly less accurate one.
    fn agrees_on(x: &[f32]) {
        let n = x.len();
        let mut packed = vec![0u8; n / QK * Q8_0_BYTES];
        cpu::quantize_q8_0(x, &mut packed);
        let (want_scale, want_quant) = split_blocks(&packed, Q8_0_BYTES);

        let cuda = Cuda::new(0).expect("device 0");
        let op = Quantize::new(&cuda, n).expect("compile");
        let mut scale = vec![0u16; n / QK];
        let mut quant = vec![0u32; n / QK * QK / 4];
        op.run(x, &mut scale, &mut quant).expect("launch");

        assert_eq!(scale, want_scale, "scales at n = {n}");
        assert_eq!(quant, want_quant, "quants at n = {n}");
    }

    /// Needs a GPU, so it is ignored like the other device tests. Run it with
    /// `cargo test -p inference --features cuda -- --ignored`.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_at_model_widths() {
        // Qwen3-4B's hidden size and its FFN width, the two lengths an
        // activation is quantised at.
        agrees_on(&values(2560, 7));
        agrees_on(&values(9728, 11));
    }

    /// The cases where the rounding is what differs rather than the layout.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_on_hard_blocks() {
        // An all-zero block: `d` is zero, `id` is forced to zero rather than
        // being an infinity, on both sides.
        agrees_on(&vec![0.0; QK * 3]);

        // Exact halves, which is where "round half away from zero" and "round
        // half to even" disagree: with amax 127 the scale is exactly 1.0 and
        // every `x.5` lands on a tie.
        let halves: Vec<f32> = (0..QK)
            .map(|i| if i == 0 { 127.0 } else { i as f32 - 16.5 })
            .collect();
        agrees_on(&halves);

        // A scale small enough to be an f16 subnormal, which is the part of
        // the conversion a software f16 and the hardware instruction are most
        // likely to spell differently.
        let tiny: Vec<f32> = (0..QK).map(|i| (i as f32 - 16.0) * 1e-8).collect();
        agrees_on(&tiny);

        // And one large enough that `d` is near the top of f16's range.
        let huge: Vec<f32> = (0..QK).map(|i| (i as f32 - 16.0) * 1e4).collect();
        agrees_on(&huge);

        // A single large element among small ones: amax comes from one lane,
        // so a reduction that dropped an element shows up.
        let mut spike = values(QK * 2, 3);
        spike[QK + 7] = 100.0;
        agrees_on(&spike);
    }

    /// A width needing a second grid block, and one of exactly one block.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_at_awkward_widths() {
        // 257 blocks: one element into a second grid block.
        agrees_on(&values(QK * 257, 5));
        // One block of 32.
        agrees_on(&values(QK, 13));
    }

    /// A length that is not a whole number of blocks has no `Q8_0` form, so
    /// it is refused at construction rather than silently truncated.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_length_that_is_not_whole_blocks() {
        let cuda = Cuda::new(0).expect("device 0");
        let e = Quantize::new(&cuda, QK + 1).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }
}

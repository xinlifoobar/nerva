//! The LM head on the GPU: `logits = W · x` for a `Q4_0` weight matrix.
//!
//! The first block of the model to move onto the device. It is the largest
//! single matrix outside the experts, it is read once per token and never
//! written, and its result can be compared against
//! [`cpu::matvec`](crate::ops::cpu::matvec) directly, which is why M3 starts
//! here rather than at attention.
//!
//! The weight is uploaded when the model loads. What runs per token is the
//! activation: quantising it to `Q8_0`, copying those few kilobytes over,
//! launching, and reading the logits back.

use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{Cuda, err};
use crate::error::{Error, Result};
use crate::ops::cpu;
use crate::weights::TensorType;

/// Elements per quantised block, for both `Q8_0` and `Q4_0`.
const QK: usize = 32;
/// Bytes per `Q8_0` block: f16 scale and 32 `i8`s.
const Q8_0_BYTES: usize = 34;
/// Bytes per `Q4_0` block: f16 scale and 16 bytes of nibble pairs.
const Q4_0_BYTES: usize = 18;

/// Most threads a block may be launched with. The kernel's reduction buffer
/// is declared at this size, and the fold halves the block each round, so a
/// launch must use a power of two no larger than this.
const MAX_BLOCK: u32 = 256;

/// Threads to give each row of `n_blocks` quantised blocks: the smallest
/// power of two that covers them, one warp at least and [`MAX_BLOCK`] at
/// most.
///
/// A thread handles one quantised block per round, so launching more threads
/// than there are blocks leaves them with nothing to do and still pays for
/// their rounds of the fold. With a vocabulary of 150k rows there is no
/// shortage of blocks to keep the device busy, so a narrower block is
/// strictly better than idle lanes.
fn block_threads(n_blocks: usize) -> u32 {
    let want = u32::try_from(n_blocks).unwrap_or(MAX_BLOCK);
    want.next_power_of_two().clamp(32, MAX_BLOCK)
}

/// One output row per CUDA block; the block's threads split that row's
/// quantised blocks between them and then reduce in shared memory.
///
/// The arithmetic mirrors [`cpu::matvec`](crate::ops::cpu::matvec)'s
/// `Q4_0` path, which is llama.cpp's: unpack each nibble pair, subtract the
/// zero point of 8, accumulate in integers, and scale by the two `f16`
/// scales. `f16_to_f32` is spelled out rather than using `__half2float` so
/// that the decode is visibly the same one `half`'s `f16` does on the host,
/// subnormals included.
const KERNEL: &str = r#"
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp = (h >> 10) & 0x1fu;
    unsigned int man = h & 0x3ffu;
    unsigned int bits;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            int e = -1;
            do { man <<= 1; e++; } while ((man & 0x400u) == 0u);
            man &= 0x3ffu;
            bits = sign | (((unsigned int)(112 - e)) << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    return __int_as_float((int)bits);
}

extern "C" __global__ void lm_head_q4_0(
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ xq,
    float* __restrict__ out,
    const int n_blocks)
{
    const int row = blockIdx.x;
    const unsigned char* wr = w + (size_t)row * (size_t)n_blocks * 18;

    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const unsigned char* wb = wr + (size_t)b * 18;
        const unsigned char* xb = xq + (size_t)b * 34;
        float dw = f16_to_f32((unsigned short)wb[0] | ((unsigned short)wb[1] << 8));
        float dx = f16_to_f32((unsigned short)xb[0] | ((unsigned short)xb[1] << 8));
        int acc = 0;
        for (int i = 0; i < 16; ++i) {
            int q = (int)wb[2 + i];
            int lo = (q & 0x0f) - 8;
            int hi = (q >> 4) - 8;
            acc += lo * (int)(signed char)xb[2 + i];
            acc += hi * (int)(signed char)xb[2 + 16 + i];
        }
        sum += (float)acc * dw * dx;
    }

    // Sized for the largest launch the host allows. The fold uses blockDim.x
    // and halves it, so it is correct for any power of two up to that; a
    // larger block would overrun.
    __shared__ float red[256];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[row] = red[0];
    }
}
"#;

/// Buffers a call writes through. Behind a lock because the model is shared
/// as `Arc<dyn Model>` while `step` takes `&self`: two threads stepping the
/// same model would otherwise queue onto one stream through one set of
/// buffers, which is wrong regardless of what the borrow checker allows.
/// Uncontended in the single-sequence case, and a lock costs nothing beside
/// a kernel.
struct Io {
    /// The activation quantised to `Q8_0`, host side.
    xq: Vec<u8>,
    /// The same bytes on the device.
    xq_dev: CudaSlice<u8>,
    /// The logits the kernel writes.
    out: CudaSlice<f32>,
}

/// A `Q4_0` LM head held in device memory, with its kernel.
pub struct LmHead {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    /// The whole matrix, row-major `Q4_0` bytes. Read-only, so it is not
    /// behind the lock.
    weight: CudaSlice<u8>,
    rows: usize,
    cols: usize,
    n_blocks: usize,
    /// Threads per launch, from [`block_threads`].
    block: u32,
    io: Mutex<Io>,
}

/// Its shape, which is what a caller can act on; the device buffers have
/// nothing readable to show. Written out because `CudaSlice` is not `Debug`.
impl std::fmt::Debug for LmHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LmHead")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("block", &self.block)
            .finish_non_exhaustive()
    }
}

impl LmHead {
    /// Uploads a `[rows, cols]` `Q4_0` matrix to `cuda` and compiles the
    /// kernel for it.
    ///
    /// Everything that can fail happens here rather than per token: the
    /// upload, the NVRTC compile, and both device allocations.
    ///
    /// Fails if `dtype` is not `Q4_0`, if `cols` is not a whole number of
    /// blocks, if `w` is too small for the shape, or if the device rejects
    /// the allocation or the compile.
    pub fn new(cuda: &Cuda, dtype: TensorType, w: &[u8], rows: usize, cols: usize) -> Result<Self> {
        if dtype != TensorType::Q4_0 {
            return Err(Error::Cuda(format!(
                "the GPU LM head needs Q4_0 weights, this model's are {dtype:?}"
            )));
        }
        if !cols.is_multiple_of(QK) {
            return Err(Error::Cuda(format!(
                "a row of {cols} is not a whole number of {QK}-element blocks"
            )));
        }
        let n_blocks = cols / QK;
        let need = rows * n_blocks * Q4_0_BYTES;
        if w.len() < need {
            return Err(Error::Cuda(format!(
                "weight is {} bytes, a [{rows}, {cols}] Q4_0 matrix needs {need}",
                w.len()
            )));
        }

        let stream = cuda.stream().clone();
        let kernel = cuda.function(KERNEL, "lm_head_q4_0")?;
        let weight = stream.clone_htod(&w[..need]).map_err(err)?;
        let io = Io {
            xq: vec![0; n_blocks * Q8_0_BYTES],
            xq_dev: stream
                .alloc_zeros::<u8>(n_blocks * Q8_0_BYTES)
                .map_err(err)?,
            out: stream.alloc_zeros::<f32>(rows).map_err(err)?,
        };
        Ok(Self {
            stream,
            kernel,
            weight,
            rows,
            cols,
            n_blocks,
            block: block_threads(n_blocks),
            io: Mutex::new(io),
        })
    }

    /// `out = W · x`, with `x.len() == cols` and `out.len() == rows`.
    ///
    /// The result is not bit-identical to the CPU path: the threads of a
    /// block sum their share of the row and are then folded pairwise, so the
    /// additions happen in a different order, and NVRTC contracts the two
    /// scalings into an FMA. Both paths quantise `x` identically, so the
    /// difference is rounding alone.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.cols || out.len() != self.rows {
            return Err(Error::Cuda(format!(
                "LM head is [{}, {}], called with x of {} and out of {}",
                self.rows,
                self.cols,
                x.len(),
                out.len()
            )));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the LM head's buffers are poisoned".into()))?;
        let io = &mut *io;

        cpu::quantize_q8_0(x, &mut io.xq);
        self.stream
            .memcpy_htod(&io.xq, &mut io.xq_dev)
            .map_err(err)?;

        let n_blocks = i32::try_from(self.n_blocks)
            .map_err(|_| Error::Cuda(format!("{} blocks per row is too many", self.n_blocks)))?;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(self.rows)
                    .map_err(|_| Error::Cuda(format!("{} rows is too many", self.rows)))?,
                1,
                1,
            ),
            block_dim: (self.block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(&self.weight)
            .arg(&io.xq_dev)
            .arg(&mut io.out)
            .arg(&n_blocks);
        // SAFETY: the kernel takes exactly these four parameters, in this
        // order and with these types. `weight` holds `rows * n_blocks`
        // Q4_0 blocks and `xq_dev` holds `n_blocks` Q8_0 ones, which is what
        // the indexing reads; `out` holds one float per block of the grid,
        // which is what it writes. `block_threads` gives a power of two no
        // larger than the size the kernel's reduction buffer is declared at.
        #[allow(unsafe_code)]
        unsafe {
            launch.launch(cfg).map_err(err)?;
        }

        self.stream.memcpy_dtoh(&io.out, out).map_err(err)?;
        // The copy is queued on the stream, so `out` is only filled once the
        // stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;
    use crate::ops::testing::values;

    /// A `[rows, cols]` matrix of `Q4_0` blocks: a plausible `f16` scale per
    /// block and pseudo-random nibbles. Any byte pattern is a valid `Q4_0`
    /// block as long as the scale is finite, so the bytes are built here
    /// rather than quantised from floats; what is under test is the kernel's
    /// reading of them, which the CPU path reads the same way.
    fn weight(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
        let n_blocks = cols / QK;
        let scales = values(rows * n_blocks, seed);
        let nibbles = values(rows * n_blocks * 16, seed ^ 0x5bf0_3635);
        let mut w = Vec::with_capacity(rows * n_blocks * Q4_0_BYTES);
        for (i, &scale) in scales.iter().enumerate() {
            // Keep the scale away from zero so every block contributes.
            w.extend_from_slice(&f16::from_f32(scale * 0.1 + 0.05).to_le_bytes());
            for &v in &nibbles[i * 16..][..16] {
                w.push(((v + 1.0) * 127.5) as u8);
            }
        }
        w
    }

    #[test]
    fn block_threads_covers_the_row_without_idle_lanes() {
        // One warp is the floor even for a short row.
        assert_eq!(block_threads(1), 32);
        assert_eq!(block_threads(32), 32);
        // Qwen3-0.6B's hidden size of 1024, then 2048 and 2560.
        assert_eq!(block_threads(33), 64);
        assert_eq!(block_threads(64), 64);
        assert_eq!(block_threads(80), 128);
        // Capped, so the kernel's reduction buffer is never overrun.
        assert_eq!(block_threads(257), MAX_BLOCK);
        assert_eq!(block_threads(usize::MAX), MAX_BLOCK);
    }

    /// The kernel against [`cpu::matvec`] on the same bytes, at a row length
    /// a real model uses.
    ///
    /// Needs a GPU, so it is ignored like the other device tests. Run it
    /// with `cargo test -p inference --features cuda -- --ignored`.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_matvec() {
        let (rows, cols) = (512, 2048);
        let w = weight(rows, cols, 11);
        let x = values(cols, 7);

        let mut want = vec![0.0; rows];
        cpu::matvec(TensorType::Q4_0, &w, &x, &mut want);

        let cuda = Cuda::new(0).expect("device 0");
        let head = LmHead::new(&cuda, TensorType::Q4_0, &w, rows, cols).expect("upload");
        let mut got = vec![0.0; rows];
        head.matvec(&x, &mut got).expect("launch");

        // Not bit-exact by construction: the block sums are folded pairwise
        // across threads instead of left to right, and NVRTC contracts the
        // two scalings into an FMA. A relative bound, since the logits here
        // run to a few hundred.
        let worst = want
            .iter()
            .zip(&got)
            .map(|(w, g)| (w - g).abs() / w.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(worst <= 1e-5, "largest relative difference {worst:e}");
        // A kernel that read nothing would also be "close" if the reference
        // were zero, so check the reference is actually doing something.
        assert!(want.iter().any(|v| v.abs() > 1.0), "degenerate reference");
    }

    /// The head is `Q4_0` only, and says so rather than reading the bytes as
    /// if they were.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_weight_that_is_not_q4_0() {
        let cuda = Cuda::new(0).expect("device 0");
        let w = vec![0u8; 64 * Q8_0_BYTES];
        let e = LmHead::new(&cuda, TensorType::Q8_0, &w, 1, 64).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// Shapes are checked against the uploaded matrix, not trusted.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_call_of_the_wrong_shape() {
        let (rows, cols) = (8, 64);
        let w = weight(rows, cols, 3);
        let cuda = Cuda::new(0).expect("device 0");
        let head = LmHead::new(&cuda, TensorType::Q4_0, &w, rows, cols).expect("upload");
        let mut out = vec![0.0; rows];
        let e = head
            .matvec(&values(cols + QK, 1), &mut out)
            .expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }
}

//! `Q4_0` matrix-by-vector product on the GPU: `out = W · x`.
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
use crate::ops::cuda::block_threads;
use crate::ops::{Q4_0_BYTES, Q8_0_BYTES, QK};
use crate::weights::TensorType;

/// The kernel's own source. The device-side helpers it calls are prepended
/// by [`Cuda::kernel`]; see `kernels/common.cu`.
const KERNEL: &str = include_str!("kernels/matvec.cu");

/// Buffers a call writes through. Behind a lock because the model is shared
/// as `Arc<dyn Model>` while `step` takes `&self`: two threads stepping the
/// same model would otherwise queue onto one stream through one set of
/// buffers, which is wrong regardless of what the borrow checker allows.
/// Uncontended in the single-sequence case, and a lock costs nothing beside
/// a kernel.
struct Io {
    /// The activation quantised to `Q8_0` in GGUF's packed layout, host side.
    /// Split into the two buffers below before it is uploaded.
    xq: Vec<u8>,
    /// One f16 scale per block, host side.
    x_scale: Vec<u16>,
    /// 32 `i8` quants per block as 8 words, host side. Apart from the scales
    /// so the device can load them as aligned words; see the kernel.
    x_quant: Vec<u32>,
    /// The scales on the device.
    xs_dev: CudaSlice<u16>,
    /// The quants on the device.
    xq_dev: CudaSlice<u32>,
    /// The logits the kernel writes.
    out: CudaSlice<f32>,
}

/// Splits GGUF's packed blocks into a scale array and a quant array.
///
/// `stride` is the packed block size and the scale is its first two bytes, so
/// this covers `Q4_0` (18 = 2 + 16) and `Q8_0` (34 = 2 + 32) both. The quants
/// come out as `u32` because that is what the kernel loads them as; the bytes
/// keep their order, which is what makes the kernel's nibble masks correct.
///
/// Visible to the rest of `ops::cuda` because it defines the layout every
/// kernel here reads: [`quantize`](super::quantize)'s kernel writes these two
/// arrays directly on the device, and its test checks that against this
/// function's output on the host's own packed bytes.
pub(super) fn split_blocks(packed: &[u8], stride: usize) -> (Vec<u16>, Vec<u32>) {
    let blocks = packed.len() / stride;
    let mut scales = Vec::with_capacity(blocks);
    let mut quants = Vec::with_capacity(blocks * (stride - 2) / 4);
    for block in packed.chunks_exact(stride) {
        scales.push(u16::from_le_bytes([block[0], block[1]]));
        for word in block[2..].as_chunks::<4>().0 {
            quants.push(u32::from_le_bytes(*word));
        }
    }
    (scales, quants)
}

/// A `Q4_0` matrix held in device memory, with its kernel.
///
/// The LM head is its only caller today; the attention projections of M3.3
/// are the same arithmetic at other shapes and use it unchanged.
pub struct Matvec {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    /// One f16 scale per block of the matrix, `rows * n_blocks` of them.
    /// Read-only, so it is not behind the lock.
    w_scale: CudaSlice<u16>,
    /// The matrix's nibble pairs, four `u32` per block. Apart from the scales
    /// so that every device load is aligned; see the kernel.
    w_quant: CudaSlice<u32>,
    rows: usize,
    cols: usize,
    n_blocks: usize,
    /// Threads per launch, from [`block_threads`].
    block: u32,
    io: Mutex<Io>,
}

/// Its shape, which is what a caller can act on; the device buffers have
/// nothing readable to show. Written out because `CudaSlice` is not `Debug`.
impl std::fmt::Debug for Matvec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Matvec")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("block", &self.block)
            .finish_non_exhaustive()
    }
}

impl Matvec {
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
                "the GPU matvec needs Q4_0 weights, this one's are {dtype:?}"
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
        let kernel = cuda.kernel(KERNEL, "matvec_q4_0")?;
        // Split once, here, because this is load time: the kernel then never
        // issues an unaligned load, which measured worth more than everything
        // else in it put together.
        let (w_scale, w_quant) = split_blocks(&w[..need], Q4_0_BYTES);
        let w_scale = stream.clone_htod(&w_scale).map_err(err)?;
        let w_quant = stream.clone_htod(&w_quant).map_err(err)?;
        let io = Io {
            xq: vec![0; n_blocks * Q8_0_BYTES],
            x_scale: vec![0; n_blocks],
            x_quant: vec![0; n_blocks * QK / 4],
            xs_dev: stream.alloc_zeros::<u16>(n_blocks).map_err(err)?,
            xq_dev: stream.alloc_zeros::<u32>(n_blocks * QK / 4).map_err(err)?,
            out: stream.alloc_zeros::<f32>(rows).map_err(err)?,
        };
        Ok(Self {
            stream,
            kernel,
            w_scale,
            w_quant,
            rows,
            cols,
            n_blocks,
            block: block_threads(n_blocks),
            io: Mutex::new(io),
        })
    }

    /// Whether this kernel reads `dtype`.
    ///
    /// Asked before [`new`](Self::new) so a weight the kernel cannot unpack
    /// leaves that one operator on the host instead of failing the whole
    /// model load. `new` still refuses such a weight, so the check is a
    /// courtesy to callers and not the safety net.
    pub fn supports(dtype: TensorType) -> bool {
        matches!(dtype, TensorType::Q4_0)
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
                "weight is [{}, {}], called with x of {} and out of {}",
                self.rows,
                self.cols,
                x.len(),
                out.len()
            )));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the matvec's buffers are poisoned".into()))?;
        let io = &mut *io;

        cpu::quantize_q8_0(x, &mut io.xq);
        // The split happens here rather than inside `quantize_q8_0`, whose
        // packed layout the CPU path reads: two thousand bytes of shuffling
        // per token, against the megabytes the kernel then reads without a
        // single unaligned access.
        let (scales, quants) = split_blocks(&io.xq, Q8_0_BYTES);
        io.x_scale.copy_from_slice(&scales);
        io.x_quant.copy_from_slice(&quants);
        self.stream
            .memcpy_htod(&io.x_scale, &mut io.xs_dev)
            .map_err(err)?;
        self.stream
            .memcpy_htod(&io.x_quant, &mut io.xq_dev)
            .map_err(err)?;

        let Io {
            xs_dev,
            xq_dev,
            out: out_dev,
            ..
        } = io;
        self.matvec_dev(xs_dev, xq_dev, out_dev)?;

        self.stream.memcpy_dtoh(&io.out, out).map_err(err)?;
        // The copy is queued on the stream, so `out` is only filled once the
        // stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }

    /// `out = W · x` for an `x` that is already quantised and already on the
    /// device: no copies, and **no synchronise**.
    ///
    /// This is the entry point a resident step uses, and the only one here
    /// whose signature is not the host one with device buffers substituted:
    /// the activation arrives as [`Quantize`](super::quantize::Quantize)'s
    /// two output arrays rather than as floats. That is deliberate. `matvec`
    /// quantises on the host, which it cannot do when the host does not have
    /// the vector, so on the device the quantise is a separate launch whose
    /// outputs feed straight into this one.
    ///
    /// `x_scale` holds one f16 per block of a row and `x_quant` eight 32-bit
    /// words each — exactly what `Quantize::run_dev` writes for a vector of
    /// `cols`. `out` holds `rows` floats.
    pub fn matvec_dev(
        &self,
        x_scale: &CudaSlice<u16>,
        x_quant: &CudaSlice<u32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        if x_scale.len() != self.n_blocks
            || x_quant.len() != self.n_blocks * QK / 4
            || out.len() != self.rows
        {
            return Err(Error::Cuda(format!(
                "weight is [{}, {}] = {} blocks a row, called with {} scales, {} words \
                 and out of {}",
                self.rows,
                self.cols,
                self.n_blocks,
                x_scale.len(),
                x_quant.len(),
                out.len()
            )));
        }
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
            .arg(&self.w_scale)
            .arg(&self.w_quant)
            .arg(x_scale)
            .arg(x_quant)
            .arg(out)
            .arg(&n_blocks);
        // SAFETY: the kernel takes exactly these six parameters, in this order
        // and with these types. `w_scale` holds one `u16` per block of
        // `rows * n_blocks` and `w_quant` four `u32` each, which is what the
        // kernel indexes with `row * n_blocks + b`; `x_scale` and `x_quant`
        // were checked just above to hold `n_blocks` of one `u16` and eight
        // `u32` each, indexed by `b` alone. `out` was checked to hold one
        // float per block of the grid, which is what it writes.
        // `block_threads` gives a power of two no larger than the size the
        // kernel's reduction buffer is declared at.
        #[allow(unsafe_code)]
        unsafe {
            launch.launch(cfg).map_err(err)?;
        }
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
        let head = Matvec::new(&cuda, TensorType::Q4_0, &w, rows, cols).expect("upload");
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

    /// The weight is `Q4_0` only, and says so rather than reading the bytes as
    /// if they were.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_weight_that_is_not_q4_0() {
        let cuda = Cuda::new(0).expect("device 0");
        let w = vec![0u8; 64 * Q8_0_BYTES];
        let e = Matvec::new(&cuda, TensorType::Q8_0, &w, 1, 64).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// Building one operator per weight matrix is a load-time cost a model
    /// pays once, not 253 NVRTC compiles.
    ///
    /// Qwen3-4B `Q4_0` has 253 `Q4_0` matrices and one compile measured
    /// 40.2 ms, so without `Cuda`'s cache this loop would take over ten
    /// seconds. The bound is deliberately loose -- a quarter of that -- so it
    /// fails on a return to per-instance compiling and not on a slow machine.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn many_operators_share_one_compile() {
        const MATRICES: usize = 253;
        let (rows, cols) = (1, QK);
        let w = weight(rows, cols, 5);
        let cuda = Cuda::new(0).expect("device 0");

        let start = std::time::Instant::now();
        let built: Vec<_> = (0..MATRICES)
            .map(|_| Matvec::new(&cuda, TensorType::Q4_0, &w, rows, cols).expect("upload"))
            .collect();
        let elapsed = start.elapsed();

        assert_eq!(built.len(), MATRICES);
        assert!(
            elapsed < std::time::Duration::from_millis(2_500),
            "{MATRICES} operators took {elapsed:?}; a compile each would be about 10 s"
        );
    }

    /// Shapes are checked against the uploaded matrix, not trusted.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_call_of_the_wrong_shape() {
        let (rows, cols) = (8, 64);
        let w = weight(rows, cols, 3);
        let cuda = Cuda::new(0).expect("device 0");
        let head = Matvec::new(&cuda, TensorType::Q4_0, &w, rows, cols).expect("upload");
        let mut out = vec![0.0; rows];
        let e = head
            .matvec(&values(cols + QK, 1), &mut out)
            .expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// SCRATCH: where the 50% of the memory roof goes.
    ///
    /// Three kernels over the same weight with the same decomposition, so the
    /// bytes fetched are identical and only the work per byte differs.
    #[test]
    #[ignore = "scratch probe, needs a CUDA device"]
    fn probe_where_the_bandwidth_goes() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};

        const ROWS: usize = 151_936;
        const COLS: usize = 2048;
        let n_blocks = COLS / QK;
        let bytes = ROWS * n_blocks * Q4_0_BYTES;

        let cuda = Cuda::new(0).expect("device 0");
        let stream = cuda.stream().clone();
        let w = weight(ROWS, COLS, 7);
        let xq = vec![0u8; n_blocks * Q8_0_BYTES];
        // Split layout: scales apart from quants, so every quant load is
        // four-byte aligned. 16 nibble bytes per weight block and 32 quants
        // per activation block are both multiples of four, which 18 and 34
        // are not.
        let blocks = ROWS * n_blocks;
        let mut w_scale = vec![0u8; blocks * 2];
        let mut w_quant = vec![0u8; blocks * 16];
        for i in 0..blocks {
            w_scale[i * 2..i * 2 + 2].copy_from_slice(&w[i * 18..i * 18 + 2]);
            w_quant[i * 16..i * 16 + 16].copy_from_slice(&w[i * 18 + 2..i * 18 + 18]);
        }
        let mut x_scale = vec![0u8; n_blocks * 2];
        let mut x_quant = vec![0u8; n_blocks * 32];
        for i in 0..n_blocks {
            x_scale[i * 2..i * 2 + 2].copy_from_slice(&xq[i * 34..i * 34 + 2]);
            x_quant[i * 32..i * 32 + 32].copy_from_slice(&xq[i * 34 + 2..i * 34 + 34]);
        }
        let ws_dev = stream.clone_htod(&w_scale).expect("ws");
        let wq_dev = stream.clone_htod(&w_quant).expect("wq");
        let xs_dev = stream.clone_htod(&x_scale).expect("xs");
        let xqs_dev = stream.clone_htod(&x_quant).expect("xq split");
        let w_dev = stream.clone_htod(&w).expect("upload w");
        let x_dev = stream.clone_htod(&xq).expect("upload x");
        let mut out = stream.alloc_zeros::<f32>(ROWS).expect("out");

        // Same loop, same strides, but only one byte of arithmetic per byte
        // read: this is what the access pattern alone costs.
        let fetch = r#"
extern "C" __global__ void probe_fetch(
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ xq,
    float* __restrict__ out, const int n_blocks)
{
    const unsigned char* wr = w + (size_t)blockIdx.x * (size_t)n_blocks * 18;
    int acc = 0;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const unsigned char* wb = wr + (size_t)b * 18;
        for (int i = 0; i < 18; ++i) { acc += wb[i]; }
    }
    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum((float)acc, red);
    if (threadIdx.x == 0) { out[blockIdx.x] = total; }
}
"#;
        // The same bytes read as four-byte words instead of one at a time.
        // 18 is not a multiple of 4, so a thread takes a whole group of two
        // blocks (36 bytes = 9 words) to stay aligned.
        let vector = r#"
extern "C" __global__ void probe_fetch_vec4(
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ xq,
    float* __restrict__ out, const int n_blocks)
{
    const unsigned int* wr =
        (const unsigned int*)(w + (size_t)blockIdx.x * (size_t)n_blocks * 18);
    const int words = (n_blocks * 18) / 4;
    unsigned int acc = 0;
    for (int i = threadIdx.x; i < words; i += blockDim.x) { acc += wr[i]; }
    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum((float)(acc & 0xff), red);
    if (threadIdx.x == 0) { out[blockIdx.x] = total; }
}
"#;

        let block = block_threads(n_blocks);
        let cfg = LaunchConfig {
            grid_dim: (ROWS as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let nb = n_blocks as i32;
        // `&'static str`: `Cuda::kernel` keys its compile cache on the
        // source's address, which only identifies it for a literal.
        let mut time = |name: &str, src: &'static str, fname: &'static str| {
            let f = cuda.kernel(src, fname).expect("compile");
            let runs = 20;
            // One warm launch, then a timed batch with a single sync.
            for _ in 0..3 {
                let mut l = stream.launch_builder(&f);
                l.arg(&w_dev).arg(&x_dev).arg(&mut out).arg(&nb);
                #[allow(unsafe_code)]
                unsafe {
                    l.launch(cfg).expect("launch");
                }
            }
            stream.synchronize().expect("sync");
            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                let mut l = stream.launch_builder(&f);
                l.arg(&w_dev).arg(&x_dev).arg(&mut out).arg(&nb);
                #[allow(unsafe_code)]
                unsafe {
                    l.launch(cfg).expect("launch");
                }
            }
            stream.synchronize().expect("sync");
            let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(runs);
            let gbs = bytes as f64 / (ms * 1e-3) / 1e9;
            eprintln!(
                "{name:<22} {ms:7.3} ms  {gbs:6.1} GB/s  {:4.0}% of roof",
                gbs / 192.0 * 100.0
            );
        };

        // The same arithmetic with packed integer dot products. Four elements
        // per `__dp4a` instead of one multiply-add each, and the nibbles come
        // out a word at a time rather than a byte at a time.
        //
        // The bias cannot be folded per lane: subtracting `0x08080808` from
        // four packed nibbles borrows across byte boundaries whenever a nibble
        // is under 8. So this accumulates `sum(q*x)` and `sum(x)` separately
        // and applies `sum((q-8)*x) = sum(q*x) - 8*sum(x)` once per block,
        // which is ggml's trick and the reason its activation format carries a
        // precomputed sum.
        let dp4a = r#"
__device__ __forceinline__ unsigned int pack4(const unsigned char* p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8)
         | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}
extern "C" __global__ void probe_dp4a(
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ xq,
    float* __restrict__ out, const int n_blocks)
{
    const unsigned char* wr = w + (size_t)blockIdx.x * (size_t)n_blocks * 18;
    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const unsigned char* wb = wr + (size_t)b * 18;
        const unsigned char* xb = xq + (size_t)b * 34;
        float dw = nerva_f16_to_f32((unsigned short)wb[0] | ((unsigned short)wb[1] << 8));
        float dx = nerva_f16_to_f32((unsigned short)xb[0] | ((unsigned short)xb[1] << 8));
        int qx = 0;
        int sx = 0;
        for (int i = 0; i < 16; i += 4) {
            const unsigned int w4 = pack4(wb + 2 + i);
            const unsigned int xl = pack4(xb + 2 + i);
            const unsigned int xh = pack4(xb + 2 + 16 + i);
            qx = __dp4a((int)(w4 & 0x0f0f0f0fu), (int)xl, qx);
            qx = __dp4a((int)((w4 >> 4) & 0x0f0f0f0fu), (int)xh, qx);
            sx = __dp4a((int)0x01010101, (int)xl, sx);
            sx = __dp4a((int)0x01010101, (int)xh, sx);
        }
        sum += (float)(qx - 8 * sx) * dw * dx;
    }
    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sum, red);
    if (threadIdx.x == 0) { out[blockIdx.x] = total; }
}
"#;

        // probe_fetch plus the activation's 34 bytes per block, read one at a
        // time exactly as the real kernel does, with the arithmetic still
        // trivial. If the cost is the load count rather than the maths, this
        // lands near the real kernel and not near probe_fetch.
        let fetch_wx = r#"
extern "C" __global__ void probe_fetch_wx(
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ xq,
    float* __restrict__ out, const int n_blocks)
{
    const unsigned char* wr = w + (size_t)blockIdx.x * (size_t)n_blocks * 18;
    int acc = 0;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const unsigned char* wb = wr + (size_t)b * 18;
        const unsigned char* xb = xq + (size_t)b * 34;
        for (int i = 0; i < 18; ++i) { acc += wb[i]; }
        for (int i = 0; i < 34; ++i) { acc += xb[i]; }
    }
    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum((float)acc, red);
    if (threadIdx.x == 0) { out[blockIdx.x] = total; }
}
"#;

        // The middle step: split arrays and dp4a, but loaded a word at a
        // time. Kept because the gap between it and the shipped kernel is what
        // says the load width matters on its own, separately from the split.
        let split = r#"
extern "C" __global__ void probe_split(
    const unsigned short* __restrict__ ws, const unsigned int* __restrict__ wq,
    const unsigned short* __restrict__ xs, const unsigned int* __restrict__ xq,
    float* __restrict__ out, const int n_blocks)
{
    const int row = blockIdx.x;
    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const int wb = row * n_blocks + b;
        const float dw = nerva_f16_to_f32(ws[wb]);
        const float dx = nerva_f16_to_f32(xs[b]);
        const unsigned int* w4 = wq + (size_t)wb * 4;   // 16 bytes = 4 words
        const unsigned int* x4 = xq + (size_t)b * 8;    // 32 bytes = 8 words
        int qx = 0;
        int sx = 0;
        for (int j = 0; j < 4; ++j) {
            const unsigned int wj = w4[j];
            const unsigned int xl = x4[j];
            const unsigned int xh = x4[j + 4];
            qx = __dp4a((int)(wj & 0x0f0f0f0fu), (int)xl, qx);
            qx = __dp4a((int)((wj >> 4) & 0x0f0f0f0fu), (int)xh, qx);
            sx = __dp4a((int)0x01010101, (int)xl, sx);
            sx = __dp4a((int)0x01010101, (int)xh, sx);
        }
        sum += (float)(qx - 8 * sx) * dw * dx;
    }
    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sum, red);
    if (threadIdx.x == 0) { out[row] = total; }
}
"#;
        {
            let mut out = stream.alloc_zeros::<f32>(ROWS).expect("split out");
            let f = cuda.kernel(split, "probe_split").expect("compile split");
            let runs = 20;
            macro_rules! go {
                () => {{
                    let mut l = stream.launch_builder(&f);
                    l.arg(&ws_dev)
                        .arg(&wq_dev)
                        .arg(&xs_dev)
                        .arg(&xqs_dev)
                        .arg(&mut out)
                        .arg(&nb);
                    #[allow(unsafe_code)]
                    unsafe {
                        l.launch(cfg).expect("launch");
                    }
                }};
            }
            for _ in 0..3 {
                go!();
            }
            stream.synchronize().expect("sync");
            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                go!();
            }
            stream.synchronize().expect("sync");
            let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(runs);
            let gbs = bytes as f64 / (ms * 1e-3) / 1e9;
            eprintln!(
                "{:<22} {ms:7.3} ms  {gbs:6.1} GB/s  {:4.0}% of roof",
                "probe_split_u32",
                gbs / 192.0 * 100.0
            );
        }

        // What ships: the same arithmetic with 128-bit loads. A weight
        // block's nibbles are 16 bytes and an activation block's quants are
        // 32, and both arrays start on a 256-byte boundary, so the offsets are
        // 16- and 32-byte aligned and `uint4` is legal without any padding.
        // This is a copy of `kernels/matvec.cu` rather than a reference to it,
        // so the probe keeps working when that file changes again; the
        // differential test is what pins the shipped one down.
        let wide = r#"
extern "C" __global__ void probe_uint4(
    const unsigned short* __restrict__ ws, const uint4* __restrict__ wq,
    const unsigned short* __restrict__ xs, const uint4* __restrict__ xq,
    float* __restrict__ out, const int n_blocks)
{
    const int row = blockIdx.x;
    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const int wb = row * n_blocks + b;
        const float dw = nerva_f16_to_f32(ws[wb]);
        const float dx = nerva_f16_to_f32(xs[b]);
        const uint4 w  = wq[wb];
        const uint4 xl = xq[b * 2];
        const uint4 xh = xq[b * 2 + 1];
        int qx = 0;
        int sx = 0;
#define NERVA_LANE(L)                                                        \
        qx = __dp4a((int)(w.L & 0x0f0f0f0fu), (int)xl.L, qx);                \
        qx = __dp4a((int)((w.L >> 4) & 0x0f0f0f0fu), (int)xh.L, qx);         \
        sx = __dp4a((int)0x01010101, (int)xl.L, sx);                         \
        sx = __dp4a((int)0x01010101, (int)xh.L, sx);
        NERVA_LANE(x) NERVA_LANE(y) NERVA_LANE(z) NERVA_LANE(w)
#undef NERVA_LANE
        sum += (float)(qx - 8 * sx) * dw * dx;
    }
    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sum, red);
    if (threadIdx.x == 0) { out[row] = total; }
}
"#;
        {
            let mut out = stream.alloc_zeros::<f32>(ROWS).expect("wide out");
            let f = cuda.kernel(wide, "probe_uint4").expect("compile uint4");
            macro_rules! go {
                () => {{
                    let mut l = stream.launch_builder(&f);
                    l.arg(&ws_dev)
                        .arg(&wq_dev)
                        .arg(&xs_dev)
                        .arg(&xqs_dev)
                        .arg(&mut out)
                        .arg(&nb);
                    #[allow(unsafe_code)]
                    unsafe {
                        l.launch(cfg).expect("launch");
                    }
                }};
            }
            for _ in 0..3 {
                go!();
            }
            stream.synchronize().expect("sync");
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                go!();
            }
            stream.synchronize().expect("sync");
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
            let gbs = bytes as f64 / (ms * 1e-3) / 1e9;
            eprintln!(
                "{:<22} {ms:7.3} ms  {gbs:6.1} GB/s  {:4.0}% of roof",
                "matvec_q4_0 (shipped)",
                gbs / 192.0 * 100.0
            );
        }

        time("probe_fetch (bytes)", fetch, "probe_fetch");
        time("probe_fetch_w+x", fetch_wx, "probe_fetch_wx");
        // What the shipped kernel replaced: the same arithmetic reading GGUF's
        // packed blocks a byte at a time. Kept so the comparison stays
        // reproducible rather than living only in a commit message.
        let packed = r#"
extern "C" __global__ void probe_packed(
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ xq,
    float* __restrict__ out, const int n_blocks)
{
    const unsigned char* wr = w + (size_t)blockIdx.x * (size_t)n_blocks * 18;
    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const unsigned char* wb = wr + (size_t)b * 18;
        const unsigned char* xb = xq + (size_t)b * 34;
        float dw = nerva_f16_to_f32((unsigned short)wb[0] | ((unsigned short)wb[1] << 8));
        float dx = nerva_f16_to_f32((unsigned short)xb[0] | ((unsigned short)xb[1] << 8));
        int acc = 0;
        for (int i = 0; i < 16; ++i) {
            int q = (int)wb[2 + i];
            acc += ((q & 0x0f) - 8) * (int)(signed char)xb[2 + i];
            acc += ((q >> 4) - 8) * (int)(signed char)xb[2 + 16 + i];
        }
        sum += (float)acc * dw * dx;
    }
    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sum, red);
    if (threadIdx.x == 0) { out[blockIdx.x] = total; }
}
"#;
        time("probe_packed (was shipped)", packed, "probe_packed");
        time("probe_dp4a", dp4a, "probe_dp4a");
        time("probe_fetch_vec4", vector, "probe_fetch_vec4");
    }
}

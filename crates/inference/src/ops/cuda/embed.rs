//! One token's embedding, gathered and dequantised out of the `Q4_0`
//! embedding matrix, on the GPU.
//!
//! This is [`layers::embed`](crate::layers::embed): a row offset followed by
//! [`cpu::decode`](crate::ops::cpu::decode). One of these a token, at the very
//! start of the step, and it is the one operation here whose weight the model
//! already holds for another purpose — Qwen3 ties `token_embd.weight` to the
//! LM head, so the same 208 MiB matrix is read by this and by
//! [`matvec::Matvec`](super::matvec::Matvec).
//!
//! That tie is not exploited yet: this type uploads its own copy of the
//! matrix. The two read it in different layouts — the matvec splits the
//! packed blocks into aligned scale and quant arrays, which is what makes it
//! fast, and this one reads GGUF's packed bytes as bytes — so sharing one
//! buffer means deciding which layout both use. The kernel comment says why
//! packed is right here and split is right there; reconciling them is worth
//! doing when the whole model is on the device and 208 MiB of duplicate VRAM
//! is a number to care about.

use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{Cuda, err};
use crate::error::{Error, Result};
use crate::ops::{Q4_0_BYTES, QK};
use crate::weights::TensorType;

/// The kernel's own source. The device-side helpers it calls are prepended
/// by [`Cuda::kernel`]; see `kernels/common.cu`.
const KERNEL: &str = include_str!("kernels/embed.cu");

/// Threads per block. Flat, not from
/// [`block_threads`](crate::ops::cuda::block_threads): there is no reduction
/// here, so nothing bounds the block to a power of two or to `MAX_BLOCK`.
const BLOCK: u32 = 256;

/// Buffers a call writes through. Behind a lock for the reason
/// [`matvec::Matvec`](super::matvec::Matvec) gives: the model is shared as
/// `Arc<dyn Model>` while `step` takes `&self`, so two threads stepping the
/// same model would otherwise drive one stream through one set of buffers.
struct Io {
    /// The decoded row the kernel writes.
    out: CudaSlice<f32>,
}

/// A `Q4_0` embedding matrix held in device memory, with its kernel.
pub struct Embed {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    /// The matrix in GGUF's packed layout, `n_tokens * n_blocks` blocks of
    /// [`Q4_0_BYTES`]. Read-only, so it is not behind the lock.
    rows: CudaSlice<u8>,
    n_tokens: usize,
    hidden: usize,
    n_blocks: usize,
    /// Blocks in the grid: one thread per quantised block of the row.
    grid: u32,
    io: Mutex<Io>,
}

/// Its shape, which is what a caller can act on; the device buffers have
/// nothing readable to show. Written out because `CudaSlice` is not `Debug`.
impl std::fmt::Debug for Embed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Embed")
            .field("n_tokens", &self.n_tokens)
            .field("hidden", &self.hidden)
            .finish_non_exhaustive()
    }
}

impl Embed {
    /// Uploads a `[n_tokens, hidden]` `Q4_0` embedding matrix to `cuda` and
    /// compiles the kernel for it.
    ///
    /// Everything that can fail happens here rather than per token: the
    /// upload, the NVRTC compile and the device allocation.
    ///
    /// Fails if `dtype` is not `Q4_0`, if `hidden` is not a whole number of
    /// blocks, if `rows` is too small for the shape, or if the device rejects
    /// the allocation or the compile.
    pub fn new(
        cuda: &Cuda,
        dtype: TensorType,
        rows: &[u8],
        n_tokens: usize,
        hidden: usize,
    ) -> Result<Self> {
        if dtype != TensorType::Q4_0 {
            return Err(Error::Cuda(format!(
                "the GPU embed needs a Q4_0 matrix, this one is {dtype:?}"
            )));
        }
        if !hidden.is_multiple_of(QK) {
            return Err(Error::Cuda(format!(
                "a row of {hidden} is not a whole number of {QK}-element blocks"
            )));
        }
        if n_tokens == 0 {
            return Err(Error::Cuda("an embedding matrix with no rows".into()));
        }
        let n_blocks = hidden / QK;
        let need = n_tokens * n_blocks * Q4_0_BYTES;
        if rows.len() < need {
            return Err(Error::Cuda(format!(
                "the matrix is {} bytes, a [{n_tokens}, {hidden}] Q4_0 one needs {need}",
                rows.len()
            )));
        }

        let stream = cuda.stream().clone();
        let kernel = cuda.kernel(KERNEL, "embed_q4_0")?;
        let rows = stream.clone_htod(&rows[..need]).map_err(err)?;
        let io = Io {
            out: stream.alloc_zeros::<f32>(hidden).map_err(err)?,
        };
        let grid = u32::try_from(n_blocks.div_ceil(BLOCK as usize)).map_err(|_| {
            Error::Cuda(format!(
                "a row of {hidden} needs more blocks than a grid has"
            ))
        })?;
        Ok(Self {
            stream,
            kernel,
            rows,
            n_tokens,
            hidden,
            n_blocks,
            grid,
            io: Mutex::new(io),
        })
    }

    /// Whether this kernel reads `dtype`.
    ///
    /// Asked before [`new`](Self::new) so an embedding the kernel cannot
    /// unpack leaves that one operator on the host instead of failing the
    /// whole model load, as [`Matvec::supports`](super::matvec::Matvec::supports)
    /// is. `new` still refuses such a matrix, so the check is a courtesy to
    /// callers and not the safety net.
    pub fn supports(dtype: TensorType) -> bool {
        matches!(dtype, TensorType::Q4_0)
    }

    /// Decodes row `token` into `out`, which must be `hidden` long.
    ///
    /// The result is bit-identical to [`cpu::decode`](crate::ops::cpu::decode)
    /// on the same row: both multiply one f16 scale by one integer per
    /// element, with no sum for an order to differ in, and
    /// `nerva_f16_to_f32` decodes the scale the same way `half`'s `f16` does.
    pub fn run(&self, token: u32, out: &mut [f32]) -> Result<()> {
        if out.len() != self.hidden {
            return Err(Error::Cuda(format!(
                "the embedding is {} wide, called with {} floats",
                self.hidden,
                out.len()
            )));
        }
        if token as usize >= self.n_tokens {
            return Err(Error::Cuda(format!(
                "token {token} is past the {} rows of this embedding",
                self.n_tokens
            )));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the embed buffers are poisoned".into()))?;
        let io = &mut *io;

        self.run_dev(token, &mut io.out)?;

        self.stream.memcpy_dtoh(&io.out, out).map_err(err)?;
        // The copy is queued on the stream, so `out` is only filled once the
        // stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }

    /// [`run`](Self::run) writing into a buffer that is already on the device:
    /// no readback, and **no synchronise**.
    ///
    /// This is the entry point a resident step uses, and the one operation
    /// here that never had an upload to remove: `token` is a kernel argument,
    /// so a call was already a launch and a readback. What goes is the
    /// readback and the synchronise.
    ///
    /// `out` must be `hidden` long.
    pub fn run_dev(&self, token: u32, out: &mut CudaSlice<f32>) -> Result<()> {
        if out.len() != self.hidden {
            return Err(Error::Cuda(format!(
                "the embedding is {} wide, called with {} floats",
                self.hidden,
                out.len()
            )));
        }
        if token as usize >= self.n_tokens {
            return Err(Error::Cuda(format!(
                "token {token} is past the {} rows of this embedding",
                self.n_tokens
            )));
        }
        let token = i32::try_from(token)
            .map_err(|_| Error::Cuda(format!("token {token} is past what the kernel takes")))?;
        let n_blocks = i32::try_from(self.n_blocks)
            .map_err(|_| Error::Cuda(format!("a row of {} blocks is too wide", self.n_blocks)))?;
        let cfg = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch.arg(&self.rows).arg(out).arg(&token).arg(&n_blocks);
        // SAFETY: the kernel takes exactly these four parameters, in this
        // order and with these types: `rows` the packed matrix it reads,
        // `out` the `hidden` floats it writes, then the scalars `token` and
        // `n_blocks`. `rows` was uploaded at `n_tokens * n_blocks *
        // Q4_0_BYTES` and `token < n_tokens` was checked above, so the row
        // offset stays inside it; `out` was checked to be `hidden ==
        // n_blocks * QK` long and each thread writes the 32 floats of its own
        // block, guarded by `b < n_blocks`. It uses no `__shared__`, hence
        // the zero.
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

    /// A `[n_tokens, hidden]` `Q4_0` matrix of deterministic bytes.
    ///
    /// The bytes are filled rather than quantised from f32: this test compares
    /// the kernel against `cpu::decode` on the *same* bytes, so they do not
    /// have to be a valid quantisation of anything, and filling them covers
    /// every nibble value and every scale sign instead of whatever a
    /// quantiser happens to produce. It also keeps a second copy of
    /// llama.cpp's `quantize_row_q4_0_ref` out of this crate.
    fn matrix(n_tokens: usize, hidden: usize) -> Vec<u8> {
        let n_blocks = hidden / QK;
        let mut packed = vec![0u8; n_tokens * n_blocks * Q4_0_BYTES];
        for (i, block) in packed
            .as_chunks_mut::<Q4_0_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            // A different scale per block, so a kernel reading the wrong block
            // or the wrong row is caught rather than cancelling out. Taken
            // through `f16` because that is what the two bytes hold.
            let d = 0.05 + 0.01 * (i % 13) as f32;
            let d = if i % 3 == 0 { -d } else { d };
            block[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                // Walks all 256 byte values across a row, so both nibbles of
                // every pair take every value including the zero point.
                *q = (i.wrapping_mul(16).wrapping_add(j)) as u8;
            }
        }
        packed
    }

    /// Needs a GPU, so it is ignored like the other device tests. Run it with
    /// `cargo test -p inference --features cuda -- --ignored`.
    ///
    /// Every row, against `cpu::decode` on the same bytes. Bit-identical is
    /// the bar here, not a tolerance: there is no sum in this operation.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_on_every_row() {
        // Qwen3-4B's hidden size, and enough rows that a row-offset mistake
        // shows up rather than aliasing onto row zero.
        let (n_tokens, hidden) = (7, 2560);
        let packed = matrix(n_tokens, hidden);

        let cuda = Cuda::new(0).expect("device 0");
        let op = Embed::new(&cuda, TensorType::Q4_0, &packed, n_tokens, hidden).expect("upload");

        let row_bytes = hidden / QK * Q4_0_BYTES;
        for token in 0..n_tokens {
            let mut want = vec![0.0; hidden];
            cpu::decode(TensorType::Q4_0, &packed[token * row_bytes..], &mut want);
            let mut got = vec![0.0; hidden];
            op.run(token as u32, &mut got).expect("launch");

            assert!(
                want.iter().any(|v| v.abs() > 0.1),
                "degenerate reference for row {token}"
            );
            assert_eq!(got, want, "row {token}");
        }
    }

    /// A width where the grid needs a second block, and one narrower than a
    /// warp, so the `b < n_blocks` guard is exercised from both sides.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_reference_at_awkward_widths() {
        for (n_tokens, hidden) in [(3usize, 8192usize), (2, 32)] {
            let packed = matrix(n_tokens, hidden);
            let cuda = Cuda::new(0).expect("device 0");
            let op =
                Embed::new(&cuda, TensorType::Q4_0, &packed, n_tokens, hidden).expect("upload");

            let row_bytes = hidden / QK * Q4_0_BYTES;
            let mut want = vec![0.0; hidden];
            cpu::decode(TensorType::Q4_0, &packed[row_bytes..], &mut want);
            let mut got = vec![0.0; hidden];
            op.run(1, &mut got).expect("launch");
            assert_eq!(got, want, "{n_tokens}x{hidden}");
        }
    }

    /// A token past the end of the matrix would read another tensor's memory,
    /// so it is refused rather than clamped.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_token_past_the_matrix() {
        let (n_tokens, hidden) = (4, 64);
        let cuda = Cuda::new(0).expect("device 0");
        let op = Embed::new(
            &cuda,
            TensorType::Q4_0,
            &matrix(n_tokens, hidden),
            n_tokens,
            hidden,
        )
        .expect("upload");
        let mut out = vec![0.0; hidden];
        let e = op.run(4, &mut out).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// And a weight the kernel cannot unpack is refused at construction, so
    /// `supports` and `new` agree.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_dtype_it_cannot_unpack() {
        assert!(Embed::supports(TensorType::Q4_0));
        assert!(!Embed::supports(TensorType::Q8_0));
        let cuda = Cuda::new(0).expect("device 0");
        let e = Embed::new(&cuda, TensorType::Q8_0, &[0; 4096], 4, 64).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }
}

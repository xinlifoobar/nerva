//! Decode-time attention on the GPU: one token's query heads against the
//! cached keys and values.
//!
//! The reference is [`layers::attention`](crate::layers), and the kernel
//! matches it element for element: grouped-query heads, a `1 / sqrt(head_dim)`
//! score scale, and keys and values laid out `[position][kv_head][head_dim]`.
//!
//! Unlike [`Matvec`](super::matvec::Matvec), nothing here is uploaded once at
//! load time. The KV cache grows by one position per token, so this call
//! copies the whole cache over before launching. That is honest about where
//! the module stands rather than where it should end up — the cache belongs in
//! device memory, appended to in place — and it is why the bench's `cuda` arm
//! is dominated by the copy at long contexts. Moving the cache onto the device
//! is a change to the cache, not to this kernel.

use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{Cuda, err};
use crate::error::{Error, Result};
use crate::ops::cuda::block_threads;

/// The kernel's own source. The device-side helpers it calls are prepended
/// by [`Cuda::kernel`]; see `kernels/common.cu`.
const KERNEL: &str = include_str!("kernels/attention.cu");

/// Buffers a call writes through. Behind a lock for the reason
/// [`Matvec`](super::matvec::Matvec)'s are: the model is shared as
/// `Arc<dyn Model>` while `step` takes `&self`, so two threads stepping it
/// would otherwise queue onto one stream through one set of buffers. A lock
/// costs nothing beside a kernel.
struct Io {
    /// The query, every head.
    q: CudaSlice<f32>,
    /// The cached keys, `[position][kv_head][head_dim]`, up to
    /// `max_positions`.
    keys: CudaSlice<f32>,
    /// The cached values, same layout.
    values: CudaSlice<f32>,
    /// One score row per head. Global rather than `__shared__` so that the
    /// context length is the caller's to choose; see the kernel's comment.
    scores: CudaSlice<f32>,
    /// The attention output, every head.
    out: CudaSlice<f32>,
    /// Positions of `keys` and `values` that [`Attention::append`] has
    /// written, so a caller cannot attend over a cache the device does not
    /// hold. Cleared by [`Attention::reset`].
    filled: usize,
}

/// Attention for one shape of head, with its kernel and device buffers.
pub struct Attention {
    stream: std::sync::Arc<CudaStream>,
    kernel: CudaFunction,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    /// Longest cache a call may pass, which is what the device buffers are
    /// sized for.
    max_positions: usize,
    /// Threads per launch, from [`block_threads`].
    block: u32,
    io: Mutex<Io>,
}

/// Its shape, which is what a caller can act on; the device buffers have
/// nothing readable to show. Written out because `CudaSlice` is not `Debug`.
impl std::fmt::Debug for Attention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Attention")
            .field("n_heads", &self.n_heads)
            .field("n_kv_heads", &self.n_kv_heads)
            .field("head_dim", &self.head_dim)
            .field("max_positions", &self.max_positions)
            .field("block", &self.block)
            .finish_non_exhaustive()
    }
}

impl Attention {
    /// Compiles the kernel for this head shape and allocates the buffers a
    /// cache of up to `max_positions` needs.
    ///
    /// Everything that can fail happens here rather than per token: the NVRTC
    /// compile and all five allocations.
    ///
    /// Fails if any of the four counts is zero, if `n_heads` is not a whole
    /// number of `n_kv_heads` groups, if the grid or the score buffer would
    /// not fit in the device's limits, or if the device rejects the
    /// allocation or the compile.
    pub fn new(
        cuda: &Cuda,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_positions: usize,
    ) -> Result<Self> {
        if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || max_positions == 0 {
            return Err(Error::Cuda(format!(
                "attention needs non-zero counts, got {n_heads} heads, {n_kv_heads} kv heads, \
                 head_dim {head_dim}, max_positions {max_positions}"
            )));
        }
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(Error::Cuda(format!(
                "{n_heads} query heads do not divide into {n_kv_heads} kv groups"
            )));
        }
        u32::try_from(n_heads)
            .map_err(|_| Error::Cuda(format!("{n_heads} heads is too many for one grid")))?;

        let kv_stride = n_kv_heads * head_dim;
        let stream = cuda.stream().clone();
        let kernel = cuda.kernel(KERNEL, "attention_decode")?;
        let io = Io {
            q: stream.alloc_zeros::<f32>(n_heads * head_dim).map_err(err)?,
            keys: stream
                .alloc_zeros::<f32>(max_positions * kv_stride)
                .map_err(err)?,
            values: stream
                .alloc_zeros::<f32>(max_positions * kv_stride)
                .map_err(err)?,
            scores: stream
                .alloc_zeros::<f32>(n_heads * max_positions)
                .map_err(err)?,
            out: stream.alloc_zeros::<f32>(n_heads * head_dim).map_err(err)?,
            filled: 0,
        };
        Ok(Self {
            stream,
            kernel,
            n_heads,
            n_kv_heads,
            head_dim,
            max_positions,
            block: block_threads(head_dim),
            io: Mutex::new(io),
        })
    }

    /// Writes one position's keys and values into the device-resident cache,
    /// then attends over positions `0..=pos`.
    ///
    /// This is the form a decode step wants, and the reason the kernel exists.
    /// [`attention`](Self::attention) re-uploads the whole cache on every
    /// call, which at 4096 positions is 16.8 MB over PCIe and about 1.7 ms of
    /// a measured 4.0 ms — so that path loses to the CPU however the kernel is
    /// written. Here only the new position crosses the bus, `n_kv_heads *
    /// head_dim * 4` bytes of it, and everything earlier is already in VRAM.
    ///
    /// `k` and `v` hold exactly one position. `pos` must be at most the number
    /// of positions already written, so a sequence is appended in order; the
    /// equal case overwrites the last position, which is what a retried step
    /// needs. Attending over a position the device was never given would read
    /// whatever an earlier sequence left in the buffer, so a hole is an error
    /// rather than a silent wrong answer. [`reset`](Self::reset) starts a new
    /// sequence.
    pub fn append(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        pos: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let heads = self.n_heads * self.head_dim;
        let kv_stride = self.n_kv_heads * self.head_dim;
        if q.len() != heads || out.len() != heads {
            return Err(Error::Cuda(format!(
                "attention is [{} heads, {} dim], called with q of {} and out of {}",
                self.n_heads,
                self.head_dim,
                q.len(),
                out.len()
            )));
        }
        if k.len() != kv_stride || v.len() != kv_stride {
            return Err(Error::Cuda(format!(
                "one position is {kv_stride} floats, got {} keys and {} values",
                k.len(),
                v.len()
            )));
        }
        if pos >= self.max_positions {
            return Err(Error::Cuda(format!(
                "position {pos} is outside 0..{}",
                self.max_positions
            )));
        }

        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the attention buffers are poisoned".into()))?;
        let io = &mut *io;
        if pos > io.filled {
            return Err(Error::Cuda(format!(
                "position {pos} would leave a hole: the device holds {}",
                io.filled
            )));
        }

        let at = pos * kv_stride;
        self.stream
            .memcpy_htod(k, &mut io.keys.slice_mut(at..at + kv_stride))
            .map_err(err)?;
        self.stream
            .memcpy_htod(v, &mut io.values.slice_mut(at..at + kv_stride))
            .map_err(err)?;
        io.filled = pos + 1;
        self.stream.memcpy_htod(q, &mut io.q).map_err(err)?;
        self.launch(io, pos + 1, out)
    }

    /// Forgets what the device holds, so the next [`append`](Self::append)
    /// starts a new sequence at position 0.
    ///
    /// The buffers are not zeroed: nothing reads past what `append` has
    /// written since the reset.
    pub fn reset(&self) -> Result<()> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the attention buffers are poisoned".into()))?;
        io.filled = 0;
        Ok(())
    }

    /// Uploads the whole cache and attends over it.
    ///
    /// Kept beside [`append`](Self::append) because it is what a test or a
    /// benchmark wants — it takes the cache as an argument, so it can be
    /// pointed at any contents without a sequence of calls first. A decode
    /// step should use `append`: this one pays for the whole cache on every
    /// call.
    ///
    /// Attention of `q` over the first `n_positions` of `keys` and `values`,
    /// into `out`.
    ///
    /// `q` and `out` hold `n_heads * head_dim` floats; `keys` and `values`
    /// hold at least `n_positions * n_kv_heads * head_dim`, laid out
    /// `[position][kv_head][head_dim]`.
    ///
    /// The result is not bit-identical to
    /// [`layers::attention`](crate::layers): each score's dot product is
    /// summed by one thread in index order while the CPU's `dot` sums it in
    /// SIMD lanes, the softmax denominator is folded pairwise across the block
    /// rather than left to right, and NVRTC contracts the multiply-adds. The
    /// weighted sum of phase 2 runs left to right in both.
    pub fn attention(
        &self,
        q: &[f32],
        keys: &[f32],
        values: &[f32],
        n_positions: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let heads = self.n_heads * self.head_dim;
        let kv_stride = self.n_kv_heads * self.head_dim;
        let need = n_positions * kv_stride;
        if q.len() != heads || out.len() != heads {
            return Err(Error::Cuda(format!(
                "attention is [{} heads, {} dim], called with q of {} and out of {}",
                self.n_heads,
                self.head_dim,
                q.len(),
                out.len()
            )));
        }
        if n_positions == 0 || n_positions > self.max_positions {
            return Err(Error::Cuda(format!(
                "{n_positions} positions is outside 1..={}",
                self.max_positions
            )));
        }
        if keys.len() < need || values.len() < need {
            return Err(Error::Cuda(format!(
                "{n_positions} positions need {need} floats of cache, got {} keys and {} values",
                keys.len(),
                values.len()
            )));
        }

        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the attention buffers are poisoned".into()))?;
        let io = &mut *io;

        self.stream.memcpy_htod(q, &mut io.q).map_err(err)?;
        // Only the live part of the cache is copied; the tail of the buffer
        // keeps whatever a shorter earlier call left there, and the kernel
        // never reads past `n_positions`.
        self.stream
            .memcpy_htod(&keys[..need], &mut io.keys.slice_mut(..need))
            .map_err(err)?;
        self.stream
            .memcpy_htod(&values[..need], &mut io.values.slice_mut(..need))
            .map_err(err)?;

        self.launch(io, n_positions, out)
    }

    /// Launches over the first `n_positions` of whatever `io` already holds,
    /// and reads the result back.
    ///
    /// Shared by [`attention`](Self::attention), which uploads the whole cache
    /// first, and [`append`](Self::append), which uploads one position. The
    /// kernel cannot tell the difference, which is the point: residency is a
    /// question of who wrote the buffers, not of what the kernel does.
    fn launch(&self, io: &mut Io, n_positions: usize, out: &mut [f32]) -> Result<()> {
        let Io {
            q,
            keys,
            values,
            scores,
            out: out_dev,
            ..
        } = io;
        self.dispatch(q, keys, values, scores, out_dev, n_positions)?;
        self.stream.memcpy_dtoh(out_dev, out).map_err(err)?;
        // The copy is queued on the stream, so `out` is only filled once the
        // stream has drained.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }

    /// [`append`](Self::append) for a query that is already on the device,
    /// writing an output that is too: no readback, and **no synchronise**.
    ///
    /// This is the entry point a resident step uses. `q` is handed to the
    /// kernel directly rather than copied into the buffer `append` uploads
    /// into — on the device there is nothing to copy it for. `k` and `v` are
    /// copied device to device into the cache, which is not overhead but the
    /// operation itself: appending a position *is* writing it into the cache.
    ///
    /// `q` and `out` hold `n_heads * head_dim` floats; `k` and `v` hold one
    /// position, `n_kv_heads * head_dim` floats. `pos` must be at most the
    /// number of positions already written, as in `append`.
    pub fn append_dev(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        pos: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let heads = self.n_heads * self.head_dim;
        let kv_stride = self.n_kv_heads * self.head_dim;
        if q.len() != heads || out.len() != heads {
            return Err(Error::Cuda(format!(
                "attention is [{} heads, {} dim], called with q of {} and out of {}",
                self.n_heads,
                self.head_dim,
                q.len(),
                out.len()
            )));
        }
        if k.len() != kv_stride || v.len() != kv_stride {
            return Err(Error::Cuda(format!(
                "one position is {kv_stride} floats, got {} keys and {} values",
                k.len(),
                v.len()
            )));
        }
        if pos >= self.max_positions {
            return Err(Error::Cuda(format!(
                "position {pos} is outside 0..{}",
                self.max_positions
            )));
        }

        let mut io = self
            .io
            .lock()
            .map_err(|_| Error::Cuda("the attention buffers are poisoned".into()))?;
        let io = &mut *io;
        if pos > io.filled {
            return Err(Error::Cuda(format!(
                "position {pos} would leave a hole: the device holds {}",
                io.filled
            )));
        }

        let at = pos * kv_stride;
        self.stream
            .memcpy_dtod(k, &mut io.keys.slice_mut(at..at + kv_stride))
            .map_err(err)?;
        self.stream
            .memcpy_dtod(v, &mut io.values.slice_mut(at..at + kv_stride))
            .map_err(err)?;
        io.filled = pos + 1;

        let Io {
            keys,
            values,
            scores,
            ..
        } = io;
        self.dispatch(q, keys, values, scores, out, pos + 1)
    }

    /// Queues the kernel over the first `n_positions` of `keys` and `values`.
    ///
    /// Takes every buffer as an argument rather than reading them off `Io`,
    /// so that the resident path can pass its own `q` and `out` while the
    /// host path passes `Io`'s. The kernel cannot tell the difference, which
    /// is the point: residency is a question of who owns the buffers, not of
    /// what the kernel does.
    fn dispatch(
        &self,
        q: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        scores: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_positions: usize,
    ) -> Result<()> {
        let n_kv_heads = i32::try_from(self.n_kv_heads)
            .map_err(|_| Error::Cuda(format!("{} kv heads is too many", self.n_kv_heads)))?;
        let head_dim = i32::try_from(self.head_dim)
            .map_err(|_| Error::Cuda(format!("a head_dim of {} is too large", self.head_dim)))?;
        let positions = i32::try_from(n_positions)
            .map_err(|_| Error::Cuda(format!("{n_positions} positions is too many")))?;
        let cfg = LaunchConfig {
            // One block per query head; `new` checked the count fits.
            grid_dim: (self.n_heads as u32, 1, 1),
            block_dim: (self.block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(q)
            .arg(keys)
            .arg(values)
            .arg(scores)
            .arg(out)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&positions);
        // SAFETY: the kernel takes exactly these eight parameters, in this
        // order and with these types. `q` and `out` hold `n_heads * head_dim`
        // floats, which is the range the kernel indexes with
        // `blockIdx.x * head_dim + d`; `keys` and `values` hold
        // `max_positions * n_kv_heads * head_dim` and are read at
        // `t * n_kv_heads * head_dim + kv_head * head_dim + i` for
        // `t < n_positions <= max_positions`; `scores` holds
        // `n_heads * max_positions` and is written at
        // `blockIdx.x * n_positions + t` over the same range of `t`. The grid
        // is `n_heads`, so `gridDim.x / n_kv_heads` is the group size `new`
        // checked divides evenly, and `block_threads` gives a power of two no
        // larger than the size the kernel's reduction buffer is declared at.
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

    /// `layers::attention` on the same inputs, which is what the kernel has to
    /// reproduce.
    fn reference(
        q: &[f32],
        keys: &[f32],
        values: &[f32],
        n_kv_heads: usize,
        head_dim: usize,
        n_positions: usize,
    ) -> Vec<f32> {
        let n_heads = q.len() / head_dim;
        let mut scores = vec![0.0; n_heads * n_positions];
        let mut out = vec![0.0; q.len()];
        layers::attention(
            q,
            keys,
            values,
            n_kv_heads,
            head_dim,
            n_positions,
            &mut scores,
            &mut out,
        );
        out
    }

    /// Fails if the kernel and the reference disagree by more than f32
    /// reordering explains, or if the reference is degenerate — an all-zero
    /// output would let a kernel that read nothing pass.
    ///
    /// The bound scales with the reduction length. Summing the same products
    /// in two orders diverges roughly as `sqrt(n)`, and the matvec work
    /// measured a worst relative disagreement of 5.6e-5 at length 2048 against
    /// a flat `1e-5` allowance. Attention reduces `head_dim` for a score and
    /// `n_positions` for an output element, so the longer of the two sets the
    /// bound. It is still four orders tighter than any wrong indexing lands.
    fn check(got: &[f32], want: &[f32], n: usize) {
        assert!(
            want.iter().any(|v| v.abs() > 1e-3),
            "reference output is degenerate, so agreement would prove nothing"
        );
        let scale = 1e-5 * (n as f32).sqrt();
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let tol = scale * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "disagreement at {i}: {g} vs {w} (tolerance {tol:.2e})"
            );
        }
    }

    /// The kernel against [`layers::attention`] at one head shape and one
    /// cache length.
    fn agrees(n_heads: usize, n_kv_heads: usize, head_dim: usize, n_positions: usize) {
        let kv = n_positions * n_kv_heads * head_dim;
        let q = values(n_heads * head_dim, 17);
        let keys = values(kv, 23);
        let vals = values(kv, 29);
        let want = reference(&q, &keys, &vals, n_kv_heads, head_dim, n_positions);

        let cuda = Cuda::new(0).expect("device 0");
        let gpu = Attention::new(&cuda, n_heads, n_kv_heads, head_dim, n_positions).expect("setup");
        let mut got = vec![0.0; n_heads * head_dim];
        gpu.attention(&q, &keys, &vals, n_positions, &mut got)
            .expect("launch");

        check(&got, &want, head_dim.max(n_positions));
    }

    /// Multi-head attention: one kv head per query head, so `kv_off` is just
    /// the head's own offset and a grouping bug cannot hide.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_attention_without_grouping() {
        agrees(8, 8, 128, 512);
    }

    /// Grouped-query attention at Qwen3-30B-A3B's shape: eight query heads
    /// share each kv head, which is where `(h / group) * head_dim` earns its
    /// test.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_attention_with_grouped_queries() {
        agrees(32, 4, 128, 2048);
    }

    /// Cache lengths either side of the 128-thread block, including 1000,
    /// which is neither a multiple of it nor a power of two: the last round of
    /// phase 1 leaves most threads with no position, and those threads must
    /// still reach both folds with a neutral value.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn matches_the_cpu_attention_at_any_cache_length() {
        for n_positions in [1, 7, 128, 129, 1000] {
            agrees(4, 2, 64, n_positions);
        }
    }

    /// Appending a sequence one position at a time gives the same answer as
    /// uploading the whole cache at the end.
    ///
    /// This is the property residency rests on: the kernel cannot tell who
    /// wrote the buffers, so a decode loop that appends must agree with a test
    /// that uploads. It also catches the obvious bug, an offset that writes
    /// every position on top of position 0.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn appending_a_sequence_matches_uploading_it_whole() {
        const H: usize = 8;
        const KV: usize = 2;
        const HD: usize = 64;
        const N: usize = 200;

        let cuda = Cuda::new(0).expect("device 0");
        let gpu = Attention::new(&cuda, H, KV, HD, N).expect("setup");
        let keys = values(N * KV * HD, 11);
        let vals = values(N * KV * HD, 12);
        let q = values(H * HD, 13);

        // Appended one position at a time, as a decode loop would.
        let mut appended = vec![0.0; H * HD];
        gpu.reset().expect("reset");
        for pos in 0..N {
            let at = pos * KV * HD;
            gpu.append(
                &q,
                &keys[at..at + KV * HD],
                &vals[at..at + KV * HD],
                pos,
                &mut appended,
            )
            .expect("append");
        }

        // The same cache, uploaded in one go.
        let mut whole = vec![0.0; H * HD];
        gpu.attention(&q, &keys, &vals, N, &mut whole)
            .expect("attention");

        assert!(
            whole.iter().any(|v| v.abs() > 1e-3),
            "a degenerate reference would prove nothing"
        );
        for (i, (&a, &w)) in appended.iter().zip(&whole).enumerate() {
            // Identical inputs through an identical kernel: these should agree
            // bit for bit, not merely closely.
            assert_eq!(a, w, "element {i} differs between append and upload");
        }
    }

    /// A position the device was never given is an error, not whatever an
    /// earlier sequence left in the buffer.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_an_append_that_would_leave_a_hole() {
        let cuda = Cuda::new(0).expect("device 0");
        let gpu = Attention::new(&cuda, 4, 2, 64, 16).expect("setup");
        let one = values(2 * 64, 1);
        let q = values(4 * 64, 2);
        let mut out = vec![0.0; 4 * 64];

        gpu.reset().expect("reset");
        // Nothing is on the device, so position 3 would skip 0, 1 and 2.
        let e = gpu
            .append(&q, &one, &one, 3, &mut out)
            .expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");

        // In order is fine, and re-writing the last position is too: a retried
        // step does exactly that.
        gpu.append(&q, &one, &one, 0, &mut out).expect("first");
        gpu.append(&q, &one, &one, 1, &mut out).expect("second");
        gpu.append(&q, &one, &one, 1, &mut out).expect("retry");

        // Past the allocation is an error whatever the fill level.
        let e = gpu
            .append(&q, &one, &one, 16, &mut out)
            .expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// Shapes are checked against what was compiled and allocated, not
    /// trusted.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_a_call_of_the_wrong_shape() {
        let cuda = Cuda::new(0).expect("device 0");
        let gpu = Attention::new(&cuda, 4, 2, 64, 16).expect("setup");
        let keys = values(16 * 2 * 64, 1);
        let mut out = vec![0.0; 4 * 64];

        // A query that is not `n_heads * head_dim` long.
        let e = gpu
            .attention(&values(4 * 32, 2), &keys, &keys, 16, &mut out)
            .expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");

        // More positions than the buffers were sized for.
        let e = gpu
            .attention(&values(4 * 64, 2), &keys, &keys, 17, &mut out)
            .expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");

        // A cache shorter than the position count claims.
        let e = gpu
            .attention(&values(4 * 64, 2), &keys[..64], &keys, 16, &mut out)
            .expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// The head counts have to group evenly, and say so rather than dividing
    /// by a group size of zero in the kernel.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn refuses_head_counts_that_do_not_group() {
        let cuda = Cuda::new(0).expect("device 0");
        let e = Attention::new(&cuda, 6, 4, 64, 16).expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }
}

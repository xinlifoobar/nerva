//! Building blocks that model architectures share: attention over the cache
//! and the SwiGLU feed-forward. Each architecture owns its layer loop and
//! calls these. Reading the weights they run on is [`crate::load`].

use rayon::prelude::*;

use crate::cache::Cache;
use crate::error::{Error, Result};
use crate::load::{Matrix, blk, matrix, vector};
use crate::ops::buffer::Buffer;
use crate::ops::cpu;
use crate::ops::placement::{Device, Placement};
use crate::weights::ModelSource;

/// `out = m · x`, checking the shapes in debug builds.
pub(crate) fn matvec(m: &Matrix, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(m.shape(), [out.len(), x.len()]);
    cpu::matvec(m.dtype(), m.bytes(), x, out);
}

/// A group of matrices that share one input: the q/k/v projections, the
/// gate/up pair, or a single matrix on its own.
///
/// **The unit is the group, not the matrix**, because that is the unit both
/// backends are already written as. `cpu::matvecs` quantises `x` once and
/// forks the rayon pool once for the rows of every matrix in the group; the
/// device path quantises once with [`Quantize`] and then launches one
/// `matvec_q4_0` per matrix. Splitting the group into one operator per matrix
/// would cost the host two pool forks per attention block, which `ops::cpu`
/// says is a large share of the work at decode shapes, and folding the
/// quantise into each matrix instead would cost the device about 108 extra
/// launches a token — 1.35 ms at the measured per-launch floor.
pub(crate) struct Projection {
    /// In call order; every one has the same number of columns.
    weights: Vec<Matrix>,
    /// Set by [`Projection::place`]; [`Placement::Host`] until then.
    ///
    /// With no backend compiled in it is written and never read, which is the
    /// truth rather than an oversight: the field exists so that `Projection`
    /// is one type in both builds.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    run: Placement<DeviceProjection>,
}

/// What a projection becomes on a CUDA device: the shared activation
/// quantiser, somewhere to put its output, and one mat-vec per matrix.
#[cfg(feature = "cuda")]
pub(crate) struct DeviceProjection {
    quantize: crate::ops::cuda::quantize::Quantize,
    /// The quantised activation, written by every call and read by every
    /// mat-vec of the same call.
    ///
    /// Behind a `Mutex` for the same reason every operator in `ops::cuda`
    /// holds its staging that way: `step` takes `&self`, and the alternative
    /// is to put per-width quantisation buffers in `Scratch`, which would put
    /// a detail of one backend's mat-vec into every architecture's buffers.
    /// Uncontended, and a step takes 145 of these locks against 652 launches.
    staging: std::sync::Mutex<Quantised>,
    matvecs: Vec<crate::ops::cuda::matvec::Matvec>,
}

/// The two halves of a `Q8_0` activation, as the mat-vec kernel reads them.
#[cfg(feature = "cuda")]
struct Quantised {
    scale: cudarc::driver::CudaSlice<u16>,
    quant: cudarc::driver::CudaSlice<u32>,
}

/// Not constructible without a backend; see [`Placement`]'s own `Nowhere`.
#[cfg(not(feature = "cuda"))]
pub(crate) type DeviceProjection = std::convert::Infallible;

impl std::fmt::Debug for Projection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Projection")
            .field("matrices", &self.weights.len())
            .finish_non_exhaustive()
    }
}

impl Projection {
    /// A group that runs on the host. Panics in debug builds if the matrices
    /// do not share a column count, which no caller can satisfy later.
    pub(crate) fn new(weights: Vec<Matrix>) -> Self {
        debug_assert!(
            weights
                .windows(2)
                .all(|w| w[0].shape()[1] == w[1].shape()[1]),
            "a projection's matrices share one input"
        );
        Self {
            weights,
            run: Placement::Host,
        }
    }

    /// One matrix on its own: the output projection, `ffn_down`, the LM head.
    pub(crate) fn one(weight: Matrix) -> Self {
        Self::new(vec![weight])
    }

    /// Uploads every matrix and compiles the kernels, so that later calls run
    /// on `device`.
    ///
    /// All or nothing per group: a group with one weight the device cannot
    /// unpack stays on the host whole, because its matrices share a quantised
    /// activation and splitting it would mean quantising twice.
    #[cfg(feature = "cuda")]
    pub(crate) fn place(&mut self, device: &Device) -> Result<()> {
        let weights = &self.weights;
        self.run.place(device, |cuda| {
            let cols = match weights.first() {
                Some(w) => w.shape()[1],
                None => return Ok(None),
            };
            if !weights
                .iter()
                .all(|w| crate::ops::cuda::matvec::Matvec::supports(w.dtype()))
            {
                return Ok(None);
            }
            let quantize = crate::ops::cuda::quantize::Quantize::new(cuda, cols)?;
            let stream = cuda.stream();
            let n_blocks = cols / crate::ops::QK;
            let staging = Quantised {
                scale: stream
                    .alloc_zeros::<u16>(n_blocks)
                    .map_err(crate::ops::cuda::err)?,
                quant: stream
                    .alloc_zeros::<u32>(n_blocks * crate::ops::QK / 4)
                    .map_err(crate::ops::cuda::err)?,
            };
            let matvecs = weights
                .iter()
                .map(|w| {
                    let [rows, cols] = *w.shape() else {
                        unreachable!("a Matrix is two-dimensional by construction")
                    };
                    crate::ops::cuda::matvec::Matvec::new(cuda, w.dtype(), w.bytes(), rows, cols)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(DeviceProjection {
                quantize,
                staging: std::sync::Mutex::new(staging),
                matvecs,
            }))
        })
    }

    /// Without the feature there is no device to place anything on, so this
    /// records the request and changes nothing.
    #[cfg(not(feature = "cuda"))]
    pub(crate) fn place(&mut self, _device: &Device) -> Result<()> {
        Ok(())
    }

    /// Whether this group runs on a device.
    pub(crate) fn is_placed(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.run.on_device().is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// `outs[i] = weights[i] · x`, wherever this group was placed.
    ///
    /// `outs` is as long as the group; a mismatch is a bug in the caller, so
    /// it is an error rather than a silent partial run.
    pub(crate) fn run(&self, x: &Buffer<f32>, outs: &mut [&mut Buffer<f32>]) -> Result<()> {
        if outs.len() != self.weights.len() {
            return Err(Error::Cuda(format!(
                "a projection of {} matrices called with {} outputs",
                self.weights.len(),
                outs.len()
            )));
        }
        match &self.run {
            Placement::Host => {
                let x = x.host()?;
                // A `Vec` because the group's size is a run-time value, and
                // `cpu::matvecs` builds a `Vec` of tasks from it anyway.
                let mut mats = Vec::with_capacity(outs.len());
                for (m, out) in self.weights.iter().zip(outs.iter_mut()) {
                    let out = out.host_mut()?;
                    debug_assert_eq!(m.shape(), [out.len(), x.len()]);
                    mats.push((m.dtype(), m.bytes(), out));
                }
                cpu::matvecs(x, &mut mats);
                Ok(())
            }
            // The operator is on the device but the activations are not:
            // the LM-head-only placement that the MoE and LFM3 architectures
            // use, where the rest of the step runs on the host. Each matrix
            // uploads `x`, launches and reads back through `Matvec`'s own host
            // entry point — the behaviour this crate had before a step could
            // keep its activations in VRAM, kept because it is still a real
            // speedup for an architecture whose other operators have no
            // kernel.
            #[cfg(feature = "cuda")]
            Placement::Cuda(p) if matches!(x, Buffer::Host(_)) => {
                let x = x.host()?;
                for (m, out) in p.matvecs.iter().zip(outs.iter_mut()) {
                    m.matvec(x, out.host_mut()?)?;
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Placement::Cuda(p) => {
                let mut staging = p
                    .staging
                    .lock()
                    .map_err(|_| Error::Cuda("a projection's staging is poisoned".into()))?;
                let Quantised { scale, quant } = &mut *staging;
                p.quantize.run_dev(x.cuda()?, scale, quant)?;
                for (m, out) in p.matvecs.iter().zip(outs.iter_mut()) {
                    m.matvec_dev(scale, quant, out.cuda_mut()?)?;
                }
                Ok(())
            }
            #[cfg(not(feature = "cuda"))]
            Placement::Nowhere(never, _) => match *never {},
        }
    }
}

/// RMS normalisation with its weight: `out = x / rms(x) * weight`.
///
/// Out of place, because every call site keeps `x` for the residual.
#[derive(Debug)]
pub(crate) struct Norm {
    weight: Vec<f32>,
    eps: f32,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    run: Placement<DeviceNorm>,
}

#[cfg(feature = "cuda")]
type DeviceNorm = crate::ops::cuda::rms_norm::RmsNorm;
#[cfg(not(feature = "cuda"))]
type DeviceNorm = std::convert::Infallible;

impl Norm {
    /// A norm that runs on the host.
    pub(crate) fn new(weight: Vec<f32>, eps: f32) -> Self {
        Self {
            weight,
            eps,
            run: Placement::Host,
        }
    }

    /// Uploads the weight and compiles the kernel.
    #[cfg(feature = "cuda")]
    pub(crate) fn place(&mut self, device: &Device) -> Result<()> {
        let (weight, eps) = (&self.weight, self.eps);
        self.run
            .place(device, |cuda| DeviceNorm::new(cuda, weight, eps).map(Some))
    }

    /// Without the feature there is no device to place anything on.
    #[cfg(not(feature = "cuda"))]
    pub(crate) fn place(&mut self, _device: &Device) -> Result<()> {
        Ok(())
    }

    /// Whether this norm runs on a device.
    pub(crate) fn is_placed(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.run.on_device().is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// `out = normed(x) * weight`, wherever this norm was placed.
    pub(crate) fn run(&self, x: &Buffer<f32>, out: &mut Buffer<f32>) -> Result<()> {
        match &self.run {
            Placement::Host => {
                cpu::rms_norm(x.host()?, &self.weight, self.eps, out.host_mut()?);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Placement::Cuda(k) => k.run_dev(x.cuda()?, out.cuda_mut()?),
            #[cfg(not(feature = "cuda"))]
            Placement::Nowhere(never, _) => match *never {},
        }
    }
}

/// An elementwise operation over two buffers of equal length, in place in the
/// first: the residual `add` and the SwiGLU `gate`.
///
/// One type with two constructors rather than two types, mirroring
/// `ops::cuda::elementwise`, which is one kernel source with two entry points:
/// the pair differ only in the expression each thread evaluates.
#[derive(Debug)]
pub(crate) struct Pointwise {
    kind: Kind,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    n: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    run: Placement<DevicePointwise>,
}

/// Which expression a [`Pointwise`] evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `a += b`.
    Add,
    /// `a = silu(a) * b`.
    Swiglu,
}

#[cfg(feature = "cuda")]
type DevicePointwise = crate::ops::cuda::elementwise::Elementwise;
#[cfg(not(feature = "cuda"))]
type DevicePointwise = std::convert::Infallible;

impl Pointwise {
    /// `a += b` over `n` elements.
    pub(crate) fn add(n: usize) -> Self {
        Self::new(Kind::Add, n)
    }

    /// `a = silu(a) * b` over `n` elements.
    pub(crate) fn swiglu(n: usize) -> Self {
        Self::new(Kind::Swiglu, n)
    }

    fn new(kind: Kind, n: usize) -> Self {
        Self {
            kind,
            n,
            run: Placement::Host,
        }
    }

    /// Compiles the kernel for this operation at this length.
    #[cfg(feature = "cuda")]
    pub(crate) fn place(&mut self, device: &Device) -> Result<()> {
        let (kind, n) = (self.kind, self.n);
        self.run.place(device, |cuda| {
            match kind {
                Kind::Add => DevicePointwise::add(cuda, n),
                Kind::Swiglu => DevicePointwise::swiglu(cuda, n),
            }
            .map(Some)
        })
    }

    /// Without the feature there is no device to place anything on.
    #[cfg(not(feature = "cuda"))]
    pub(crate) fn place(&mut self, _device: &Device) -> Result<()> {
        Ok(())
    }

    /// Whether this operation runs on a device.
    pub(crate) fn is_placed(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.run.on_device().is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// Applies the operation to `a` and `b`, in place in `a`.
    pub(crate) fn run(&self, a: &mut Buffer<f32>, b: &Buffer<f32>) -> Result<()> {
        match &self.run {
            Placement::Host => {
                let b = b.host()?;
                let a = a.host_mut()?;
                match self.kind {
                    Kind::Add => add(a, b),
                    Kind::Swiglu => swiglu(a, b),
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Placement::Cuda(k) => {
                // Borrowed one at a time: the kernel reads `b` while it writes
                // `a`, and they are different buffers.
                let b = b.cuda()?;
                k.run_dev(a.cuda_mut()?, b)
            }
            #[cfg(not(feature = "cuda"))]
            Placement::Nowhere(never, _) => match *never {},
        }
    }
}

/// The token embedding: row `token` of a quantised `[vocab, hidden]` matrix,
/// dequantised into the residual stream.
pub(crate) struct Embedding {
    weight: Matrix,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    run: Placement<DeviceEmbedding>,
}

#[cfg(feature = "cuda")]
type DeviceEmbedding = crate::ops::cuda::embed::Embed;
#[cfg(not(feature = "cuda"))]
type DeviceEmbedding = std::convert::Infallible;

impl std::fmt::Debug for Embedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Embedding")
            .field("shape", &self.weight.shape())
            .finish_non_exhaustive()
    }
}

impl Embedding {
    /// An embedding that runs on the host.
    pub(crate) fn new(weight: Matrix) -> Self {
        Self {
            weight,
            run: Placement::Host,
        }
    }

    /// Uploads the matrix and compiles the kernel.
    ///
    /// This is the largest upload a dense model does — 208 MiB for Qwen3-4B —
    /// and Qwen3 ties the embedding to the LM head, so the same bytes are
    /// uploaded again by the head's [`Projection`]. Sharing them is worth
    /// doing and is not done here; the kernels read different layouts.
    #[cfg(feature = "cuda")]
    pub(crate) fn place(&mut self, device: &Device) -> Result<()> {
        let [rows, cols] = *self.weight.shape() else {
            unreachable!("a Matrix is two-dimensional by construction")
        };
        let (dtype, bytes) = (self.weight.dtype(), self.weight.bytes());
        self.run.place(device, |cuda| {
            if !DeviceEmbedding::supports(dtype) {
                return Ok(None);
            }
            DeviceEmbedding::new(cuda, dtype, bytes, rows, cols).map(Some)
        })
    }

    /// Without the feature there is no device to place anything on.
    #[cfg(not(feature = "cuda"))]
    pub(crate) fn place(&mut self, _device: &Device) -> Result<()> {
        Ok(())
    }

    /// Whether this embedding runs on a device.
    pub(crate) fn is_placed(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.run.on_device().is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// Writes `token`'s embedding into `out`.
    pub(crate) fn run(&self, token: u32, out: &mut Buffer<f32>) -> Result<()> {
        match &self.run {
            Placement::Host => {
                embed(&self.weight, token, out.host_mut()?);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Placement::Cuda(k) => k.run_dev(token, out.cuda_mut()?),
            #[cfg(not(feature = "cuda"))]
            Placement::Nowhere(never, _) => match *never {},
        }
    }
}

/// Per-head RMS norm and RoPE over a Q or K projection.
#[derive(Debug)]
pub(crate) struct Rope {
    norm: Vec<f32>,
    eps: f32,
    theta: f32,
    head_dim: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    n_heads: usize,
    /// Divides the angle of each pair, for the partial RoPE some
    /// architectures use; `None` rotates every pair.
    factors: Option<Vec<f32>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    run: Placement<DeviceRope>,
}

#[cfg(feature = "cuda")]
type DeviceRope = crate::ops::cuda::qk_norm_rope::QkNormRope;
#[cfg(not(feature = "cuda"))]
type DeviceRope = std::convert::Infallible;

impl Rope {
    /// A norm-and-rotate that runs on the host.
    pub(crate) fn new(
        norm: Vec<f32>,
        eps: f32,
        theta: f32,
        n_heads: usize,
        head_dim: usize,
        factors: Option<Vec<f32>>,
    ) -> Self {
        Self {
            norm,
            eps,
            theta,
            head_dim,
            n_heads,
            factors,
            run: Placement::Host,
        }
    }

    /// Compiles the kernel for this projection's geometry.
    ///
    /// A projection with frequency factors stays on the host: the kernel
    /// rotates every pair at the base frequency, which is what the Qwen3
    /// models do, and a partial RoPE is a different kernel rather than a
    /// parameter of this one.
    #[cfg(feature = "cuda")]
    pub(crate) fn place(&mut self, device: &Device) -> Result<()> {
        let (norm, eps, theta) = (&self.norm, self.eps, self.theta);
        let (n_heads, head_dim) = (self.n_heads, self.head_dim);
        let partial = self.factors.is_some();
        self.run.place(device, |cuda| {
            if partial {
                return Ok(None);
            }
            DeviceRope::new(cuda, n_heads, head_dim, norm, eps, theta).map(Some)
        })
    }

    /// Without the feature there is no device to place anything on.
    #[cfg(not(feature = "cuda"))]
    pub(crate) fn place(&mut self, _device: &Device) -> Result<()> {
        Ok(())
    }

    /// Whether this projection's norm and rotation run on a device.
    pub(crate) fn is_placed(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.run.on_device().is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// Normalises and rotates every head of `heads`, in place, at `pos`.
    pub(crate) fn run(&self, heads: &mut Buffer<f32>, pos: usize) -> Result<()> {
        match &self.run {
            Placement::Host => {
                qk_norm_rope(
                    heads.host_mut()?,
                    self.head_dim,
                    &self.norm,
                    self.eps,
                    pos,
                    self.theta,
                    self.factors.as_deref(),
                );
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Placement::Cuda(k) => k.run_dev(heads.cuda_mut()?, pos),
            #[cfg(not(feature = "cuda"))]
            Placement::Nowhere(never, _) => match *never {},
        }
    }
}

/// Attention over the cached positions, and the cache itself.
///
/// The two backends keep the cache in different places and that is the point:
/// on the host it is the model's [`Cache`], written per layer; on a device it
/// is the operator's own VRAM, so that only the new position crosses the bus.
/// A caller passes both and the placement decides which is read.
#[derive(Debug)]
pub(crate) struct Attend {
    n_kv_heads: usize,
    head_dim: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    n_heads: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    run: Placement<DeviceAttend>,
}

#[cfg(feature = "cuda")]
type DeviceAttend = crate::ops::cuda::attention::Attention;
#[cfg(not(feature = "cuda"))]
type DeviceAttend = std::convert::Infallible;

impl Attend {
    /// Attention that runs on the host, over the model's own cache.
    pub(crate) fn new(n_heads: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            n_kv_heads,
            head_dim,
            n_heads,
            run: Placement::Host,
        }
    }

    /// Allocates this layer's key and value cache in device memory, for at
    /// most `max_positions` of them.
    ///
    /// 288 KiB a position for Qwen3-4B across its 36 layers, so the context
    /// the session will actually use is what gets allocated, not the one the
    /// model was trained for.
    #[cfg(feature = "cuda")]
    pub(crate) fn place(&mut self, device: &Device, max_positions: usize) -> Result<()> {
        let (n_heads, n_kv_heads, head_dim) = (self.n_heads, self.n_kv_heads, self.head_dim);
        self.run.place(device, |cuda| {
            DeviceAttend::new(cuda, n_heads, n_kv_heads, head_dim, max_positions).map(Some)
        })
    }

    /// Without the feature there is no device to place anything on.
    #[cfg(not(feature = "cuda"))]
    pub(crate) fn place(&mut self, _device: &Device, _max_positions: usize) -> Result<()> {
        Ok(())
    }

    /// Whether this attention runs on a device.
    pub(crate) fn is_placed(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.run.on_device().is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// Appends this position's keys and values, then attends over the cached
    /// positions from `start` to `pos` inclusive.
    ///
    /// `start` bounds what the layer reads: `0` for a layer that attends over
    /// everything, the window's first position for a sliding-window layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        cache: &mut Cache,
        layer: usize,
        pos: usize,
        start: usize,
        q: &Buffer<f32>,
        k: &Buffer<f32>,
        v: &Buffer<f32>,
        scores: &mut Buffer<f32>,
        out: &mut Buffer<f32>,
    ) -> Result<()> {
        match &self.run {
            Placement::Host => {
                cache.write(layer, pos, k.host()?, v.host()?);
                let (keys, values) = cache.layer_range(layer, start, pos + 1);
                attention(
                    q.host()?,
                    keys,
                    values,
                    self.n_kv_heads,
                    self.head_dim,
                    pos + 1 - start,
                    scores.host_mut()?,
                    out.host_mut()?,
                );
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Placement::Cuda(k_cache) => {
                // The resident cache gets no other signal that the host cache
                // was cleared: a step at position zero starts a sequence.
                if pos == 0 {
                    k_cache.reset()?;
                }
                let (q, k, v) = (q.cuda()?, k.cuda()?, v.cuda()?);
                k_cache.append_dev(q, k, v, pos, out.cuda_mut()?)
            }
            #[cfg(not(feature = "cuda"))]
            Placement::Nowhere(never, _) => match *never {},
        }
    }
}

/// [`cpu::matvecs`] over model matrices, checking their shapes.
pub(crate) fn matvecs<const N: usize>(x: &[f32], mats: [(&Matrix, &mut [f32]); N]) {
    let mut mats = mats.map(|(m, out)| {
        debug_assert_eq!(m.shape(), [out.len(), x.len()]);
        (m.dtype(), m.bytes(), out)
    });
    cpu::matvecs(x, &mut mats);
}

/// [`matvecs`] for a list of matrices built at run time, such as one pair per
/// expert a router chose.
///
/// Takes an iterator rather than an array because the count is a run-time
/// value; it collects the matrices the kernel's own shape needs, so callers
/// do not handle raw types and bytes.
pub(crate) fn matvecs_dyn<'a, I>(x: &[f32], mats: I)
where
    I: IntoIterator<Item = (&'a Matrix, &'a mut [f32])>,
{
    let mut mats: Vec<_> = mats
        .into_iter()
        .map(|(m, out)| {
            debug_assert_eq!(m.shape(), [out.len(), x.len()]);
            (m.dtype(), m.bytes(), out)
        })
        .collect();
    cpu::matvecs(x, &mut mats);
}

/// `x += y`, the residual connection.
pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Decodes the embedding of `token`, row `token` of `embd`, into `out`.
pub(crate) fn embed(embd: &Matrix, token: u32, out: &mut [f32]) {
    // `Tensor::new` checked that each row of `embd` is a whole number of
    // blocks, and the model checked `embd`'s shape, so this cannot fail.
    let row_bytes = embd
        .dtype()
        .bytes_for(out.len())
        .expect("embedding rows are whole blocks");
    cpu::decode(
        embd.dtype(),
        &embd.bytes()[token as usize * row_bytes..],
        out,
    );
}

/// The buffers an attention block works in.
///
/// Lives here, with the attention code, rather than in the model that owns
/// the whole [`Scratch`](crate::models::Scratch).
#[derive(Debug)]
pub(crate) struct AttnScratch {
    /// Queries, `[n_heads][head_dim]`.
    pub(crate) q: Buffer<f32>,
    /// Keys of this position, `[n_kv_heads][head_dim]`.
    pub(crate) k: Buffer<f32>,
    /// Values of this position, `[n_kv_heads][head_dim]`.
    pub(crate) v: Buffer<f32>,
    /// The block's output per head, `[n_heads][head_dim]`.
    pub(crate) heads: Buffer<f32>,
    /// One row of scores per query head.
    ///
    /// Host only: a device attention keeps its scores beside its cache, where
    /// the kernel can reach them without a round trip, so this is allocated
    /// empty on a device rather than sized for the context.
    pub(crate) scores: Buffer<f32>,
    /// One output gate per query head; empty unless the architecture gates
    /// attention heads.
    pub(crate) head_gate: Vec<f32>,
}

impl AttnScratch {
    /// Buffers for attention of these widths over at most `max_positions`
    /// cached positions.
    pub(crate) fn new(
        device: &Device,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_positions: usize,
    ) -> Result<Self> {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let scores = match device {
            Device::Cpu => n_heads * max_positions,
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => 0,
        };
        Ok(AttnScratch {
            q: Buffer::zeros(device, q_dim)?,
            k: Buffer::zeros(device, kv_dim)?,
            v: Buffer::zeros(device, kv_dim)?,
            heads: Buffer::zeros(device, q_dim)?,
            scores: Buffer::zeros(device, scores)?,
            head_gate: Vec::new(),
        })
    }

    /// Adds one output gate per query head.
    pub(crate) fn with_head_gate(mut self, n_heads: usize) -> Self {
        self.head_gate = vec![0.0; n_heads];
        self
    }
}

/// The buffers a gated feed-forward block works in: one segment for a dense
/// layer, one per chosen expert for an MoE layer.
#[derive(Debug)]
pub(crate) struct FfnScratch {
    /// The gate branch.
    pub(crate) gate: Buffer<f32>,
    /// The up branch.
    pub(crate) up: Buffer<f32>,
}

impl FfnScratch {
    /// Buffers for `blocks` gated blocks of `intermediate_size` each: one
    /// block for a dense layer, `n_experts_used` for an MoE layer.
    pub(crate) fn new(device: &Device, blocks: usize, intermediate_size: usize) -> Result<Self> {
        Ok(FfnScratch {
            gate: Buffer::zeros(device, blocks * intermediate_size)?,
            up: Buffer::zeros(device, blocks * intermediate_size)?,
        })
    }
}

/// The buffers a short convolution block works in; empty unless the
/// architecture has convolution layers.
#[derive(Debug, Default)]
pub(crate) struct ConvScratch {
    /// The input projection: B, C and x.
    pub(crate) bcx: Vec<f32>,
    /// The convolution's output, one value per channel.
    pub(crate) out: Vec<f32>,
}

impl ConvScratch {
    /// Buffers for a convolution over `channels` channels.
    pub(crate) fn new(channels: usize) -> Self {
        ConvScratch {
            bcx: vec![0.0; 3 * channels],
            out: vec![0.0; channels],
        }
    }
}

/// Scaled dot-product attention of one token over `n_positions` cached
/// positions, with grouped-query heads.
///
/// `q` and `out` hold every query head, `[n_heads][head_dim]`; `keys` and
/// `values` are `[position][kv_head][head_dim]`. `scores` holds one row of
/// equal length, at least `n_positions`, per query head.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    n_positions: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let hd = head_dim;
    let n_heads = q.len() / hd;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let kv_stride = n_kv_heads * hd;
    let n_scores = scores.len() / n_heads;
    // Heads are independent, so each runs as its own rayon task with its own
    // slice of the scores buffer.
    q.par_chunks_exact(hd)
        .zip(out.par_chunks_exact_mut(hd))
        .zip(scores.par_chunks_exact_mut(n_scores))
        .enumerate()
        .for_each(|(h, ((q, out), scores))| {
            let kv_off = (h / group) * hd;
            let scores = &mut scores[..n_positions];
            for (t, score) in scores.iter_mut().enumerate() {
                let k = &keys[t * kv_stride + kv_off..][..hd];
                *score = cpu::dot(q, k) * scale;
            }
            cpu::softmax(scores);
            out.fill(0.0);
            for (t, &p) in scores.iter().enumerate() {
                let v = &values[t * kv_stride + kv_off..][..hd];
                for (o, v) in out.iter_mut().zip(v) {
                    *o += p * v;
                }
            }
        });
}

/// The SwiGLU gate, `gate = silu(gate) ⊙ up`, in place.
pub(crate) fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (g, u) in gate.iter_mut().zip(up) {
        *g = cpu::silu(*g) * u;
    }
}

/// Scales each head of `heads` (`[n_heads][head_dim]`) by
/// `sigmoid(gate[head])`: the per-head output gate of LFM3's attention.
pub(crate) fn gate_heads(heads: &mut [f32], gate: &[f32]) {
    let head_dim = heads.len() / gate.len();
    for (head, &g) in heads.chunks_exact_mut(head_dim).zip(gate) {
        let g = cpu::sigmoid(g);
        for v in head {
            *v *= g;
        }
    }
}

/// One step of a causal depthwise convolution over channels, without bias.
///
/// `weight` is `[channel][kernel]` and `state` holds each channel's last
/// `kernel - 1` inputs, `[channel][kernel - 1]`, oldest first. The taps
/// line up as PyTorch's `Conv1d` with `kernel - 1` zeros of left padding
/// does: `weight[c][kernel - 1]` multiplies `x[c]`, and `weight[c][0]` the
/// oldest stored input. `state` then moves along by one input.
pub(crate) fn short_conv(x: &[f32], state: &mut [f32], weight: &[f32], out: &mut [f32]) {
    let kernel = weight.len() / x.len();
    let past = kernel - 1;
    debug_assert_eq!(state.len(), x.len() * past);
    for (c, (&x, out)) in x.iter().zip(out.iter_mut()).enumerate() {
        let w = &weight[c * kernel..][..kernel];
        let s = &mut state[c * past..][..past];
        let mut sum = w[past] * x;
        for (w, s) in w.iter().zip(s.iter()) {
            sum += w * s;
        }
        *out = sum;
        if past > 0 {
            s.copy_within(1.., 0);
            s[past - 1] = x;
        }
    }
}

/// What an attention block needs from its model's configuration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnConfig {
    /// Width of the residual stream.
    pub(crate) hidden_size: usize,
    /// Number of query heads.
    pub(crate) n_heads: usize,
    /// Number of key/value heads (grouped-query attention).
    pub(crate) n_kv_heads: usize,
    /// Size of one attention head.
    pub(crate) head_dim: usize,
    /// RoPE base frequency.
    pub(crate) rope_theta: f32,
    /// Epsilon the per-head Q and K norms use.
    pub(crate) rms_norm_eps: f32,
}

/// The attention block as the Qwen3 models run it: QK-norm, NEOX RoPE over
/// every past position, attention over the cache, then the output
/// projection.
///
/// Takes a normed input and writes an output, as [`Ffn`] does; the residual
/// stream stays the model's. Each of its five operators carries its own
/// placement, so this one body is the block on every backend.
#[derive(Debug)]
pub(crate) struct Attn {
    /// Q, K and V, which share the normed input.
    qkv: Projection,
    q_rope: Rope,
    k_rope: Rope,
    attend: Attend,
    /// `[hidden, n_heads * head_dim]`.
    o: Projection,
}

impl Attn {
    /// Loads layer `block`'s `attn_q`, `attn_k`, `attn_v`, their head norms
    /// and `attn_output`. The block's input norm belongs to the layer, as
    /// `ffn_norm` does.
    pub(crate) fn load(src: &impl ModelSource, block: usize, config: AttnConfig) -> Result<Self> {
        let n = |s: &str| blk(block, s);
        let h = config.hidden_size;
        let (hd, eps, theta) = (config.head_dim, config.rms_norm_eps, config.rope_theta);
        let q_dim = config.n_heads * hd;
        let kv_dim = config.n_kv_heads * hd;
        Ok(Attn {
            qkv: Projection::new(vec![
                matrix(src, &n("attn_q"), q_dim, h)?,
                matrix(src, &n("attn_k"), kv_dim, h)?,
                matrix(src, &n("attn_v"), kv_dim, h)?,
            ]),
            // No frequency factors: Qwen3 rotates every pair at the base
            // frequency.
            q_rope: Rope::new(
                vector(src, &n("attn_q_norm"), hd)?,
                eps,
                theta,
                config.n_heads,
                hd,
                None,
            ),
            k_rope: Rope::new(
                vector(src, &n("attn_k_norm"), hd)?,
                eps,
                theta,
                config.n_kv_heads,
                hd,
                None,
            ),
            attend: Attend::new(config.n_heads, config.n_kv_heads, hd),
            o: Projection::one(matrix(src, &n("attn_output"), h, q_dim)?),
        })
    }

    /// Moves every operator of the block to `device`, keeping this layer's
    /// key and value cache for at most `max_positions` positions.
    pub(crate) fn place(&mut self, device: &Device, max_positions: usize) -> Result<()> {
        self.qkv.place(device)?;
        self.q_rope.place(device)?;
        self.k_rope.place(device)?;
        self.attend.place(device, max_positions)?;
        self.o.place(device)
    }

    /// Whether every operator of the block runs on a device.
    pub(crate) fn is_placed(&self) -> bool {
        self.qkv.is_placed()
            && self.q_rope.is_placed()
            && self.k_rope.is_placed()
            && self.attend.is_placed()
            && self.o.is_placed()
    }

    /// Runs layer `l`'s attention on `x` at position `pos`, into `out`,
    /// through `s`.
    pub(crate) fn forward(
        &self,
        l: usize,
        pos: usize,
        cache: &mut Cache,
        x: &Buffer<f32>,
        s: &mut AttnScratch,
        out: &mut Buffer<f32>,
    ) -> Result<()> {
        self.qkv.run(x, &mut [&mut s.q, &mut s.k, &mut s.v])?;
        self.q_rope.run(&mut s.q, pos)?;
        self.k_rope.run(&mut s.k, pos)?;
        // A window start of 0: every layer attends over every past position.
        self.attend.run(
            cache,
            l,
            pos,
            0,
            &s.q,
            &s.k,
            &s.v,
            &mut s.scores,
            &mut s.heads,
        )?;
        self.o.run(&s.heads, &mut [out])
    }
}

/// The gated feed-forward block, `down · (silu(gate · x) ⊙ (up · x))`.
#[derive(Debug)]
pub(crate) struct Ffn {
    /// The gate and up branches, which share the normed input.
    gate_up: Projection,
    /// `[hidden, intermediate]`.
    down: Projection,
    swiglu: Pointwise,
}

impl Ffn {
    /// Loads layer `block`'s `ffn_gate`, `ffn_up` and `ffn_down`.
    pub(crate) fn load(
        src: &impl ModelSource,
        block: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self> {
        Ok(Ffn {
            gate_up: Projection::new(vec![
                matrix(src, &blk(block, "ffn_gate"), intermediate_size, hidden_size)?,
                matrix(src, &blk(block, "ffn_up"), intermediate_size, hidden_size)?,
            ]),
            down: Projection::one(matrix(
                src,
                &blk(block, "ffn_down"),
                hidden_size,
                intermediate_size,
            )?),
            swiglu: Pointwise::swiglu(intermediate_size),
        })
    }

    /// Moves every operator of the block to `device`.
    pub(crate) fn place(&mut self, device: &Device) -> Result<()> {
        self.gate_up.place(device)?;
        self.swiglu.place(device)?;
        self.down.place(device)
    }

    /// Whether every operator of the block runs on a device.
    pub(crate) fn is_placed(&self) -> bool {
        self.gate_up.is_placed() && self.swiglu.is_placed() && self.down.is_placed()
    }

    /// Runs the block on `x`, into `out`, through `s`.
    pub(crate) fn forward(
        &self,
        x: &Buffer<f32>,
        s: &mut FfnScratch,
        out: &mut Buffer<f32>,
    ) -> Result<()> {
        self.gate_up.run(x, &mut [&mut s.gate, &mut s.up])?;
        self.swiglu.run(&mut s.gate, &s.up)?;
        self.down.run(&s.gate, &mut [out])
    }
}

/// RMSNorm and RoPE over each head of `heads` (`[n_heads][head_dim]`): what
/// every attention layer does to Q and K before writing K to the cache.
///
/// `factors` divides the angle of each pair, for the partial RoPE some
/// architectures use; `None` rotates every pair. See
/// [`cpu::rope_neox_factors`].
pub(crate) fn qk_norm_rope(
    heads: &mut [f32],
    head_dim: usize,
    norm: &[f32],
    eps: f32,
    pos: usize,
    theta: f32,
    factors: Option<&[f32]>,
) {
    for head in heads.chunks_exact_mut(head_dim) {
        cpu::rms_norm_inplace(head, norm, eps);
        cpu::rope_neox_factors(head, pos, theta, factors);
    }
}

/// Writes the token at `pos` to layer `layer`'s cache, then attends over the
/// cached positions from `start` to `pos` inclusive.
///
/// `start` bounds what the layer reads: `0` for a layer that attends over
/// everything, the window's first position for a sliding-window layer. Reads
/// `s.q`, `s.k` and `s.v`; writes `s.attn` through `s.scores`.
pub(crate) fn attend(
    cache: &mut Cache,
    layer: usize,
    pos: usize,
    start: usize,
    n_kv_heads: usize,
    head_dim: usize,
    s: &mut AttnScratch,
) -> Result<()> {
    // Destructured so the buffers are borrowed one by one: `attention` reads
    // `q` while it writes `scores` and `heads`.
    let AttnScratch {
        q,
        k,
        v,
        heads,
        scores,
        ..
    } = s;
    cache.write(layer, pos, k.host()?, v.host()?);
    let (keys, values) = cache.layer_range(layer, start, pos + 1);
    attention(
        q.host()?,
        keys,
        values,
        n_kv_heads,
        head_dim,
        pos + 1 - start,
        scores.host_mut()?,
        heads.host_mut()?,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_heads_scales_each_head() {
        let mut heads = [1.0f32, 2.0, 3.0, 4.0];
        gate_heads(&mut heads, &[0.0, 2.0]);
        let g = cpu::sigmoid(2.0);
        assert_eq!(heads, [0.5, 1.0, 3.0 * g, 4.0 * g]);
    }

    /// Feeding inputs one at a time gives the same result as convolving the
    /// whole zero-padded sequence at once.
    #[test]
    fn short_conv_steps_match_full_convolution() {
        const CHANNELS: usize = 2;
        const KERNEL: usize = 3;
        let weight = [0.5f32, -1.0, 2.0, 0.25, 0.75, -0.5];
        let xs: [[f32; CHANNELS]; 4] = [[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0], [2.0, 1.0]];

        let mut state = [0.0; CHANNELS * (KERNEL - 1)];
        for (t, x) in xs.iter().enumerate() {
            let mut out = [0.0; CHANNELS];
            short_conv(x, &mut state, &weight, &mut out);
            for c in 0..CHANNELS {
                // y[t] = sum_j w[j] * x[t - (KERNEL - 1) + j], zero before t = 0.
                let expected: f32 = (0..KERNEL)
                    .filter_map(|j| {
                        let i = (t + j).checked_sub(KERNEL - 1)?;
                        Some(weight[c * KERNEL + j] * xs[i][c])
                    })
                    .sum();
                assert_eq!(out[c], expected, "step {t}, channel {c}");
            }
        }
        // The state holds the last two inputs, oldest first.
        assert_eq!(state, [-1.0, 2.0, 4.0, 1.0]);
    }
}

/// The two arms of each operator's dispatch, compared against each other.
#[cfg(all(test, feature = "cuda"))]
mod dispatch_tests {
    use std::sync::Arc;

    use super::*;
    use crate::ops::testing::values;
    use crate::ops::{Q4_0_BYTES, QK};
    use crate::weights::{SharedBytes, TensorType};

    /// A `Q4_0` matrix of `rows` by `cols`, with finite scales.
    fn q4_0(rows: usize, cols: usize, seed: u8) -> Matrix {
        let n = rows * (cols / QK) * Q4_0_BYTES;
        let bytes: Vec<u8> = (0..n)
            .map(|i| {
                if i % Q4_0_BYTES < 2 {
                    // A finite f16 scale (1.0), varying nothing: the point
                    // here is that two backends agree, not the values.
                    [0x00u8, 0x3c][i % 2]
                } else {
                    ((i + seed as usize) % 251) as u8
                }
            })
            .collect();
        let buf: SharedBytes = Arc::new(bytes);
        let range = 0..buf.as_ref().as_ref().len();
        Matrix::new(TensorType::Q4_0, vec![rows, cols], buf, range).expect("a Q4_0 matrix")
    }

    /// Host and device buffers of the same contents.
    fn buffers(device: &Device, v: &[f32]) -> (Buffer<f32>, Buffer<f32>) {
        let mut host = Buffer::zeros(&Device::Cpu, v.len()).expect("host");
        host.host_mut().expect("host").copy_from_slice(v);
        let mut dev = Buffer::zeros(device, v.len()).expect("device");
        if let Buffer::Cuda { slice, stream } = &mut dev {
            stream.memcpy_htod(v, slice).expect("upload");
        }
        (host, dev)
    }

    /// Reads a buffer back whatever it is.
    fn read(b: &Buffer<f32>) -> Vec<f32> {
        let mut out = vec![0.0; b.len()];
        b.to_host(&mut out).expect("read back");
        out
    }

    /// The two arms of one operator agree.
    ///
    /// This is what the per-operator differential tests in `ops::cuda` cannot
    /// show: those compare a kernel with `ops::cpu`, while these compare the
    /// two arms of the dispatch a step actually goes through, including which
    /// buffer each arm takes and in which direction.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_norm_agrees_on_both_arms() {
        let device = Device::cuda(0).expect("device 0");
        let n = 256;
        let (weight, x) = (values(n, 3), values(n, 5));

        let host = Norm::new(weight.clone(), 1e-6);
        let mut placed = Norm::new(weight, 1e-6);
        placed.place(&device).expect("place");
        assert!(placed.is_placed());

        let (xh, xd) = buffers(&device, &x);
        let mut outh = Buffer::zeros(&Device::Cpu, n).expect("host out");
        let mut outd = Buffer::zeros(&device, n).expect("device out");
        host.run(&xh, &mut outh).expect("host arm");
        placed.run(&xd, &mut outd).expect("device arm");

        for (i, (a, b)) in read(&outh).iter().zip(read(&outd)).enumerate() {
            assert!((a - b).abs() <= 1e-5, "differ at {i}: {a} vs {b}");
        }
    }

    /// Both elementwise operations, on both arms.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn pointwise_agrees_on_both_arms() {
        let device = Device::cuda(0).expect("device 0");
        let n = 512;
        let (a, b) = (values(n, 7), values(n, 11));

        for (name, host, mut placed) in [
            ("add", Pointwise::add(n), Pointwise::add(n)),
            ("swiglu", Pointwise::swiglu(n), Pointwise::swiglu(n)),
        ] {
            placed.place(&device).expect("place");
            let (mut ah, mut ad) = buffers(&device, &a);
            let (bh, bd) = buffers(&device, &b);
            host.run(&mut ah, &bh).expect("host arm");
            placed.run(&mut ad, &bd).expect("device arm");
            for (i, (x, y)) in read(&ah).iter().zip(read(&ad)).enumerate() {
                assert!((x - y).abs() <= 1e-5, "{name} differs at {i}: {x} vs {y}");
            }
        }
    }

    /// A group of matrices, on both arms: one quantise and two mat-vecs.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_projection_agrees_on_both_arms() {
        let device = Device::cuda(0).expect("device 0");
        let (rows, cols) = (64, 128);
        let x = values(cols, 13);

        let host = Projection::new(vec![q4_0(rows, cols, 1), q4_0(rows, cols, 2)]);
        let mut placed = Projection::new(vec![q4_0(rows, cols, 1), q4_0(rows, cols, 2)]);
        placed.place(&device).expect("place");
        assert!(placed.is_placed());

        let (xh, xd) = buffers(&device, &x);
        let mut host_out = [
            Buffer::zeros(&Device::Cpu, rows).expect("out"),
            Buffer::zeros(&Device::Cpu, rows).expect("out"),
        ];
        let mut dev_out = [
            Buffer::zeros(&device, rows).expect("out"),
            Buffer::zeros(&device, rows).expect("out"),
        ];
        {
            let [a, b] = &mut host_out;
            host.run(&xh, &mut [a, b]).expect("host arm");
        }
        {
            let [a, b] = &mut dev_out;
            placed.run(&xd, &mut [a, b]).expect("device arm");
        }

        for (m, (h, d)) in host_out.iter().zip(&dev_out).enumerate() {
            let (h, d) = (read(h), read(d));
            assert!(h.iter().any(|v| v.abs() > 0.1), "degenerate matrix {m}");
            for (i, (a, b)) in h.iter().zip(&d).enumerate() {
                let tol = 1e-4 * a.abs().max(1.0);
                assert!(
                    (a - b).abs() <= tol,
                    "matrix {m} differs at {i}: {a} vs {b}"
                );
            }
        }
    }

    /// A projection on the device, called with host buffers: the LM-head-only
    /// placement that the MoE and LFM3 architectures use.
    ///
    /// It must agree with the same group on the host, because that is the only
    /// thing making it a fallback rather than a second answer.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_placed_projection_accepts_host_buffers() {
        let device = Device::cuda(0).expect("device 0");
        let (rows, cols) = (32, 64);
        let x = values(cols, 17);

        let host = Projection::one(q4_0(rows, cols, 3));
        let mut placed = Projection::one(q4_0(rows, cols, 3));
        placed.place(&device).expect("place");

        let (xh, _) = buffers(&device, &x);
        let mut want = Buffer::zeros(&Device::Cpu, rows).expect("out");
        let mut got = Buffer::zeros(&Device::Cpu, rows).expect("out");
        host.run(&xh, &mut [&mut want]).expect("host arm");
        placed
            .run(&xh, &mut [&mut got])
            .expect("placed, host buffers");

        for (i, (a, b)) in read(&want).iter().zip(read(&got)).enumerate() {
            let tol = 1e-4 * a.abs().max(1.0);
            assert!((a - b).abs() <= tol, "differ at {i}: {a} vs {b}");
        }
    }

    /// An operator on a device given a host buffer reports it, naming both
    /// sides, rather than copying or panicking.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_placed_norm_refuses_a_host_buffer() {
        let device = Device::cuda(0).expect("device 0");
        let n = 64;
        let mut placed = Norm::new(values(n, 3), 1e-6);
        placed.place(&device).expect("place");

        let x = Buffer::zeros(&Device::Cpu, n).expect("host");
        let mut out = Buffer::zeros(&Device::Cpu, n).expect("host");
        let Err(Error::Cuda(message)) = placed.run(&x, &mut out) else {
            panic!("a placed norm must not read a host buffer");
        };
        assert!(message.contains("host"), "{message}");
    }
}

//! Qwen3 dense, entirely on a CUDA device.
//!
//! [`Qwen3::step`](super::qwen3::Qwen3) runs on the host and calls
//! [`ops::cpu`](crate::ops::cpu) for every one of the 543 operations a token
//! needs. This is the same step with every one of those operations as a kernel
//! launch, over activations that never leave VRAM, drained **once** per token.
//!
//! # Why a second step rather than one that dispatches
//!
//! Every operation in `layers` takes `&[f32]` and `&mut [f32]`. Making those
//! generic over "host or device buffer" would mean rewriting
//! [`layers::attend`](crate::layers), the MoE router and the short
//! convolution, none of which this milestone touches and all of which index
//! host slices in ways a device buffer cannot answer. The CPU path is also the
//! reference this path is checked against, so changing it to add this one
//! would remove the thing being compared to.
//!
//! The cost of that choice is honest and worth stating: **there are now two
//! descriptions of Qwen3's forward pass**, and they can drift.
//! `logits_match_the_cpu_path` over a multi-token prompt is what catches it,
//! and it is the reason that test exists rather than a smaller one.
//!
//! # What it does not do
//!
//! Placement here is all or nothing. If any one of the model's 253 matrices is
//! a quantisation [`Matvec`] cannot unpack, [`Resident::new`] returns
//! `Ok(None)` and the whole model stays on the host — where
//! [`Head`](crate::layers::Head)'s [`Placement`](crate::ops::placement::Placement)
//! would have left that one operator behind and run the rest on the device.
//! That is a real regression in behaviour for a mixed-quantisation GGUF, and
//! it buys a step function that does not have to branch per operation. Every
//! matrix of Qwen3-4B `Q4_0` is `Q4_0`, so it does not bite for the model this
//! was built for; a mixed one falls back to the CPU path entirely rather than
//! running wrong.

use cudarc::driver::CudaSlice;

use crate::error::{Error, Result};
use crate::layers::{Attn, Ffn, Head};
use crate::models::qwen3::Qwen3Config;
use crate::ops::cuda::attention::Attention;
use crate::ops::cuda::elementwise::Elementwise;
use crate::ops::cuda::embed::Embed;
use crate::ops::cuda::matvec::Matvec;
use crate::ops::cuda::qk_norm_rope::QkNormRope;
use crate::ops::cuda::quantize::Quantize;
use crate::ops::cuda::rms_norm::RmsNorm;
use crate::ops::cuda::{Cuda, err};
use crate::ops::{QK, placement::Device};

/// One layer's operators, each holding its own weight in device memory.
struct Layer {
    attn_norm: RmsNorm,
    q: Matvec,
    k: Matvec,
    v: Matvec,
    q_rope: QkNormRope,
    k_rope: QkNormRope,
    /// Owns this layer's KV cache, which stays in VRAM across tokens.
    attn: Attention,
    o: Matvec,
    ffn_norm: RmsNorm,
    gate: Matvec,
    up: Matvec,
    down: Matvec,
}

/// The activation buffers a token is computed in. All of them stay allocated
/// for the model's lifetime; nothing here is copied to the host inside a step.
struct Buffers {
    /// The residual stream.
    x: CudaSlice<f32>,
    /// A normalised copy of `x`, a block's input.
    xn: CudaSlice<f32>,
    /// A block's output, before it is added back into `x`.
    out: CudaSlice<f32>,
    /// `xn` quantised: one f16 scale and eight words per block.
    xn_scale: CudaSlice<u16>,
    xn_quant: CudaSlice<u32>,
    /// The attention heads' output quantised, for the `o` projection. A
    /// separate pair from `xn`'s because `n_heads * head_dim` need not equal
    /// the hidden size.
    heads_scale: CudaSlice<u16>,
    heads_quant: CudaSlice<u32>,
    /// The gate branch quantised, for the `down` projection.
    ffn_scale: CudaSlice<u16>,
    ffn_quant: CudaSlice<u32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    /// Attention's output per head, the `o` projection's input.
    heads: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    /// The logits, read back once per token.
    logits: CudaSlice<f32>,
}

/// Qwen3 dense with every weight and every activation in device memory.
pub(super) struct Resident {
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    layers: Vec<Layer>,
    embed: Embed,
    output_norm: RmsNorm,
    head: Matvec,
    /// Quantisers, one per width rather than one per matrix: the kernel is
    /// the same and an instance holds nothing a call writes through on the
    /// resident path.
    quant_hidden: Quantize,
    quant_heads: Quantize,
    quant_ffn: Quantize,
    /// Likewise the elementwise operations, one per width.
    add: Elementwise,
    swiglu: Elementwise,
    buffers: std::sync::Mutex<Buffers>,
    vocab_size: usize,
}

/// Its shape, which is what a caller can act on; the device buffers have
/// nothing readable to show.
impl std::fmt::Debug for Resident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Resident")
            .field("layers", &self.layers.len())
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

/// A matvec for `m`, or `None` if its quantisation has no kernel.
///
/// The `None` is what makes [`Resident::new`] fall back rather than fail, and
/// it is checked per matrix because a GGUF may quantise one tensor
/// differently from the rest.
fn matvec(cuda: &Cuda, m: &crate::load::Matrix) -> Result<Option<Matvec>> {
    let [rows, cols] = *m.shape() else {
        unreachable!("a Matrix is two-dimensional by construction")
    };
    if !Matvec::supports(m.dtype()) {
        return Ok(None);
    }
    Matvec::new(cuda, m.dtype(), m.bytes(), rows, cols).map(Some)
}

/// `None` short-circuits the whole build: `?` on a `Result<Option<_>>` would
/// only unwrap the `Result`.
macro_rules! some_or_fallback {
    ($e:expr) => {
        match $e? {
            Some(v) => v,
            None => return Ok(None),
        }
    };
}

impl Resident {
    /// Builds every operator and every buffer, or `Ok(None)` if any weight's
    /// quantisation has no kernel.
    ///
    /// `max_positions` sizes the KV caches, so this needs the context length
    /// the session will actually use — at 36 layers, 8 kv heads and a head_dim
    /// of 128 a cache costs 288 KiB a position, so taking the model's trained
    /// maximum instead would allocate tens of gigabytes for a short session.
    /// That is why [`Model::place`](crate::models::Model::place) carries it.
    ///
    /// Everything that can fail happens here: 253 uploads, the compiles (one
    /// per distinct kernel, shared through [`Cuda::kernel`]'s cache) and the
    /// allocations.
    pub(super) fn new(
        device: &Device,
        config: &Qwen3Config,
        embd: &crate::load::Matrix,
        layers: &[(&[f32], &Attn, &[f32], &Ffn)],
        output_norm: &[f32],
        head: &Head,
        max_positions: usize,
    ) -> Result<Option<Self>> {
        let Device::Cuda(cuda) = device else {
            return Ok(None);
        };
        let c = config;
        let (h, hd) = (c.hidden_size, c.head_dim);
        let q_dim = c.n_heads * hd;
        let kv_dim = c.n_kv_heads * hd;
        let eps = c.rms_norm_eps;
        let theta = c.rope_theta;

        if !h.is_multiple_of(QK)
            || !c.intermediate_size.is_multiple_of(QK)
            || !q_dim.is_multiple_of(QK)
        {
            return Err(Error::Cuda(format!(
                "the kernels need every projection width to be a whole number of {QK}-element \
                 blocks: hidden {h}, ffn {}, q {q_dim}",
                c.intermediate_size
            )));
        }

        if !Embed::supports(embd.dtype()) {
            return Ok(None);
        }
        let [vocab, embd_cols] = *embd.shape() else {
            unreachable!("a Matrix is two-dimensional by construction")
        };
        debug_assert_eq!(embd_cols, h);

        let mut built = Vec::with_capacity(layers.len());
        for (attn_norm, attn, ffn_norm, ffn) in layers {
            built.push(Layer {
                attn_norm: RmsNorm::new(cuda, attn_norm, eps)?,
                q: some_or_fallback!(matvec(cuda, &attn.q)),
                k: some_or_fallback!(matvec(cuda, &attn.k)),
                v: some_or_fallback!(matvec(cuda, &attn.v)),
                q_rope: QkNormRope::new(cuda, c.n_heads, hd, &attn.q_norm, eps, theta)?,
                k_rope: QkNormRope::new(cuda, c.n_kv_heads, hd, &attn.k_norm, eps, theta)?,
                attn: Attention::new(cuda, c.n_heads, c.n_kv_heads, hd, max_positions)?,
                o: some_or_fallback!(matvec(cuda, &attn.o)),
                ffn_norm: RmsNorm::new(cuda, ffn_norm, eps)?,
                gate: some_or_fallback!(matvec(cuda, &ffn.gate)),
                up: some_or_fallback!(matvec(cuda, &ffn.up)),
                down: some_or_fallback!(matvec(cuda, &ffn.down)),
            });
        }

        let stream = cuda.stream().clone();
        let alloc_f = |n: usize| stream.alloc_zeros::<f32>(n).map_err(err);
        let alloc_s = |n: usize| stream.alloc_zeros::<u16>(n / QK).map_err(err);
        let alloc_q = |n: usize| stream.alloc_zeros::<u32>(n / QK * QK / 4).map_err(err);

        let buffers = Buffers {
            x: alloc_f(h)?,
            xn: alloc_f(h)?,
            out: alloc_f(h)?,
            xn_scale: alloc_s(h)?,
            xn_quant: alloc_q(h)?,
            heads_scale: alloc_s(q_dim)?,
            heads_quant: alloc_q(q_dim)?,
            ffn_scale: alloc_s(c.intermediate_size)?,
            ffn_quant: alloc_q(c.intermediate_size)?,
            q: alloc_f(q_dim)?,
            k: alloc_f(kv_dim)?,
            v: alloc_f(kv_dim)?,
            heads: alloc_f(q_dim)?,
            gate: alloc_f(c.intermediate_size)?,
            up: alloc_f(c.intermediate_size)?,
            logits: alloc_f(vocab)?,
        };

        Ok(Some(Resident {
            layers: built,
            embed: Embed::new(cuda, embd.dtype(), embd.bytes(), vocab, h)?,
            output_norm: RmsNorm::new(cuda, output_norm, eps)?,
            head: some_or_fallback!(matvec(cuda, head.weight())),
            quant_hidden: Quantize::new(cuda, h)?,
            quant_heads: Quantize::new(cuda, q_dim)?,
            quant_ffn: Quantize::new(cuda, c.intermediate_size)?,
            add: Elementwise::add(cuda, h)?,
            swiglu: Elementwise::swiglu(cuda, c.intermediate_size)?,
            stream,
            buffers: std::sync::Mutex::new(buffers),
            vocab_size: vocab,
        }))
    }

    /// Forgets every layer's KV cache, so the next token at position 0 starts
    /// a new sequence.
    ///
    /// [`step`](Self::step) calls this itself when `pos` is zero, which is the
    /// only signal a resident cache gets that the host's [`Cache`] was
    /// cleared: the two are separate buffers and nothing else connects them.
    fn reset(&self) -> Result<()> {
        for layer in &self.layers {
            layer.attn.reset()?;
        }
        Ok(())
    }

    /// One decode step, entirely on the device, with one synchronise at the
    /// end.
    ///
    /// Queues 543 launches for a 36-layer model and drains the stream once,
    /// just before the logits are copied back. Nothing in between reads a
    /// result, which is what makes that possible.
    pub(super) fn step(&self, token: u32, pos: usize, logits: &mut [f32]) -> Result<()> {
        if logits.len() != self.vocab_size {
            return Err(Error::Cuda(format!(
                "the vocabulary is {}, called with {} logits",
                self.vocab_size,
                logits.len()
            )));
        }
        if pos == 0 {
            self.reset()?;
        }

        let mut b = self
            .buffers
            .lock()
            .map_err(|_| Error::Cuda("the resident buffers are poisoned".into()))?;
        let b = &mut *b;

        self.embed.run_dev(token, &mut b.x)?;

        for layer in &self.layers {
            // Attention block.
            layer.attn_norm.run_dev(&b.x, &mut b.xn)?;
            self.quant_hidden
                .run_dev(&b.xn, &mut b.xn_scale, &mut b.xn_quant)?;
            layer.q.matvec_dev(&b.xn_scale, &b.xn_quant, &mut b.q)?;
            layer.k.matvec_dev(&b.xn_scale, &b.xn_quant, &mut b.k)?;
            layer.v.matvec_dev(&b.xn_scale, &b.xn_quant, &mut b.v)?;
            layer.q_rope.run_dev(&mut b.q, pos)?;
            layer.k_rope.run_dev(&mut b.k, pos)?;
            layer.attn.append_dev(&b.q, &b.k, &b.v, pos, &mut b.heads)?;
            self.quant_heads
                .run_dev(&b.heads, &mut b.heads_scale, &mut b.heads_quant)?;
            layer
                .o
                .matvec_dev(&b.heads_scale, &b.heads_quant, &mut b.out)?;
            self.add.run_dev(&mut b.x, &b.out)?;

            // Feed-forward block (SwiGLU).
            layer.ffn_norm.run_dev(&b.x, &mut b.xn)?;
            self.quant_hidden
                .run_dev(&b.xn, &mut b.xn_scale, &mut b.xn_quant)?;
            layer
                .gate
                .matvec_dev(&b.xn_scale, &b.xn_quant, &mut b.gate)?;
            layer.up.matvec_dev(&b.xn_scale, &b.xn_quant, &mut b.up)?;
            self.swiglu.run_dev(&mut b.gate, &b.up)?;
            self.quant_ffn
                .run_dev(&b.gate, &mut b.ffn_scale, &mut b.ffn_quant)?;
            layer
                .down
                .matvec_dev(&b.ffn_scale, &b.ffn_quant, &mut b.out)?;
            self.add.run_dev(&mut b.x, &b.out)?;
        }

        self.output_norm.run_dev(&b.x, &mut b.xn)?;
        self.quant_hidden
            .run_dev(&b.xn, &mut b.xn_scale, &mut b.xn_quant)?;
        self.head
            .matvec_dev(&b.xn_scale, &b.xn_quant, &mut b.logits)?;

        self.stream.memcpy_dtoh(&b.logits, logits).map_err(err)?;
        // The one synchronise of the token. Every launch above is still
        // queued until this returns.
        self.stream.synchronize().map_err(err)?;
        Ok(())
    }
}

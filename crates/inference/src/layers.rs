//! Building blocks that model architectures share: attention over the cache
//! and the SwiGLU feed-forward. Each architecture owns its layer loop and
//! calls these. Reading the weights they run on is [`crate::load`].

use rayon::prelude::*;

use crate::cache::Cache;
use crate::error::Result;
use crate::load::{Matrix, blk, matrix, vector};
use crate::ops::cpu;
use crate::ops::placement::{Device, Placement};
use crate::weights::ModelSource;

/// `out = m · x`, checking the shapes in debug builds.
pub(crate) fn matvec(m: &Matrix, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(m.shape(), [out.len(), x.len()]);
    cpu::matvec(m.dtype(), m.bytes(), x, out);
}

/// The LM head: the matrix that turns the final hidden state into logits,
/// and the device it runs on.
///
/// Every architecture ends its step the same way, so the choice of where
/// that matvec runs is made once, here, rather than in each of them. With no
/// GPU attached this is a [`Matrix`] and a call to [`matvec`].
pub(crate) struct Head {
    weight: Matrix,
    /// Set by [`Head::place`]; [`Placement::Host`] until then, and on a model
    /// loaded without a device.
    ///
    /// With no backend compiled in it is written and never read, which is the
    /// truth rather than an oversight: the field exists so that `Head` is one
    /// type in both builds.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    run: Placement<HeadOnDevice>,
}

/// What the head becomes on a CUDA device. A type alias so `Head` names one
/// thing whether or not the feature is on; `Placement::Cuda` is the variant
/// that disappears with it.
#[cfg(feature = "cuda")]
type HeadOnDevice = crate::ops::cuda::matvec::Matvec;
#[cfg(not(feature = "cuda"))]
type HeadOnDevice = std::convert::Infallible;

impl Head {
    /// A head that runs on the CPU.
    pub(crate) fn new(weight: Matrix) -> Self {
        Self {
            weight,
            run: Placement::Host,
        }
    }

    /// Moves the weight into device memory and compiles the kernel, so that
    /// later calls to [`matvec`](Head::matvec) run there.
    ///
    /// Called while the model is being built, never per token: the upload is
    /// the whole matrix, the largest one outside the experts. A weight the
    /// device's kernel cannot read leaves the head on the host rather than
    /// failing the load; see [`Placement::place`].
    #[cfg(feature = "cuda")]
    pub(crate) fn place(&mut self, device: &Device) -> Result<()> {
        let [rows, cols] = *self.weight.shape() else {
            unreachable!("a Matrix is two-dimensional by construction")
        };
        let (dtype, bytes) = (self.weight.dtype(), self.weight.bytes());
        self.run.place(device, |cuda| {
            if !HeadOnDevice::supports(dtype) {
                return Ok(None);
            }
            HeadOnDevice::new(cuda, dtype, bytes, rows, cols).map(Some)
        })
    }

    /// Without the feature there is no device to place anything on, so this
    /// records the request and changes nothing.
    #[cfg(not(feature = "cuda"))]
    pub(crate) fn place(&mut self, _device: &Device) -> Result<()> {
        Ok(())
    }

    /// The weight itself, for a backend that places the whole model rather
    /// than this one operator: `models::qwen3_cuda` builds its own matvec for
    /// it alongside the other 252.
    ///
    /// Only that backend asks, so without the feature nothing calls this.
    #[cfg(feature = "cuda")]
    pub(crate) fn weight(&self) -> &Matrix {
        &self.weight
    }

    /// `out = head · x`, on the GPU if one was attached.
    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        debug_assert_eq!(self.weight.shape(), [out.len(), x.len()]);
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.run.on_device() {
            return gpu.matvec(x, out);
        }
        cpu::matvec(self.weight.dtype(), self.weight.bytes(), x, out);
        Ok(())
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
    pub(crate) q: Vec<f32>,
    /// Keys of this position, `[n_kv_heads][head_dim]`.
    pub(crate) k: Vec<f32>,
    /// Values of this position, `[n_kv_heads][head_dim]`.
    pub(crate) v: Vec<f32>,
    /// The block's output per head, `[n_heads][head_dim]`.
    pub(crate) heads: Vec<f32>,
    /// One row of scores per query head.
    pub(crate) scores: Vec<f32>,
    /// One output gate per query head; empty unless the architecture gates
    /// attention heads.
    pub(crate) head_gate: Vec<f32>,
}

impl AttnScratch {
    /// Buffers for attention of these widths over at most `max_positions`
    /// cached positions.
    pub(crate) fn new(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_positions: usize,
    ) -> Self {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        AttnScratch {
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            heads: vec![0.0; q_dim],
            scores: vec![0.0; n_heads * max_positions],
            head_gate: Vec::new(),
        }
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
    pub(crate) gate: Vec<f32>,
    /// The up branch.
    pub(crate) up: Vec<f32>,
}

impl FfnScratch {
    /// Buffers for `blocks` gated blocks of `intermediate_size` each: one
    /// block for a dense layer, `n_experts_used` for an MoE layer.
    pub(crate) fn new(blocks: usize, intermediate_size: usize) -> Self {
        FfnScratch {
            gate: vec![0.0; blocks * intermediate_size],
            up: vec![0.0; blocks * intermediate_size],
        }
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
/// stream stays the model's. The geometry is copied in at load time, so a
/// per-token call passes only the layer, the position and the cache.
#[derive(Debug)]
pub(crate) struct Attn {
    config: AttnConfig,
    /// `[n_heads * head_dim, hidden]`.
    pub(crate) q: Matrix,
    /// `[n_kv_heads * head_dim, hidden]`.
    pub(crate) k: Matrix,
    /// `[n_kv_heads * head_dim, hidden]`.
    pub(crate) v: Matrix,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    /// `[hidden, n_heads * head_dim]`.
    pub(crate) o: Matrix,
}

impl Attn {
    /// Loads layer `block`'s `attn_q`, `attn_k`, `attn_v`, their head norms
    /// and `attn_output`. The block's input norm belongs to the layer, as
    /// `ffn_norm` does.
    pub(crate) fn load(src: &impl ModelSource, block: usize, config: AttnConfig) -> Result<Self> {
        let n = |s: &str| blk(block, s);
        let h = config.hidden_size;
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        Ok(Attn {
            config,
            q: matrix(src, &n("attn_q"), q_dim, h)?,
            k: matrix(src, &n("attn_k"), kv_dim, h)?,
            v: matrix(src, &n("attn_v"), kv_dim, h)?,
            q_norm: vector(src, &n("attn_q_norm"), config.head_dim)?,
            k_norm: vector(src, &n("attn_k_norm"), config.head_dim)?,
            o: matrix(src, &n("attn_output"), h, q_dim)?,
        })
    }

    /// Runs layer `l`'s attention on `x` at position `pos`, into `out`,
    /// through `s`.
    pub(crate) fn forward(
        &self,
        l: usize,
        pos: usize,
        cache: &mut Cache,
        x: &[f32],
        s: &mut AttnScratch,
        out: &mut [f32],
    ) {
        let c = &self.config;
        let (hd, eps) = (c.head_dim, c.rms_norm_eps);
        matvecs(
            x,
            [
                (&self.q, &mut s.q),
                (&self.k, &mut s.k),
                (&self.v, &mut s.v),
            ],
        );
        // No frequency factors: Qwen3 rotates every pair at the base
        // frequency.
        qk_norm_rope(&mut s.q, hd, &self.q_norm, eps, pos, c.rope_theta, None);
        qk_norm_rope(&mut s.k, hd, &self.k_norm, eps, pos, c.rope_theta, None);
        // A window start of 0: every layer attends over every past position.
        attend(cache, l, pos, 0, c.n_kv_heads, hd, s);
        matvec(&self.o, &s.heads, out);
    }
}

/// The gated feed-forward block, `down · (silu(gate · x) ⊙ (up · x))`.
#[derive(Debug)]
pub(crate) struct Ffn {
    /// `[intermediate, hidden]`.
    pub(crate) gate: Matrix,
    /// `[intermediate, hidden]`.
    pub(crate) up: Matrix,
    /// `[hidden, intermediate]`.
    pub(crate) down: Matrix,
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
            gate: matrix(src, &blk(block, "ffn_gate"), intermediate_size, hidden_size)?,
            up: matrix(src, &blk(block, "ffn_up"), intermediate_size, hidden_size)?,
            down: matrix(src, &blk(block, "ffn_down"), hidden_size, intermediate_size)?,
        })
    }

    /// Runs the block on `x`, into `out`, through `s`.
    pub(crate) fn forward(&self, x: &[f32], s: &mut FfnScratch, out: &mut [f32]) {
        let FfnScratch { gate, up } = s;
        matvecs(x, [(&self.gate, &mut *gate), (&self.up, &mut *up)]);
        swiglu(gate, up);
        matvec(&self.down, gate, out);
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
) {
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
    cache.write(layer, pos, k, v);
    let (keys, values) = cache.layer_range(layer, start, pos + 1);
    attention(
        q,
        keys,
        values,
        n_kv_heads,
        head_dim,
        pos + 1 - start,
        scores,
        heads,
    );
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

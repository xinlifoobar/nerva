//! The buffers one forward pass works in.
//!
//! One concrete type, not an associated one, so that [`Model`](super::Model)
//! stays usable as `Arc<dyn Model>`. It therefore names the buffers of every
//! architecture — but each block's own buffers live with that block
//! ([`AttnScratch`], [`FfnScratch`], [`ConvScratch`], [`MoeScratch`]), and
//! this type only holds the residual stream and composes them. The blocks an
//! architecture does not have stay empty, so a model allocates only what its
//! own layers touch.
//!
//! Every buffer here is a [`Buffer`], which is what lets one `step` run on the
//! host or on a device: the activations of a device model never leave VRAM
//! between operators, and the step that drives them names no backend. A
//! scratch is allocated on the device the model was placed on, and an operator
//! that disagrees with it reports that rather than copying — see
//! [`ops::buffer`](crate::ops::buffer).

use crate::error::Result;
use crate::layers::{AttnScratch, ConvScratch, FfnScratch};
use crate::moe::MoeScratch;
use crate::ops::buffer::Buffer;
use crate::ops::placement::Device;

/// The buffers one [`Model::forward`](super::Model::forward) needs,
/// allocated once per call.
///
/// The fields are the crate's own, so `Model` can only be implemented inside
/// this crate; [`load`](super::load) is the registry of architectures.
pub struct Scratch {
    /// The residual stream.
    pub(crate) x: Buffer<f32>,
    /// A normalised copy of `x`, the input of a block.
    pub(crate) xn: Buffer<f32>,
    /// The output of a block, before it is added back into `x`.
    pub(crate) out: Buffer<f32>,
    /// The step's logits, where the LM head writes them.
    ///
    /// On a device this is the last buffer of the step and the only one read
    /// back, which is where a token's one synchronise happens.
    pub(crate) logits: Buffer<f32>,
    /// What the attention blocks work in.
    pub(crate) attn: AttnScratch,
    /// What the feed-forward blocks work in, dense or expert.
    pub(crate) ffn: FfnScratch,
    /// What the convolution blocks work in; empty unless the architecture has
    /// any.
    pub(crate) conv: ConvScratch,
    /// What the router works in; empty unless the architecture has MoE layers.
    pub(crate) moe: MoeScratch,
}

impl Scratch {
    /// Buffers for a model of these widths on `device`, attending over at
    /// most `max_positions` positions.
    ///
    /// Fails only if the device refuses an allocation. A session allocates
    /// one of these per forward call rather than per token, and a device one
    /// is the model's whole working set — 16 buffers for Qwen3-4B.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Device,
        hidden_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        vocab_size: usize,
        max_positions: usize,
    ) -> Result<Self> {
        Ok(Scratch {
            x: Buffer::zeros(device, hidden_size)?,
            xn: Buffer::zeros(device, hidden_size)?,
            out: Buffer::zeros(device, hidden_size)?,
            logits: Buffer::zeros(device, vocab_size)?,
            attn: AttnScratch::new(device, n_heads, n_kv_heads, head_dim, max_positions)?,
            ffn: FfnScratch::new(device, 1, intermediate_size)?,
            conv: ConvScratch::default(),
            moe: MoeScratch::default(),
        })
    }

    /// Adds room for one attention output gate per query head.
    pub fn with_head_gate(mut self, n_heads: usize) -> Self {
        self.attn = self.attn.with_head_gate(n_heads);
        self
    }

    /// Adds room for a short convolution over `channels` channels.
    pub fn with_short_conv(mut self, channels: usize) -> Self {
        self.conv = ConvScratch::new(channels);
        self
    }

    /// Adds room for a Mixture-of-Experts feed-forward block.
    ///
    /// An expert is the same gated block a dense layer has, so the chosen
    /// experts' branches go in `ffn`, one segment each; a model with MoE
    /// layers asks [`Scratch::new`] for no dense width and calls this
    /// instead.
    pub fn with_moe(
        mut self,
        device: &Device,
        hidden_size: usize,
        n_experts: usize,
        n_experts_used: usize,
        expert_ff_size: usize,
    ) -> Result<Self> {
        self.ffn = FfnScratch::new(device, n_experts_used, expert_ff_size)?;
        self.moe = MoeScratch::new(hidden_size, n_experts, n_experts_used);
        Ok(self)
    }
}

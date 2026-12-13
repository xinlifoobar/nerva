//! The buffers one forward pass works in.
//!
//! One concrete type, not an associated one, so that [`Model`](super::Model)
//! stays usable as `Arc<dyn Model>`. It therefore names the buffers of every
//! architecture — but each block's own buffers live with that block
//! ([`AttnScratch`], [`FfnScratch`], [`ConvScratch`], [`MoeScratch`]), and
//! this type only holds the residual stream and composes them. The blocks an
//! architecture does not have stay empty, so a model allocates only what its
//! own layers touch.

use crate::layers::{AttnScratch, ConvScratch, FfnScratch};
use crate::moe::MoeScratch;

/// The buffers one [`Model::forward`](super::Model::forward) needs,
/// allocated once per call.
///
/// The fields are the crate's own, so `Model` can only be implemented inside
/// this crate; [`load`](super::load) is the registry of architectures.
pub struct Scratch {
    /// The residual stream.
    pub(crate) x: Vec<f32>,
    /// A normalised copy of `x`, the input of a block.
    pub(crate) xn: Vec<f32>,
    /// The output of a block, before it is added back into `x`.
    pub(crate) out: Vec<f32>,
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
    /// Buffers for a model of these widths, attending over at most
    /// `max_positions` positions.
    pub fn new(
        hidden_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        max_positions: usize,
    ) -> Self {
        Scratch {
            x: vec![0.0; hidden_size],
            xn: vec![0.0; hidden_size],
            out: vec![0.0; hidden_size],
            attn: AttnScratch::new(n_heads, n_kv_heads, head_dim, max_positions),
            ffn: FfnScratch::new(1, intermediate_size),
            conv: ConvScratch::default(),
            moe: MoeScratch::default(),
        }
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
        hidden_size: usize,
        n_experts: usize,
        n_experts_used: usize,
        expert_ff_size: usize,
    ) -> Self {
        self.ffn = FfnScratch::new(n_experts_used, expert_ff_size);
        self.moe = MoeScratch::new(hidden_size, n_experts, n_experts_used);
        self
    }
}

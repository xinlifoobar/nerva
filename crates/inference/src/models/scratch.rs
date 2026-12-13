//! The buffers one forward pass works in.
//!
//! One concrete type, not an associated one, so that
//! [`Model`](super::Model) stays usable as `Arc<dyn Model>`. It therefore
//! names the buffers of every architecture; all but the first group are
//! opt-in, so a model allocates only what its own layers touch.

/// The buffers one [`Model::forward`](super::Model::forward) needs, allocated once per call.
///
/// Every architecture uses the first group. The mixer buffers after it stay
/// empty unless an architecture asks for them with [`Scratch::with_head_gate`]
/// or [`Scratch::with_short_conv`], so a model allocates only what its own
/// layers touch.
///
/// The fields are the crate's own, so `Model` can only be implemented
/// inside this crate; [`load`](super::load) is the registry of
/// architectures.
pub struct Scratch {
    /// The residual stream.
    pub(crate) x: Vec<f32>,
    /// A normalised copy of `x`, the input of a block.
    pub(crate) xn: Vec<f32>,
    /// The output of a block, before it is added back into `x`.
    pub(crate) out: Vec<f32>,
    /// Queries, `[n_heads][head_dim]`.
    pub(crate) q: Vec<f32>,
    /// Keys of this position, `[n_kv_heads][head_dim]`.
    pub(crate) k: Vec<f32>,
    /// Values of this position, `[n_kv_heads][head_dim]`.
    pub(crate) v: Vec<f32>,
    /// Attention output, `[n_heads][head_dim]`.
    pub(crate) attn: Vec<f32>,
    /// One row of scores per query head.
    pub(crate) scores: Vec<f32>,
    /// The feed-forward gate branch: one for a dense layer, one segment per
    /// chosen expert for an MoE layer.
    pub(crate) gate: Vec<f32>,
    /// The feed-forward up branch, sized like `gate`.
    pub(crate) up: Vec<f32>,
    /// One output gate per query head; empty unless the architecture gates
    /// attention heads.
    pub(crate) head_gate: Vec<f32>,
    /// A short convolution's input projection, B, C and x; empty unless the
    /// architecture has convolution layers.
    pub(crate) bcx: Vec<f32>,
    /// A short convolution's output, one value per channel; empty unless the
    /// architecture has convolution layers.
    pub(crate) conv: Vec<f32>,
    /// One router score per expert, then its softmax in place; empty unless
    /// the architecture has MoE layers.
    pub(crate) probs: Vec<f32>,
    /// The experts this token runs, best first.
    pub(crate) chosen: Vec<usize>,
    /// Their gate weights, in the same order.
    pub(crate) weights: Vec<f32>,
    /// Each chosen expert's output, `[n_experts_used][hidden_size]`, before
    /// they are combined.
    pub(crate) expert_out: Vec<f32>,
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
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        Scratch {
            x: vec![0.0; hidden_size],
            xn: vec![0.0; hidden_size],
            out: vec![0.0; hidden_size],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim],
            // One row of `max_positions` scores per query head.
            scores: vec![0.0; n_heads * max_positions],
            gate: vec![0.0; intermediate_size],
            up: vec![0.0; intermediate_size],
            head_gate: Vec::new(),
            bcx: Vec::new(),
            conv: Vec::new(),
            probs: Vec::new(),
            chosen: Vec::new(),
            weights: Vec::new(),
            expert_out: Vec::new(),
        }
    }

    /// Adds room for one attention output gate per query head.
    pub fn with_head_gate(mut self, n_heads: usize) -> Self {
        self.head_gate = vec![0.0; n_heads];
        self
    }

    /// Adds room for a short convolution over `channels` channels.
    pub fn with_short_conv(mut self, channels: usize) -> Self {
        self.bcx = vec![0.0; 3 * channels];
        self.conv = vec![0.0; channels];
        self
    }

    /// Adds room for a Mixture-of-Experts feed-forward block: the router's
    /// scores and the chosen experts' outputs.
    ///
    /// An expert is the same gated block a dense layer has, so the chosen
    /// experts' branches go in `gate` and `up`, one segment each; a model
    /// with MoE layers asks [`Scratch::new`] for no dense width and calls
    /// this instead.
    pub fn with_moe(
        mut self,
        hidden_size: usize,
        n_experts: usize,
        n_experts_used: usize,
        expert_ff_size: usize,
    ) -> Self {
        self.probs = vec![0.0; n_experts];
        self.chosen = vec![0; n_experts_used];
        self.weights = vec![0.0; n_experts_used];
        self.gate = vec![0.0; n_experts_used * expert_ff_size];
        self.up = vec![0.0; n_experts_used * expert_ff_size];
        self.expert_out = vec![0.0; n_experts_used * hidden_size];
        self
    }
}

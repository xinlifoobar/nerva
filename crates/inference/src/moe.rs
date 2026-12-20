//! Mixture-of-Experts feed-forward: a router that scores every expert, and
//! the few experts it picks.
//!
//! An MoE layer replaces the single feed-forward network with `n_experts`
//! smaller ones plus a router. Each token runs only `n_experts_used` of them,
//! so most of a layer's weights are never read for a given token. See
//! `docs/inference.md` for where those weights live and why the experts run
//! on the CPU.
//!
//! GGUF stacks a layer's experts into one tensor per projection, so an
//! expert's own matrix is an entry of it ([`Tensor::entry`]).

use crate::error::{Error, Result};
use crate::layers::{self, FfnScratch, matvec, swiglu};
use crate::load::{self, Matrix};
use crate::ops::buffer::Buffer;
use crate::ops::cpu;
use crate::weights::ModelSource;

/// Smallest positive normal `f16` (2^-14), the floor llama.cpp clamps the sum
/// of the chosen gate weights to before dividing by it. Kept the same so our
/// numerics stay comparable with its CPU backend.
const WEIGHT_SUM_FLOOR: f32 = 1.0 / 16384.0;

/// What the router works in: its scores, and what it chose.
///
/// The chosen experts' own branches are in [`FfnScratch`], because an expert
/// is the same gated block a dense layer has. Empty by default, so a model
/// without MoE layers allocates nothing.
#[derive(Debug, Default)]
pub(crate) struct MoeScratch {
    /// One router score per expert, then its softmax in place. [`top_k`]
    /// consumes it, so it is rewritten every call.
    probs: Vec<f32>,
    /// The experts this token runs, best first.
    chosen: Vec<usize>,
    /// Their gate weights, in the same order.
    weights: Vec<f32>,
    /// Each chosen expert's output, `[n_experts_used][hidden_size]`, before
    /// they are combined.
    expert_out: Vec<f32>,
}

impl MoeScratch {
    /// What the last [`MoeFfn::forward`] chose: the experts, best first, and
    /// their gate weights. Empty for a model without MoE layers.
    pub(crate) fn routed(&self) -> (&[usize], &[f32]) {
        (&self.chosen, &self.weights)
    }

    /// Buffers for a router over `n_experts` that picks `n_experts_used`.
    pub(crate) fn new(hidden_size: usize, n_experts: usize, n_experts_used: usize) -> Self {
        MoeScratch {
            probs: vec![0.0; n_experts],
            chosen: vec![0; n_experts_used],
            weights: vec![0.0; n_experts_used],
            expert_out: vec![0.0; n_experts_used * hidden_size],
        }
    }
}

/// One expert: the three matrices of a gated block.
///
/// Not a [`layers::Ffn`], although the arithmetic is the same one. An expert
/// is never run alone — the chosen experts' gate and up rows all go into a
/// single [`layers::matvecs_dyn`] call, which quantises `x` once and forks
/// the pool once for the rows of all of them — so what this needs is the
/// matrices, not a block that owns its own operators and placement.
#[derive(Debug)]
struct Expert {
    /// `[n_ff_exp, hidden]`.
    gate: Matrix,
    /// `[n_ff_exp, hidden]`.
    up: Matrix,
    /// `[hidden, n_ff_exp]`.
    down: Matrix,
}

/// One MoE feed-forward block: a layer's router and experts.
#[derive(Debug)]
pub(crate) struct MoeFfn {
    /// Router, `[n_experts, hidden_size]`.
    router: Matrix,
    /// Every expert, in file order. Each of its matrices points into the
    /// stacked tensor it came from, so splitting them costs no weight memory.
    experts: Vec<Expert>,
    n_experts_used: usize,
    n_ff_exp: usize,
}

impl MoeFfn {
    /// Loads layer `block`'s router and experts.
    pub(crate) fn load(
        src: &impl ModelSource,
        block: usize,
        hidden_size: usize,
        n_experts: usize,
        n_experts_used: usize,
        n_ff_exp: usize,
    ) -> Result<Self> {
        if n_experts_used > n_experts {
            return Err(Error::InvalidConfig(format!(
                "{n_experts_used} experts used is more than the {n_experts} a layer has"
            )));
        }
        let n = |s: &str| load::blk(block, s);
        let h = hidden_size;
        // GGUF stores the three projections of every expert stacked, gate and
        // up as `[expert][n_ff_exp][hidden]` and down as
        // `[expert][hidden][n_ff_exp]`.
        let gate = src.require_tensor(&n("ffn_gate_exps"), &[n_experts, n_ff_exp, h])?;
        let up = src.require_tensor(&n("ffn_up_exps"), &[n_experts, n_ff_exp, h])?;
        let down = src.require_tensor(&n("ffn_down_exps"), &[n_experts, h, n_ff_exp])?;
        let experts = (0..n_experts)
            .map(|e| {
                Ok(Expert {
                    gate: gate.entry(e)?,
                    up: up.entry(e)?,
                    down: down.entry(e)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MoeFfn {
            router: load::matrix(src, &n("ffn_gate_inp"), n_experts, h)?,
            experts,
            n_experts_used,
            n_ff_exp,
        })
    }

    /// Runs the block on `x`, into `out`, through the router's buffers and
    /// the experts' own.
    pub(crate) fn forward(
        &self,
        x: &Buffer<f32>,
        f: &mut FfnScratch,
        s: &mut MoeScratch,
        out: &mut Buffer<f32>,
    ) -> Result<()> {
        let (k, n_ff) = (self.n_experts_used, self.n_ff_exp);
        // Host slices throughout: the experts have no device kernel, so a
        // model with MoE layers keeps its buffers on the host and these
        // accessors only spell that out. See `ops::buffer`.
        let x = x.host()?;
        let out = out.host_mut()?;
        // Destructured so the scores and the branches are borrowed one by one.
        let MoeScratch {
            probs,
            chosen,
            weights,
            expert_out,
        } = s;
        let FfnScratch { gate, up } = f;
        let (gate, up) = (gate.host_mut()?, up.host_mut()?);
        let chosen = &mut chosen[..k];
        let weights = &mut weights[..k];

        let probs = &mut probs[..self.experts.len()];
        matvec(&self.router, x, probs);
        // Softmax over every expert, then pick among the probabilities: the
        // order llama.cpp and `transformers` both use.
        cpu::softmax(probs);
        top_k(probs, chosen, weights);
        normalise(weights);

        // The chosen experts' gate and up rows all read the same `x`, so they
        // go into one call: it quantises `x` once and forks the pool once for
        // every row of all of them.
        let gate = &mut gate[..k * n_ff];
        let up = &mut up[..k * n_ff];
        layers::matvecs_dyn(
            x,
            chosen
                .iter()
                .zip(gate.chunks_exact_mut(n_ff))
                .zip(up.chunks_exact_mut(n_ff))
                .flat_map(|((&e, gate), up)| {
                    let expert = &self.experts[e];
                    [(&expert.gate, gate), (&expert.up, up)]
                }),
        );

        for (gate, up) in gate.chunks_exact_mut(n_ff).zip(up.chunks_exact(n_ff)) {
            swiglu(gate, up);
        }

        // Each down projection has its own input, so these cannot share a
        // call. Every one is still row-parallel inside.
        let hidden = out.len();
        let expert_out = &mut expert_out[..k * hidden];
        for ((&e, gate), down) in chosen
            .iter()
            .zip(gate.chunks_exact(n_ff))
            .zip(expert_out.chunks_exact_mut(hidden))
        {
            matvec(&self.experts[e].down, gate, down);
        }

        // Combine in rank order, so the sum is the same every run.
        out.fill(0.0);
        for (&w, down) in weights.iter().zip(expert_out.chunks_exact(hidden)) {
            for (o, d) in out.iter_mut().zip(down) {
                *o += w * d;
            }
        }
        Ok(())
    }
}

/// Writes the indices of the `chosen.len()` largest values of `probs` into
/// `chosen`, largest first, and their values into `weights`.
///
/// Ties go to the lower index, as a descending sort by value would. `probs`
/// is left unusable: each chosen entry is set to minus infinity so the next
/// pass skips it.
fn top_k(probs: &mut [f32], chosen: &mut [usize], weights: &mut [f32]) {
    debug_assert!(chosen.len() <= probs.len());
    for (slot, weight) in chosen.iter_mut().zip(weights.iter_mut()) {
        let mut best = 0;
        // Strictly greater, so the first of equal values wins.
        for (e, &p) in probs.iter().enumerate() {
            if p > probs[best] {
                best = e;
            }
        }
        *slot = best;
        *weight = probs[best];
        probs[best] = f32::NEG_INFINITY;
    }
}

/// Divides `weights` by their sum, so the chosen experts' gates add to one.
fn normalise(weights: &mut [f32]) {
    let sum: f32 = weights.iter().sum();
    // A sum of zero would divide by zero; llama.cpp clamps the same way.
    let sum = sum.max(WEIGHT_SUM_FLOOR);
    for w in weights {
        *w /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_takes_the_largest_in_order() {
        let mut probs = [0.1f32, 0.5, 0.2, 0.5];
        let (mut chosen, mut weights) = ([0; 3], [0.0; 3]);
        top_k(&mut probs, &mut chosen, &mut weights);
        // Both 0.5s are picked, the lower index first.
        assert_eq!(chosen, [1, 3, 2]);
        assert_eq!(weights, [0.5, 0.5, 0.2]);
    }

    #[test]
    fn normalise_makes_weights_sum_to_one() {
        // Compared exactly, which holds for a reason rather than by luck:
        // these three f32s sum to exactly 1.0, so dividing by that sum
        // returns each one unchanged.
        let mut weights = [0.5f32, 0.3, 0.2];
        normalise(&mut weights);
        assert_eq!(weights.iter().sum::<f32>(), 1.0);
        assert_eq!(weights, [0.5, 0.3, 0.2]);
        let mut weights = [0.2f32, 0.2];
        normalise(&mut weights);
        assert_eq!(weights, [0.5, 0.5]);
        // An all-zero router does not divide by zero.
        let mut weights = [0.0f32, 0.0];
        normalise(&mut weights);
        assert!(weights.iter().all(|w| w.is_finite()));
    }
}

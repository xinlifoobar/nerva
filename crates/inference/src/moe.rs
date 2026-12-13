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
use crate::layers::{self, Matrix, matvec, swiglu};
use crate::ops::cpu;
use crate::weights::{ModelSource, TensorType};

/// Smallest positive normal `f16` (2^-14), the floor llama.cpp clamps the sum
/// of the chosen gate weights to before dividing by it. Kept the same so our
/// numerics stay comparable with its CPU backend.
const WEIGHT_SUM_FLOOR: f32 = 1.0 / 16384.0;

/// The buffers one [`MoeFfn::forward`] needs, reused by every token.
#[derive(Debug)]
pub(crate) struct MoeScratch {
    /// One router score per expert, then its softmax in place. [`top_k`]
    /// consumes it, so it is rewritten every call.
    probs: Vec<f32>,
    /// The chosen experts, best first.
    chosen: Vec<usize>,
    /// Their gate weights, in the same order.
    weights: Vec<f32>,
    /// The gate branch of each chosen expert, `[n_experts_used][n_ff_exp]`.
    gate: Vec<f32>,
    /// The up branch of each chosen expert, `[n_experts_used][n_ff_exp]`.
    up: Vec<f32>,
    /// The output of each chosen expert, `[n_experts_used][hidden_size]`.
    down: Vec<f32>,
}

impl MoeScratch {
    /// Buffers for a model of these widths.
    pub(crate) fn new(
        hidden_size: usize,
        n_experts: usize,
        n_experts_used: usize,
        n_ff_exp: usize,
    ) -> Self {
        MoeScratch {
            probs: vec![0.0; n_experts],
            chosen: vec![0; n_experts_used],
            weights: vec![0.0; n_experts_used],
            gate: vec![0.0; n_experts_used * n_ff_exp],
            up: vec![0.0; n_experts_used * n_ff_exp],
            down: vec![0.0; n_experts_used * hidden_size],
        }
    }
}

/// One expert's three projections.
#[derive(Debug)]
struct Expert {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// One MoE feed-forward block: a layer's router and experts.
#[derive(Debug)]
pub(crate) struct MoeFfn {
    /// Router, `[n_experts, hidden_size]`.
    router: Matrix,
    /// Every expert, in file order. Each matrix points into the stacked
    /// tensor it came from, so splitting them costs no weight memory.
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
        let n = |s: &str| layers::blk(block, s);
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
            router: layers::matrix(src, &n("ffn_gate_inp"), n_experts, h)?,
            experts,
            n_experts_used,
            n_ff_exp,
        })
    }

    /// Runs the block on `x`, into `out`.
    ///
    /// Returns the chosen experts, best first, and the gate weight of each,
    /// so a caller can record what was routed where.
    pub(crate) fn forward<'s>(
        &self,
        x: &[f32],
        s: &'s mut MoeScratch,
        out: &mut [f32],
    ) -> (&'s [usize], &'s [f32]) {
        let (k, n_ff) = (self.n_experts_used, self.n_ff_exp);
        let chosen = &mut s.chosen[..k];
        let weights = &mut s.weights[..k];

        let probs = &mut s.probs[..self.experts.len()];
        matvec(&self.router, x, probs);
        // Softmax over every expert, then pick among the probabilities: the
        // order llama.cpp and `transformers` both use.
        cpu::softmax(probs);
        top_k(probs, chosen, weights);
        normalise(weights);

        // The chosen experts' gate and up rows all read the same `x`, so they
        // go into one call: it quantises `x` once and forks the pool once for
        // every row of all of them.
        let gate = &mut s.gate[..k * n_ff];
        let up = &mut s.up[..k * n_ff];
        let mut mats = Vec::with_capacity(2 * k);
        for ((&e, gate), up) in chosen
            .iter()
            .zip(gate.chunks_exact_mut(n_ff))
            .zip(up.chunks_exact_mut(n_ff))
        {
            let expert = &self.experts[e];
            mats.push(as_matmul(&expert.gate, x, gate));
            mats.push(as_matmul(&expert.up, x, up));
        }
        cpu::matvecs(x, &mut mats);

        for (gate, up) in gate.chunks_exact_mut(n_ff).zip(up.chunks_exact(n_ff)) {
            swiglu(gate, up);
        }

        // Each down projection has its own input, so these cannot share a
        // call. Every one is still row-parallel inside.
        let down = &mut s.down[..k * out.len()];
        for ((&e, gate), down) in chosen
            .iter()
            .zip(gate.chunks_exact(n_ff))
            .zip(down.chunks_exact_mut(out.len()))
        {
            matvec(&self.experts[e].down, gate, down);
        }

        // Combine in rank order, so the sum is the same every run.
        out.fill(0.0);
        for (&w, down) in weights.iter().zip(down.chunks_exact(out.len())) {
            for (o, d) in out.iter_mut().zip(down) {
                *o += w * d;
            }
        }
        (chosen, weights)
    }
}

/// A weight matrix as [`cpu::matvecs`] takes it, with the shape check
/// [`matvec`] does.
fn as_matmul<'a>(
    m: &'a Matrix,
    x: &[f32],
    out: &'a mut [f32],
) -> (TensorType, &'a [u8], &'a mut [f32]) {
    debug_assert_eq!(m.shape(), [out.len(), x.len()]);
    (m.dtype(), m.bytes(), out)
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
        let mut weights = [0.5f32, 0.3, 0.2];
        normalise(&mut weights);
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

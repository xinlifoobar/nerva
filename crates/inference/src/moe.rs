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

use std::io::{self, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::error::{Error, Result};
use crate::layers::{self, Ffn, FfnScratch, matvec, swiglu};
use crate::load::{self, Matrix};
use crate::ops::cpu;
use crate::weights::ModelSource;

/// Smallest positive normal `f16` (2^-14), the floor llama.cpp clamps the sum
/// of the chosen gate weights to before dividing by it. Kept the same so our
/// numerics stay comparable with its CPU backend.
const WEIGHT_SUM_FLOOR: f32 = 1.0 / 16384.0;

/// What a run routed where: how often each expert was used, and
/// optionally every token's choice.
///
/// The counts are what M4's expert cache needs to start warm instead of
/// cold; the per-token detail is for looking at how routing moves over a
/// sequence. Recording takes `&self`, because [`Model::step`] does, so the
/// counts are atomics and the detail sits behind a mutex. Both are off a
/// model's path entirely unless one is attached.
///
/// [`Model::step`]: crate::models::Model::step
#[derive(Debug)]
pub struct RouteTrace {
    n_layers: usize,
    n_experts: usize,
    /// `[layer][expert]`, flattened.
    counts: Vec<AtomicU32>,
    /// Every recorded choice, flattened so a record costs no allocation.
    detail: Option<Mutex<Detail>>,
}

/// Every choice a run made, in the order it made them.
#[derive(Debug, Default)]
struct Detail {
    /// Experts per choice, from the first record.
    k: usize,
    /// Position in the sequence, one per record.
    pos: Vec<u32>,
    /// Layer, one per record.
    layer: Vec<u32>,
    /// The chosen experts, `k` per record.
    experts: Vec<u32>,
    /// Their gate weights, `k` per record.
    weights: Vec<f32>,
}

impl RouteTrace {
    /// Counts for a model with these many layers and experts per layer.
    ///
    /// Assumes every layer has the same number of experts, and every token
    /// the same number of chosen ones: the counts are one rectangle and
    /// [`write_counts`](RouteTrace::write_counts) lays it out row by row, and
    /// the detail stores `k` once for every record. An architecture that
    /// varies either per layer — shared experts, or layers that are not all
    /// MoE — needs this type widened before it can be traced.
    ///
    /// # Panics
    ///
    /// If either size is zero. A model's own sizes never are, because
    /// `Meta::int` rejects a zero, so this catches only a caller that made
    /// one up — and it catches it here rather than inside
    /// [`write_counts`](RouteTrace::write_counts), which lays the counts out
    /// one layer at a time and cannot do that in rows of nothing.
    pub fn new(n_layers: usize, n_experts: usize) -> Self {
        assert!(
            n_layers > 0 && n_experts > 0,
            "a routing trace needs at least one layer and one expert, got {n_layers} by {n_experts}"
        );
        RouteTrace {
            n_layers,
            n_experts,
            counts: (0..n_layers * n_experts)
                .map(|_| AtomicU32::new(0))
                .collect(),
            detail: None,
        }
    }

    /// Also keeps every token's choice, for [`RouteTrace::write_detail`].
    ///
    /// One record per layer per token, so this grows with the run; the
    /// counts alone do not.
    pub fn with_detail(mut self) -> Self {
        self.detail = Some(Mutex::new(Detail::default()));
        self
    }

    /// Records that layer `layer`, at sequence position `pos`, ran `experts`
    /// with these gate weights.
    pub(crate) fn record(&self, layer: usize, pos: usize, experts: &[usize], weights: &[f32]) {
        for &e in experts {
            // Saturating, so a run long enough to overflow a count reports
            // the maximum instead of wrapping to nothing.
            let slot = &self.counts[layer * self.n_experts + e];
            let _ = slot.try_update(Ordering::Relaxed, Ordering::Relaxed, |c| {
                Some(c.saturating_add(1))
            });
        }
        if let Some(detail) = &self.detail {
            // A poisoned mutex means another thread panicked while
            // recording; the trace is diagnostic, so carry on with what is
            // there rather than taking the model down with it.
            let mut d = detail.lock().unwrap_or_else(|e| e.into_inner());
            d.k = experts.len();
            d.pos.push(pos as u32);
            d.layer.push(layer as u32);
            d.experts.extend(experts.iter().map(|&e| e as u32));
            d.weights.extend_from_slice(weights);
        }
    }

    /// How many times layer `layer` ran expert `expert`.
    pub fn count(&self, layer: usize, expert: usize) -> u32 {
        self.counts[layer * self.n_experts + expert].load(Ordering::Relaxed)
    }

    /// Every count, summed.
    pub fn total(&self) -> u64 {
        self.counts
            .iter()
            .map(|c| u64::from(c.load(Ordering::Relaxed)))
            .sum()
    }

    /// Writes the counts as one JSON object: the two sizes, then
    /// `counts[layer][expert]`.
    ///
    /// Written by hand, because this crate has no JSON dependency and the
    /// shape is fixed.
    pub fn write_counts(&self, w: &mut impl Write) -> io::Result<()> {
        write!(
            w,
            "{{\"n_layers\":{},\"n_experts\":{},\"counts\":[",
            self.n_layers, self.n_experts
        )?;
        for (l, row) in self.counts.chunks_exact(self.n_experts).enumerate() {
            write!(w, "{}[", if l == 0 { "" } else { "," })?;
            for (e, c) in row.iter().enumerate() {
                write!(
                    w,
                    "{}{}",
                    if e == 0 { "" } else { "," },
                    c.load(Ordering::Relaxed)
                )?;
            }
            write!(w, "]")?;
        }
        writeln!(w, "]}}")
    }

    /// Writes every recorded choice as JSON Lines, one record per line.
    ///
    /// Writes nothing if the trace was not built with
    /// [`with_detail`](RouteTrace::with_detail).
    pub fn write_detail(&self, w: &mut impl Write) -> io::Result<()> {
        let Some(detail) = &self.detail else {
            return Ok(());
        };
        let d = detail.lock().unwrap_or_else(|e| e.into_inner());
        for (i, (&pos, &layer)) in d.pos.iter().zip(&d.layer).enumerate() {
            write!(w, "{{\"pos\":{pos},\"layer\":{layer},\"experts\":[")?;
            let experts = &d.experts[i * d.k..][..d.k];
            let weights = &d.weights[i * d.k..][..d.k];
            for (j, e) in experts.iter().enumerate() {
                write!(w, "{}{e}", if j == 0 { "" } else { "," })?;
            }
            write!(w, "],\"weights\":[")?;
            for (j, x) in weights.iter().enumerate() {
                write!(w, "{}{x}", if j == 0 { "" } else { "," })?;
            }
            writeln!(w, "]}}")?;
        }
        Ok(())
    }
}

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

/// One MoE feed-forward block: a layer's router and experts.
#[derive(Debug)]
pub(crate) struct MoeFfn {
    /// Router, `[n_experts, hidden_size]`.
    router: Matrix,
    /// Every expert, in file order. An expert is the same SwiGLU block a
    /// dense layer has; each of its matrices points into the stacked tensor
    /// it came from, so splitting them costs no weight memory.
    experts: Vec<Ffn>,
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
                Ok(Ffn {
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
        x: &[f32],
        f: &mut FfnScratch,
        s: &mut MoeScratch,
        out: &mut [f32],
    ) {
        let (k, n_ff) = (self.n_experts_used, self.n_ff_exp);
        // Destructured so the scores and the branches are borrowed one by one.
        let MoeScratch {
            probs,
            chosen,
            weights,
            expert_out,
        } = s;
        let FfnScratch { gate, up } = f;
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

    /// A trace with no detail records counts and writes an empty detail file.
    #[test]
    fn trace_counts_every_use() {
        let t = RouteTrace::new(2, 4);
        t.record(0, 0, &[3, 1], &[0.6, 0.4]);
        t.record(1, 0, &[3, 3], &[0.5, 0.5]);
        t.record(0, 1, &[3, 0], &[0.9, 0.1]);
        assert_eq!((t.count(0, 3), t.count(0, 1), t.count(0, 0)), (2, 1, 1));
        // The same expert twice in one call counts twice.
        assert_eq!(t.count(1, 3), 2);
        assert_eq!(t.count(1, 0), 0);
        assert_eq!(t.total(), 6);

        let mut out = Vec::new();
        t.write_counts(&mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "{\"n_layers\":2,\"n_experts\":4,\"counts\":[[1,1,0,2],[0,0,0,2]]}\n"
        );

        let mut out = Vec::new();
        t.write_detail(&mut out).unwrap();
        assert!(out.is_empty(), "no detail was asked for");
    }

    /// With detail, every call is one JSON Lines record.
    #[test]
    fn trace_detail_is_one_line_per_call() {
        let t = RouteTrace::new(2, 4).with_detail();
        t.record(0, 0, &[3, 1], &[0.75, 0.25]);
        t.record(1, 7, &[0, 2], &[0.5, 0.5]);

        let mut out = Vec::new();
        t.write_detail(&mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "{\"pos\":0,\"layer\":0,\"experts\":[3,1],\"weights\":[0.75,0.25]}\n\
             {\"pos\":7,\"layer\":1,\"experts\":[0,2],\"weights\":[0.5,0.5]}\n"
        );
        // Detail does not replace the counts.
        assert_eq!(t.total(), 4);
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

    #[test]
    #[should_panic = "at least one layer and one expert"]
    fn a_trace_of_no_experts_is_refused_when_it_is_built() {
        RouteTrace::new(2, 0);
    }
}

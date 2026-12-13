//! What a run routed where.
//!
//! Separate from [`crate::moe`] because it is observation, not arithmetic:
//! [`MoeFfn::forward`](crate::moe::MoeFfn::forward) never touches a trace,
//! and a model that was given one reads the router's choice out of the
//! scratch buffers afterwards. Keeping it apart also keeps the atomics and
//! the mutex off the forward path's page.

use std::io::{self, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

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

    /// Writes one line saying how much of the model the run touched and
    /// where it concentrated.
    ///
    /// The counts answer this too, but only through a script; the `generate`
    /// tool prints this beside its timings, so a run says something about its
    /// routing without one. Ties for the hottest go to the lower layer, then
    /// the lower expert, the way the router's own top-k breaks them.
    pub fn write_summary(&self, w: &mut impl Write) -> io::Result<()> {
        let count = |c: &AtomicU32| c.load(Ordering::Relaxed);
        let used = self.counts.iter().filter(|c| count(c) > 0).count();
        let mut hottest = 0;
        for (i, c) in self.counts.iter().enumerate() {
            if count(c) > count(&self.counts[hottest]) {
                hottest = i;
            }
        }
        writeln!(
            w,
            "routing: {} expert uses, {used}/{} (layer, expert) slots touched, \
             hottest L{}/E{} {}x",
            self.total(),
            self.counts.len(),
            hottest / self.n_experts,
            hottest % self.n_experts,
            count(&self.counts[hottest]),
        )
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn summary_names_the_hottest_slot() {
        let t = RouteTrace::new(2, 4);
        t.record(0, 0, &[3, 1], &[0.6, 0.4]);
        t.record(1, 0, &[3, 3], &[0.5, 0.5]);
        t.record(0, 1, &[3, 0], &[0.9, 0.1]);

        let mut out = Vec::new();
        t.write_summary(&mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "routing: 6 expert uses, 4/8 (layer, expert) slots touched, hottest L0/E3 2x\n"
        );
    }

    /// A trace of a run that routed nothing still writes a line.
    #[test]
    fn summary_of_an_empty_run_is_all_zeroes() {
        let mut out = Vec::new();
        RouteTrace::new(2, 4).write_summary(&mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "routing: 0 expert uses, 0/8 (layer, expert) slots touched, hottest L0/E0 0x\n"
        );
    }

    #[test]
    #[should_panic = "at least one layer and one expert"]
    fn a_trace_of_no_experts_is_refused_when_it_is_built() {
        RouteTrace::new(2, 0);
    }
}

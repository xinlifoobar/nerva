//! RMSNorm plus NeoX RoPE over a projection's heads, on every implementation
//! the crate has.
//!
//! Shaped like `benches/matvec.rs`, and for the same two reasons: a table of
//! arms makes adding an implementation a row rather than a branch, and every
//! arm is checked against the first before any of them is timed, because a
//! kernel that is wrong is also, usually, fast.
//!
//! What the numbers mean here is **not** a bandwidth figure, unlike the matvec
//! bench. This operation touches one activation — tens of kilobytes at most —
//! so nothing in it is memory bound. `Throughput::Bytes` is set to the bytes a
//! call moves (the heads in and the heads out, plus the norm weight) so that
//! the two shapes are comparable to each other, but the figure to read is the
//! wall time: at these sizes a `cuda/*` arm is dominated by the upload, the
//! launch and the synchronise, and the comparison worth having is against the
//! CPU arm's few microseconds.
//!
//! Scope, as in the matvec bench, is what a token pays: a `cuda/*` arm times
//! the copy over, the launch, the copy back and the synchronise, because that
//! is the only scope comparable to a CPU arm. A kernel-only span needs CUDA
//! events inside the wrapper and is a separate arm when the `profiling`
//! feature exists.
//!
//! The CPU arm composes `cpu::rms_norm_inplace` and `cpu::rope_neox_factors`
//! rather than calling `layers::qk_norm_rope`, which is `pub(crate)`: this is
//! the same loop over `chunks_exact_mut`, and widening that function's
//! visibility for a benchmark would be an API item that exists for a bench.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use inference::ops::cpu;

/// Qwen3's RoPE base and RMSNorm epsilon, so the arms do the arithmetic a real
/// model asks for.
const THETA: f32 = 1_000_000.0;
const EPS: f32 = 1e-6;

/// A position well into a context, so the angles are not the small ones near
/// zero and the double-precision path is exercised.
const POS: usize = 4096;

/// What an arm does: normalise and rotate `heads` in place for position `pos`.
type Run = Box<dyn Fn(&mut [f32], usize)>;

/// One way to compute it, whatever it runs on.
struct Arm {
    /// Backend and kernel, as criterion will label it: `cuda/qk_norm_rope`.
    name: &'static str,
    run: Run,
}

/// Deterministic values in `[-1, 1)`, from the same generator the crate's unit
/// tests use. A bench must not depend on a random seed, and zeros would make
/// every arm agree for the wrong reason.
fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// Fails loudly if two arms disagree by more than f32 reordering explains, and
/// if the reference is degenerate — an all-zero output would otherwise let a
/// broken arm pass.
///
/// `1e-5 * expected.abs().max(1.0)` is enough here, unlike in the matvec
/// bench: the only reduction is the mean square over `head_dim` elements, two
/// orders shorter than an LM head row, and the angle is computed in double on
/// both sides.
fn check(name: &str, got: &[f32], want: &[f32]) {
    assert!(
        want.iter().any(|v| v.abs() > 1e-3),
        "reference output is degenerate, so agreement would prove nothing"
    );
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = 1e-5 * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{name} disagrees at {i}: {g} vs {w} (tolerance {tol:.2e})"
        );
    }
}

/// Every arm available in this build, for `n_heads` heads of `head_dim`.
///
/// The norm weight is moved into each closure, so a device arm uploads it once
/// here rather than per iteration — it is a load-time cost in the engine too.
fn arms(n_heads: usize, head_dim: usize, norm: Vec<f32>) -> Vec<Arm> {
    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: {
            let norm = norm.clone();
            Box::new(move |heads, pos| {
                for head in heads.chunks_exact_mut(head_dim) {
                    cpu::rms_norm_inplace(head, &norm, EPS);
                    cpu::rope_neox_factors(head, pos, THETA, None);
                }
            })
        },
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, qk_norm_rope::QkNormRope};

        // A machine with the feature compiled in but no usable device still
        // benchmarks the CPU arm rather than failing.
        match Cuda::new(0)
            .and_then(|cuda| QkNormRope::new(&cuda, n_heads, head_dim, &norm, EPS, THETA))
        {
            Ok(gpu) => arms.push(Arm {
                name: "cuda/qk_norm_rope",
                run: Box::new(move |heads, pos| gpu.run(heads, pos).expect("qk_norm_rope")),
            }),
            Err(e) => eprintln!("no cuda arm: {e}"),
        }
    }

    // The head count is only read when there is a device to upload to.
    #[cfg(not(feature = "cuda"))]
    let _ = n_heads;

    arms
}

fn bench(c: &mut Criterion) {
    // Qwen3-0.6B's Q projection, then Qwen3-30B-A3B's, both at the head_dim of
    // 128 the family uses. The two differ only in head count, which is what
    // the grid is, so a figure that is really launch overhead shows up as the
    // two being the same rather than as one plausible number.
    for (n_heads, head_dim) in [(16usize, 128usize), (32, 128)] {
        let norm = values(head_dim, 3);
        let input = values(n_heads * head_dim, 1);
        let arms = arms(n_heads, head_dim, norm);

        let mut reference: Option<Vec<f32>> = None;
        for arm in &arms {
            let mut heads = input.clone();
            (arm.run)(&mut heads, POS);
            match &reference {
                None => reference = Some(heads),
                Some(want) => check(arm.name, &heads, want),
            }
        }

        let mut group = c.benchmark_group(format!("qk_norm_rope/{n_heads}x{head_dim}"));
        // The heads in and back out, plus the norm weight: the bytes a call
        // moves. Not a bandwidth figure at this size; see the module comment.
        let bytes = (2 * n_heads * head_dim + head_dim) * size_of::<f32>();
        group.throughput(Throughput::Bytes(bytes as u64));
        for arm in &arms {
            group.bench_function(BenchmarkId::from_parameter(arm.name), |b| {
                // Each iteration starts from the same input: the operation is
                // in place, so iterating on its own output would rotate an
                // already rotated head.
                b.iter_batched_ref(
                    || input.clone(),
                    |heads| (arm.run)(black_box(heads), black_box(POS)),
                    criterion::BatchSize::SmallInput,
                );
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);

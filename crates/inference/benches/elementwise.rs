//! The elementwise binary operations a decode step runs, on every
//! implementation the crate has.
//!
//! Shaped like `benches/rms_norm.rs`, and for the same two reasons: a table of
//! arms makes adding an implementation a row rather than a branch, and every
//! arm is checked against the first before any of them is timed, because a
//! kernel that is wrong is also, usually, fast.
//!
//! The figure to read is wall time, not throughput. A hidden-2560 residual is
//! 20 KiB in and 10 KiB out — three orders below anything this device is
//! bandwidth-bound on — so a `cuda/*` arm here is its two uploads, its launch,
//! its readback and its synchronise, and nothing else. `Throughput::Bytes` is
//! set to the bytes a call moves only so the shapes are comparable to one
//! another.
//!
//! Scope, as in the other benches: a `cuda/*` arm times the copies over, the
//! launch, the copy back and the synchronise, because that is the only scope
//! comparable to a CPU arm. What this bench is for is showing how much of the
//! GPU number is fixed cost, which is the measurement that decides whether
//! these kernels ever need fusing into their neighbours.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use inference::ops::cpu;

/// What an arm does: apply the operation to `a` in place, reading `b`.
type Run = Box<dyn Fn(&mut [f32], &[f32])>;

/// One way to compute it, whatever it runs on.
struct Arm {
    /// Backend and kernel, as criterion will label it: `cuda/add`.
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

/// Every arm of the residual add available in this build, for vectors of `n`.
///
/// `layers::add` is `pub(crate)`, so the CPU arm writes the loop out. It is
/// one line, and widening that function's visibility for a benchmark would be
/// an API item that exists for a bench.
fn add_arms(n: usize) -> Vec<Arm> {
    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: Box::new(|a: &mut [f32], b: &[f32]| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }),
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, elementwise::Elementwise};

        // A machine with the feature compiled in but no usable device still
        // benchmarks the CPU arm rather than failing.
        match Cuda::new(0).and_then(|cuda| Elementwise::add(&cuda, n)) {
            Ok(gpu) => arms.push(Arm {
                name: "cuda/add",
                run: Box::new(move |a, b| gpu.run(a, b).expect("add")),
            }),
            Err(e) => eprintln!("no cuda add arm: {e}"),
        }
    }

    // The length is only read when there is a device to upload to.
    let _ = n;

    arms
}

/// Every arm of the FFN gate available in this build, for vectors of `n`.
///
/// `layers::swiglu` is `pub(crate)` like `layers::add`, so the CPU arm writes
/// the loop out over the public `cpu::silu`.
fn swiglu_arms(n: usize) -> Vec<Arm> {
    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: Box::new(|gate: &mut [f32], up: &[f32]| {
            for (g, u) in gate.iter_mut().zip(up) {
                *g = cpu::silu(*g) * u;
            }
        }),
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, elementwise::Elementwise};

        match Cuda::new(0).and_then(|cuda| Elementwise::swiglu(&cuda, n)) {
            Ok(gpu) => arms.push(Arm {
                name: "cuda/swiglu",
                run: Box::new(move |gate, up| gpu.run(gate, up).expect("swiglu")),
            }),
            Err(e) => eprintln!("no cuda swiglu arm: {e}"),
        }
    }

    // The length is only read when there is a device to upload to.
    let _ = n;

    arms
}

fn bench(c: &mut Criterion) {
    // Qwen3-4B's hidden size, where the residual is added, and its FFN width,
    // where the gate runs. Both operations are timed at both lengths: the grid
    // scales with the length, so a figure that is really launch overhead shows
    // up as the two being the same rather than as one plausible number.
    for n in [2560usize, 9728] {
        let a0 = values(n, 1);
        let b = values(n, 3);

        for (op, arms) in [("add", add_arms(n)), ("swiglu", swiglu_arms(n))] {
            let mut reference: Option<Vec<f32>> = None;
            for arm in &arms {
                let mut a = a0.clone();
                (arm.run)(&mut a, &b);
                match &reference {
                    None => reference = Some(a),
                    Some(want) => check(arm.name, &a, want),
                }
            }

            let mut group = c.benchmark_group(format!("{op}/{n}"));
            // Both vectors in and one back out: the bytes a call moves. Not a
            // bandwidth figure at this size; see the module comment.
            let bytes = 3 * n * size_of::<f32>();
            group.throughput(Throughput::Bytes(bytes as u64));
            for arm in &arms {
                group.bench_function(BenchmarkId::from_parameter(arm.name), |bencher| {
                    // Each iteration starts from the same input: the operation
                    // is in place, so iterating on its own output would
                    // accumulate.
                    bencher.iter_batched_ref(
                        || a0.clone(),
                        |a| (arm.run)(black_box(a), black_box(&b)),
                        criterion::BatchSize::SmallInput,
                    );
                });
            }
            group.finish();
        }
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);

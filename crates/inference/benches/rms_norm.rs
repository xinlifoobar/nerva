//! RMS normalisation of one activation vector, on every implementation the
//! crate has.
//!
//! Shaped like `benches/qk_norm_rope.rs`, and for the same two reasons: a
//! table of arms makes adding an implementation a row rather than a branch,
//! and every arm is checked against the first before any of them is timed,
//! because a kernel that is wrong is also, usually, fast.
//!
//! The figure to read is wall time, not throughput. A hidden-2560 vector is
//! 10 KiB in and 10 KiB out — three orders below anything this device is
//! bandwidth-bound on — so a `cuda/*` arm here is its upload, its launch and
//! its synchronise, and nothing else. `Throughput::Bytes` is set to the bytes
//! a call moves only so the shapes are comparable to one another.
//!
//! Scope, as in the other benches: a `cuda/*` arm times the copy over, the
//! launch, the copy back and the synchronise, because that is the only scope
//! comparable to a CPU arm. What this bench is for is showing how much of the
//! GPU number is fixed cost, which is the measurement that decides whether
//! this kernel ever needs fusing into the matvec after it.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use inference::ops::cpu;

/// Qwen3's RMSNorm epsilon, so the arms do the arithmetic a real model asks
/// for.
const EPS: f32 = 1e-6;

/// What an arm does: normalise `x` into `out`.
type Run = Box<dyn Fn(&[f32], &mut [f32])>;

/// One way to compute it, whatever it runs on.
struct Arm {
    /// Backend and kernel, as criterion will label it: `cuda/rms_norm`.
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

/// Every arm available in this build, for vectors of `n`.
///
/// The norm weight is moved into each closure, so a device arm uploads it once
/// here rather than per iteration — it is a load-time cost in the engine too.
fn arms(n: usize, weight: Vec<f32>) -> Vec<Arm> {
    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: {
            let weight = weight.clone();
            Box::new(move |x, out| cpu::rms_norm(x, &weight, EPS, out))
        },
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, rms_norm::RmsNorm};

        // A machine with the feature compiled in but no usable device still
        // benchmarks the CPU arm rather than failing.
        match Cuda::new(0).and_then(|cuda| RmsNorm::new(&cuda, &weight, EPS)) {
            Ok(gpu) => arms.push(Arm {
                name: "cuda/rms_norm",
                run: Box::new(move |x, out| gpu.run(x, out).expect("rms_norm")),
            }),
            Err(e) => eprintln!("no cuda arm: {e}"),
        }
    }

    // The length is only read when there is a device to upload to.
    let _ = n;

    arms
}

fn bench(c: &mut Criterion) {
    // Qwen3-0.6B, Qwen3-4B and Qwen3-8B's hidden sizes. The grid is one block
    // whatever the length, so a figure that is really launch overhead shows up
    // as the three being the same rather than as one plausible number.
    for n in [1024usize, 2560, 4096] {
        let weight = values(n, 3);
        let input = values(n, 1);
        let arms = arms(n, weight);

        let mut reference: Option<Vec<f32>> = None;
        for arm in &arms {
            let mut out = vec![0.0; n];
            (arm.run)(&input, &mut out);
            match &reference {
                None => reference = Some(out),
                Some(want) => check(arm.name, &out, want),
            }
        }

        let mut group = c.benchmark_group(format!("rms_norm/{n}"));
        // The vector in, the vector out and the weight: the bytes a call
        // moves. Not a bandwidth figure at this size; see the module comment.
        let bytes = 3 * n * size_of::<f32>();
        group.throughput(Throughput::Bytes(bytes as u64));
        for arm in &arms {
            group.bench_function(BenchmarkId::from_parameter(arm.name), |b| {
                let mut out = vec![0.0; n];
                b.iter(|| (arm.run)(black_box(&input), black_box(&mut out)));
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);

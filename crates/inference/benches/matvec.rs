//! `out = W · x` on every implementation the crate has, over one shared weight.
//!
//! Two things come out of this bench, and the second is why it is a table of
//! arms rather than two hard-coded cases.
//!
//! **An achieved memory bandwidth.** `Throughput::Bytes` is set to the weight's
//! size, so criterion reports bytes per second directly. A `Q4_0` matvec reads
//! every weight exactly once and reuses nothing, so that figure *is* the
//! achieved bandwidth of whichever memory the weight lives in — host DRAM for a
//! `cpu/*` arm, VRAM for a `cuda/*` one. `docs/inference-profiling.md` lists
//! the host figure as unverified and load-bearing; this is where it comes from.
//!
//! **A comparison between implementations of one operation.** The GPU will have
//! several matvecs before long — a `Q8_0` sibling, and whatever variants the
//! roofline work turns up — so an arm is a name and a closure, and adding one
//! is a row. Each arm runs the same input and is checked against the first for
//! agreement before any of them is timed: a kernel that is wrong is also,
//! usually, fast.
//!
//! Scope matters when reading the numbers. A `cuda/*` arm here times **what a
//! token pays** — quantise, upload, launch, read back, synchronise — because
//! that is the only scope comparable to a CPU arm. The kernel-only span
//! belongs against the roofline band instead, and measuring it needs CUDA
//! events inside `Matvec`, which is the `profiling` feature that is still not
//! built. When it is, it is one more arm.
//!
//! Absent for the same reason: a `cpu/scalar` arm. `ops::cpu::matvec` picks the
//! AVX2 path at run time and `ops::cpu::simd` is private, so the scalar
//! reference is not reachable from a bench, and widening the API to reach it
//! would be a public item that exists for a benchmark.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use inference::ops::cpu;
use inference::weights::TensorType;

/// Weight type every arm reads. `Q4_0` is what the GPU kernel takes and what
/// the measured models are quantised to.
const DTYPE: TensorType = TensorType::Q4_0;

/// What an arm does: `out = W · x` for the weight it captured at construction.
type Run = Box<dyn Fn(&[f32], &mut [f32])>;

/// One way to compute `out = W · x`, whatever it runs on.
struct Arm {
    /// Backend and kernel, as criterion will label it: `cuda/matvec_q4_0`.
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

/// A `[rows, cols]` `Q4_0` weight: an f16 scale then 16 nibble-pair bytes per
/// 32 elements, which is the layout `TensorType::Q4_0` documents.
fn weight(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let blocks = rows * (cols / DTYPE.block_size());
    let mut w = Vec::with_capacity(blocks * DTYPE.block_bytes());
    let mut state = seed.wrapping_mul(2_246_822_519).wrapping_add(1);
    for _ in 0..blocks {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // A scale near 1, varied per block so the f16 decode is exercised
        // rather than constant-folded by the reader.
        let scale = half::f16::from_f32(0.5 + (state >> 24) as f32 / 512.0);
        w.extend_from_slice(&scale.to_bits().to_le_bytes());
        for _ in 0..DTYPE.block_bytes() - 2 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            w.push((state >> 16) as u8);
        }
    }
    w
}

/// Fails loudly if two arms disagree by more than f32 reordering explains, and
/// if the reference is degenerate — all-zero outputs would otherwise let a
/// broken arm pass.
///
/// `ops::testing::assert_close`'s `1e-5 * expected.abs().max(1.0)` is **too
/// tight here**, and the reason is the row length rather than a bad kernel: the
/// unit tests reduce tens of terms, a real LM head row reduces `cols` of them,
/// and summing the same products in two different orders diverges roughly as
/// `sqrt(n)`. Measured on this machine at `cols = 2048`, CPU against GPU: the
/// worst relative disagreement was **5.6e-5**, against a `1e-5` allowance. So
/// the bound scales with the row, which keeps it a real check — it is still
/// four orders tighter than any wrong unpacking would land.
fn check(name: &str, cols: usize, got: &[f32], want: &[f32]) {
    assert!(
        want.iter().any(|v| v.abs() > 1e-3),
        "reference output is degenerate, so agreement would prove nothing"
    );
    let scale = 1e-5 * (cols as f32).sqrt();
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = scale * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{name} disagrees at row {i}: {g} vs {w} (tolerance {tol:.2e})"
        );
    }
}

/// Every arm available in this build, for a weight of `[rows, cols]`.
///
/// The weight is moved into each closure, so a device arm uploads it once here
/// rather than per iteration — the upload is a load-time cost in the engine too.
fn arms(rows: usize, cols: usize, w: Vec<u8>) -> Vec<Arm> {
    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: {
            let w = w.clone();
            Box::new(move |x, out| cpu::matvec(DTYPE, &w, x, out))
        },
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, matvec::Matvec};

        // A machine with the feature compiled in but no usable device still
        // benchmarks the CPU arm rather than failing.
        match Cuda::new(0).and_then(|cuda| Matvec::new(&cuda, DTYPE, &w, rows, cols)) {
            Ok(gpu) => arms.push(Arm {
                name: "cuda/matvec_q4_0",
                run: Box::new(move |x, out| gpu.matvec(x, out).expect("matvec")),
            }),
            Err(e) => eprintln!("no cuda arm: {e}"),
        }
    }

    // The shape is only read when there is a device to upload to.
    #[cfg(not(feature = "cuda"))]
    let _ = (rows, cols);

    arms
}

fn bench(c: &mut Criterion) {
    // The real LM head of Qwen3-30B-A3B, then one an order of magnitude
    // smaller, so a figure that is really a cache effect shows up as the two
    // disagreeing rather than as one plausible number.
    for (rows, cols) in [(151_936usize, 2048usize), (4096, 2048)] {
        let bytes = DTYPE
            .bytes_for(rows * cols)
            .expect("a whole number of blocks");
        let x = values(cols, 1);
        let arms = arms(rows, cols, weight(rows, cols, 2));

        let mut reference: Option<Vec<f32>> = None;
        for arm in &arms {
            let mut out = vec![0.0; rows];
            (arm.run)(&x, &mut out);
            match &reference {
                None => reference = Some(out),
                Some(want) => check(arm.name, cols, &out, want),
            }
        }

        let mut group = c.benchmark_group(format!("matvec_q4_0/{rows}x{cols}"));
        // Weight bytes per call, so criterion's throughput line is the
        // achieved read bandwidth.
        group.throughput(Throughput::Bytes(bytes as u64));
        for arm in &arms {
            let mut out = vec![0.0; rows];
            group.bench_function(BenchmarkId::from_parameter(arm.name), |b| {
                b.iter(|| (arm.run)(black_box(&x), black_box(&mut out)));
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);

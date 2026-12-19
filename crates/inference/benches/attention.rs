//! Decode-time attention on every implementation the crate has, swept over
//! context length.
//!
//! Same shape as `benches/matvec.rs` — a table of named arms, each checked
//! against the first before any of them is timed, because a kernel that is
//! wrong is also, usually, fast — and the same two things come out of it.
//!
//! **An achieved memory bandwidth.** `Throughput::Bytes` is set to the KV
//! bytes a call reads: `n_positions * n_kv_heads * head_dim * 4` for the keys
//! and the same again for the values. Decode attention reads each of them
//! exactly once per token and reuses nothing across positions, so that figure
//! is the achieved read bandwidth of whichever memory the cache lives in.
//!
//! **A comparison between implementations**, swept over context rather than
//! measured at one point. Attention's cost is a function of how much cache
//! there is: 128 positions is a short chat turn and 4096 is a long one, and a
//! single arm at a single length would hide the slope entirely. That slope is
//! the whole reason the operation matters.
//!
//! Two scope caveats, both of which make the numbers read worse than the
//! engine will:
//!
//! - The `cuda` arm times **what a token pays today**: uploading the cache,
//!   launching, reading back, synchronising. The upload is the larger half at
//!   long contexts and it is temporary — the cache belongs in device memory,
//!   appended to in place — but it is what the code does, so it is what is
//!   timed. The kernel-only span belongs against the roofline band and needs
//!   CUDA events inside `Attention` to measure.
//! - The `cpu` arm is **serial**, while `layers::attention` runs one rayon
//!   task per head. `layers` is private and rayon is not a dev-dependency, so
//!   the arm is rebuilt here from the public `ops::cpu` primitives the real
//!   one calls. Divide its time by the core count to guess at the real CPU
//!   path; do not read it as the engine's number.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rayon::prelude::*;

use inference::ops::cpu;

/// Qwen3-30B-A3B's attention shape: 32 query heads over 4 kv heads, 128 wide.
const N_HEADS: usize = 32;
const N_KV_HEADS: usize = 4;
const HEAD_DIM: usize = 128;

/// What an arm does: attention of `q` over `n_positions` of the keys and
/// values it captured, into `out`.
type Run = Box<dyn Fn(&[f32], &mut [f32])>;

/// One way to compute decode attention, whatever it runs on.
struct Arm {
    /// Backend and kernel, as criterion will label it:
    /// `cuda/attention_decode`.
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

/// `layers::attention` rebuilt from the public primitives it calls, **one
/// rayon task per head, as the real one does**.
///
/// It is rebuilt rather than called because `layers` is private to the crate
/// and a bench is a separate target. Rebuilding it serially would have been
/// easier and would have made every GPU arm look better than it is — the same
/// trap as benchmarking against `ops::cpu`'s scalar reference, which
/// `docs/inference-profiling.md` warns about from the other direction. The
/// head loop, the grouped-query offset and the score stride are copied from
/// the original so the two stay comparable; if `layers::attention` changes,
/// this has to follow, and the agreement check is what catches it.
fn cpu_attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    n_positions: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let hd = HEAD_DIM;
    let group = N_HEADS / N_KV_HEADS;
    let scale = 1.0 / (hd as f32).sqrt();
    let kv_stride = N_KV_HEADS * hd;
    let n_scores = scores.len() / N_HEADS;
    q.par_chunks_exact(hd)
        .zip(out.par_chunks_exact_mut(hd))
        .zip(scores.par_chunks_exact_mut(n_scores))
        .enumerate()
        .for_each(|(h, ((q, out), scores))| {
            let kv_off = (h / group) * hd;
            let scores = &mut scores[..n_positions];
            for (t, score) in scores.iter_mut().enumerate() {
                *score = cpu::dot(q, &keys[t * kv_stride + kv_off..][..hd]) * scale;
            }
            cpu::softmax(scores);
            out.fill(0.0);
            for (t, &p) in scores.iter().enumerate() {
                let v = &values[t * kv_stride + kv_off..][..hd];
                for (o, v) in out.iter_mut().zip(v) {
                    *o += p * v;
                }
            }
        });
}

/// Fails loudly if two arms disagree by more than f32 reordering explains, and
/// if the reference is degenerate — all-zero outputs would otherwise let a
/// broken arm pass.
///
/// `ops::testing::assert_close`'s flat `1e-5` is too tight at these lengths,
/// and the reason is the reduction rather than a bad kernel: summing the same
/// products in two orders diverges roughly as `sqrt(n)`, and the matvec work
/// measured a worst relative disagreement of 5.6e-5 at length 2048 against
/// that allowance. Attention reduces `head_dim` for a score and `n_positions`
/// for an output element, so the longer of the two sets the bound. It is still
/// four orders tighter than any wrong indexing would land.
fn check(name: &str, n: usize, got: &[f32], want: &[f32]) {
    assert!(
        want.iter().any(|v| v.abs() > 1e-3),
        "reference output is degenerate, so agreement would prove nothing"
    );
    let scale = 1e-5 * (n as f32).sqrt();
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = scale * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{name} disagrees at {i}: {g} vs {w} (tolerance {tol:.2e})"
        );
    }
}

/// Every arm available in this build, for a cache of `n_positions`.
///
/// Two device arms, because the difference between them is the whole question:
/// `cuda/upload-per-call` sends the entire cache every call, `cuda/resident`
/// keeps it in VRAM and appends one position, which is what a decode step does
/// once `Attention::append` is wired in.
fn arms(
    n_positions: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] q_for_prefill: Vec<f32>,
) -> Vec<Arm> {
    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: {
            let (k, v) = (keys.clone(), values.clone());
            Box::new(move |q, out| {
                // An arm is `Fn`, so the scratch cannot be captured mutably.
                // One allocation of `n_positions` floats per call is a
                // rounding error beside reading the whole cache.
                // One row per head: the serial version reused a single row,
                // the parallel one cannot, and `layers::attention` sizes it
                // per head for the same reason.
                let mut scores = vec![0.0; N_HEADS * n_positions];
                cpu_attention(q, &k, &v, n_positions, &mut scores, out);
            })
        },
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, attention::Attention};

        // A machine with the feature compiled in but no usable device still
        // benchmarks the CPU arm rather than failing.
        let kv_stride = N_KV_HEADS * HEAD_DIM;
        match Cuda::new(0)
            .and_then(|cuda| Attention::new(&cuda, N_HEADS, N_KV_HEADS, HEAD_DIM, n_positions))
        {
            Ok(gpu) => {
                // The cache is resident: positions before the last are
                // appended once, here, as a decode loop would have appended
                // them on earlier tokens. The timed call then appends only the
                // new position, which is what a token actually pays.
                gpu.reset().expect("reset");
                for pos in 0..n_positions {
                    let at = pos * kv_stride;
                    gpu.append(
                        &q_for_prefill,
                        &keys[at..at + kv_stride],
                        &values[at..at + kv_stride],
                        pos,
                        &mut vec![0.0; N_HEADS * HEAD_DIM],
                    )
                    .expect("prefill");
                }
                let last = n_positions - 1;
                let (lk, lv) = (
                    keys[last * kv_stride..][..kv_stride].to_vec(),
                    values[last * kv_stride..][..kv_stride].to_vec(),
                );
                let resident = std::sync::Arc::new(gpu);
                let whole = std::sync::Arc::clone(&resident);
                arms.push(Arm {
                    name: "cuda/resident",
                    run: Box::new(move |q, out| {
                        // Overwriting the last position is allowed and is what
                        // a retried step does, so the cache stays `n_positions`
                        // long across iterations.
                        resident.append(q, &lk, &lv, last, out).expect("append");
                    }),
                });
                arms.push(Arm {
                    name: "cuda/upload-per-call",
                    run: Box::new(move |q, out| {
                        whole
                            .attention(q, &keys, &values, n_positions, out)
                            .expect("attention");
                    }),
                });
            }
            Err(e) => eprintln!("no cuda arm: {e}"),
        }
    }

    arms
}

fn bench(c: &mut Criterion) {
    // A short turn, a long one, and the two steps between: attention's cost
    // is a function of context, so one point would hide the slope.
    for n_positions in [128usize, 512, 2048, 4096] {
        let kv = n_positions * N_KV_HEADS * HEAD_DIM;
        // Keys and values, four bytes each, read once per call.
        let bytes = 2 * kv * size_of::<f32>();
        let q = values(N_HEADS * HEAD_DIM, 1);
        let arms = arms(n_positions, values(kv, 2), values(kv, 3), q.clone());

        let mut reference: Option<Vec<f32>> = None;
        for arm in &arms {
            let mut out = vec![0.0; N_HEADS * HEAD_DIM];
            (arm.run)(&q, &mut out);
            match &reference {
                None => reference = Some(out),
                Some(want) => check(arm.name, HEAD_DIM.max(n_positions), &out, want),
            }
        }

        let mut group = c.benchmark_group(format!("attention_decode/{n_positions}"));
        // Cache bytes per call, so criterion's throughput line is the achieved
        // read bandwidth.
        group.throughput(Throughput::Bytes(bytes as u64));
        for arm in &arms {
            let mut out = vec![0.0; N_HEADS * HEAD_DIM];
            group.bench_function(BenchmarkId::from_parameter(arm.name), |b| {
                b.iter(|| (arm.run)(black_box(&q), black_box(&mut out)));
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);

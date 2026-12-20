//! What chaining operators on the device is worth, against doing the same
//! work one host call at a time.
//!
//! Every other bench in this crate times one operator. This one times a
//! *sequence* of four — quantise, matvec, normalise, add — because that is
//! where the cost the rest of them measured actually lives. Each of those
//! benches found a GPU arm of 60 to 100 µs that barely moved with the size of
//! the data, and `embed`, which has no upload at all, was the slowest of them.
//! The suspect is the per-call `synchronize()`, and a single operator cannot
//! convict it: you need two in a row to see what not draining between them
//! costs.
//!
//! The three arms:
//!
//!   * `cpu` — the host kernels, which is what the model runs today.
//!   * `cuda/per-call` — the host entry points (`Matvec::matvec`,
//!     `RmsNorm::run`, …), each uploading, launching, reading back and
//!     synchronising. This is what a model that called the GPU operators
//!     through their host signatures would pay.
//!   * `cuda/chained` — the `*_dev` entry points over buffers that stay on the
//!     device, with **one** synchronise at the end of the sequence.
//!
//! The two cuda arms run the same four kernels with the same launch
//! geometries over the same numbers. The only difference is where the buffers
//! live and how often the stream is drained, so the gap between them is that
//! and nothing else.
//!
//! The weight is square and small on purpose. A big matvec would dominate the
//! sequence and hide exactly what is being measured; at `n = 256` the kernels
//! are nearly free and what is left is the overhead under test.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use inference::ops::cpu;
use inference::weights::TensorType;

/// Elements per quantised block and bytes per `Q4_0` block, as GGUF defines
/// them; `ops`'s own copies are `pub(crate)`.
const QK: usize = 32;
const Q4_0_BYTES: usize = 18;

/// RMSNorm epsilon, as the models use it.
const EPS: f32 = 1e-6;

/// What an arm does: run the whole sequence for `x` and leave the result in
/// `out`.
///
/// `FnMut`, unlike the other benches' arms: an arm here owns the scratch the
/// sequence works in — device buffers for the chained arm, host vectors for
/// the per-call one — and allocating it inside the closure would put a
/// `malloc` into what is being measured.
type Run = Box<dyn FnMut(&[f32], &mut [f32])>;

/// One way to run the sequence, whatever it runs on.
struct Arm {
    /// As criterion will label it: `cuda/chained`.
    name: &'static str,
    run: Run,
}

/// Deterministic values in `[-1, 1)`, from the same generator the crate's unit
/// tests use.
fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// An `[n, n]` `Q4_0` weight of deterministic bytes with a finite scale per
/// block. Filled rather than quantised: every arm reads the same bytes.
fn weight(n: usize) -> Vec<u8> {
    (0..n * (n / QK) * Q4_0_BYTES)
        .map(|i| {
            if i % Q4_0_BYTES < 2 {
                [0x00u8, 0x3c][i % 2]
            } else {
                (i % 251) as u8
            }
        })
        .collect()
}

/// Fails loudly if two arms disagree by more than f32 reordering explains.
///
/// The tolerance is the matvec's — it folds a row across a block — and the
/// norm and the add do not widen it.
fn check(name: &str, got: &[f32], want: &[f32]) {
    assert!(
        want.iter().any(|v| v.abs() > 0.1),
        "reference output is degenerate, so agreement would prove nothing"
    );
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = 1e-4 * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{name} disagrees at {i}: {g} vs {w} (tolerance {tol:.2e})"
        );
    }
}

/// Every arm available in this build, for an `[n, n]` weight.
fn arms(n: usize, w: Vec<u8>, norm: Vec<f32>) -> Vec<Arm> {
    // Only the cuda arms push, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: {
            let (w, norm) = (w.clone(), norm.clone());
            Box::new(move |x: &[f32], out: &mut [f32]| {
                cpu::matvec(TensorType::Q4_0, &w, x, out);
                let mut normed = vec![0.0; out.len()];
                cpu::rms_norm(out, &norm, EPS, &mut normed);
                for (a, b) in out.iter_mut().zip(&normed) {
                    *a += b;
                }
            })
        },
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{
            Cuda, elementwise::Elementwise, matvec::Matvec, quantize::Quantize, rms_norm::RmsNorm,
        };

        // One device for both arms, so they share the compile cache and
        // neither pays for the other's NVRTC time.
        match Cuda::new(0) {
            Ok(cuda) => {
                let stream = cuda.stream().clone();
                let built = (|| {
                    Ok::<_, inference::error::Error>((
                        Quantize::new(&cuda, n)?,
                        Matvec::new(&cuda, TensorType::Q4_0, &w, n, n)?,
                        RmsNorm::new(&cuda, &norm, EPS)?,
                        Elementwise::add(&cuda, n)?,
                    ))
                })();
                match built {
                    Ok((quant, mat, rms, add)) => {
                        // Buffers for the chained arm, allocated once as a
                        // resident scratch would be.
                        let mut xs = stream.alloc_zeros::<u16>(n / QK).expect("scales");
                        let mut xq = stream.alloc_zeros::<u32>(n / QK * QK / 4).expect("quants");
                        let mut proj = stream.alloc_zeros::<f32>(n).expect("projected");
                        let mut normed = stream.alloc_zeros::<f32>(n).expect("normed");
                        let mut x_dev = stream.alloc_zeros::<f32>(n).expect("x");
                        let chain_stream = stream.clone();

                        // Host buffers for the per-call arm.
                        let mut packed_s = vec![0u16; n / QK];
                        let mut packed_q = vec![0u32; n / QK * QK / 4];
                        let mut host_normed = vec![0.0f32; n];

                        arms.push(Arm {
                            name: "cuda/chained",
                            run: Box::new(move |x, out| {
                                // The upload of the token's own activation is
                                // the one copy a resident step still makes --
                                // and in a real step not even this, since the
                                // activation is produced on the device by the
                                // block before. It is kept here so the two
                                // cuda arms are given the same input.
                                chain_stream.memcpy_htod(x, &mut x_dev).expect("x");
                                quant.run_dev(&x_dev, &mut xs, &mut xq).expect("quantise");
                                mat.matvec_dev(&xs, &xq, &mut proj).expect("matvec");
                                rms.run_dev(&proj, &mut normed).expect("norm");
                                add.run_dev(&mut proj, &normed).expect("add");
                                chain_stream.memcpy_dtoh(&proj, out).expect("readback");
                                // The one synchronise of the sequence.
                                chain_stream.synchronize().expect("synchronise");
                            }),
                        });

                        // Rebuilt rather than cloned: the operators above were
                        // moved into the closure. They share the compile cache,
                        // so this is allocations and uploads, not compiles.
                        match (|| {
                            Ok::<_, inference::error::Error>((
                                Quantize::new(&cuda, n)?,
                                Matvec::new(&cuda, TensorType::Q4_0, &w, n, n)?,
                                RmsNorm::new(&cuda, &norm, EPS)?,
                                Elementwise::add(&cuda, n)?,
                            ))
                        })() {
                            Ok((quant, mat, rms, add)) => arms.push(Arm {
                                name: "cuda/per-call",
                                run: Box::new(move |x, out| {
                                    quant
                                        .run(x, &mut packed_s, &mut packed_q)
                                        .expect("quantise");
                                    mat.matvec(x, out).expect("matvec");
                                    rms.run(out, &mut host_normed).expect("norm");
                                    add.run(out, &host_normed).expect("add");
                                }),
                            }),
                            Err(e) => eprintln!("no cuda/per-call arm: {e}"),
                        }
                    }
                    Err(e) => eprintln!("no cuda arms: {e}"),
                }
            }
            Err(e) => eprintln!("no cuda device: {e}"),
        }
    }

    // The width is only read when there is a device to build for.
    let _ = n;

    arms
}

fn bench(c: &mut Criterion) {
    // Small and square on purpose: see the module comment. At 256 the four
    // kernels are nearly free and what the bench measures is the overhead
    // around them.
    let n = 256usize;
    let x = values(n, 7);
    let norm = values(n, 11);
    let mut arms = arms(n, weight(n), norm);

    let mut reference: Option<Vec<f32>> = None;
    for arm in &mut arms {
        let mut out = vec![0.0; n];
        (arm.run)(&x, &mut out);
        match &reference {
            None => reference = Some(out),
            Some(want) => check(arm.name, &out, want),
        }
    }

    let mut group = c.benchmark_group(format!("chain/{n}"));
    // The weight, which is what the sequence actually reads.
    group.throughput(Throughput::Bytes((n * (n / QK) * Q4_0_BYTES) as u64));
    for arm in &mut arms {
        let run = &mut arm.run;
        group.bench_function(BenchmarkId::from_parameter(arm.name), |b| {
            let mut out = vec![0.0; n];
            b.iter(|| run(black_box(&x), black_box(&mut out)));
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

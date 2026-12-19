//! Quantising an activation to `Q8_0`, on every implementation the crate has.
//!
//! Shaped like `benches/rms_norm.rs`, and for the same two reasons: a table of
//! arms makes adding an implementation a row rather than a branch, and every
//! arm is checked against the first before any of them is timed.
//!
//! The check here is **equality**, not a tolerance. These are the bytes a
//! matvec multiplies, so an arm that rounded differently would be doing
//! different arithmetic rather than slightly less accurate arithmetic.
//!
//! The figure to read is wall time. The CPU arm is expected to win by a wide
//! margin and that is not the point: this kernel exists because once the
//! activation lives in VRAM the host does not have it to quantise, and
//! copying it back is the round trip residency removes. What the bench is for
//! is the size of the fixed cost, so the residency change can be measured
//! against it.
//!
//! Scope: the `cuda/*` arm times the upload, the launch, both readbacks and
//! the synchronise — the same scope as the other benches, and the one the
//! residency change will remove most of.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use inference::ops::cpu;
use inference::weights::TensorType;

/// Elements per block and bytes per `Q8_0` block, as GGUF defines them;
/// `ops`'s own copies are `pub(crate)`.
const QK: usize = 32;
const Q8_0_BYTES: usize = 34;

/// What an arm does: quantise `x` into one f16 scale per block and eight
/// 32-bit words per block, the layout the matvec's kernel reads.
type Run = Box<dyn Fn(&[f32], &mut [u16], &mut [u32])>;

/// One way to compute it, whatever it runs on.
struct Arm {
    /// Backend and kernel, as criterion will label it: `cuda/quantize_q8_0`.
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

/// Every arm available in this build, for vectors of `n`.
///
/// The CPU arm quantises into GGUF's packed layout and then splits it, which
/// is exactly what `Matvec::matvec` does per token today — the split is part
/// of the cost, not a step added for the comparison.
fn arms(n: usize) -> Vec<Arm> {
    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: Box::new(move |x: &[f32], scale: &mut [u16], quant: &mut [u32]| {
            let mut packed = vec![0u8; x.len() / QK * Q8_0_BYTES];
            cpu::quantize_q8_0(x, &mut packed);
            for (i, block) in packed.as_chunks::<Q8_0_BYTES>().0.iter().enumerate() {
                scale[i] = u16::from_le_bytes([block[0], block[1]]);
                for (j, word) in block[2..].as_chunks::<4>().0.iter().enumerate() {
                    quant[i * 8 + j] = u32::from_le_bytes(*word);
                }
            }
        }),
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, quantize::Quantize};

        // A machine with the feature compiled in but no usable device still
        // benchmarks the CPU arm rather than failing.
        match Cuda::new(0).and_then(|cuda| Quantize::new(&cuda, n)) {
            Ok(gpu) => arms.push(Arm {
                name: "cuda/quantize_q8_0",
                run: Box::new(move |x, scale, quant| {
                    gpu.run(x, scale, quant).expect("quantize");
                }),
            }),
            Err(e) => eprintln!("no cuda arm: {e}"),
        }
    }

    // The length is only read when there is a device to compile for.
    let _ = n;
    // Keeps the import used in a build without the feature.
    let _ = TensorType::Q8_0;

    arms
}

fn bench(c: &mut Criterion) {
    // Qwen3-4B's hidden size and its FFN width: the two lengths an activation
    // is quantised at, once per matvec.
    for n in [2560usize, 9728] {
        let input = values(n, 1);
        let arms = arms(n);
        let blocks = n / QK;

        let mut reference: Option<(Vec<u16>, Vec<u32>)> = None;
        for arm in &arms {
            let mut scale = vec![0u16; blocks];
            let mut quant = vec![0u32; blocks * 8];
            (arm.run)(&input, &mut scale, &mut quant);
            match &reference {
                None => {
                    assert!(
                        scale.iter().any(|&s| s != 0),
                        "reference output is degenerate, so agreement would prove nothing"
                    );
                    reference = Some((scale, quant));
                }
                Some((want_s, want_q)) => {
                    assert_eq!(&scale, want_s, "{} disagrees on the scales", arm.name);
                    assert_eq!(&quant, want_q, "{} disagrees on the quants", arm.name);
                }
            }
        }

        let mut group = c.benchmark_group(format!("quantize_q8_0/{n}"));
        // The vector in and the quantised form out: the bytes a call moves.
        let bytes = n * size_of::<f32>() + blocks * Q8_0_BYTES;
        group.throughput(Throughput::Bytes(bytes as u64));
        for arm in &arms {
            group.bench_function(BenchmarkId::from_parameter(arm.name), |b| {
                let mut scale = vec![0u16; blocks];
                let mut quant = vec![0u32; blocks * 8];
                b.iter(|| {
                    (arm.run)(
                        black_box(&input),
                        black_box(&mut scale),
                        black_box(&mut quant),
                    );
                });
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);

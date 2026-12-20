//! One token's embedding out of a `Q4_0` matrix, on every implementation the
//! crate has.
//!
//! Shaped like `benches/rms_norm.rs`, and for the same two reasons: a table of
//! arms makes adding an implementation a row rather than a branch, and every
//! arm is checked against the first before any of them is timed, because a
//! kernel that is wrong is also, usually, fast.
//!
//! The shape is Qwen3-4B's real embedding — 151936 rows of 2560 — because the
//! interesting part of this operation is that it reads **one row of a 208 MiB
//! matrix**. A toy vocabulary would fit in L2 and measure nothing. A call
//! reads 1440 bytes and writes 10 KiB whatever the vocabulary is, so the
//! vocabulary size changes only where the row comes from, not how much work
//! there is.
//!
//! Scope, as in the other benches: a `cuda/*` arm times the launch, the copy
//! back and the synchronise — there is no upload, because `token` is a kernel
//! argument and the matrix went over when the model loaded. The CPU arm has
//! no copies at all, so this is the one small kernel whose comparison is not
//! dominated by a host-to-device transfer on one side only.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use inference::ops::cpu;
use inference::weights::TensorType;

/// Elements per `Q4_0` block and bytes per block, as `ops` defines them. Not
/// imported, because `ops`'s copies are `pub(crate)`; the values are
/// llama.cpp's and are in the GGUF format, not this crate's to choose.
const QK: usize = 32;
const Q4_0_BYTES: usize = 18;

/// What an arm does: decode row `token` into `out`.
type Run = Box<dyn Fn(u32, &mut [f32])>;

/// One way to compute it, whatever it runs on.
struct Arm {
    /// Backend and kernel, as criterion will label it: `cuda/embed_q4_0`.
    name: &'static str,
    run: Run,
}

/// A `[n_tokens, hidden]` `Q4_0` matrix of deterministic bytes.
///
/// Filled rather than quantised from f32, as the unit tests do it: every arm
/// decodes the same bytes, so they need not be a valid quantisation of
/// anything, and filling them covers every nibble value.
fn matrix(n_tokens: usize, hidden: usize) -> Vec<u8> {
    let n_blocks = hidden / QK;
    let mut packed = vec![0u8; n_tokens * n_blocks * Q4_0_BYTES];
    for (i, block) in packed
        .as_chunks_mut::<Q4_0_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let d = 0.05 + 0.01 * (i % 13) as f32;
        let d = if i % 3 == 0 { -d } else { d };
        block[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for (j, q) in block[2..].iter_mut().enumerate() {
            *q = (i.wrapping_mul(16).wrapping_add(j)) as u8;
        }
    }
    packed
}

/// Fails loudly if two arms disagree, and if the reference is degenerate — an
/// all-zero output would otherwise let a broken arm pass.
///
/// Equality and not a tolerance: this operation has no sum in it, so every
/// arm multiplies one f16 scale by one integer per element and the results
/// are bit-identical or wrong.
fn check(name: &str, got: &[f32], want: &[f32]) {
    assert!(
        want.iter().any(|v| v.abs() > 1e-3),
        "reference output is degenerate, so agreement would prove nothing"
    );
    assert_eq!(got, want, "{name} disagrees with the reference");
}

/// Every arm available in this build, for a `[n_tokens, hidden]` matrix.
///
/// The matrix is moved into each closure, so a device arm uploads it once
/// here rather than per iteration — it is a load-time cost in the engine too.
fn arms(n_tokens: usize, hidden: usize, packed: Vec<u8>) -> Vec<Arm> {
    let row_bytes = hidden / QK * Q4_0_BYTES;

    // Only the cuda arm pushes, so without that feature nothing mutates it.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut arms = vec![Arm {
        name: "cpu",
        run: {
            let packed = packed.clone();
            Box::new(move |token, out| {
                cpu::decode(TensorType::Q4_0, &packed[token as usize * row_bytes..], out);
            })
        },
    }];

    #[cfg(feature = "cuda")]
    {
        use inference::ops::cuda::{Cuda, embed::Embed};

        // A machine with the feature compiled in but no usable device still
        // benchmarks the CPU arm rather than failing. So does one whose VRAM
        // cannot hold a 208 MiB matrix.
        match Cuda::new(0)
            .and_then(|cuda| Embed::new(&cuda, TensorType::Q4_0, &packed, n_tokens, hidden))
        {
            Ok(gpu) => arms.push(Arm {
                name: "cuda/embed_q4_0",
                run: Box::new(move |token, out| gpu.run(token, out).expect("embed")),
            }),
            Err(e) => eprintln!("no cuda arm: {e}"),
        }
    }

    // The row count is only read when there is a device to upload to.
    let _ = n_tokens;

    arms
}

fn bench(c: &mut Criterion) {
    // Qwen3-4B's embedding, which is also its LM head: 151936 rows of 2560,
    // 208 MiB of Q4_0.
    let (n_tokens, hidden) = (151_936usize, 2560usize);
    let packed = matrix(n_tokens, hidden);
    // Far enough into the vocabulary that the row is nowhere near the start of
    // the matrix, which is the part a cache would hide.
    let token = 100_000u32;
    let arms = arms(n_tokens, hidden, packed);

    let mut reference: Option<Vec<f32>> = None;
    for arm in &arms {
        let mut out = vec![0.0; hidden];
        (arm.run)(token, &mut out);
        match &reference {
            None => reference = Some(out),
            Some(want) => check(arm.name, &out, want),
        }
    }

    let mut group = c.benchmark_group(format!("embed/{n_tokens}x{hidden}"));
    // The row in and the decoded vector out: the bytes a call moves. Not a
    // bandwidth figure — it is one row — but it makes the two arms
    // comparable.
    let bytes = hidden / QK * Q4_0_BYTES + hidden * size_of::<f32>();
    group.throughput(Throughput::Bytes(bytes as u64));
    for arm in &arms {
        group.bench_function(BenchmarkId::from_parameter(arm.name), |b| {
            let mut out = vec![0.0; hidden];
            b.iter(|| (arm.run)(black_box(token), black_box(&mut out)));
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

//! Where a resident decode step's time actually goes, on a real model.
//!
//! The end-to-end figure for Qwen3-4B `Q4_0` is 22.52 tok/s, or 44.4 ms a
//! token, against a 14.0 ms memory roof. The per-kernel benches account for
//! only about 20 ms of that — 14.1 ms of matvec (`benches/matvec.rs`'s
//! `matvec_dev` group, summed over the model's 253 matrices) plus 5.3 ms of
//! small kernels (`benches/chain.rs`'s `resident` group, each at its
//! per-token count) — so roughly 24 ms had no owner.
//!
//! Two things could hide 24 ms and no bench can tell them apart: time inside
//! `Model::step`, or time outside it in the engine's sampling and
//! bookkeeping. This times `step` alone on both paths, so the answer is one
//! subtraction rather than an argument.
//!
//! Needs the real model, so it reads `NERVA_QWEN3_4B_GGUF` and skips without
//! it, as the other real-model tests read `NERVA_QWEN3_DIR`. Run it with
//!
//! ```text
//! cargo test -p inference --features cuda --release \
//!   --test cuda_decode_budget -- --ignored --nocapture
//! ```
//!
//! `--release` matters: a debug build measures the bounds checks rustc leaves
//! in, not the device.
//!
//! # Why there is no host arm here
//!
//! A `Device::Cpu` arm in this same test measured 145 ms a token, while
//! `generate --device cpu` on the same file reports 11.93 tok/s — 84 ms. The
//! test is the wrong place for that comparison and the discrepancy is the
//! reason: loading twice maps the 2.3 GB file twice and uploads 2.11 GiB to
//! VRAM in between, so the host arm's weight reads are not served by the page
//! cache the way `generate`'s are. Setting rayon to `generate`'s eleven
//! threads changed nothing, so that was not it either. Rather than publish a
//! host number this process cannot produce fairly, the host figure comes from
//! `generate` and lives in `docs/inference-profiling.md`.
#![cfg(feature = "cuda")]

use std::sync::Arc;
use std::time::Instant;

use inference::{Device, Model, load_on_file};

/// Context to place for. Small on purpose: this measures short-prompt decode,
/// where attention is a rounding error and the matvecs are everything.
const CTX: usize = 256;

/// Tokens to time, after a warm-up. Enough that one slow step does not set the
/// figure, few enough that the test stays quick.
const STEPS: usize = 24;

#[test]
#[ignore = "needs a CUDA device and the real Qwen3-4B Q4_0 file"]
fn a_resident_step_costs_what_the_kernels_cost() {
    let Ok(path) = std::env::var("NERVA_QWEN3_4B_GGUF") else {
        eprintln!("NERVA_QWEN3_4B_GGUF unset; skipping");
        return;
    };

    let device = Device::cuda(0).expect("device 0");
    let gpu = load_on_file(&path, device, CTX).expect("load onto the device");
    assert!(
        gpu.fully_on_device(),
        "this measurement is meaningless unless the resident path was built"
    );
    time_steps("cuda", &gpu);
}

/// Times [`Model::step`] alone, after a warm-up step, and prints ms a token.
///
/// No assertion on the number: this is a measurement, and pinning a
/// wall-clock figure would make the test fail on a different card. The only
/// bound is that it ran and produced logits.
fn time_steps(what: &str, model: &Arc<dyn Model>) {
    let mut logits = vec![0.0f32; model.info().vocab_size];
    let mut cache = model.new_cache(CTX);
    let mut scratch = model.new_scratch(CTX).expect("scratch");

    // One step to pay for anything lazy: the first launch of each kernel, and
    // the first touch of each page of the mapped file.
    model
        .step(1, &mut cache, &mut scratch, &mut logits)
        .expect("warm-up step");

    let start = Instant::now();
    for i in 0..STEPS {
        model
            .step((i % 1000) as u32 + 1, &mut cache, &mut scratch, &mut logits)
            .expect("step");
    }
    let per_token = start.elapsed() / STEPS as u32;

    eprintln!(
        "{what}  Model::step alone: {:7.2} ms/token ({:6.2} tok/s)",
        per_token.as_secs_f64() * 1e3,
        1.0 / per_token.as_secs_f64()
    );
    assert!(
        logits.iter().any(|v| v.abs() > 0.1),
        "{what}: degenerate logits, so the timing measured nothing"
    );
}

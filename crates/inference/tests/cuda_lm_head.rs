//! A model on the GPU against the same file on the CPU.
//!
//! The unit tests in `ops::cuda` pin each kernel down against its
//! `ops::cpu` counterpart on synthetic bytes. This checks the other half:
//! that a model loaded onto a device produces the same logits as the same
//! file loaded without one, through the whole forward pass and the real
//! weights.
//!
//! The `Q4_0` fixture runs every operation of a step on the device, the
//! activations never leaving VRAM. There is one description of that forward
//! pass and both runs go through it, so what this compares is every
//! operator's two arms at once, over real weights -- the arms themselves are
//! compared one at a time in `layers::dispatch_tests`. `fully_on_device` is
//! asserted because without it a fallback to the host path would make this
//! compare the CPU against itself and pass for the wrong reason.
#![cfg(feature = "cuda")]

use inference::{Device, load_file, load_on_file};

/// Context length to place the model for. Small on purpose: it sizes the
/// device-resident KV cache, and these tests run one or a few tokens.
const CTX: usize = 64;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

/// Needs a GPU, so it is ignored like the other device tests. Run it with
/// `cargo test -p inference --features cuda -- --ignored`.
#[test]
#[ignore = "needs a CUDA device"]
fn logits_match_the_cpu_path() {
    // The only fixture whose `output.weight` is Q4_0, which is all the
    // kernel reads; its vocabulary is 256, so these tokens are in range.
    let path = format!("{DIR}/qwen3-tiny-q4_0.gguf");
    let tokens = [1u32, 17, 200, 3, 99];

    let cpu = load_file(&path).expect("load for the CPU");
    let mut cache = cpu.new_cache(64);
    let want = cpu.forward(&tokens, &mut cache).expect("CPU forward");

    let device = Device::cuda(0).expect("device 0");
    let gpu = load_on_file(&path, device, CTX).expect("load onto the device");
    assert!(
        gpu.fully_on_device(),
        "every weight in this fixture is Q4_0, so the resident path must have \
         been built -- a fallback here would compare the CPU against itself"
    );
    let mut cache = gpu.new_cache(64);
    let got = gpu.forward(&tokens, &mut cache).expect("GPU forward");

    assert_eq!(want.len(), got.len());
    // Every reduction in the model is reordered now, not just the head's: each
    // of the matvecs folds a row across a block, each RMSNorm folds its mean
    // square the same way, and so does the softmax denominator. The measured
    // worst difference is **2.4e-7**, which is one ulp at this magnitude -- the
    // reordering does not compound over this fixture's layers at all. The
    // bound is 1e-5, forty times that, so it is a real check and not a
    // rubber stamp. Absolute, because these logits are around 1.
    let worst = want
        .iter()
        .zip(&got)
        .map(|(w, g)| (w - g).abs())
        .fold(0.0f32, f32::max);
    assert!(worst <= 1e-5, "largest difference {worst:e}");
    // The run has to have produced something for that bound to mean anything.
    assert!(want.iter().any(|v| v.abs() > 0.1), "degenerate logits");
}

/// A weight the device's kernel cannot read leaves that block on the host
/// instead of failing the load.
///
/// Before `Placement`, `Matvec::new` refusing a non-`Q4_0` weight propagated
/// out of `Model::place` and failed the whole model, so a `Q8_0` model could
/// not be loaded with `--device cuda` at all. The logits must match the CPU
/// path *exactly* here, not to rounding: nothing moved, so nothing reordered a
/// sum.
#[test]
#[ignore = "needs a CUDA device"]
fn a_weight_the_kernel_cannot_read_stays_on_the_host() {
    let path = format!("{DIR}/qwen3-tiny-q8_0.gguf");
    let tokens = [1u32, 17, 200, 3, 99];

    let cpu = load_file(&path).expect("load for the CPU");
    let mut cache = cpu.new_cache(64);
    let want = cpu.forward(&tokens, &mut cache).expect("CPU forward");

    let device = Device::cuda(0).expect("device 0");
    let gpu = load_on_file(&path, device, CTX).expect("a Q8_0 head must not fail the load");
    let mut cache = gpu.new_cache(64);
    let got = gpu.forward(&tokens, &mut cache).expect("forward");

    assert_eq!(want, got, "nothing moved to the device, so nothing changed");
}

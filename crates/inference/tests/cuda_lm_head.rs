//! The GPU LM head against the CPU one, on a real model file.
//!
//! The unit tests in `ops::cuda::matvec` pin the kernel down against
//! `ops::cpu::matvec` on synthetic bytes. This checks the other half: that a
//! model loaded onto a device produces the same logits as the same file
//! loaded without one, through the whole forward pass and the real
//! `output.weight`.
#![cfg(feature = "cuda")]

use inference::{Device, load_file, load_on_file};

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
    let gpu = load_on_file(&path, &device).expect("load onto the device");
    let mut cache = gpu.new_cache(64);
    let got = gpu.forward(&tokens, &mut cache).expect("GPU forward");

    assert_eq!(want.len(), got.len());
    // Only the LM head moved, so the hidden states going into it are
    // bit-identical; the difference is the kernel's own reduction order and
    // its FMA. Absolute, because these logits are around 1.
    let worst = want
        .iter()
        .zip(&got)
        .map(|(w, g)| (w - g).abs())
        .fold(0.0f32, f32::max);
    assert!(worst <= 1e-4, "largest difference {worst:e}");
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
    let gpu = load_on_file(&path, &device).expect("a Q8_0 head must not fail the load");
    let mut cache = gpu.new_cache(64);
    let got = gpu.forward(&tokens, &mut cache).expect("forward");

    assert_eq!(want, got, "nothing moved to the device, so nothing changed");
}

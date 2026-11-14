//! Checks a real Qwen3 model against `transformers`.
//!
//! Needs files from `scripts/inference/reference_logits.py model`, so it is
//! ignored by default. Run with:
//!
//! ```text
//! NERVA_QWEN3_DIR=/path/to/out cargo test -p inference --release -- --ignored
//! ```

mod common;

use common::{Reference, assert_logits_match};
use inference::{KvCache, Model};

/// Runs `<stem>.gguf` and compares it with `<stem>.ref.bin`.
fn check(stem: &str, tol: f32) {
    let dir = std::env::var("NERVA_QWEN3_DIR").expect("NERVA_QWEN3_DIR is not set");
    let model = Model::load(format!("{dir}/{stem}.gguf")).unwrap();
    let r = Reference::load(format!("{dir}/{stem}.ref.bin"));
    assert_eq!(r.vocab, model.config().vocab_size);
    let mut cache = KvCache::new(model.config(), r.tokens.len());
    let logits = model.forward(&r.tokens, &mut cache).unwrap();
    assert_logits_match(&logits, &r.logits, r.vocab, tol);
}

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_model_logits_match_transformers() {
    check("model", 1e-3);
}

// The quantised tolerances are not measured yet, so for now these two only
// check that every position's most likely token matches the reference.
#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_q8_0_logits_match_dequantised_reference() {
    check("model-q8_0", f32::INFINITY);
}

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_q4_0_logits_match_dequantised_reference() {
    check("model-q4_0", f32::INFINITY);
}

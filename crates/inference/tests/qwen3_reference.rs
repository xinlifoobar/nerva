//! Checks a real Qwen3 model against `transformers`.
//!
//! Needs files from `scripts/inference/reference_logits.py model`, so it is
//! ignored by default. Run with:
//!
//! ```text
//! NERVA_QWEN3_DIR=/path/to/out cargo test -p inference --release -- --ignored
//! ```

mod common;

use common::{Reference, argmax, assert_logits_match, max_abs_diff};
use inference::{KvCache, Model, Tokenizer};

fn dir() -> String {
    std::env::var("NERVA_QWEN3_DIR").expect("NERVA_QWEN3_DIR is not set")
}

fn load(stem: &str) -> (Vec<f32>, Reference) {
    let dir = dir();
    let model = Model::load(format!("{dir}/{stem}.gguf")).unwrap();
    let r = Reference::load(format!("{dir}/{stem}.ref.bin"));
    assert_eq!(r.vocab, model.config().vocab_size);
    let mut cache = KvCache::new(model.config(), r.tokens.len());
    let logits = model.forward(&r.tokens, &mut cache).unwrap();
    (logits, r)
}

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_model_logits_match_transformers() {
    let (logits, r) = load("model");
    assert_logits_match(&logits, &r.logits, r.vocab, 1e-3);
}

// The reference runs the dequantised weights with float activations. The
// engine quantises every matmul input to Q8_0, as llama.cpp does, and on
// Qwen3-0.6B that alone moves logits (of about 20) by up to 0.63 at positions
// 1 and later; the tolerance is about 3x that. With float activations the
// engine matches the reference to 1e-3, so the weights are read correctly.
//
// TODO: check the quantised models against llama.cpp as well as
// `transformers`. Measured once by hand on Qwen3-0.6B: llama.cpp's CPU
// backend has the same error against `transformers` (5.0 for Q8_0 and 1.0 for
// Q4_0 at position 0), the engine is within 0.08 of llama.cpp at position 0
// and 0.65 after it, and llama.cpp's own scalar and AVX2 builds differ by as
// much. With llama.cpp logits next to each `.ref.bin`, position 0 no longer
// needs skipping and the tolerance can come from that build-to-build spread.
const QUANTISED_TOL: f32 = 2.0;

/// Compares a quantised model with its reference, from position 1 on.
///
/// Position 0 is left out: the first token's activations are far larger in a
/// few dimensions, so Q8_0 blocks that hold one lose the rest of their
/// values. The measured error there is 1.0 for Q4_0 and 5.0 for Q8_0, and
/// the reference's two best tokens are only 0.02 apart.
fn check_quantised(stem: &str) {
    let (logits, r) = load(stem);
    let rows = logits
        .chunks_exact(r.vocab)
        .zip(r.logits.chunks_exact(r.vocab))
        .enumerate();
    for (i, (a, e)) in rows.skip(1) {
        let diff = max_abs_diff(a, e);
        eprintln!("position {i}: max abs diff {diff:e}");
        assert!(
            diff <= QUANTISED_TOL,
            "position {i}: max abs diff {diff} > {QUANTISED_TOL}"
        );
        // The best token must agree wherever the reference is decisive.
        let best = argmax(e);
        let runner_up = e
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != best)
            .map(|(_, v)| *v)
            .fold(f32::NEG_INFINITY, f32::max);
        if e[best] - runner_up > QUANTISED_TOL {
            assert_eq!(argmax(a), best, "argmax differs at position {i}");
        }
    }
}

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_q8_0_logits_match_dequantised_reference() {
    check_quantised("model-q8_0");
}

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_q4_0_logits_match_dequantised_reference() {
    check_quantised("model-q4_0");
}

/// `PROMPT` in `scripts/inference/reference_logits.py`; keep the two in sync.
const PROMPT: &str = "The capital of France is Paris. The capital of Germany is";

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_tokenizer_matches_transformers() {
    let dir = dir();
    let tokenizer = Tokenizer::from_file(format!("{dir}/tokenizer.json")).unwrap();
    // The script tokenised PROMPT with `transformers`' `AutoTokenizer`.
    let r = Reference::load(format!("{dir}/model.ref.bin"));
    let tokens = tokenizer.encode(PROMPT).unwrap();
    assert_eq!(tokens, r.tokens);
    assert_eq!(tokenizer.decode(&tokens).unwrap(), PROMPT);
}

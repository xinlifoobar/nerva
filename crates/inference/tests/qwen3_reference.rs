//! Checks a real Qwen3 model against `transformers`, and its quantised copies
//! against llama.cpp too.
//!
//! Needs files from `scripts/inference/reference_logits.py model`, so it is
//! ignored by default. Run with:
//!
//! ```text
//! NERVA_QWEN3_DIR=/path/to/out cargo test -p inference --release -- --ignored
//! ```

mod common;

use common::{Reference, argmax, assert_logits_match, max_abs_diff};
use inference::Tokenizer;

fn dir() -> String {
    std::env::var("NERVA_QWEN3_DIR").expect("NERVA_QWEN3_DIR is not set")
}

fn load(stem: &str) -> (Vec<f32>, Reference) {
    let dir = dir();
    let model = inference::load_file(format!("{dir}/{stem}.gguf")).unwrap();
    let r = Reference::load(format!("{dir}/{stem}.ref.bin"));
    assert_eq!(r.vocab, model.info().vocab_size);
    // Qwen3 ends a reply with `<|im_end|>`, and the file declares it, so
    // `nerva-server` and `generate` stop on it without a hard-coded id.
    let tokenizer = Tokenizer::from_file(format!("{dir}/tokenizer.json")).unwrap();
    assert_eq!(model.info().eos_token, tokenizer.token_id("<|im_end|>"));
    let mut cache = model.new_cache(r.tokens.len());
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
// The llama.cpp tests below check the quantised path itself.
const QUANTISED_TOL: f32 = 2.0;

/// Compares a quantised model with its reference, from position 1 on.
///
/// Position 0 is left out: the first token's activations are far larger in a
/// few dimensions, so Q8_0 blocks that hold one lose the rest of their
/// values. The measured error there is 1.0 for Q4_0 and 5.0 for Q8_0, and
/// the reference's two best tokens are only 0.02 apart.
fn check_quantised(stem: &str) {
    let (logits, r) = load(stem);
    check_rows(&logits, &r, 1, QUANTISED_TOL);
}

/// Checks every row from `skip` on against `r`: values within `tol`, and the
/// same best token wherever the reference's lead over the runner-up is more
/// than `tol`.
fn check_rows(logits: &[f32], r: &Reference, skip: usize, tol: f32) {
    let rows = logits
        .chunks_exact(r.vocab)
        .zip(r.logits.chunks_exact(r.vocab))
        .enumerate();
    for (i, (a, e)) in rows.skip(skip) {
        let diff = max_abs_diff(a, e);
        eprintln!("position {i}: max abs diff {diff:e}");
        assert!(diff <= tol, "position {i}: max abs diff {diff} > {tol}");
        let best = argmax(e);
        let runner_up = e
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != best)
            .map(|(_, v)| *v)
            .fold(f32::NEG_INFINITY, f32::max);
        if e[best] - runner_up > tol {
            assert_eq!(argmax(a), best, "argmax differs at position {i}");
        }
    }
}

// llama.cpp's portable C build and its AVX2 build differ by up to 0.55 on
// Qwen3-0.6B and 1.17 on Qwen3-4B: the same integer block sums, added up in a
// different order, drift apart over the layers. The engine is within 0.69 and
// 0.80 of the C build. The tolerance sits just above the build-to-build
// spread, so the engine is held to the standard llama.cpp holds itself to.
const LLAMA_CPP_TOL: f32 = 1.5;

/// Compares a quantised model with llama.cpp's CPU backend running the same
/// file (`<stem>.llama.bin`), at every position. Unlike `transformers`,
/// llama.cpp also quantises activations, so position 0 needs no exception.
fn check_quantised_llama_cpp(stem: &str) {
    let (logits, _) = load(stem);
    let r = Reference::load(format!("{}/{stem}.llama.bin", dir()));
    check_rows(&logits, &r, 0, LLAMA_CPP_TOL);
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

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_q8_0_logits_match_llama_cpp() {
    check_quantised_llama_cpp("model-q8_0");
}

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_q4_0_logits_match_llama_cpp() {
    check_quantised_llama_cpp("model-q4_0");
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

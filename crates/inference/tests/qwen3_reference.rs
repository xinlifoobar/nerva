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

#[test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
fn real_model_logits_match_transformers() {
    let dir = std::env::var("NERVA_QWEN3_DIR").expect("NERVA_QWEN3_DIR is not set");
    let model = Model::load(format!("{dir}/model.gguf")).unwrap();
    let r = Reference::load(format!("{dir}/model.ref.bin"));
    assert_eq!(r.vocab, model.config().vocab_size);
    let mut cache = KvCache::new(model.config(), r.tokens.len());
    let logits = model.forward(&r.tokens, &mut cache).unwrap();
    assert_logits_match(&logits, &r.logits, r.vocab, 1e-3);
}

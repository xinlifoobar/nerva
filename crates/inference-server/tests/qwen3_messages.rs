//! The Messages API on a real Qwen3 model. Needs the files written by
//! `scripts/inference/reference_logits.py` (`model.gguf`, `tokenizer.json`), so it is
//! ignored by default. Run with:
//!
//! ```text
//! NERVA_QWEN3_DIR=/path/to/out cargo test -p inference-server --release -- --ignored
//! ```

mod common;

use std::sync::Arc;

use axum::http::StatusCode;
use inference::gguf::GgufFile;
use inference::{ChatTemplate, Model, Tokenizer};
use inference_server::{AppState, Generator, router};
use serde_json::json;

use common::post_messages;

#[tokio::test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
async fn real_model_answers() {
    let dir = std::env::var("NERVA_QWEN3_DIR").expect("NERVA_QWEN3_DIR is not set");
    let gguf = GgufFile::open(format!("{dir}/model.gguf")).unwrap();
    let tokenizer = Arc::new(Tokenizer::from_file(format!("{dir}/tokenizer.json")).unwrap());
    // The template comes from the model file, as in `nerva-server`.
    let template = ChatTemplate::from_source(&gguf, &tokenizer, None).unwrap();
    let model = Arc::new(Model::from_source(&gguf).unwrap());
    let app = router(Arc::new(AppState {
        model_name: "qwen3".into(),
        generator: Generator::new(model, tokenizer, template, 1024),
    }));

    let req = json!({
        "model": "qwen3",
        "max_tokens": 64,
        "temperature": 0,
        "system": "You are concise.",
        "messages": [{ "role": "user", "content": "Name three primes." }],
    });
    let (status, resp) = post_messages(app, req.to_string()).await;
    eprintln!("{resp:#}");
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["stop_reason"], "end_turn");
    let text = resp["content"][0]["text"].as_str().unwrap();
    assert!(text.contains('2') && text.contains('3'), "{text}");
    assert!(!text.contains("<|im_end|>") && !text.contains("<think>"));
    assert!(resp["usage"]["input_tokens"].as_u64().unwrap() > 10);
    assert!(resp["usage"]["output_tokens"].as_u64().unwrap() > 0);
}

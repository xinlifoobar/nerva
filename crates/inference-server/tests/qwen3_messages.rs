//! The Messages API on a real Qwen3 model. Needs the files written by
//! `scripts/inference/reference_logits.py` (`model.gguf`, `tokenizer.json`), so it is
//! ignored by default. The tool-use test needs a model that calls tools
//! reliably, such as Qwen3-4B. Run with:
//!
//! ```text
//! NERVA_QWEN3_DIR=/path/to/out cargo test -p inference-server --release -- --ignored
//! ```

mod common;

use std::sync::Arc;

use axum::Router;
use axum::http::StatusCode;
use inference::gguf::GgufFile;
use inference::{ChatTemplate, Tokenizer};
use inference_server::{AppState, Generator, router};
use serde_json::{Value, json};

use common::{post_messages, post_sse};

/// The router over the model in `NERVA_QWEN3_DIR`, named `qwen3`.
fn app(context_len: usize) -> Router {
    let dir = std::env::var("NERVA_QWEN3_DIR").expect("NERVA_QWEN3_DIR is not set");
    let gguf = GgufFile::open(format!("{dir}/model.gguf")).unwrap();
    let tokenizer = Arc::new(Tokenizer::from_file(format!("{dir}/tokenizer.json")).unwrap());
    // The template comes from the model file, as in `nerva-server`.
    let template = ChatTemplate::from_source(&gguf, &tokenizer, None).unwrap();
    let model = inference::load(&gguf).unwrap();
    router(Arc::new(AppState {
        model_name: "qwen3".into(),
        generator: Generator::new(model, tokenizer, template, context_len),
    }))
}

#[tokio::test]
#[ignore = "needs a real model; set NERVA_QWEN3_DIR"]
async fn real_model_answers() {
    let app = app(1024);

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

/// One agent turn as a Messages API harness drives it: the model calls a
/// tool, the harness answers with a `tool_result`, and the model answers in
/// text that uses it.
#[tokio::test]
#[ignore = "needs a real model that calls tools (Qwen3-4B); set NERVA_QWEN3_DIR"]
async fn real_model_completes_a_tool_turn() {
    let app = app(4096);
    let question = json!({
        "role": "user",
        "content": "What does notes.txt say? Read it with the read_file tool.",
    });
    let mut req = json!({
        "model": "qwen3",
        "max_tokens": 256,
        "temperature": 0,
        "tools": [{
            "name": "read_file",
            "description": "Read a text file in the workspace.",
            "input_schema": {
                "type": "object",
                "properties": { "path": { "type": "string", "description": "Path of the file." } },
                "required": ["path"],
            },
        }],
        "messages": [question],
    });

    let (status, resp) = post_messages(app.clone(), req.to_string()).await;
    eprintln!("{resp:#}");
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["stop_reason"], "tool_use");
    let content = resp["content"].as_array().unwrap().clone();
    let call = content.last().unwrap();
    assert_eq!(call["type"], "tool_use");
    assert_eq!(call["name"], "read_file");
    let path = call["input"]["path"].as_str().unwrap();
    assert!(path.contains("notes.txt"), "{path}");

    // The same request streamed gives the same call as a tool_use block.
    let mut streamed = req.clone();
    streamed["stream"] = json!(true);
    let (status, events) = post_sse(app.clone(), "/v1/messages", streamed.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{events:?}");
    let (_, start) = events
        .iter()
        .find(|(name, data)| {
            name == "content_block_start" && data["content_block"]["type"] == "tool_use"
        })
        .expect("no tool_use block streamed");
    assert_eq!(start["content_block"]["name"], "read_file");
    let partial: String = events
        .iter()
        .filter(|(name, data)| name == "content_block_delta" && data["index"] == start["index"])
        .map(|(_, data)| data["delta"]["partial_json"].as_str().unwrap())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&partial).unwrap(),
        call["input"]
    );

    req["messages"] = json!([
        question,
        { "role": "assistant", "content": content },
        { "role": "user", "content": [{
            "type": "tool_result",
            "tool_use_id": call["id"],
            "content": "The launch code is 4271.",
        }]},
    ]);
    let (status, resp) = post_messages(app, req.to_string()).await;
    eprintln!("{resp:#}");
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["stop_reason"], "end_turn");
    let text = resp["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("4271"), "{text}");
}

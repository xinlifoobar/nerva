//! The router end to end on the tiny fixture model from the `inference`
//! crate, with a small byte-level tokenizer that knows the ChatML tokens.

mod common;

use std::sync::Arc;

use axum::Router;
use axum::http::StatusCode;
use inference::{ChatTemplate, Message, Role, Tokenizer};
use inference_server::{AppState, Generator, router};
use serde_json::{Value, json};

use common::{post_json, post_messages};
use inference_server::ir;

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/qwen3-tiny.gguf"
);
const NAME: &str = "tiny";
/// The fixture model has no chat template, so the tests use Qwen3's.
const TEMPLATE: &str = include_str!("../../inference/tests/qwen3_chat_template.jinja");

fn template() -> ChatTemplate {
    ChatTemplate::new(TEMPLATE, "", "<|im_end|>").unwrap()
}

/// A byte-level BPE without merges: one token per printable ASCII byte, plus
/// space, newline and the ChatML special tokens. 99 tokens, so every id is
/// inside the tiny model's 256-token vocabulary.
fn tokenizer() -> Tokenizer {
    // Byte-level BPE maps printable ASCII to itself, space to `Ġ` and
    // newline to `Ċ`.
    let mut vocab = serde_json::Map::new();
    let chars = (b'!'..=b'~').map(char::from).chain(['Ġ', 'Ċ']);
    for (id, c) in chars.enumerate() {
        vocab.insert(c.to_string(), json!(id));
    }
    let first_special = vocab.len();
    let added: Vec<Value> = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
        .iter()
        .enumerate()
        .map(|(i, t)| {
            json!({
                "id": first_special + i, "content": t, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true,
            })
        })
        .collect();
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true,
    });
    let json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": [],
        },
    });
    Tokenizer::from_bytes(json.to_string().as_bytes()).unwrap()
}

fn app(context_len: usize) -> Router {
    let model = inference::load_file(MODEL).unwrap();
    router(Arc::new(AppState {
        model_name: NAME.into(),
        generator: Generator::new(model, Arc::new(tokenizer()), template(), context_len),
    }))
}

fn request(max_tokens: u32) -> Value {
    json!({
        "model": NAME,
        "max_tokens": max_tokens,
        "temperature": 0,
        "messages": [{ "role": "user", "content": "Hi" }],
    })
}

fn prompt_tokens() -> u32 {
    let prompt = template()
        .render(&[Message {
            role: Role::User,
            content: "Hi".into(),
        }])
        .unwrap();
    tokenizer().encode(&prompt).unwrap().len() as u32
}

fn text(resp: &Value) -> &str {
    resp["content"][0]["text"].as_str().unwrap_or("")
}

#[tokio::test]
async fn generates_a_message() {
    let (status, resp) = post_messages(app(256), request(8).to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert_eq!(resp["type"], "message");
    assert_eq!(resp["role"], "assistant");
    assert_eq!(resp["model"], NAME);
    assert!(resp["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(resp["stop_sequence"], Value::Null);
    assert_eq!(resp["usage"]["input_tokens"], prompt_tokens());

    let output = resp["usage"]["output_tokens"].as_u64().unwrap();
    match resp["stop_reason"].as_str().unwrap() {
        "max_tokens" => assert_eq!(output, 8),
        "end_turn" => assert!(output < 8),
        other => panic!("unexpected stop_reason {other}"),
    }
}

#[tokio::test]
async fn greedy_is_deterministic() {
    let app = app(256);
    let (_, a) = post_messages(app.clone(), request(8).to_string()).await;
    let (_, b) = post_messages(app, request(8).to_string()).await;
    assert_eq!(a["content"], b["content"]);
}

#[tokio::test]
async fn stop_sequence_spanning_tokens_cuts_the_text() {
    let app = app(256);
    let (_, full) = post_messages(app.clone(), request(16).to_string()).await;
    // Every test token is one character, so the first three characters of
    // the greedy reply are its first three tokens: the stop sequence spans
    // three text pieces and matches at the very start.
    let stop: String = text(&full).chars().take(3).collect();
    assert_eq!(stop.chars().count(), 3, "greedy reply too short: {full}");

    let mut req = request(16);
    req["stop_sequences"] = json!(["not in the reply", stop]);
    let (status, resp) = post_messages(app, req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert_eq!(resp["stop_reason"], "stop_sequence");
    assert_eq!(resp["stop_sequence"], stop);
    assert_eq!(resp["content"], json!([]));
    // Generation stopped as soon as the third token completed the match.
    assert_eq!(resp["usage"]["output_tokens"], 3);
}

#[tokio::test]
async fn wrong_model_is_not_found() {
    let mut req = request(4);
    req["model"] = json!("other");
    let (status, resp) = post_messages(app(256), req.to_string()).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(resp["type"], "error");
    assert_eq!(resp["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn prompt_too_long_for_context() {
    let ctx = prompt_tokens() as usize + 3;
    let (status, resp) = post_messages(app(ctx), request(4).to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "invalid_request_error");
    assert!(
        resp["error"]["message"]
            .as_str()
            .unwrap()
            .contains("context length"),
        "{resp}"
    );
    // Exactly filling the context is allowed.
    let (status, resp) = post_messages(app(ctx), request(3).to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
}

#[tokio::test]
async fn malformed_json_gets_a_messages_error() {
    let (status, resp) = post_messages(app(256), "{ nope").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(resp["type"], "error");
    assert_eq!(resp["error"]["type"], "invalid_request_error");
}

fn ir_request(max_tokens: u32) -> Value {
    json!({
        "model": NAME,
        "max_tokens": max_tokens,
        "sampling": { "temperature": 0 },
        "messages": [{ "role": "user", "content": "Hi" }],
    })
}

#[tokio::test]
async fn ir_endpoint_generates() {
    let (status, resp) = post_json(app(256), ir::PATH, ir_request(8).to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    let resp: ir::IrResponse = serde_json::from_value(resp).unwrap();
    assert_eq!(resp.model, NAME);
    assert_eq!(resp.message.role, ir::RoleJson::Assistant);
    assert_eq!(resp.usage.input_tokens, prompt_tokens());
    match resp.stop_reason {
        ir::StopReasonJson::MaxTokens => assert_eq!(resp.usage.output_tokens, 8),
        ir::StopReasonJson::EndTurn => assert!(resp.usage.output_tokens < 8),
        other => panic!("unexpected stop_reason {other:?}"),
    }
}

#[tokio::test]
async fn ir_and_messages_endpoints_agree() {
    let app = app(256);
    let (_, ir) = post_json(app.clone(), ir::PATH, ir_request(8).to_string()).await;
    let (_, messages) = post_messages(app, request(8).to_string()).await;
    assert_eq!(ir["message"]["content"].as_str().unwrap(), text(&messages));
    assert_eq!(ir["usage"], messages["usage"]);
}

#[tokio::test]
async fn ir_stop_sequence_is_reported() {
    let app = app(256);
    let (_, full) = post_json(app.clone(), ir::PATH, ir_request(16).to_string()).await;
    let stop: String = full["message"]["content"]
        .as_str()
        .unwrap()
        .chars()
        .take(2)
        .collect();
    assert_eq!(stop.chars().count(), 2, "greedy reply too short: {full}");

    let mut req = ir_request(16);
    req["stop"] = json!([stop]);
    let (status, resp) = post_json(app, ir::PATH, req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert_eq!(
        resp["stop_reason"],
        json!({ "type": "stop_sequence", "sequence": stop })
    );
    assert_eq!(resp["message"]["content"], "");
}

#[tokio::test]
async fn ir_errors() {
    let mut wrong_model = ir_request(4);
    wrong_model["model"] = json!("other");
    let mut bad_top_p = ir_request(4);
    bad_top_p["sampling"]["top_p"] = json!(0);
    let mut unknown = ir_request(4);
    unknown["top_k"] = json!(5);

    let cases = [
        (wrong_model.to_string(), StatusCode::NOT_FOUND, "not_found"),
        (
            bad_top_p.to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request",
        ),
        (
            unknown.to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request",
        ),
        (
            "{ nope".to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request",
        ),
    ];
    for (body, status, kind) in cases {
        let (got, resp) = post_json(app(256), ir::PATH, body.clone()).await;
        assert_eq!(got, status, "{body}: {resp}");
        assert_eq!(resp["error"]["type"], kind, "{body}: {resp}");
    }

    // Too long for the context is the client's fault too.
    let ctx = prompt_tokens() as usize + 3;
    let (status, resp) = post_json(app(ctx), ir::PATH, ir_request(4).to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "invalid_request");
}

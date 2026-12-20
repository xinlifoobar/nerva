//! The router end to end on the tiny fixture model from the `inference`
//! crate, with a small byte-level tokenizer that knows the ChatML tokens.

mod common;

use std::sync::Arc;

use axum::Router;
use axum::http::StatusCode;
use inference::{ChatTemplate, Message, Role, Tokenizer};
use inference_server::{AppState, Generator, router};
use serde_json::{Value, json};

use axum::body::Body;
use axum::http::Request;
use common::{post_json, post_messages};
use inference_server::ir;
use tower::ServiceExt;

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

fn generator(context_len: usize) -> Generator {
    generator_with(template(), context_len)
}

fn generator_with(template: ChatTemplate, context_len: usize) -> Generator {
    let model = inference::load_file(MODEL).unwrap();
    Generator::new(model, Arc::new(tokenizer()), template, context_len)
}

fn app(context_len: usize) -> Router {
    app_with(generator(context_len))
}

fn app_with(generator: Generator) -> Router {
    router(Arc::new(AppState {
        model_name: NAME.into(),
        generator,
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
        .render(&[Message::text(Role::User, "Hi")], &[])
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

/// Sends `body` to `POST path` and returns the status and, for a stream, its
/// server-sent events as (name, JSON data) pairs; an unnamed event has an
/// empty name, and Chat Completions' closing `[DONE]` is the JSON string
/// `"[DONE]"`. A non-stream response comes back as one event named `json`.
pub async fn post_sse(
    app: Router,
    path: &str,
    body: impl Into<Body>,
) -> (StatusCode, Vec<(String, Value)>) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .body(body.into())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let is_stream = resp
        .headers()
        .get("content-type")
        .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"));
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    if !is_stream {
        return (
            status,
            vec![("json".into(), serde_json::from_slice(&bytes).unwrap())],
        );
    }
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let events = text
        .split("\n\n")
        .filter(|block| !block.trim().is_empty())
        .map(|block| {
            let mut name = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("event:") {
                    name = v.trim_start().to_string();
                } else if let Some(v) = line.strip_prefix("data:") {
                    data.push_str(v.strip_prefix(' ').unwrap_or(v));
                }
            }
            let data = if data == "[DONE]" {
                Value::from(data)
            } else {
                serde_json::from_str(&data).unwrap()
            };
            (name, data)
        })
        .collect();
    (status, events)
}

fn names(events: &[(String, Value)]) -> Vec<&str> {
    events.iter().map(|(name, _)| name.as_str()).collect()
}

/// The text of a Messages stream's `content_block_delta` events, joined.
fn streamed_text(events: &[(String, Value)]) -> String {
    events
        .iter()
        .filter(|(name, _)| name == "content_block_delta")
        .map(|(_, data)| data["delta"]["text"].as_str().unwrap())
        .collect()
}

#[tokio::test]
async fn streamed_message_matches_the_whole_one() {
    let app = app(256);
    let (_, whole) = post_messages(app.clone(), request(16).to_string()).await;
    let mut req = request(16);
    req["stream"] = json!(true);
    let (status, events) = post_sse(app, "/v1/messages", req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{events:?}");

    // message_start, content_block_start, content_block_delta+,
    // content_block_stop, message_delta, message_stop.
    let names = names(&events);
    let deltas = names.len() - 5;
    assert!(deltas >= 1, "{names:?}");
    let mut expected = vec!["message_start", "content_block_start"];
    expected.extend(std::iter::repeat_n("content_block_delta", deltas));
    expected.extend(["content_block_stop", "message_delta", "message_stop"]);
    assert_eq!(names, expected);

    assert_eq!(streamed_text(&events), text(&whole));
    let start = &events[0].1["message"];
    assert!(start["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(start["model"], NAME);
    assert_eq!(
        start["usage"]["input_tokens"],
        whole["usage"]["input_tokens"]
    );
    let delta = &events[events.len() - 2].1;
    assert_eq!(delta["delta"]["stop_reason"], whole["stop_reason"]);
    assert_eq!(
        delta["usage"]["output_tokens"],
        whole["usage"]["output_tokens"]
    );
}

#[tokio::test]
async fn streamed_stop_sequence_is_never_sent() {
    let app = app(256);
    let (_, whole) = post_messages(app.clone(), request(16).to_string()).await;
    // A stop sequence in the middle of the greedy reply: the characters
    // before it are streamed, it and everything after it are not.
    let reply: Vec<char> = text(&whole).chars().collect();
    assert!(reply.len() >= 5, "greedy reply too short: {whole}");
    let stop: String = reply[3..5].iter().collect();
    let before = text(&whole)
        .split(stop.as_str())
        .next()
        .unwrap()
        .to_string();

    let mut req = request(16);
    req["stream"] = json!(true);
    req["stop_sequences"] = json!([stop]);
    let (status, events) = post_sse(app, "/v1/messages", req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{events:?}");
    assert_eq!(streamed_text(&events), before);
    let delta = &events[events.len() - 2].1;
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(delta["delta"]["stop_sequence"], stop);
}

#[tokio::test]
async fn stream_request_errors_are_plain_json() {
    let mut req = request(4);
    req["stream"] = json!(true);
    req["model"] = json!("other");
    let (status, events) = post_sse(app(256), "/v1/messages", req.to_string()).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(events[0].0, "json");
    assert_eq!(events[0].1["error"]["type"], "not_found_error");

    // Too long for the context is found before the stream starts too.
    let ctx = prompt_tokens() as usize + 3;
    let mut req = request(4);
    req["stream"] = json!(true);
    let (status, events) = post_sse(app(ctx), "/v1/messages", req.to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(events[0].1["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn ir_stream_matches_the_whole_reply() {
    let app = app(256);
    let (_, whole) = post_json(app.clone(), ir::PATH, ir_request(16).to_string()).await;
    let mut req = ir_request(16);
    req["stream"] = json!(true);
    let (status, events) = post_sse(app, ir::PATH, req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{events:?}");

    let events: Vec<ir::StreamEventJson> = events
        .into_iter()
        .map(|(name, data)| {
            let event: ir::StreamEventJson = serde_json::from_value(data).unwrap();
            assert_eq!(name, event.name());
            event
        })
        .collect();
    let (last, deltas) = events.split_last().unwrap();
    let text: String = deltas
        .iter()
        .map(|e| match e {
            ir::StreamEventJson::TextDelta { text } => text.as_str(),
            other => panic!("expected a text delta, got {other:?}"),
        })
        .collect();
    assert_eq!(text, whole["message"]["content"].as_str().unwrap());
    match last {
        ir::StreamEventJson::Stop { stop_reason, usage } => {
            assert_eq!(
                serde_json::to_value(stop_reason).unwrap(),
                whole["stop_reason"]
            );
            assert_eq!(serde_json::to_value(usage).unwrap(), whole["usage"]);
        }
        other => panic!("expected stop, got {other:?}"),
    }
}

#[test]
fn breaking_emit_cancels_generation() {
    let generator = generator(256);
    let req = inference::chat::GenerateRequest {
        messages: vec![Message::text(Role::User, "Hi")],
        tools: Vec::new(),
        max_tokens: 16,
        sampling: inference::chat::SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
        },
        stop: vec![],
    };
    let mut events = Vec::new();
    generator
        .run(generator.prepare(&req).unwrap(), |event| {
            events.push(event);
            std::ops::ControlFlow::Break(())
        })
        .unwrap();
    // One delta, then nothing: no Stop event after a cancellation.
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(matches!(
        events[0],
        inference::chat::StreamEvent::TextDelta(_)
    ));
}

fn tool_request() -> Value {
    let mut req = ir_request(4);
    req["tools"] = json!([{
        "name": "run_command",
        "description": "Run a command.",
        "parameters": { "type": "object", "properties": { "command": { "type": "string" } } },
    }]);
    req
}

#[tokio::test]
async fn ir_endpoint_renders_tools() {
    // The tiny model cannot be made to call a tool; this checks that the
    // tools reach the prompt and the reply is still served.
    let (status, resp) = post_json(app(4096), ir::PATH, tool_request().to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    let resp: ir::IrResponse = serde_json::from_value(resp).unwrap();
    assert!(resp.usage.input_tokens > prompt_tokens() + 100, "{resp:?}");
}

#[tokio::test]
async fn tools_need_a_template_with_a_tool_call_format() {
    let plain = ChatTemplate::new(
        "{% for m in messages %}{{ m.content }}{% endfor %}",
        "",
        "<|im_end|>",
    )
    .unwrap();
    let app = app_with(generator_with(plain, 256));
    let (status, resp) = post_json(app, ir::PATH, tool_request().to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "invalid_request");
    let message = resp["error"]["message"].as_str().unwrap();
    assert!(message.contains("tool-call format"), "{message}");
}

const CHAT: &str = "/v1/chat/completions";

/// The conversation of [`request`] as a Chat Completions request.
fn chat_request(max_tokens: u32) -> Value {
    json!({
        "model": NAME,
        "max_completion_tokens": max_tokens,
        "temperature": 0,
        "messages": [{ "role": "user", "content": "Hi" }],
    })
}

fn chat_text(resp: &Value) -> &str {
    resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
}

#[tokio::test]
async fn chat_completion_generates() {
    let (status, resp) = post_json(app(256), CHAT, chat_request(8).to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert_eq!(resp["object"], "chat.completion");
    assert_eq!(resp["model"], NAME);
    assert!(resp["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(resp["choices"][0]["message"]["role"], "assistant");
    let usage = &resp["usage"];
    assert_eq!(usage["prompt_tokens"], prompt_tokens());
    let completion = usage["completion_tokens"].as_u64().unwrap();
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        u64::from(prompt_tokens()) + completion
    );
    match resp["choices"][0]["finish_reason"].as_str().unwrap() {
        "length" => assert_eq!(completion, 8),
        "stop" => assert!(completion < 8),
        other => panic!("unexpected finish_reason {other}"),
    }
}

#[tokio::test]
async fn chat_and_messages_endpoints_agree() {
    // The same conversation through both APIs gives the same tokens at
    // temperature 0.
    let app = app(256);
    let (_, chat) = post_json(app.clone(), CHAT, chat_request(16).to_string()).await;
    let (_, messages) = post_messages(app, request(16).to_string()).await;
    assert_eq!(chat_text(&chat), text(&messages));
    assert_eq!(
        chat["usage"]["prompt_tokens"],
        messages["usage"]["input_tokens"]
    );
    assert_eq!(
        chat["usage"]["completion_tokens"],
        messages["usage"]["output_tokens"]
    );
    let finish = match messages["stop_reason"].as_str().unwrap() {
        "max_tokens" => "length",
        _ => "stop",
    };
    assert_eq!(chat["choices"][0]["finish_reason"], finish);
}

#[tokio::test]
async fn chat_without_a_limit_fills_the_context() {
    let ctx = prompt_tokens() as usize + 5;
    let mut req = chat_request(1);
    req.as_object_mut().unwrap().remove("max_completion_tokens");
    let (status, resp) = post_json(app(ctx), CHAT, req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    let completion = resp["usage"]["completion_tokens"].as_u64().unwrap();
    match resp["choices"][0]["finish_reason"].as_str().unwrap() {
        "length" => assert_eq!(completion, 5, "{resp}"),
        _ => assert!(completion < 5, "{resp}"),
    }

    // A prompt that fills the context leaves no room for a reply.
    let ctx = prompt_tokens() as usize;
    let (status, resp) = post_json(app(ctx), CHAT, req.to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "invalid_request_error");

    // A limit that is given must fit, as in the other APIs.
    let ctx = prompt_tokens() as usize + 3;
    let (status, _) = post_json(app(ctx), CHAT, chat_request(4).to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn chat_errors() {
    let mut wrong_model = chat_request(4);
    wrong_model["model"] = json!("other");
    let (status, resp) = post_json(app(256), CHAT, wrong_model.to_string()).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{resp}");
    assert_eq!(resp["error"]["code"], "model_not_found");

    let (status, resp) = post_json(app(256), CHAT, "{ nope").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn streamed_chat_matches_the_whole_one() {
    let app = app(256);
    let (_, whole) = post_json(app.clone(), CHAT, chat_request(16).to_string()).await;
    let mut req = chat_request(16);
    req["stream"] = json!(true);
    req["stream_options"] = json!({ "include_usage": true });
    let (status, events) = post_sse(app, CHAT, req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{events:?}");
    assert!(events.iter().all(|(name, _)| name.is_empty()), "{events:?}");

    let (done, chunks) = events.split_last().unwrap();
    assert_eq!(done.1, "[DONE]");
    let (usage, chunks) = chunks.split_last().unwrap();
    assert_eq!(usage.1["choices"], json!([]));
    assert_eq!(usage.1["usage"], whole["usage"]);

    let first = &chunks[0].1;
    assert_eq!(first["object"], "chat.completion.chunk");
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    let text: String = chunks
        .iter()
        .filter_map(|(_, c)| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, chat_text(&whole));
    let last = &chunks[chunks.len() - 1].1;
    assert_eq!(
        last["choices"][0]["finish_reason"],
        whole["choices"][0]["finish_reason"]
    );
    assert!(
        chunks.iter().all(|(_, c)| c["id"] == first["id"]),
        "{chunks:?}"
    );
}

#[tokio::test]
async fn chat_stream_errors_are_plain_json() {
    let mut req = chat_request(4);
    req["stream"] = json!(true);
    req["model"] = json!("other");
    let (status, events) = post_sse(app(256), CHAT, req.to_string()).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(events[0].0, "json");
    assert_eq!(events[0].1["error"]["code"], "model_not_found");
}

#[tokio::test]
async fn chat_renders_tools() {
    // As for the IR endpoint: the tools reach the prompt, and the prompt is
    // the same one the IR endpoint renders for the same tools.
    let mut req = chat_request(4);
    req["tools"] = json!([{
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a command.",
            "parameters": { "type": "object", "properties": { "command": { "type": "string" } } },
        },
    }]);
    let app = app(4096);
    let (status, chat) = post_json(app.clone(), CHAT, req.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{chat}");
    let (_, ir) = post_json(app, ir::PATH, tool_request().to_string()).await;
    assert_eq!(chat["usage"]["prompt_tokens"], ir["usage"]["input_tokens"]);
    assert!(
        chat["usage"]["prompt_tokens"].as_u64().unwrap() > u64::from(prompt_tokens()) + 100,
        "{chat}"
    );

    // `tool_choice: none` leaves them out.
    req["tool_choice"] = json!("none");
    let (_, none) = post_json(app_with(generator(4096)), CHAT, req.to_string()).await;
    assert_eq!(none["usage"]["prompt_tokens"], prompt_tokens());
}

//! The Messages API (`POST /v1/messages`), text only, whole or streamed.
//!
//! Converts the API's JSON to the IR and back. Everything specific to this
//! API lives here: field names, value ranges, which fields are allowed, the
//! response shape and the error format.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::AppState;
use crate::error::GenerateError;
use crate::sse::{self, SseEvent};
use inference::chat::{
    GenerateRequest, GenerateResponse, Message, Role, SamplingParams, StopReason, StreamEvent,
};

/// Handles `POST /v1/messages`.
///
/// The body is taken as bytes and parsed here rather than with axum's `Json`
/// extractor, so that malformed or unsupported requests get a Messages API
/// error instead of axum's plain-text 4xx. With `stream: true` the reply is
/// a stream of server-sent events; a request that fails before generation
/// starts still gets a JSON error with its status.
pub(crate) async fn create_message(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    match handle(state, &body).await {
        Ok(resp) => resp,
        Err(e) => e.into_response(),
    }
}

async fn handle(state: Arc<AppState>, body: &[u8]) -> Result<Response, ApiError> {
    let req = parse(body)?;
    let model = req.model.clone();
    let stream = req.stream;
    let ir = to_ir(req, &state.model_name)?;
    if stream {
        return stream_message(state, model, ir).await;
    }
    // Generation is CPU-bound and waits for the engine lock, so it runs on a
    // blocking thread to keep the runtime free to accept connections.
    let resp = tokio::task::spawn_blocking(move || state.generator.generate(&ir))
        .await
        .map_err(|e| ApiError::api(format!("generation task failed: {e}")))??;
    Ok(Json(MessagesResponse::new(model, resp)).into_response())
}

/// Streams the reply to `ir` as Messages API events.
async fn stream_message(
    state: Arc<AppState>,
    model: String,
    ir: GenerateRequest,
) -> Result<Response, ApiError> {
    let s = Arc::clone(&state);
    let prepared = tokio::task::spawn_blocking(move || s.generator.prepare(&ir))
        .await
        .map_err(|e| ApiError::api(format!("generation task failed: {e}")))??;
    let start = message_start(message_id(), model, prepared.prompt_tokens());
    let mut events = EventRenderer::default();
    Ok(sse::respond(state, prepared, vec![start], move |event| {
        events.render(event)
    }))
}

/// One Messages API stream event, tagged by `type`, which is also the SSE
/// event name. Its `Error` variant is also the API's error body.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum EventJson {
    MessageStart {
        message: MessagesResponse,
    },
    ContentBlockStart {
        index: u32,
        content_block: TextBlock,
    },
    ContentBlockDelta {
        index: u32,
        delta: TextBlock,
    },
    ContentBlockStop {
        index: u32,
    },
    MessageDelta {
        delta: StopJson,
        usage: OutputUsage,
    },
    MessageStop,
    Error {
        error: ErrorDetail,
    },
}

impl EventJson {
    fn into_sse(self) -> SseEvent {
        let name = match self {
            EventJson::MessageStart { .. } => "message_start",
            EventJson::ContentBlockStart { .. } => "content_block_start",
            EventJson::ContentBlockDelta { .. } => "content_block_delta",
            EventJson::ContentBlockStop { .. } => "content_block_stop",
            EventJson::MessageDelta { .. } => "message_delta",
            EventJson::MessageStop => "message_stop",
            EventJson::Error { .. } => "error",
        };
        SseEvent::json(name, &self)
    }
}

/// `message_delta`'s `delta`.
#[derive(Debug, Serialize)]
struct StopJson {
    stop_reason: &'static str,
    stop_sequence: Option<String>,
}

/// `message_delta`'s `usage`: only the output count is final there.
#[derive(Debug, Serialize)]
struct OutputUsage {
    output_tokens: u32,
}

/// `message_start`: the message with no content yet.
fn message_start(id: String, model: String, input_tokens: u32) -> SseEvent {
    EventJson::MessageStart {
        message: MessagesResponse {
            id,
            kind: "message",
            role: "assistant",
            model,
            content: vec![],
            stop_reason: None,
            stop_sequence: None,
            usage: UsageJson {
                input_tokens,
                output_tokens: 0,
            },
        },
    }
    .into_sse()
}

/// Turns generation events into Messages API events, after
/// `message_start`.
///
/// The one text block is opened by the first text, so a reply with no text
/// has no block, as in the non-streaming response.
#[derive(Debug, Default)]
struct EventRenderer {
    block_open: bool,
}

impl EventRenderer {
    fn render(&mut self, event: Result<StreamEvent, GenerateError>) -> Vec<SseEvent> {
        let mut out = Vec::new();
        match event {
            Ok(StreamEvent::TextDelta(text)) => {
                if !self.block_open {
                    self.block_open = true;
                    out.push(EventJson::ContentBlockStart {
                        index: 0,
                        content_block: TextBlock {
                            kind: "text",
                            text: String::new(),
                        },
                    });
                }
                out.push(EventJson::ContentBlockDelta {
                    index: 0,
                    delta: TextBlock {
                        kind: "text_delta",
                        text,
                    },
                });
            }
            // Requests through this API carry no tools, so the generator
            // never sends a call (tool use here is milestone T4 in
            // docs/tool-use.md).
            Ok(StreamEvent::ToolCall(_)) => {}
            Ok(StreamEvent::Stop { reason, usage }) => {
                if self.block_open {
                    out.push(EventJson::ContentBlockStop { index: 0 });
                }
                let (stop_reason, stop_sequence) = stop_reason(reason);
                out.push(EventJson::MessageDelta {
                    delta: StopJson {
                        stop_reason,
                        stop_sequence,
                    },
                    usage: OutputUsage {
                        output_tokens: usage.output_tokens,
                    },
                });
                out.push(EventJson::MessageStop);
            }
            Err(e) => out.push(EventJson::Error {
                error: ApiError::from(e).detail(),
            }),
        }
        out.into_iter().map(EventJson::into_sse).collect()
    }
}

/// The Messages API's `stop_reason` and `stop_sequence`.
fn stop_reason(reason: StopReason) -> (&'static str, Option<String>) {
    match reason {
        StopReason::EndTurn => ("end_turn", None),
        StopReason::MaxTokens => ("max_tokens", None),
        StopReason::StopSequence(s) => ("stop_sequence", Some(s)),
        StopReason::ToolUse => ("tool_use", None),
    }
}

/// A request body. Unknown fields, including ones the API has but this
/// server does not support yet (`tools`, `top_k`, `thinking`, `metadata`,
/// ...), are rejected by name rather than ignored.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MessagesRequest {
    model: String,
    /// Signed, so that a negative value gets the range error below, which
    /// names the field, instead of a serde type error, which does not.
    max_tokens: i64,
    messages: Vec<InputMessage>,
    system: Option<Content>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InputMessage {
    role: InputRole,
    content: Content,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum InputRole {
    User,
    Assistant,
}

/// Message or system content: a string or a list of `text` blocks, joined.
///
/// Parsed from a raw JSON value rather than an untagged enum, whose error
/// ("did not match any variant") would not say what is wrong.
#[derive(Debug)]
struct Content(String);

impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Content::from_value(Value::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl Content {
    fn from_value(v: Value) -> Result<Self, String> {
        let blocks = match v {
            Value::String(s) => return Ok(Content(s)),
            Value::Array(blocks) => blocks,
            _ => return Err("content must be a string or a list of content blocks".into()),
        };
        let mut text = String::new();
        for block in blocks {
            let Value::Object(mut block) = block else {
                return Err("content block must be an object".into());
            };
            match block.remove("type") {
                Some(Value::String(t)) if t == "text" => {}
                Some(Value::String(t)) => {
                    return Err(format!("content block type `{t}` is not supported"));
                }
                _ => return Err("content block needs a string `type`".into()),
            }
            let Some(Value::String(t)) = block.remove("text") else {
                return Err("text content block needs a string `text`".into());
            };
            if let Some(field) = block.keys().next() {
                return Err(format!("unknown field `{field}` in text content block"));
            }
            text.push_str(&t);
        }
        Ok(Content(text))
    }
}

fn parse(body: &[u8]) -> Result<MessagesRequest, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::invalid_request(e.to_string()))
}

/// Applies this API's rules and builds the IR request.
fn to_ir(req: MessagesRequest, model_name: &str) -> Result<GenerateRequest, ApiError> {
    if req.model != model_name {
        return Err(ApiError::not_found(format!(
            "model `{}` not found; this server serves `{model_name}`",
            req.model
        )));
    }
    let max_tokens = u32::try_from(req.max_tokens)
        .ok()
        .filter(|&n| n >= 1)
        .ok_or_else(|| {
            ApiError::invalid_request(format!("max_tokens must be in [1, {}]", u32::MAX))
        })?;
    let defaults = SamplingParams::default();
    let temperature = req.temperature.unwrap_or(defaults.temperature);
    if !(0.0..=1.0).contains(&temperature) {
        return Err(ApiError::invalid_request("temperature must be in [0, 1]"));
    }
    let top_p = req.top_p.unwrap_or(defaults.top_p);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(ApiError::invalid_request("top_p must be in (0, 1]"));
    }
    if req.stop_sequences.iter().any(String::is_empty) {
        return Err(ApiError::invalid_request(
            "stop_sequences must not be empty strings",
        ));
    }
    if req.messages.is_empty() {
        return Err(ApiError::invalid_request("messages must not be empty"));
    }
    let mut expected = InputRole::User;
    for (i, m) in req.messages.iter().enumerate() {
        if m.role != expected {
            return Err(ApiError::invalid_request(format!(
                "messages[{i}]: roles must alternate user/assistant, starting with user"
            )));
        }
        expected = match m.role {
            InputRole::User => InputRole::Assistant,
            InputRole::Assistant => InputRole::User,
        };
    }

    if let Some(last) = req.messages.last()
        && last.role == InputRole::Assistant
        && last.content.0.ends_with(char::is_whitespace)
    {
        return Err(ApiError::invalid_request(
            "final assistant content cannot end with trailing whitespace",
        ));
    }

    let system = req
        .system
        .map(|Content(content)| Message::text(Role::System, content));
    let messages = system
        .into_iter()
        .chain(req.messages.into_iter().map(|m| {
            let role = match m.role {
                InputRole::User => Role::User,
                InputRole::Assistant => Role::Assistant,
            };
            Message::text(role, m.content.0)
        }))
        .collect();
    Ok(GenerateRequest {
        messages,
        tools: Vec::new(),
        max_tokens,
        sampling: SamplingParams { temperature, top_p },
        stop: req.stop_sequences,
    })
}

/// A response body.
#[derive(Debug, Serialize)]
struct MessagesResponse {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<TextBlock>,
    /// `None` only in a stream's `message_start`.
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: UsageJson,
}

#[derive(Debug, Serialize)]
struct TextBlock {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
}

#[derive(Debug, Serialize)]
struct UsageJson {
    input_tokens: u32,
    output_tokens: u32,
}

impl MessagesResponse {
    fn new(model: String, resp: GenerateResponse) -> Self {
        let (stop_reason, stop_sequence) = stop_reason(resp.stop_reason);
        // The API returns no block rather than an empty one, for example when
        // a prefilled reply ends at once.
        let content = if resp.message.content.is_empty() {
            vec![]
        } else {
            vec![TextBlock {
                kind: "text",
                text: resp.message.content,
            }]
        };
        MessagesResponse {
            id: message_id(),
            kind: "message",
            role: "assistant",
            model,
            content,
            stop_reason: Some(stop_reason),
            stop_sequence,
            usage: UsageJson {
                input_tokens: resp.usage.input_tokens,
                output_tokens: resp.usage.output_tokens,
            },
        }
    }
}

/// A unique `msg_...` id: start time of the process plus a counter, so ids
/// differ across restarts and within one run.
fn message_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static START: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let start = *START.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    });
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("msg_{start:016x}{n:08x}")
}

/// An error in the Messages API format:
/// `{"type": "error", "error": {"type": ..., "message": ...}}`.
#[derive(Debug)]
pub(crate) struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn invalid_request(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
        }
    }

    fn not_found(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: message.into(),
        }
    }

    fn api(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "api_error",
            message: message.into(),
        }
    }
}

/// The inside of an error body: `{"type": ..., "message": ...}`.
#[derive(Debug, Serialize)]
struct ErrorDetail {
    #[serde(rename = "type")]
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn detail(self) -> ErrorDetail {
        ErrorDetail {
            kind: self.kind,
            message: self.message,
        }
    }
}

impl From<GenerateError> for ApiError {
    fn from(e: GenerateError) -> Self {
        if e.is_client_error() {
            ApiError::invalid_request(e.to_string())
        } else {
            ApiError::api(e.to_string())
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        // The body is the same JSON as a mid-stream `error` event's data.
        let status = self.status;
        (
            status,
            Json(EventJson::Error {
                error: self.detail(),
            }),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference::chat::Usage;
    use serde_json::json;

    const MODEL: &str = "Qwen3-0.6B";

    fn ir(body: Value) -> Result<GenerateRequest, ApiError> {
        to_ir(parse(body.to_string().as_bytes())?, MODEL)
    }

    fn base() -> Value {
        json!({
            "model": MODEL,
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "Hi" }],
        })
    }

    fn with(field: &str, value: Value) -> Value {
        let mut b = base();
        b[field] = value;
        b
    }

    fn msg(role: Role, content: &str) -> Message {
        Message::text(role, content)
    }

    #[track_caller]
    fn assert_error(body: Value, status: StatusCode, kind: &str, needle: &str) {
        let e = ir(body).unwrap_err();
        assert_eq!((e.status, e.kind), (status, kind), "{}", e.message);
        assert!(
            e.message.contains(needle),
            "{:?} lacks {needle:?}",
            e.message
        );
    }

    #[test]
    fn minimal_request_uses_defaults() {
        assert_eq!(
            ir(base()).unwrap(),
            GenerateRequest {
                messages: vec![msg(Role::User, "Hi")],
                tools: Vec::new(),
                max_tokens: 16,
                sampling: SamplingParams {
                    temperature: 1.0,
                    top_p: 1.0
                },
                stop: vec![],
            }
        );
    }

    #[test]
    fn full_request() {
        let body = json!({
            "model": MODEL,
            "max_tokens": 256,
            "system": [{ "type": "text", "text": "Be " }, { "type": "text", "text": "brief." }],
            "messages": [
                { "role": "user", "content": [{ "type": "text", "text": "Hi" }] },
                { "role": "assistant", "content": "Hello" },
                { "role": "user", "content": "Primes?" },
                { "role": "assistant", "content": "2," },
            ],
            "temperature": 0.7,
            "top_p": 0.9,
            "stop_sequences": ["\n\n"],
            "stream": false,
        });
        assert_eq!(
            ir(body).unwrap(),
            GenerateRequest {
                messages: vec![
                    msg(Role::System, "Be brief."),
                    msg(Role::User, "Hi"),
                    msg(Role::Assistant, "Hello"),
                    msg(Role::User, "Primes?"),
                    msg(Role::Assistant, "2,"),
                ],
                tools: Vec::new(),
                max_tokens: 256,
                sampling: SamplingParams {
                    temperature: 0.7,
                    top_p: 0.9
                },
                stop: vec!["\n\n".into()],
            }
        );
    }

    #[test]
    fn unsupported_and_unknown_fields_are_named() {
        for field in [
            "tools",
            "tool_choice",
            "top_k",
            "thinking",
            "metadata",
            "bogus",
        ] {
            assert_error(
                with(field, json!(1)),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("`{field}`"),
            );
        }
        let mut b = base();
        b["messages"][0]["name"] = json!("x");
        assert_error(
            b,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`name`",
        );
    }

    #[test]
    fn streaming_is_accepted() {
        assert!(ir(with("stream", json!(true))).is_ok());
    }

    fn names(events: &[SseEvent]) -> Vec<&'static str> {
        events.iter().map(|e| e.name).collect()
    }

    #[test]
    fn stream_events_follow_the_messages_api() {
        let start = message_start("msg_1".into(), MODEL.into(), 24);
        assert_eq!(start.name, "message_start");
        assert_eq!(
            start.parsed(),
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": MODEL,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": 24, "output_tokens": 0 },
                },
            })
        );

        let mut r = EventRenderer::default();
        let first = r.render(Ok(StreamEvent::TextDelta("2, ".into())));
        assert_eq!(
            names(&first),
            ["content_block_start", "content_block_delta"]
        );
        assert_eq!(
            first[0].parsed(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" },
            })
        );
        assert_eq!(
            first[1].parsed(),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": "2, " },
            })
        );
        let second = r.render(Ok(StreamEvent::TextDelta("3".into())));
        assert_eq!(names(&second), ["content_block_delta"]);

        let stop = r.render(Ok(StreamEvent::Stop {
            reason: StopReason::StopSequence("\n".into()),
            usage: Usage {
                input_tokens: 24,
                output_tokens: 3,
            },
        }));
        assert_eq!(
            names(&stop),
            ["content_block_stop", "message_delta", "message_stop"]
        );
        assert_eq!(
            stop[0].parsed(),
            json!({ "type": "content_block_stop", "index": 0 })
        );
        assert_eq!(
            stop[1].parsed(),
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "stop_sequence", "stop_sequence": "\n" },
                "usage": { "output_tokens": 3 },
            })
        );
        assert_eq!(stop[2].parsed(), json!({ "type": "message_stop" }));
    }

    #[test]
    fn empty_streamed_reply_has_no_block() {
        let mut r = EventRenderer::default();
        let stop = r.render(Ok(StreamEvent::Stop {
            reason: StopReason::EndTurn,
            usage: Usage {
                input_tokens: 1,
                output_tokens: 1,
            },
        }));
        assert_eq!(names(&stop), ["message_delta", "message_stop"]);
        assert_eq!(stop[0].parsed()["delta"]["stop_reason"], "end_turn");
        assert_eq!(stop[0].parsed()["delta"]["stop_sequence"], Value::Null);
    }

    #[test]
    fn mid_stream_failure_is_an_error_event() {
        let e = GenerateError::Engine(inference::Error::EmptyPrompt);
        let events = EventRenderer::default().render(Err(e));
        assert_eq!(names(&events), ["error"]);
        assert_eq!(events[0].parsed()["type"], "error");
        assert_eq!(events[0].parsed()["error"]["type"], "api_error");
    }

    #[test]
    fn non_text_content_is_rejected() {
        let image = json!([{ "type": "image", "source": {} }]);
        let mut b = base();
        b["messages"][0]["content"] = image.clone();
        assert_error(
            b,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`image`",
        );
        assert_error(
            with("system", image),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`image`",
        );
        let cached = json!([{ "type": "text", "text": "x", "cache_control": {} }]);
        assert_error(
            with("system", cached),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`cache_control`",
        );
        assert_error(
            with("system", json!(3)),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "string or a list",
        );
    }

    #[test]
    fn malformed_json_and_missing_fields() {
        let e = parse(b"{ nope").unwrap_err();
        assert_eq!(
            (e.status, e.kind),
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        );
        let mut b = base();
        b.as_object_mut().unwrap().remove("max_tokens");
        assert_error(
            b,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`max_tokens`",
        );
    }

    #[test]
    fn wrong_model_is_not_found() {
        assert_error(
            with("model", json!("other")),
            StatusCode::NOT_FOUND,
            "not_found_error",
            "`other`",
        );
    }

    #[test]
    fn value_ranges() {
        let bad = [
            ("max_tokens", json!(0), "max_tokens"),
            ("max_tokens", json!(-1), "max_tokens"),
            ("max_tokens", json!(1u64 << 32), "max_tokens"),
            ("temperature", json!(-0.1), "temperature"),
            ("temperature", json!(1.5), "temperature"),
            ("top_p", json!(0.0), "top_p"),
            ("top_p", json!(1.01), "top_p"),
            ("stop_sequences", json!([""]), "stop_sequences"),
        ];
        for (field, value, needle) in bad {
            assert_error(
                with(field, value),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                needle,
            );
        }
        for (field, value) in [
            ("temperature", json!(0)),
            ("temperature", json!(1)),
            ("top_p", json!(1)),
        ] {
            assert!(ir(with(field, value)).is_ok());
        }
    }

    #[test]
    fn conversation_shape() {
        let user = json!({ "role": "user", "content": "a" });
        let assistant = json!({ "role": "assistant", "content": "b" });
        for messages in [
            json!([]),
            json!([assistant]),
            json!([user, user]),
            json!([user, assistant, assistant]),
            json!([{ "role": "system", "content": "s" }]),
            json!([user, { "role": "assistant", "content": "prefill " }]),
        ] {
            let e = ir(with("messages", messages.clone())).unwrap_err();
            assert_eq!(
                e.status,
                StatusCode::BAD_REQUEST,
                "{messages}: {}",
                e.message
            );
        }
    }

    #[test]
    fn response_shape() {
        let usage = Usage {
            input_tokens: 24,
            output_tokens: 8,
        };
        let render = |content: &str, stop_reason| {
            let mut v = serde_json::to_value(MessagesResponse::new(
                MODEL.into(),
                GenerateResponse {
                    message: msg(Role::Assistant, content),
                    stop_reason,
                    usage,
                },
            ))
            .unwrap();
            let id = v.as_object_mut().unwrap().remove("id").unwrap();
            assert!(id.as_str().unwrap().starts_with("msg_"), "{id}");
            v
        };
        assert_eq!(
            render("2, 3 and 5.", StopReason::EndTurn),
            json!({
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{ "type": "text", "text": "2, 3 and 5." }],
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": { "input_tokens": 24, "output_tokens": 8 },
            })
        );
        let v = render("", StopReason::StopSequence("\n\n".into()));
        assert_eq!(v["content"], json!([]));
        assert_eq!(v["stop_reason"], "stop_sequence");
        assert_eq!(v["stop_sequence"], "\n\n");
        assert_eq!(
            render("x", StopReason::MaxTokens)["stop_reason"],
            "max_tokens"
        );
    }

    #[test]
    fn message_ids_are_unique() {
        assert_ne!(message_id(), message_id());
    }
}

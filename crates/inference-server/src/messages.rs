//! The Messages API (`POST /v1/messages`): text and client tools, whole or
//! streamed.
//!
//! Converts the API's JSON to the IR and back. Everything specific to this
//! API lives here: field names, value ranges, which fields are allowed, the
//! response shape and the error format. Tool use follows
//! `docs/tool-use.md` (Messages API).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::AppState;
use crate::error::GenerateError;
use crate::ir::json_from_text;
use crate::sse::{self, SseEvent};
use inference::chat::{
    GenerateRequest, GenerateResponse, Message, Role, SamplingParams, StopReason, StreamEvent,
    ToolCall, ToolSpec,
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
    let Translated { ir, parallel } = to_ir(req, &state.model_name)?;
    if stream {
        return stream_message(state, model, ir, parallel).await;
    }
    // Generation is CPU-bound and waits for the engine lock, so it runs on a
    // blocking thread to keep the runtime free to accept connections.
    let resp = tokio::task::spawn_blocking(move || state.generator.generate(&ir))
        .await
        .map_err(|e| ApiError::api(format!("generation task failed: {e}")))??;
    Ok(Json(MessagesResponse::new(model, resp, parallel)).into_response())
}

/// Streams the reply to `ir` as Messages API events.
async fn stream_message(
    state: Arc<AppState>,
    model: String,
    ir: GenerateRequest,
    parallel: bool,
) -> Result<Response, ApiError> {
    let s = Arc::clone(&state);
    let prepared = tokio::task::spawn_blocking(move || s.generator.prepare(&ir))
        .await
        .map_err(|e| ApiError::api(format!("generation task failed: {e}")))??;
    let start = message_start(message_id(), model, prepared.prompt_tokens());
    let mut events = EventRenderer::new(parallel);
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
        content_block: ContentBlockJson,
    },
    ContentBlockDelta {
        index: u32,
        delta: DeltaJson,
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

/// A `content_block_delta`'s `delta`.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum DeltaJson {
    TextDelta { text: String },
    InputJsonDelta { partial_json: String },
}

/// Turns generation events into Messages API events, after
/// `message_start`.
///
/// The text block is opened by the first text, so a reply with no text has
/// no text block, as in the non-streaming response. Each tool call is a
/// block of its own after it, sent whole: the generator only reports a call
/// once generation has ended.
#[derive(Debug, Default)]
struct EventRenderer {
    /// The index the next block gets.
    next_index: u32,
    /// The text block, at `next_index - 1`, is open.
    text_open: bool,
    /// How many more calls may be sent; `None` is no limit.
    calls_left: Option<usize>,
}

impl EventRenderer {
    /// `parallel: false` sends only the first call, for
    /// `disable_parallel_tool_use`.
    fn new(parallel: bool) -> Self {
        EventRenderer {
            calls_left: (!parallel).then_some(1),
            ..EventRenderer::default()
        }
    }

    fn open_block(&mut self, content_block: ContentBlockJson, out: &mut Vec<EventJson>) -> u32 {
        let index = self.next_index;
        self.next_index += 1;
        out.push(EventJson::ContentBlockStart {
            index,
            content_block,
        });
        index
    }

    fn close_text(&mut self, out: &mut Vec<EventJson>) {
        if self.text_open {
            self.text_open = false;
            out.push(EventJson::ContentBlockStop {
                index: self.next_index - 1,
            });
        }
    }

    fn render(&mut self, event: Result<StreamEvent, GenerateError>) -> Vec<SseEvent> {
        let mut out = Vec::new();
        match event {
            Ok(StreamEvent::TextDelta(text)) => {
                if !self.text_open {
                    self.text_open = true;
                    self.open_block(
                        ContentBlockJson::Text {
                            text: String::new(),
                        },
                        &mut out,
                    );
                }
                out.push(EventJson::ContentBlockDelta {
                    index: self.next_index - 1,
                    delta: DeltaJson::TextDelta { text },
                });
            }
            Ok(StreamEvent::ToolCall(call)) => {
                if let Some(left) = &mut self.calls_left {
                    if *left == 0 {
                        return Vec::new();
                    }
                    *left -= 1;
                }
                self.close_text(&mut out);
                // As in the real API, the block starts with an empty input
                // and the arguments follow as JSON text; one piece is valid,
                // since clients join them.
                let index = self.open_block(
                    ContentBlockJson::ToolUse {
                        id: call.id,
                        name: call.name,
                        input: Value::Object(serde_json::Map::new()),
                    },
                    &mut out,
                );
                out.push(EventJson::ContentBlockDelta {
                    index,
                    delta: DeltaJson::InputJsonDelta {
                        partial_json: call.arguments,
                    },
                });
                out.push(EventJson::ContentBlockStop { index });
            }
            Ok(StreamEvent::Stop { reason, usage }) => {
                self.close_text(&mut out);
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
/// server does not support (`top_k`, `thinking`, ...), are rejected by name
/// rather than ignored, so a client never gets a silently different
/// distribution.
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
    #[serde(default)]
    tools: Vec<ToolJson>,
    tool_choice: Option<ToolChoice>,
    /// Accepted and ignored: it changes no generated token, and this server
    /// keeps no per-user state.
    #[serde(rename = "metadata")]
    _metadata: Option<IgnoredAny>,
}

/// A tool definition. Only client tools with a JSON schema are supported;
/// server tools (web search and the like) have another `type` and are
/// refused.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolJson {
    name: String,
    #[serde(default)]
    description: String,
    /// Optional here so that a server tool, which has none, is refused for
    /// its `type` rather than for a missing schema.
    input_schema: Option<Value>,
    #[serde(rename = "type")]
    kind: Option<String>,
    /// Accepted and ignored: this server has no prompt cache to steer.
    #[serde(rename = "cache_control")]
    _cache_control: Option<IgnoredAny>,
}

impl ToolJson {
    fn into_spec(self, i: usize) -> Result<ToolSpec, ApiError> {
        if let Some(kind) = self.kind.filter(|k| k != "custom") {
            return Err(ApiError::invalid_request(format!(
                "tools[{i}]: tool type `{kind}` is not supported; only custom tools with an input_schema are"
            )));
        }
        let schema = self.input_schema.ok_or_else(|| {
            ApiError::invalid_request(format!("tools[{i}]: missing field `input_schema`"))
        })?;
        Ok(ToolSpec {
            name: self.name,
            description: self.description,
            parameters: schema.to_string(),
        })
    }
}

/// `tool_choice`. Forcing a call (`any`, `tool`) needs constrained decoding,
/// which this server does not have, so those are refused; their fields are
/// parsed only so the error names the real problem.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ToolChoice {
    Auto {
        #[serde(default)]
        disable_parallel_tool_use: bool,
    },
    None,
    Any {
        #[serde(default, rename = "disable_parallel_tool_use")]
        _disable_parallel_tool_use: bool,
    },
    Tool {
        #[serde(rename = "name")]
        _name: String,
        #[serde(default, rename = "disable_parallel_tool_use")]
        _disable_parallel_tool_use: bool,
    },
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

/// Message or system content: a string, which is one text block, or a list
/// of content blocks.
///
/// Parsed from a raw JSON value rather than an untagged enum, whose error
/// ("did not match any variant") would not say what is wrong.
#[derive(Debug)]
struct Content(Vec<Block>);

/// A content block this server understands.
#[derive(Debug, Clone, PartialEq)]
enum Block {
    Text(String),
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        /// The result's text blocks, joined.
        content: String,
        is_error: bool,
    },
}

impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Content::from_value(Value::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl Content {
    fn from_value(v: Value) -> Result<Self, String> {
        match v {
            Value::String(s) => Ok(Content(vec![Block::Text(s)])),
            Value::Array(blocks) => blocks
                .into_iter()
                .map(parse_block)
                .collect::<Result<_, _>>()
                .map(Content),
            _ => Err("content must be a string or a list of content blocks".into()),
        }
    }

    /// The text of content that may only hold text blocks, joined; `what`
    /// names it in the error.
    fn text_only(self, what: &str) -> Result<String, String> {
        self.0
            .into_iter()
            .map(|b| match b {
                Block::Text(t) => Ok(t),
                _ => Err(format!("{what} may only hold text blocks")),
            })
            .collect()
    }
}

fn parse_block(block: Value) -> Result<Block, String> {
    let Value::Object(mut block) = block else {
        return Err("content block must be an object".into());
    };
    let kind = match block.remove("type") {
        Some(Value::String(t)) => t,
        _ => return Err("content block needs a string `type`".into()),
    };
    // Accepted and ignored on every block: this server has no prompt cache
    // to steer, and harnesses send it routinely.
    block.remove("cache_control");
    let mut string = |field: &str| match block.remove(field) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(format!("{kind} content block needs a string `{field}`")),
    };
    let parsed = match kind.as_str() {
        "text" => Block::Text(string("text")?),
        "tool_use" => {
            let id = string("id")?;
            let name = string("name")?;
            let input = block
                .remove("input")
                .ok_or("tool_use content block needs `input`")?;
            Block::ToolUse { id, name, input }
        }
        "tool_result" => {
            let tool_use_id = string("tool_use_id")?;
            let content = match block.remove("content") {
                None => String::new(),
                Some(v) => Content::from_value(v)?.text_only("tool_result content")?,
            };
            let is_error = match block.remove("is_error") {
                None => false,
                Some(Value::Bool(e)) => e,
                Some(_) => return Err("tool_result `is_error` must be a boolean".into()),
            };
            Block::ToolResult {
                tool_use_id,
                content,
                is_error,
            }
        }
        t => return Err(format!("content block type `{t}` is not supported")),
    };
    if let Some(field) = block.keys().next() {
        return Err(format!("unknown field `{field}` in {kind} content block"));
    }
    Ok(parsed)
}

fn parse(body: &[u8]) -> Result<MessagesRequest, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::invalid_request(e.to_string()))
}

/// A request translated to the IR, with what the IR does not carry.
#[derive(Debug)]
struct Translated {
    ir: GenerateRequest,
    /// `false` for `disable_parallel_tool_use`: only the first call the
    /// model makes is returned.
    parallel: bool,
}

/// Applies this API's rules and builds the IR request.
fn to_ir(req: MessagesRequest, model_name: &str) -> Result<Translated, ApiError> {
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

    let (offer_tools, parallel) = match req.tool_choice {
        None => (true, true),
        Some(ToolChoice::Auto {
            disable_parallel_tool_use,
        }) => (true, !disable_parallel_tool_use),
        Some(ToolChoice::None) => (false, true),
        Some(ToolChoice::Any { .. } | ToolChoice::Tool { .. }) => {
            return Err(ApiError::invalid_request(
                "tool_choice `any` and `tool` are not supported: forcing a call needs constrained decoding",
            ));
        }
    };
    let tools = req
        .tools
        .into_iter()
        .enumerate()
        .map(|(i, t)| t.into_spec(i))
        .collect::<Result<Vec<_>, _>>()?;
    // With `none` the model is not shown the tools, so it answers in text.
    let tools = if offer_tools { tools } else { Vec::new() };

    let mut messages = Vec::new();
    if let Some(system) = req.system {
        let text = system
            .text_only("system")
            .map_err(ApiError::invalid_request)?;
        messages.push(Message::text(Role::System, text));
    }
    // Ids of the previous assistant message's calls not answered yet.
    let mut unanswered: Vec<String> = Vec::new();
    for (i, m) in req.messages.into_iter().enumerate() {
        let error = |what: &str| ApiError::invalid_request(format!("messages[{i}]: {what}"));
        match m.role {
            InputRole::Assistant => {
                let mut message = Message::text(Role::Assistant, "");
                for block in m.content.0 {
                    match block {
                        // The IR keeps a message's text before its calls.
                        Block::Text(_) if !message.tool_calls.is_empty() => {
                            return Err(error("a text block cannot follow a tool_use block"));
                        }
                        Block::Text(t) => message.content.push_str(&t),
                        Block::ToolUse { id, name, input } => message.tool_calls.push(ToolCall {
                            id,
                            name,
                            arguments: input.to_string(),
                        }),
                        Block::ToolResult { .. } => {
                            return Err(error("tool_result blocks belong in user messages"));
                        }
                    }
                }
                unanswered = message.tool_calls.iter().map(|c| c.id.clone()).collect();
                messages.push(message);
            }
            InputRole::User => {
                let mut text: Option<String> = None;
                let mut results = false;
                for block in m.content.0 {
                    match block {
                        Block::Text(t) => text.get_or_insert_with(String::new).push_str(&t),
                        Block::ToolResult { .. } if text.is_some() => {
                            return Err(error("tool_result blocks must come before any text"));
                        }
                        Block::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            results = true;
                            unanswered.retain(|id| *id != tool_use_id);
                            let content = if is_error {
                                format!("Error: {content}")
                            } else {
                                content
                            };
                            let mut message = Message::text(Role::Tool, content);
                            message.tool_call_id = Some(tool_use_id);
                            messages.push(message);
                        }
                        Block::ToolUse { .. } => {
                            return Err(error("tool_use blocks belong in assistant messages"));
                        }
                    }
                }
                if let Some(id) = unanswered.first() {
                    return Err(error(&format!(
                        "tool_use `{id}` of the previous message has no tool_result"
                    )));
                }
                // A message of results alone adds no user turn.
                if text.is_some() || !results {
                    messages.push(Message::text(Role::User, text.unwrap_or_default()));
                }
            }
        }
    }

    if let Some(last) = messages.last()
        && last.role == Role::Assistant
        && last.content.ends_with(char::is_whitespace)
    {
        return Err(ApiError::invalid_request(
            "final assistant content cannot end with trailing whitespace",
        ));
    }
    let ir = GenerateRequest {
        messages,
        tools,
        max_tokens,
        sampling: SamplingParams { temperature, top_p },
        stop: req.stop_sequences,
    };
    // The IR's own rules cover the rest: tool names and schemas, call
    // inputs, results answering a call, and no calls in a prefill.
    crate::ir::validate(&ir).map_err(ApiError::invalid_request)?;
    Ok(Translated { ir, parallel })
}

/// A response body.
#[derive(Debug, Serialize)]
struct MessagesResponse {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<ContentBlockJson>,
    /// `None` only in a stream's `message_start`.
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: UsageJson,
}

/// A content block of a reply, whole or as a stream's
/// `content_block_start`.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentBlockJson {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

impl From<ToolCall> for ContentBlockJson {
    fn from(c: ToolCall) -> Self {
        ContentBlockJson::ToolUse {
            input: json_from_text(&c.arguments),
            id: c.id,
            name: c.name,
        }
    }
}

#[derive(Debug, Serialize)]
struct UsageJson {
    input_tokens: u32,
    output_tokens: u32,
}

impl MessagesResponse {
    /// `parallel: false` keeps only the first call, for
    /// `disable_parallel_tool_use`.
    fn new(model: String, resp: GenerateResponse, parallel: bool) -> Self {
        let (stop_reason, stop_sequence) = stop_reason(resp.stop_reason);
        let mut content = Vec::new();
        // The API returns no block rather than an empty one, for example when
        // a prefilled reply ends at once or a reply only calls tools.
        if !resp.message.content.is_empty() {
            content.push(ContentBlockJson::Text {
                text: resp.message.content,
            });
        }
        let calls = if parallel { usize::MAX } else { 1 };
        content.extend(
            resp.message
                .tool_calls
                .into_iter()
                .take(calls)
                .map(ContentBlockJson::from),
        );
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

    fn translate(body: Value) -> Result<Translated, ApiError> {
        to_ir(parse(body.to_string().as_bytes())?, MODEL)
    }

    fn ir(body: Value) -> Result<GenerateRequest, ApiError> {
        translate(body).map(|t| t.ir)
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
        for field in ["top_k", "thinking", "bogus"] {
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
        assert_error(
            with(
                "system",
                json!([{ "type": "text", "text": "x", "citations": [] }]),
            ),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`citations`",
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
                true,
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

    const SCHEMA: &str = r#"{"type":"object","properties":{"command":{"type":"string"}}}"#;

    fn tools_json() -> Value {
        json!([{
            "name": "run_command",
            "description": "Run a command.",
            "input_schema": serde_json::from_str::<Value>(SCHEMA).unwrap(),
            "cache_control": { "type": "ephemeral" },
        }])
    }

    fn run_command() -> ToolSpec {
        ToolSpec {
            name: "run_command".into(),
            description: "Run a command.".into(),
            parameters: SCHEMA.into(),
        }
    }

    fn call(id: &str, command: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "run_command".into(),
            arguments: json!({ "command": command }).to_string(),
        }
    }

    fn tool_use(id: &str, command: &str) -> Value {
        json!({ "type": "tool_use", "id": id, "name": "run_command", "input": { "command": command } })
    }

    fn tool_result(id: &str, content: Value) -> Value {
        json!({ "type": "tool_result", "tool_use_id": id, "content": content })
    }

    /// A conversation after two calls, as an agent harness sends it.
    fn tool_conversation() -> Value {
        json!({
            "model": MODEL,
            "max_tokens": 16,
            "system": [{ "type": "text", "text": "Be brief.", "cache_control": { "type": "ephemeral" } }],
            "tools": tools_json(),
            "metadata": { "user_id": "u1" },
            "messages": [
                { "role": "user", "content": "What is here?" },
                { "role": "assistant", "content": [
                    { "type": "text", "text": "Let me look." },
                    tool_use("toolu_1", "ls"),
                    tool_use("toolu_2", "pwd"),
                ]},
                { "role": "user", "content": [
                    tool_result("toolu_1", json!("Cargo.toml")),
                    {
                        "type": "tool_result", "tool_use_id": "toolu_2", "is_error": true,
                        "content": [{ "type": "text", "text": "no " }, { "type": "text", "text": "shell" }],
                        "cache_control": { "type": "ephemeral" },
                    },
                    { "type": "text", "text": "Thanks." },
                ]},
            ],
        })
    }

    #[test]
    fn tool_conversation_maps_to_the_ir() {
        let Translated { ir, parallel } = translate(tool_conversation()).unwrap();
        assert!(parallel);
        let mut assistant = msg(Role::Assistant, "Let me look.");
        assistant.tool_calls = vec![call("toolu_1", "ls"), call("toolu_2", "pwd")];
        let mut first = msg(Role::Tool, "Cargo.toml");
        first.tool_call_id = Some("toolu_1".into());
        let mut second = msg(Role::Tool, "Error: no shell");
        second.tool_call_id = Some("toolu_2".into());
        assert_eq!(
            ir.messages,
            [
                msg(Role::System, "Be brief."),
                msg(Role::User, "What is here?"),
                assistant,
                first,
                second,
                msg(Role::User, "Thanks."),
            ]
        );
        assert_eq!(ir.tools, [run_command()]);
    }

    #[test]
    fn results_alone_add_no_user_turn() {
        let mut body = tool_conversation();
        body["messages"][2]["content"]
            .as_array_mut()
            .unwrap()
            .truncate(2);
        let ir = ir(body).unwrap();
        assert_eq!(ir.messages.last().unwrap().role, Role::Tool);
        let mut no_content = tool_conversation();
        no_content["messages"][2]["content"][0]
            .as_object_mut()
            .unwrap()
            .remove("content");
        assert_eq!(ir_ok(no_content).messages[3].content, "");
    }

    fn ir_ok(body: Value) -> GenerateRequest {
        ir(body).unwrap_or_else(|e| panic!("{}", e.message))
    }

    #[test]
    fn tool_choice() {
        let mut body = with("tools", tools_json());
        assert_eq!(ir_ok(body.clone()).tools, [run_command()]);

        body["tool_choice"] = json!({ "type": "auto" });
        assert!(translate(body.clone()).unwrap().parallel);
        body["tool_choice"] = json!({ "type": "auto", "disable_parallel_tool_use": true });
        let t = translate(body.clone()).unwrap();
        assert!(!t.parallel);
        assert_eq!(t.ir.tools, [run_command()]);

        body["tool_choice"] = json!({ "type": "none" });
        assert!(ir_ok(body.clone()).tools.is_empty());

        for forced in [
            json!({ "type": "any" }),
            json!({ "type": "tool", "name": "run_command" }),
        ] {
            body["tool_choice"] = forced;
            assert_error(
                body.clone(),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "constrained decoding",
            );
        }
    }

    #[test]
    fn tool_definitions() {
        let mut custom = tools_json();
        custom[0]["type"] = json!("custom");
        custom[0].as_object_mut().unwrap().remove("description");
        let ir = ir_ok(with("tools", custom));
        assert_eq!(ir.tools[0].description, "");

        let bad = [
            (
                json!([{ "type": "web_search_20250305", "name": "web_search" }]),
                "`web_search_20250305`",
            ),
            (json!([{ "name": "run_command" }]), "`input_schema`"),
            (
                json!([{ "name": "a b", "input_schema": { "type": "object" } }]),
                "tools[0].name",
            ),
            (
                json!([{ "name": "t", "input_schema": [] }]),
                "tools[0].parameters",
            ),
            (
                json!([{ "name": "t", "input_schema": {}, "strict": true }]),
                "`strict`",
            ),
        ];
        for (tools, needle) in bad {
            assert_error(
                with("tools", tools),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                needle,
            );
        }
    }

    #[test]
    fn tool_conversation_rules() {
        type Break = fn(&mut Value);
        let broken: [(Break, &str); 8] = [
            (
                |b| {
                    let blocks = b["messages"][1]["content"].as_array_mut().unwrap();
                    blocks.push(json!({ "type": "text", "text": "x" }));
                },
                "cannot follow a tool_use",
            ),
            (
                |b| b["messages"][2]["content"][0] = json!({ "type": "text", "text": "x" }),
                "before any text",
            ),
            (
                |b| {
                    b["messages"][2]["content"]
                        .as_array_mut()
                        .unwrap()
                        .remove(1);
                },
                "`toolu_2` of the previous message has no tool_result",
            ),
            (
                |b| b["messages"][0]["content"] = json!([tool_use("toolu_9", "ls")]),
                "belong in assistant messages",
            ),
            (
                |b| b["messages"][1]["content"][0] = tool_result("toolu_1", json!("x")),
                "belong in user messages",
            ),
            (
                |b| {
                    let blocks = b["messages"][2]["content"].as_array_mut().unwrap();
                    blocks.insert(0, tool_result("toolu_9", json!("x")));
                },
                "not a call of the assistant message before it",
            ),
            (
                |b| {
                    b["messages"].as_array_mut().unwrap().pop();
                },
                "prefill",
            ),
            (
                |b| b["messages"][2]["content"][0]["content"] = json!([tool_use("toolu_1", "ls")]),
                "tool_result content may only hold text blocks",
            ),
        ];
        assert!(translate(tool_conversation()).is_ok());
        for (breaks, needle) in broken {
            let mut body = tool_conversation();
            breaks(&mut body);
            assert_error(
                body,
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                needle,
            );
        }
        assert_error(
            with("system", json!([tool_use("toolu_1", "ls")])),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "system may only hold text blocks",
        );
    }

    fn tool_reply(text: &str) -> GenerateResponse {
        let mut message = msg(Role::Assistant, text);
        message.tool_calls = vec![call("call_7", "ls"), call("call_8", "pwd")];
        GenerateResponse {
            message,
            stop_reason: StopReason::ToolUse,
            usage: Usage {
                input_tokens: 30,
                output_tokens: 9,
            },
        }
    }

    #[test]
    fn tool_use_response_shape() {
        let v = serde_json::to_value(MessagesResponse::new(
            MODEL.into(),
            tool_reply("Let me look."),
            true,
        ))
        .unwrap();
        assert_eq!(
            v["content"],
            json!([
                { "type": "text", "text": "Let me look." },
                { "type": "tool_use", "id": "call_7", "name": "run_command", "input": { "command": "ls" } },
                { "type": "tool_use", "id": "call_8", "name": "run_command", "input": { "command": "pwd" } },
            ])
        );
        assert_eq!(v["stop_reason"], "tool_use");
        assert_eq!(v["stop_sequence"], Value::Null);

        let v = serde_json::to_value(MessagesResponse::new(MODEL.into(), tool_reply(""), false))
            .unwrap();
        assert_eq!(
            v["content"],
            json!([{ "type": "tool_use", "id": "call_7", "name": "run_command", "input": { "command": "ls" } }])
        );
    }

    /// Renders `reply` as the generator would stream it.
    fn stream(reply: GenerateResponse, parallel: bool) -> Vec<SseEvent> {
        let mut r = EventRenderer::new(parallel);
        let mut events = Vec::new();
        if !reply.message.content.is_empty() {
            events.extend(r.render(Ok(StreamEvent::TextDelta(reply.message.content))));
        }
        for c in reply.message.tool_calls {
            events.extend(r.render(Ok(StreamEvent::ToolCall(c))));
        }
        events.extend(r.render(Ok(StreamEvent::Stop {
            reason: reply.stop_reason,
            usage: reply.usage,
        })));
        events
    }

    #[test]
    fn streamed_tool_use_blocks() {
        let events = stream(tool_reply("Let me look."), true);
        let parsed: Vec<Value> = events.iter().map(SseEvent::parsed).collect();
        assert_eq!(
            names(&events),
            [
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(
            parsed[2],
            json!({ "type": "content_block_stop", "index": 0 })
        );
        assert_eq!(
            parsed[3],
            json!({
                "type": "content_block_start",
                "index": 1,
                "content_block": { "type": "tool_use", "id": "call_7", "name": "run_command", "input": {} },
            })
        );
        assert_eq!(
            parsed[4],
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "input_json_delta", "partial_json": "{\"command\":\"ls\"}" },
            })
        );
        assert_eq!(
            parsed[5],
            json!({ "type": "content_block_stop", "index": 1 })
        );
        assert_eq!(parsed[6]["index"], 2);
        assert_eq!(parsed[6]["content_block"]["id"], "call_8");
        assert_eq!(parsed[9]["delta"]["stop_reason"], "tool_use");

        // A reply of calls alone starts at index 0; with parallel use
        // disabled only the first call is sent.
        let events = stream(tool_reply(""), false);
        assert_eq!(
            names(&events),
            [
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[0].parsed()["index"], 0);
        assert_eq!(events[0].parsed()["content_block"]["id"], "call_7");
    }
}

//! The Chat Completions API (`POST /v1/chat/completions`), text and tool
//! calls, whole or streamed.
//!
//! Converts the API's JSON to the IR and back, like [`crate::messages`] for
//! the Messages API. Everything specific to this API lives here: field
//! names, value ranges, which fields are allowed, the response and chunk
//! shapes and the error format.

use std::sync::Arc;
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
use crate::ir;
use crate::messages::Content;
use crate::sse::{self, SseEvent};
use inference::chat::{
    GenerateRequest, GenerateResponse, Message, Role, SamplingParams, StopReason, StreamEvent,
    ToolCall, ToolSpec, Usage,
};

/// The most stop sequences the API takes.
const MAX_STOP: usize = 4;

/// The schema of a function declared without `parameters`: the API reads
/// that as a function that takes none.
const NO_PARAMETERS: &str = r#"{"type":"object","properties":{}}"#;

/// Handles `POST /v1/chat/completions`.
///
/// The body is parsed here rather than by axum's `Json` extractor, so every
/// failure gets a Chat Completions error. With `stream: true` the reply is a
/// stream of `chat.completion.chunk` events; a request that fails before
/// generation starts still gets a JSON error with its status.
pub(crate) async fn create_chat_completion(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Response {
    match handle(state, &body).await {
        Ok(resp) => resp,
        Err(e) => e.into_response(),
    }
}

async fn handle(state: Arc<AppState>, body: &[u8]) -> Result<Response, ApiError> {
    let req = parse(body)?;
    let model = req.model.clone();
    let chat = to_ir(req, &state.model_name)?;
    let task_failed = |e| ApiError::server(format!("generation task failed: {e}"));
    let Converted {
        ir,
        fit,
        stream,
        include_usage,
        parallel_tool_calls,
    } = chat;
    // Generation is CPU-bound and waits for the engine lock, so it runs on a
    // blocking thread to keep the runtime free to accept connections.
    let prepare = move |state: &AppState| {
        if fit {
            state.generator.prepare_to_fit(&ir)
        } else {
            state.generator.prepare(&ir)
        }
    };
    if stream {
        let s = Arc::clone(&state);
        let prepared = tokio::task::spawn_blocking(move || prepare(&s))
            .await
            .map_err(task_failed)??;
        let mut events = EventRenderer::new(model, include_usage, parallel_tool_calls);
        let first = vec![events.first()];
        return Ok(sse::respond(state, prepared, first, move |event| {
            events.render(event)
        }));
    }
    let mut resp = tokio::task::spawn_blocking(move || {
        let prepared = prepare(&state)?;
        state.generator.generate_prepared(prepared)
    })
    .await
    .map_err(task_failed)??;
    if !parallel_tool_calls {
        resp.message.tool_calls.truncate(1);
    }
    Ok(Json(ChatCompletion::new(model, resp)).into_response())
}

/// A request body. Unknown fields, including ones the API has but this
/// server does not support (`logit_bias`, `response_format`, ...), are
/// rejected by name rather than ignored. Fields clients commonly send at
/// values that change nothing (`n`, the penalties, `logprobs`) are taken
/// only at those values; `user` and `seed` are accepted and ignored.
///
/// Optional fields are `Option`s, so that an explicit `null`, which many
/// clients send, means the same as leaving the field out.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    model: String,
    messages: Vec<InputMessage>,
    /// Signed, so that a negative value gets the range error below, which
    /// names the field, instead of a serde type error, which does not.
    max_completion_tokens: Option<i64>,
    /// The older name of `max_completion_tokens`.
    max_tokens: Option<i64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// A string or a list of strings.
    stop: Option<Value>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    tools: Option<Vec<ToolJson>>,
    /// `"auto"`, `"none"`, `"required"` or a named function.
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    n: Option<i64>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logprobs: Option<bool>,
    /// Ignored: the server keeps no per-user state.
    #[allow(dead_code)]
    user: Option<String>,
    /// Ignored: the API makes it best effort, and the server seeds every
    /// request's sampler itself.
    #[allow(dead_code)]
    seed: Option<i64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: Option<bool>,
}

/// One input message. Which fields a role may have is checked in [`to_ir`]
/// and by the IR's rules, which give clearer errors than a serde enum.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InputMessage {
    role: InputRole,
    /// Optional only for an assistant message with `tool_calls`.
    content: Option<Content>,
    tool_calls: Option<Vec<ToolCallJson>>,
    tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum InputRole {
    System,
    /// The API's newer name for `system`.
    Developer,
    User,
    Assistant,
    Tool,
}

/// `tools[]`: `{"type": "function", "function": {...}}`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolJson {
    #[serde(rename = "type")]
    kind: String,
    function: FunctionJson,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FunctionJson {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    /// Strict schema adherence needs constrained decoding, so only `false`
    /// is taken.
    strict: Option<bool>,
}

/// A tool call, in an assistant message of the request or in a response:
/// `{"id", "type": "function", "function": {"name", "arguments"}}`, with
/// `arguments` as JSON text.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ToolCallJson {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: CallFunctionJson,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CallFunctionJson {
    name: String,
    arguments: String,
}

impl From<ToolCall> for ToolCallJson {
    fn from(c: ToolCall) -> Self {
        ToolCallJson {
            id: c.id,
            kind: "function".into(),
            function: CallFunctionJson {
                name: c.name,
                arguments: c.arguments,
            },
        }
    }
}

fn parse(body: &[u8]) -> Result<ChatRequest, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::invalid_request(e.to_string()))
}

/// A request converted to the IR, with what the IR does not carry.
#[derive(Debug)]
struct Converted {
    ir: GenerateRequest,
    /// No token limit was given: `ir.max_tokens` is an upper bound and the
    /// reply may fill the context.
    fit: bool,
    stream: bool,
    include_usage: bool,
    /// `false` keeps only the first call of a reply.
    parallel_tool_calls: bool,
}

/// Applies this API's rules, then the IR's, and builds the IR request.
fn to_ir(req: ChatRequest, model_name: &str) -> Result<Converted, ApiError> {
    if req.model != model_name {
        return Err(ApiError::model_not_found(format!(
            "model `{}` not found; this server serves `{model_name}`",
            req.model
        )));
    }

    let limit = match (req.max_completion_tokens, req.max_tokens) {
        (Some(_), Some(_)) => {
            return Err(ApiError::invalid_request(
                "give max_completion_tokens or max_tokens, not both",
            ));
        }
        (Some(n), None) => Some(("max_completion_tokens", n)),
        (None, Some(n)) => Some(("max_tokens", n)),
        (None, None) => None,
    };
    let (max_tokens, fit) = match limit {
        Some((field, n)) => {
            let n = u32::try_from(n).ok().filter(|&n| n >= 1).ok_or_else(|| {
                ApiError::invalid_request(format!("{field} must be in [1, {}]", u32::MAX))
            })?;
            (n, false)
        }
        // As many as the context has room for.
        None => (u32::MAX, true),
    };

    let defaults = SamplingParams::default();
    let temperature = req.temperature.unwrap_or(defaults.temperature);
    if !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::invalid_request("temperature must be in [0, 2]"));
    }
    let top_p = req.top_p.unwrap_or(defaults.top_p);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(ApiError::invalid_request("top_p must be in (0, 1]"));
    }
    let stop = stop_sequences(req.stop)?;

    // Fields that change nothing at these values, and that this server
    // cannot honour at any other.
    if req.n.is_some_and(|n| n != 1) {
        return Err(ApiError::invalid_request("n must be 1"));
    }
    for (field, value) in [
        ("presence_penalty", req.presence_penalty),
        ("frequency_penalty", req.frequency_penalty),
    ] {
        if value.is_some_and(|v| v != 0.0) {
            return Err(ApiError::invalid_request(format!(
                "{field} is not supported; it must be 0"
            )));
        }
    }
    if req.logprobs == Some(true) {
        return Err(ApiError::invalid_request(
            "logprobs is not supported; it must be false",
        ));
    }

    let stream = req.stream.unwrap_or(false);
    let include_usage = match req.stream_options {
        Some(_) if !stream => {
            return Err(ApiError::invalid_request(
                "stream_options is only allowed with stream: true",
            ));
        }
        Some(options) => options.include_usage.unwrap_or(false),
        None => false,
    };

    let mut tools = req
        .tools
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(i, t)| tool_spec(i, t))
        .collect::<Result<Vec<_>, _>>()?;
    match req.tool_choice {
        None => {}
        Some(Value::String(s)) if s == "auto" => {}
        Some(Value::String(s)) if s == "none" => tools.clear(),
        // Forcing a call needs constrained decoding, which this server does
        // not do (see docs/tool-use.md).
        Some(Value::String(s)) if s == "required" => {
            return Err(ApiError::invalid_request(
                "tool_choice `required` is not supported; use `auto` or `none`",
            ));
        }
        Some(Value::Object(_)) => {
            return Err(ApiError::invalid_request(
                "tool_choice naming a function is not supported; use `auto` or `none`",
            ));
        }
        Some(_) => {
            return Err(ApiError::invalid_request(
                "tool_choice must be `auto`, `none`, `required` or an object",
            ));
        }
    }

    let messages = req
        .messages
        .into_iter()
        .enumerate()
        .map(|(i, m)| message(i, m))
        .collect::<Result<Vec<_>, _>>()?;

    let ir = GenerateRequest {
        messages,
        tools,
        max_tokens,
        sampling: SamplingParams { temperature, top_p },
        stop,
    };
    // System message first, and the tool rules: the IR's, shared with the
    // IR endpoint.
    ir::validate(&ir).map_err(ApiError::invalid_request)?;
    Ok(Converted {
        ir,
        fit,
        stream,
        include_usage,
        parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
    })
}

/// `stop`: a string or a list of up to [`MAX_STOP`] strings, none empty.
fn stop_sequences(stop: Option<Value>) -> Result<Vec<String>, ApiError> {
    let stop = match stop {
        None => vec![],
        Some(Value::String(s)) => vec![s],
        Some(Value::Array(items)) => items
            .into_iter()
            .map(|v| match v {
                Value::String(s) => Ok(s),
                _ => Err(ApiError::invalid_request("stop must hold only strings")),
            })
            .collect::<Result<_, _>>()?,
        Some(_) => {
            return Err(ApiError::invalid_request(
                "stop must be a string or a list of strings",
            ));
        }
    };
    if stop.len() > MAX_STOP {
        return Err(ApiError::invalid_request(format!(
            "stop holds at most {MAX_STOP} sequences"
        )));
    }
    if stop.iter().any(String::is_empty) {
        return Err(ApiError::invalid_request("stop must not be empty strings"));
    }
    Ok(stop)
}

fn tool_spec(i: usize, t: ToolJson) -> Result<ToolSpec, ApiError> {
    if t.kind != "function" {
        return Err(ApiError::invalid_request(format!(
            "tools[{i}].type `{}` is not supported; only `function` is",
            t.kind
        )));
    }
    if t.function.strict == Some(true) {
        return Err(ApiError::invalid_request(format!(
            "tools[{i}].function.strict is not supported; it must be false"
        )));
    }
    Ok(ToolSpec {
        name: t.function.name,
        description: t.function.description.unwrap_or_default(),
        parameters: t
            .function
            .parameters
            .map_or_else(|| NO_PARAMETERS.to_owned(), |p| p.to_string()),
    })
}

fn message(i: usize, m: InputMessage) -> Result<Message, ApiError> {
    let role = match m.role {
        InputRole::System | InputRole::Developer => Role::System,
        InputRole::User => Role::User,
        InputRole::Assistant => Role::Assistant,
        InputRole::Tool => Role::Tool,
    };
    let content = match (m.content, role) {
        (Some(Content(text)), _) => text,
        // An assistant message that only calls tools has no content.
        (None, Role::Assistant) => String::new(),
        (None, _) => {
            return Err(ApiError::invalid_request(format!(
                "messages[{i}].content is required"
            )));
        }
    };
    let tool_calls = m
        .tool_calls
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(j, c)| {
            if c.kind != "function" {
                return Err(ApiError::invalid_request(format!(
                    "messages[{i}].tool_calls[{j}].type must be `function`"
                )));
            }
            // The IR's rules check that `arguments` is a JSON object.
            Ok(ToolCall {
                id: c.id,
                name: c.function.name,
                arguments: c.function.arguments,
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(Message {
        role,
        content,
        tool_calls,
        tool_call_id: m.tool_call_id,
    })
}

/// The API's `finish_reason`. A stop sequence is reported as `stop`, like
/// an end of turn: the API does not say which sequence matched.
fn finish_reason(reason: &StopReason) -> &'static str {
    match reason {
        StopReason::EndTurn | StopReason::StopSequence(_) => "stop",
        StopReason::MaxTokens => "length",
        StopReason::ToolUse => "tool_calls",
    }
}

/// Seconds since the Unix epoch, the API's `created`.
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A whole response body.
#[derive(Debug, Serialize)]
struct ChatCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: [Choice; 1],
    usage: UsageJson,
}

#[derive(Debug, Serialize)]
struct Choice {
    index: u32,
    message: OutputMessage,
    /// Always `null`: log probabilities are not supported.
    logprobs: Option<()>,
    finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
struct OutputMessage {
    role: &'static str,
    /// `null` when the reply only calls tools.
    content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCallJson>,
}

#[derive(Debug, Serialize)]
struct UsageJson {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

impl From<Usage> for UsageJson {
    fn from(u: Usage) -> Self {
        UsageJson {
            prompt_tokens: u.input_tokens,
            completion_tokens: u.output_tokens,
            total_tokens: u.input_tokens.saturating_add(u.output_tokens),
        }
    }
}

impl ChatCompletion {
    fn new(model: String, resp: GenerateResponse) -> Self {
        let Message {
            content,
            tool_calls,
            ..
        } = resp.message;
        let content = (!(content.is_empty() && !tool_calls.is_empty())).then_some(content);
        ChatCompletion {
            id: crate::unique_id("chatcmpl-"),
            object: "chat.completion",
            created: now(),
            model,
            choices: [Choice {
                index: 0,
                message: OutputMessage {
                    role: "assistant",
                    content,
                    tool_calls: tool_calls.into_iter().map(ToolCallJson::from).collect(),
                },
                logprobs: None,
                finish_reason: finish_reason(&resp.stop_reason),
            }],
            usage: resp.usage.into(),
        }
    }
}

/// One `chat.completion.chunk`.
#[derive(Debug, Serialize)]
struct Chunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    /// One choice, or none in the closing usage chunk.
    choices: Vec<ChunkChoice>,
    /// Left out unless `stream_options.include_usage` asked for it; then
    /// `null` in every chunk but the last, which has no choices.
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Option<UsageJson>>,
}

#[derive(Debug, Serialize)]
struct ChunkChoice {
    index: u32,
    delta: Delta,
    logprobs: Option<()>,
    finish_reason: Option<&'static str>,
}

#[derive(Debug, Default, Serialize)]
struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCallDelta>,
}

/// A call in a chunk: the call with its position in the reply. Each call is
/// sent whole, in one chunk.
#[derive(Debug, Serialize)]
struct ToolCallDelta {
    index: u32,
    #[serde(flatten)]
    call: ToolCallJson,
}

/// Turns generation events into chunks.
#[derive(Debug)]
struct EventRenderer {
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    parallel_tool_calls: bool,
    /// Calls sent so far: the next call's `index`.
    calls: u32,
}

impl EventRenderer {
    fn new(model: String, include_usage: bool, parallel_tool_calls: bool) -> Self {
        EventRenderer {
            id: crate::unique_id("chatcmpl-"),
            created: now(),
            model,
            include_usage,
            parallel_tool_calls,
            calls: 0,
        }
    }

    fn chunk(&self, delta: Delta, finish_reason: Option<&'static str>) -> SseEvent {
        self.event(
            vec![ChunkChoice {
                index: 0,
                delta,
                logprobs: None,
                finish_reason,
            }],
            None,
        )
    }

    fn event(&self, choices: Vec<ChunkChoice>, usage: Option<UsageJson>) -> SseEvent {
        SseEvent::unnamed_json(&Chunk {
            id: &self.id,
            object: "chat.completion.chunk",
            created: self.created,
            model: &self.model,
            choices,
            usage: self.include_usage.then_some(usage),
        })
    }

    /// The opening chunk, sent before generation: the role, no text yet.
    fn first(&self) -> SseEvent {
        self.chunk(
            Delta {
                role: Some("assistant"),
                content: Some(String::new()),
                ..Delta::default()
            },
            None,
        )
    }

    fn render(&mut self, event: Result<StreamEvent, GenerateError>) -> Vec<SseEvent> {
        match event {
            Ok(StreamEvent::TextDelta(text)) => vec![self.chunk(
                Delta {
                    content: Some(text),
                    ..Delta::default()
                },
                None,
            )],
            Ok(StreamEvent::ToolCall(_)) if !self.parallel_tool_calls && self.calls > 0 => {
                vec![]
            }
            Ok(StreamEvent::ToolCall(call)) => {
                let index = self.calls;
                self.calls += 1;
                vec![self.chunk(
                    Delta {
                        tool_calls: vec![ToolCallDelta {
                            index,
                            call: call.into(),
                        }],
                        ..Delta::default()
                    },
                    None,
                )]
            }
            Ok(StreamEvent::Stop { reason, usage }) => {
                let mut out = vec![self.chunk(Delta::default(), Some(finish_reason(&reason)))];
                if self.include_usage {
                    out.push(self.event(vec![], Some(usage.into())));
                }
                out.push(SseEvent::unnamed_raw("[DONE]"));
                out
            }
            Err(e) => vec![SseEvent::unnamed_json(&ErrorBody {
                error: ApiError::from(e).detail(),
            })],
        }
    }
}

/// An error in the Chat Completions format:
/// `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug)]
pub(crate) struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: Option<&'static str>,
    message: String,
}

impl ApiError {
    fn invalid_request(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            code: None,
            message: message.into(),
        }
    }

    fn model_not_found(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::NOT_FOUND,
            kind: "invalid_request_error",
            code: Some("model_not_found"),
            message: message.into(),
        }
    }

    fn server(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "server_error",
            code: None,
            message: message.into(),
        }
    }

    fn detail(self) -> ErrorDetail {
        ErrorDetail {
            message: self.message,
            kind: self.kind,
            param: None,
            code: self.code,
        }
    }
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Debug, Serialize)]
struct ErrorDetail {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
    /// Always `null`: errors name the field in `message` instead.
    param: Option<()>,
    code: Option<&'static str>,
}

impl From<GenerateError> for ApiError {
    fn from(e: GenerateError) -> Self {
        if e.is_client_error() {
            ApiError::invalid_request(e.to_string())
        } else {
            ApiError::server(e.to_string())
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        // The body is the same JSON as a mid-stream error chunk.
        let status = self.status;
        (
            status,
            Json(ErrorBody {
                error: self.detail(),
            }),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MODEL: &str = "Qwen3-0.6B";

    fn convert(body: Value) -> Result<Converted, ApiError> {
        to_ir(parse(body.to_string().as_bytes())?, MODEL)
    }

    fn ir(body: Value) -> Result<GenerateRequest, ApiError> {
        convert(body).map(|c| c.ir)
    }

    fn base() -> Value {
        json!({
            "model": MODEL,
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
    fn assert_error(body: Value, status: StatusCode, needle: &str) {
        let e = convert(body).unwrap_err();
        assert_eq!(e.status, status, "{}", e.message);
        assert!(
            e.message.contains(needle),
            "{:?} lacks {needle:?}",
            e.message
        );
    }

    #[track_caller]
    fn assert_invalid(body: Value, needle: &str) {
        assert_error(body, StatusCode::BAD_REQUEST, needle);
    }

    fn run_command() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a command.",
                "parameters": { "type": "object", "properties": { "command": { "type": "string" } } },
            },
        })
    }

    #[test]
    fn minimal_request_fills_the_context() {
        let c = convert(base()).unwrap();
        assert_eq!(
            c.ir,
            GenerateRequest {
                messages: vec![msg(Role::User, "Hi")],
                tools: Vec::new(),
                max_tokens: u32::MAX,
                sampling: SamplingParams {
                    temperature: 1.0,
                    top_p: 1.0
                },
                stop: vec![],
            }
        );
        assert!(c.fit && !c.stream && !c.include_usage && c.parallel_tool_calls);
    }

    #[test]
    fn full_request() {
        let body = json!({
            "model": MODEL,
            "max_completion_tokens": 256,
            "messages": [
                { "role": "developer", "content": [{ "type": "text", "text": "Be " }, { "type": "text", "text": "brief." }] },
                { "role": "user", "content": [{ "type": "text", "text": "Hi" }] },
                { "role": "assistant", "content": "Hello" },
                { "role": "user", "content": "Primes?" },
            ],
            "temperature": 1.5,
            "top_p": 0.9,
            "stop": ["\n\n", "END"],
            "stream": true,
            "stream_options": { "include_usage": true },
            "n": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0.0,
            "logprobs": false,
            "user": "someone",
            "seed": 42,
        });
        let c = convert(body).unwrap();
        assert_eq!(
            c.ir,
            GenerateRequest {
                messages: vec![
                    msg(Role::System, "Be brief."),
                    msg(Role::User, "Hi"),
                    msg(Role::Assistant, "Hello"),
                    msg(Role::User, "Primes?"),
                ],
                tools: Vec::new(),
                max_tokens: 256,
                sampling: SamplingParams {
                    temperature: 1.5,
                    top_p: 0.9
                },
                stop: vec!["\n\n".into(), "END".into()],
            }
        );
        assert!(!c.fit && c.stream && c.include_usage);
    }

    #[test]
    fn token_limit_takes_either_name_and_nulls_are_omissions() {
        assert_eq!(ir(with("max_tokens", json!(7))).unwrap().max_tokens, 7);
        let mut b = with("max_tokens", json!(7));
        b["max_completion_tokens"] = json!(8);
        assert_invalid(b, "not both");
        for field in ["max_tokens", "stop", "tools", "temperature", "stream"] {
            let c = convert(with(field, Value::Null)).unwrap();
            assert!(c.fit && !c.stream && c.ir.stop.is_empty() && c.ir.tools.is_empty());
        }
    }

    #[test]
    fn stop_is_a_string_or_a_list() {
        assert_eq!(ir(with("stop", json!("x"))).unwrap().stop, ["x"]);
        assert_invalid(with("stop", json!(["a", "b", "c", "d", "e"])), "at most 4");
        assert_invalid(with("stop", json!([""])), "empty");
        assert_invalid(with("stop", json!([1])), "only strings");
        assert_invalid(with("stop", json!(1)), "string or a list");
    }

    #[test]
    fn value_ranges() {
        let bad = [
            ("max_tokens", json!(0)),
            ("max_tokens", json!(-1)),
            ("max_completion_tokens", json!(1u64 << 32)),
            ("temperature", json!(-0.1)),
            ("temperature", json!(2.1)),
            ("top_p", json!(0.0)),
            ("top_p", json!(1.01)),
        ];
        for (field, value) in bad {
            assert_invalid(with(field, value), field);
        }
        for (field, value) in [("temperature", json!(0)), ("temperature", json!(2))] {
            assert!(ir(with(field, value)).is_ok());
        }
    }

    #[test]
    fn no_op_fields_only_at_their_no_op_values() {
        for (field, value) in [
            ("n", json!(2)),
            ("presence_penalty", json!(0.5)),
            ("frequency_penalty", json!(-1)),
            ("logprobs", json!(true)),
        ] {
            assert_invalid(with(field, value), field);
        }
        assert_invalid(
            with("stream_options", json!({ "include_usage": true })),
            "stream: true",
        );
    }

    #[test]
    fn unsupported_and_unknown_fields_are_named() {
        for field in [
            "logit_bias",
            "top_logprobs",
            "response_format",
            "modalities",
            "top_k",
            "bogus",
        ] {
            assert_invalid(with(field, json!(1)), &format!("`{field}`"));
        }
        let mut b = base();
        b["messages"][0]["name"] = json!("x");
        assert_invalid(b, "`name`");
        let mut b = base();
        b["messages"][0]["content"] = json!([{ "type": "image_url", "image_url": {} }]);
        assert_invalid(b, "`image_url`");
    }

    #[test]
    fn wrong_model_is_not_found() {
        let e = convert(with("model", json!("other"))).unwrap_err();
        assert_eq!(
            (e.status, e.code),
            (StatusCode::NOT_FOUND, Some("model_not_found"))
        );
        assert!(e.message.contains("`other`"), "{}", e.message);
    }

    #[test]
    fn conversation_rules() {
        let user = json!({ "role": "user", "content": "a" });
        let system = json!({ "role": "system", "content": "s" });
        for (messages, needle) in [
            (json!([]), "must not be empty"),
            (json!([user, system]), "system message may only come first"),
            (json!([{ "role": "user" }]), "content is required"),
            (json!([{ "role": "tool", "content": "x" }]), "tool_call_id"),
            (json!([{ "role": "robot", "content": "x" }]), "robot"),
        ] {
            assert_invalid(with("messages", messages), needle);
        }
    }

    #[test]
    fn tools_map_onto_the_ir() {
        let body = json!({
            "model": MODEL,
            "tools": [run_command(), { "type": "function", "function": { "name": "now" } }],
            "messages": [
                { "role": "user", "content": "How many lines?" },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_7",
                        "type": "function",
                        "function": { "name": "run_command", "arguments": "{\"command\":\"wc -l README.md\"}" },
                    }],
                },
                { "role": "tool", "tool_call_id": "call_7", "content": [{ "type": "text", "text": "120" }] },
            ],
        });
        let req = ir(body).unwrap();
        assert_eq!(
            req.tools,
            [
                ToolSpec {
                    name: "run_command".into(),
                    description: "Run a command.".into(),
                    parameters: run_command()["function"]["parameters"].to_string(),
                },
                ToolSpec {
                    name: "now".into(),
                    description: String::new(),
                    parameters: NO_PARAMETERS.into(),
                },
            ]
        );
        assert_eq!(
            req.messages[1],
            Message {
                role: Role::Assistant,
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_7".into(),
                    name: "run_command".into(),
                    arguments: "{\"command\":\"wc -l README.md\"}".into(),
                }],
                tool_call_id: None,
            }
        );
        assert_eq!(
            req.messages[2],
            Message {
                role: Role::Tool,
                content: "120".into(),
                tool_calls: vec![],
                tool_call_id: Some("call_7".into()),
            }
        );
    }

    #[test]
    fn tool_choice_and_parallel_calls() {
        let tools = json!([run_command()]);
        let mut b = with("tools", tools.clone());
        b["tool_choice"] = json!("auto");
        assert_eq!(ir(b).unwrap().tools.len(), 1);
        let mut b = with("tools", tools.clone());
        b["tool_choice"] = json!("none");
        assert!(ir(b).unwrap().tools.is_empty());
        let mut b = with("tools", tools.clone());
        b["tool_choice"] = json!("required");
        assert_invalid(b, "`required`");
        let mut b = with("tools", tools.clone());
        b["tool_choice"] = json!({ "type": "function", "function": { "name": "run_command" } });
        assert_invalid(b, "naming a function");
        let mut b = with("tools", tools);
        b["parallel_tool_calls"] = json!(false);
        assert!(!convert(b).unwrap().parallel_tool_calls);
    }

    #[test]
    fn bad_tools_and_calls_are_refused() {
        let mut strict = run_command();
        strict["function"]["strict"] = json!(true);
        assert_invalid(with("tools", json!([strict])), "strict");
        let mut other = run_command();
        other["type"] = json!("custom");
        assert_invalid(with("tools", json!([other])), "`custom`");
        let mut bad_name = run_command();
        bad_name["function"]["name"] = json!("a b");
        assert_invalid(with("tools", json!([bad_name])), "tools[0].name");

        let call = |arguments: &str| {
            json!([
                { "role": "user", "content": "a" },
                {
                    "role": "assistant",
                    "tool_calls": [{ "id": "c", "type": "function", "function": { "name": "f", "arguments": arguments } }],
                },
                { "role": "tool", "tool_call_id": "c", "content": "r" },
            ])
        };
        assert_invalid(
            with("messages", call("[1]")),
            "arguments must be a JSON object",
        );
        assert_invalid(
            with("messages", call("{")),
            "arguments must be a JSON object",
        );
        let mut wrong_id = call("{}");
        wrong_id[2]["tool_call_id"] = json!("d");
        assert_invalid(with("messages", wrong_id), "`d`");
    }

    fn usage() -> Usage {
        Usage {
            input_tokens: 24,
            output_tokens: 8,
        }
    }

    fn ls_call() -> ToolCall {
        ToolCall {
            id: "call_7".into(),
            name: "run_command".into(),
            arguments: r#"{"command":"ls"}"#.into(),
        }
    }

    fn render(message: Message, stop_reason: StopReason) -> Value {
        let mut v = serde_json::to_value(ChatCompletion::new(
            MODEL.into(),
            GenerateResponse {
                message,
                stop_reason,
                usage: usage(),
            },
        ))
        .unwrap();
        let o = v.as_object_mut().unwrap();
        let id = o.remove("id").unwrap();
        assert!(id.as_str().unwrap().starts_with("chatcmpl-"), "{id}");
        assert!(o.remove("created").unwrap().as_u64().unwrap() > 0);
        v
    }

    #[test]
    fn response_shape() {
        assert_eq!(
            render(msg(Role::Assistant, "2, 3 and 5."), StopReason::EndTurn),
            json!({
                "object": "chat.completion",
                "model": MODEL,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "2, 3 and 5." },
                    "logprobs": null,
                    "finish_reason": "stop",
                }],
                "usage": { "prompt_tokens": 24, "completion_tokens": 8, "total_tokens": 32 },
            })
        );
        for (reason, expected) in [
            (StopReason::StopSequence("\n".into()), "stop"),
            (StopReason::MaxTokens, "length"),
        ] {
            let v = render(msg(Role::Assistant, ""), reason);
            assert_eq!(v["choices"][0]["finish_reason"], expected);
            assert_eq!(v["choices"][0]["message"]["content"], "");
        }
    }

    #[test]
    fn tool_call_response_shape() {
        let mut message = msg(Role::Assistant, "");
        message.tool_calls = vec![ls_call()];
        let v = render(message, StopReason::ToolUse);
        assert_eq!(
            v["choices"][0],
            json!({
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_7",
                        "type": "function",
                        "function": { "name": "run_command", "arguments": "{\"command\":\"ls\"}" },
                    }],
                },
                "logprobs": null,
                "finish_reason": "tool_calls",
            })
        );
    }

    /// The chunks' data with the per-stream `id` and `created` checked and
    /// removed; `[DONE]` as a string.
    fn data(events: &[SseEvent]) -> Vec<Value> {
        events
            .iter()
            .map(|e| {
                assert_eq!(e.name, None);
                if e.data == "[DONE]" {
                    return json!("[DONE]");
                }
                let mut v = e.parsed();
                if let Some(o) = v.as_object_mut()
                    && o.contains_key("id")
                {
                    assert!(
                        o.remove("id")
                            .unwrap()
                            .as_str()
                            .unwrap()
                            .starts_with("chatcmpl-")
                    );
                    o.remove("created").unwrap();
                }
                v
            })
            .collect()
    }

    fn chunk(delta: Value, finish_reason: Value) -> Value {
        json!({
            "object": "chat.completion.chunk",
            "model": MODEL,
            "choices": [{ "index": 0, "delta": delta, "logprobs": null, "finish_reason": finish_reason }],
        })
    }

    #[test]
    fn stream_chunks_follow_the_api() {
        let mut r = EventRenderer::new(MODEL.into(), false, true);
        let mut events = vec![r.first()];
        events.extend(r.render(Ok(StreamEvent::TextDelta("2, ".into()))));
        events.extend(r.render(Ok(StreamEvent::Stop {
            reason: StopReason::EndTurn,
            usage: usage(),
        })));
        assert_eq!(
            data(&events),
            [
                chunk(json!({ "role": "assistant", "content": "" }), Value::Null),
                chunk(json!({ "content": "2, " }), Value::Null),
                chunk(json!({}), json!("stop")),
                json!("[DONE]"),
            ]
        );
        // One id for the whole stream.
        let ids: Vec<Value> = events[..3]
            .iter()
            .map(|e| e.parsed()["id"].clone())
            .collect();
        assert!(ids.iter().all(|id| *id == ids[0]), "{ids:?}");
    }

    #[test]
    fn streamed_usage_comes_last_when_asked() {
        let mut r = EventRenderer::new(MODEL.into(), true, true);
        let mut events = vec![r.first()];
        events.extend(r.render(Ok(StreamEvent::Stop {
            reason: StopReason::MaxTokens,
            usage: usage(),
        })));
        let data = data(&events);
        assert_eq!(data.len(), 4);
        assert_eq!(data[0]["usage"], Value::Null);
        assert!(data[0].as_object().unwrap().contains_key("usage"));
        assert_eq!(data[1]["choices"][0]["finish_reason"], "length");
        assert_eq!(
            data[2],
            json!({
                "object": "chat.completion.chunk",
                "model": MODEL,
                "choices": [],
                "usage": { "prompt_tokens": 24, "completion_tokens": 8, "total_tokens": 32 },
            })
        );
        assert_eq!(data[3], "[DONE]");
    }

    #[test]
    fn streamed_tool_calls_are_indexed() {
        let call = |id: &str| {
            let mut c = ls_call();
            c.id = id.into();
            Ok(StreamEvent::ToolCall(c))
        };
        let mut r = EventRenderer::new(MODEL.into(), false, true);
        let first = data(&r.render(call("call_1")));
        let second = data(&r.render(call("call_2")));
        assert_eq!(
            first,
            [chunk(
                json!({ "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "run_command", "arguments": "{\"command\":\"ls\"}" },
                }] }),
                Value::Null,
            )]
        );
        assert_eq!(
            second[0]["choices"][0]["delta"]["tool_calls"][0]["index"],
            1
        );
        let stop = data(&r.render(Ok(StreamEvent::Stop {
            reason: StopReason::ToolUse,
            usage: usage(),
        })));
        assert_eq!(stop[0]["choices"][0]["finish_reason"], "tool_calls");

        // Without parallel calls only the first is sent.
        let mut r = EventRenderer::new(MODEL.into(), false, false);
        assert_eq!(r.render(call("call_1")).len(), 1);
        assert!(r.render(call("call_2")).is_empty());
    }

    #[test]
    fn mid_stream_failure_is_an_error_chunk() {
        let e = GenerateError::Engine(inference::Error::EmptyPrompt);
        let events = EventRenderer::new(MODEL.into(), false, true).render(Err(e));
        let data = data(&events);
        assert_eq!(data.len(), 1);
        assert_eq!(data[0]["error"]["type"], "server_error");
        assert_eq!(data[0]["error"]["param"], Value::Null);
    }

    #[test]
    fn error_body_shape() {
        let body = ErrorBody {
            error: ApiError::model_not_found("nope").detail(),
        };
        assert_eq!(
            serde_json::to_value(body).unwrap(),
            json!({ "error": {
                "message": "nope",
                "type": "invalid_request_error",
                "param": null,
                "code": "model_not_found",
            } })
        );
    }

    #[test]
    fn malformed_json() {
        let e = parse(b"{ nope").unwrap_err();
        assert_eq!(e.status, StatusCode::BAD_REQUEST);
        let mut b = base();
        b.as_object_mut().unwrap().remove("model");
        assert_invalid(b, "`model`");
    }
}

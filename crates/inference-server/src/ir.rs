//! The IR endpoint (`POST /nerva/v1/generate`): the internal representation
//! itself as JSON.
//!
//! The Messages API and later Chat Completions are for outside clients and
//! carry their own field names and rules. This endpoint is for Nerva's own
//! clients, chiefly `harness-core`: it takes a [`GenerateRequest`] and returns
//! a [`GenerateResponse`] with nothing added or renamed, so a caller sees
//! exactly what the generation path sees. The JSON types here are public and
//! (de)serialize both ways, so the server and its clients share one wire
//! format and cannot drift.
//!
//! The IR types live in [`inference::chat`] and are re-exported here, so a
//! client needs only this crate. `inference` stays free of serde: the JSON
//! form is an API format, and API formats live in this crate.

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

pub use inference::chat::{
    GenerateRequest, GenerateResponse, Message, Role, SamplingParams, StopReason, StreamEvent,
    ToolCall, ToolSpec, Usage,
};
use serde_json::Value;

use crate::AppState;
use crate::error::GenerateError;
use crate::sse::{self, SseEvent};

/// The path the endpoint is served at.
pub const PATH: &str = "/nerva/v1/generate";

/// A request body: the model to use and a [`GenerateRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IrRequest {
    /// Must match the name of the loaded model.
    pub model: String,
    /// [`GenerateRequest::messages`].
    pub messages: Vec<MessageJson>,
    /// [`GenerateRequest::tools`]. Omitted means none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpecJson>,
    /// [`GenerateRequest::max_tokens`].
    pub max_tokens: u32,
    /// [`GenerateRequest::sampling`]. Omitted means [`SamplingParams::default`].
    #[serde(default)]
    pub sampling: SamplingJson,
    /// [`GenerateRequest::stop`]. Omitted means none.
    #[serde(default)]
    pub stop: Vec<String>,
    /// Whether to answer with a stream of [`StreamEventJson`] server-sent
    /// events instead of one [`IrResponse`]. Omitted means `false`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub stream: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl IrRequest {
    /// The body that asks `model` for `req`.
    pub fn new(model: impl Into<String>, req: &GenerateRequest) -> Self {
        IrRequest {
            model: model.into(),
            messages: req.messages.iter().map(MessageJson::from).collect(),
            tools: req.tools.iter().map(ToolSpecJson::from).collect(),
            max_tokens: req.max_tokens,
            sampling: req.sampling.into(),
            stop: req.stop.clone(),
            stream: false,
        }
    }

    /// The IR request, without the model name.
    pub fn to_ir(&self) -> GenerateRequest {
        GenerateRequest {
            messages: self.messages.iter().map(Message::from).collect(),
            tools: self.tools.iter().map(ToolSpec::from).collect(),
            max_tokens: self.max_tokens,
            sampling: self.sampling.into(),
            stop: self.stop.clone(),
        }
    }
}

/// A [`Message`] as JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessageJson {
    /// Who wrote the message.
    pub role: RoleJson,
    /// The text.
    pub content: String,
    /// [`Message::tool_calls`]. Omitted means none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallJson>,
    /// [`Message::tool_call_id`]. Omitted means none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl From<&Message> for MessageJson {
    fn from(m: &Message) -> Self {
        MessageJson {
            role: m.role.into(),
            content: m.content.clone(),
            tool_calls: m.tool_calls.iter().map(ToolCallJson::from).collect(),
            tool_call_id: m.tool_call_id.clone(),
        }
    }
}

impl From<&MessageJson> for Message {
    fn from(m: &MessageJson) -> Self {
        Message {
            role: m.role.into(),
            content: m.content.clone(),
            tool_calls: m.tool_calls.iter().map(ToolCall::from).collect(),
            tool_call_id: m.tool_call_id.clone(),
        }
    }
}

/// A [`ToolSpec`] as JSON, with `parameters` as a JSON object rather than
/// the IR's text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSpecJson {
    /// [`ToolSpec::name`].
    pub name: String,
    /// [`ToolSpec::description`]. Omitted means empty.
    #[serde(default)]
    pub description: String,
    /// [`ToolSpec::parameters`]: a JSON Schema object.
    pub parameters: Value,
}

impl From<&ToolSpec> for ToolSpecJson {
    fn from(t: &ToolSpec) -> Self {
        ToolSpecJson {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters: json_from_text(&t.parameters),
        }
    }
}

impl From<&ToolSpecJson> for ToolSpec {
    fn from(t: &ToolSpecJson) -> Self {
        ToolSpec {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters: t.parameters.to_string(),
        }
    }
}

/// A [`ToolCall`] as JSON, with `arguments` as a JSON object rather than
/// the IR's text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallJson {
    /// [`ToolCall::id`].
    pub id: String,
    /// [`ToolCall::name`].
    pub name: String,
    /// [`ToolCall::arguments`]: a JSON object.
    pub arguments: Value,
}

impl From<&ToolCall> for ToolCallJson {
    fn from(c: &ToolCall) -> Self {
        ToolCallJson {
            id: c.id.clone(),
            name: c.name.clone(),
            arguments: json_from_text(&c.arguments),
        }
    }
}

impl From<&ToolCallJson> for ToolCall {
    fn from(c: &ToolCallJson) -> Self {
        ToolCall {
            id: c.id.clone(),
            name: c.name.clone(),
            arguments: c.arguments.to_string(),
        }
    }
}

/// The IR's JSON text as a JSON value. Text that is not JSON is sent as a
/// string, which the server's [`validate`] then refuses as not an object,
/// so a client's mistake is reported rather than lost.
fn json_from_text(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()))
}

/// A [`Role`] as JSON: `"system"`, `"user"`, `"assistant"` or `"tool"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RoleJson {
    /// [`Role::System`].
    System,
    /// [`Role::User`].
    User,
    /// [`Role::Assistant`].
    Assistant,
    /// [`Role::Tool`].
    Tool,
}

impl From<Role> for RoleJson {
    fn from(r: Role) -> Self {
        match r {
            Role::System => RoleJson::System,
            Role::User => RoleJson::User,
            Role::Assistant => RoleJson::Assistant,
            Role::Tool => RoleJson::Tool,
        }
    }
}

impl From<RoleJson> for Role {
    fn from(r: RoleJson) -> Self {
        match r {
            RoleJson::System => Role::System,
            RoleJson::User => Role::User,
            RoleJson::Assistant => Role::Assistant,
            RoleJson::Tool => Role::Tool,
        }
    }
}

/// [`SamplingParams`] as JSON. A missing field takes the IR default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingJson {
    /// [`SamplingParams::temperature`].
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// [`SamplingParams::top_p`].
    #[serde(default = "default_top_p")]
    pub top_p: f32,
}

fn default_temperature() -> f32 {
    SamplingParams::default().temperature
}

fn default_top_p() -> f32 {
    SamplingParams::default().top_p
}

impl Default for SamplingJson {
    fn default() -> Self {
        SamplingParams::default().into()
    }
}

impl From<SamplingParams> for SamplingJson {
    fn from(s: SamplingParams) -> Self {
        SamplingJson {
            temperature: s.temperature,
            top_p: s.top_p,
        }
    }
}

impl From<SamplingJson> for SamplingParams {
    fn from(s: SamplingJson) -> Self {
        SamplingParams {
            temperature: s.temperature,
            top_p: s.top_p,
        }
    }
}

/// A response body: the model that answered and a [`GenerateResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IrResponse {
    /// The loaded model's name, as in the request.
    pub model: String,
    /// [`GenerateResponse::message`].
    pub message: MessageJson,
    /// [`GenerateResponse::stop_reason`].
    pub stop_reason: StopReasonJson,
    /// [`GenerateResponse::usage`].
    pub usage: UsageJson,
}

impl IrResponse {
    /// The body for `resp` from `model`.
    pub fn new(model: impl Into<String>, resp: &GenerateResponse) -> Self {
        IrResponse {
            model: model.into(),
            message: (&resp.message).into(),
            stop_reason: (&resp.stop_reason).into(),
            usage: resp.usage.into(),
        }
    }

    /// The IR response, without the model name.
    pub fn to_ir(&self) -> GenerateResponse {
        GenerateResponse {
            message: (&self.message).into(),
            stop_reason: (&self.stop_reason).into(),
            usage: self.usage.into(),
        }
    }
}

/// A [`StopReason`] as JSON, tagged by `type`:
/// `{"type": "end_turn"}`, `{"type": "max_tokens"}`,
/// `{"type": "stop_sequence", "sequence": "..."}` or `{"type": "tool_use"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum StopReasonJson {
    /// [`StopReason::EndTurn`].
    EndTurn,
    /// [`StopReason::MaxTokens`].
    MaxTokens,
    /// [`StopReason::StopSequence`].
    StopSequence {
        /// The entry of the request's `stop` that matched.
        sequence: String,
    },
    /// [`StopReason::ToolUse`].
    ToolUse,
}

impl From<&StopReason> for StopReasonJson {
    fn from(s: &StopReason) -> Self {
        match s {
            StopReason::EndTurn => StopReasonJson::EndTurn,
            StopReason::MaxTokens => StopReasonJson::MaxTokens,
            StopReason::StopSequence(sequence) => StopReasonJson::StopSequence {
                sequence: sequence.clone(),
            },
            StopReason::ToolUse => StopReasonJson::ToolUse,
        }
    }
}

impl From<&StopReasonJson> for StopReason {
    fn from(s: &StopReasonJson) -> Self {
        match s {
            StopReasonJson::EndTurn => StopReason::EndTurn,
            StopReasonJson::MaxTokens => StopReason::MaxTokens,
            StopReasonJson::StopSequence { sequence } => StopReason::StopSequence(sequence.clone()),
            StopReasonJson::ToolUse => StopReason::ToolUse,
        }
    }
}

/// [`Usage`] as JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageJson {
    /// [`Usage::input_tokens`].
    pub input_tokens: u32,
    /// [`Usage::output_tokens`].
    pub output_tokens: u32,
}

impl From<Usage> for UsageJson {
    fn from(u: Usage) -> Self {
        UsageJson {
            input_tokens: u.input_tokens,
            output_tokens: u.output_tokens,
        }
    }
}

impl From<UsageJson> for Usage {
    fn from(u: UsageJson) -> Self {
        Usage {
            input_tokens: u.input_tokens,
            output_tokens: u.output_tokens,
        }
    }
}

/// One server-sent event of a streamed reply, tagged by `type`, which is
/// also the SSE event name:
/// `{"type": "text_delta", "text": "..."}`, then one
/// `{"type": "tool_call", "id": ..., "name": ..., "arguments": {...}}` per
/// call, then `{"type": "stop", "stop_reason": {...}, "usage": {...}}`; or, if
/// generation fails after the stream started,
/// `{"type": "error", "error": {"type": ..., "message": ...}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum StreamEventJson {
    /// [`StreamEvent::TextDelta`].
    TextDelta {
        /// The new text.
        text: String,
    },
    /// [`StreamEvent::ToolCall`]: one complete call, after the text.
    ToolCall(ToolCallJson),
    /// [`StreamEvent::Stop`]. Always the last event of a stream that did not
    /// fail.
    Stop {
        /// Why generation ended.
        stop_reason: StopReasonJson,
        /// Token counts.
        usage: UsageJson,
    },
    /// Generation failed; the stream ends here.
    Error {
        /// What went wrong.
        error: ErrorDetail,
    },
}

impl StreamEventJson {
    /// The SSE event name: the same as `type`.
    pub fn name(&self) -> &'static str {
        match self {
            StreamEventJson::TextDelta { .. } => "text_delta",
            StreamEventJson::ToolCall(_) => "tool_call",
            StreamEventJson::Stop { .. } => "stop",
            StreamEventJson::Error { .. } => "error",
        }
    }
}

impl From<&StreamEvent> for StreamEventJson {
    fn from(e: &StreamEvent) -> Self {
        match e {
            StreamEvent::TextDelta(text) => StreamEventJson::TextDelta { text: text.clone() },
            StreamEvent::ToolCall(call) => StreamEventJson::ToolCall(call.into()),
            StreamEvent::Stop { reason, usage } => StreamEventJson::Stop {
                stop_reason: reason.into(),
                usage: (*usage).into(),
            },
        }
    }
}

/// An error body: `{"error": {"type": ..., "message": ...}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorBody {
    /// What went wrong.
    pub error: ErrorDetail,
}

/// The contents of an [`ErrorBody`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorDetail {
    /// The kind of error, which also fixes the HTTP status.
    #[serde(rename = "type")]
    pub kind: ErrorKind,
    /// A human-readable description.
    pub message: String,
}

/// The kind of an [`ErrorDetail`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// 400: the request is malformed, breaks an IR rule or does not fit in
    /// the context.
    InvalidRequest,
    /// 404: `model` is not the loaded model.
    NotFound,
    /// 500: generation failed.
    Internal,
}

impl ErrorKind {
    /// The HTTP status this kind is sent with.
    pub fn status(self) -> StatusCode {
        match self {
            ErrorKind::InvalidRequest => StatusCode::BAD_REQUEST,
            ErrorKind::NotFound => StatusCode::NOT_FOUND,
            ErrorKind::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl ErrorBody {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        ErrorBody {
            error: ErrorDetail {
                kind,
                message: message.into(),
            },
        }
    }
}

impl From<GenerateError> for ErrorBody {
    fn from(e: GenerateError) -> Self {
        let kind = if e.is_client_error() {
            ErrorKind::InvalidRequest
        } else {
            ErrorKind::Internal
        };
        ErrorBody::new(kind, e.to_string())
    }
}

impl IntoResponse for ErrorBody {
    fn into_response(self) -> Response {
        (self.error.kind.status(), Json(self)).into_response()
    }
}

/// Checks the IR's own value rules, the loosest any API needs (see
/// [`inference::chat`]). Rules of a particular API, such as the Messages
/// API's user/assistant alternation, are not applied here.
pub fn validate(req: &GenerateRequest) -> Result<(), String> {
    if req.messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(i) = req
        .messages
        .iter()
        .skip(1)
        .position(|m| m.role == Role::System)
    {
        return Err(format!(
            "messages[{}]: a system message may only come first",
            i + 1
        ));
    }
    if req.max_tokens == 0 {
        return Err("max_tokens must be at least 1".into());
    }
    let SamplingParams { temperature, top_p } = req.sampling;
    if !(temperature.is_finite() && temperature >= 0.0) {
        return Err("sampling.temperature must be finite and >= 0".into());
    }
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err("sampling.top_p must be in (0, 1]".into());
    }
    if req.stop.iter().any(String::is_empty) {
        return Err("stop must not contain empty strings".into());
    }
    validate_tools(req)
}

/// The IR's tool rules (see `docs/tool-use.md`): well-formed, unique tools;
/// calls only from the assistant, with object arguments and ids unique
/// within their message; and each tool result answering a call of the
/// assistant message before it. A call may name a tool no longer in `tools`,
/// so a harness can offer fewer tools later in a conversation.
fn validate_tools(req: &GenerateRequest) -> Result<(), String> {
    let mut names = std::collections::HashSet::new();
    for (i, t) in req.tools.iter().enumerate() {
        let valid_name = (1..=64).contains(&t.name.len())
            && t.name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if !valid_name {
            return Err(format!("tools[{i}].name must match [A-Za-z0-9_-]{{1,64}}"));
        }
        if !names.insert(t.name.as_str()) {
            return Err(format!("tools[{i}]: tool `{}` is defined twice", t.name));
        }
        if !is_json_object(&t.parameters) {
            return Err(format!("tools[{i}].parameters must be a JSON object"));
        }
    }

    // The calls of the assistant message the next tool results answer.
    let mut answerable: &[ToolCall] = &[];
    for (i, m) in req.messages.iter().enumerate() {
        if !m.tool_calls.is_empty() && m.role != Role::Assistant {
            return Err(format!(
                "messages[{i}]: only assistant messages have tool_calls"
            ));
        }
        // Ids only need to tell apart the calls a result can answer, those
        // of one message: a restarted server counts from `call_1` again.
        let mut ids = std::collections::HashSet::new();
        for (j, c) in m.tool_calls.iter().enumerate() {
            let at = format!("messages[{i}].tool_calls[{j}]");
            if c.id.is_empty() {
                return Err(format!("{at}.id must not be empty"));
            }
            if !ids.insert(c.id.as_str()) {
                return Err(format!("{at}: id `{}` is used twice", c.id));
            }
            if !is_json_object(&c.arguments) {
                return Err(format!("{at}.arguments must be a JSON object"));
            }
        }
        match (m.role, &m.tool_call_id) {
            (Role::Tool, None) => {
                return Err(format!("messages[{i}]: a tool message needs tool_call_id"));
            }
            (Role::Tool, Some(id)) if !answerable.iter().any(|c| &c.id == id) => {
                return Err(format!(
                    "messages[{i}]: tool_call_id `{id}` is not a call of the assistant message before it"
                ));
            }
            (Role::Tool, Some(_)) => {}
            (_, Some(_)) => {
                return Err(format!(
                    "messages[{i}]: only tool messages have tool_call_id"
                ));
            }
            (_, None) => {}
        }
        match m.role {
            Role::Assistant => answerable = &m.tool_calls,
            Role::Tool => {}
            Role::System | Role::User => answerable = &[],
        }
    }
    if let Some(last) = req.messages.last()
        && last.role == Role::Assistant
        && !last.tool_calls.is_empty()
    {
        return Err("the final assistant message is a prefill and cannot have tool_calls".into());
    }
    Ok(())
}

fn is_json_object(text: &str) -> bool {
    matches!(serde_json::from_str(text), Ok(Value::Object(_)))
}

/// Handles `POST /nerva/v1/generate`.
///
/// Like the Messages handler, the body is parsed here rather than by axum's
/// `Json` extractor, so every failure gets an [`ErrorBody`]. With
/// `stream: true` the reply is a stream of [`StreamEventJson`] server-sent
/// events; a request that fails before generation starts still gets an
/// [`ErrorBody`] with its status.
pub(crate) async fn generate(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    match handle(state, &body).await {
        Ok(resp) => resp,
        Err(e) => e.into_response(),
    }
}

async fn handle(state: Arc<AppState>, body: &[u8]) -> Result<Response, ErrorBody> {
    let req: IrRequest = serde_json::from_slice(body)
        .map_err(|e| ErrorBody::new(ErrorKind::InvalidRequest, e.to_string()))?;
    if req.model != state.model_name {
        return Err(ErrorBody::new(
            ErrorKind::NotFound,
            format!(
                "model `{}` not found; this server serves `{}`",
                req.model, state.model_name
            ),
        ));
    }
    let ir = req.to_ir();
    validate(&ir).map_err(|m| ErrorBody::new(ErrorKind::InvalidRequest, m))?;
    let task_failed =
        |e| ErrorBody::new(ErrorKind::Internal, format!("generation task failed: {e}"));
    if req.stream {
        let s = Arc::clone(&state);
        let prepared = tokio::task::spawn_blocking(move || s.generator.prepare(&ir))
            .await
            .map_err(task_failed)??;
        return Ok(sse::respond(state, prepared, Vec::new(), |event| {
            let json = match event {
                Ok(event) => StreamEventJson::from(&event),
                Err(e) => StreamEventJson::Error {
                    error: ErrorBody::from(e).error,
                },
            };
            vec![stream_event(&json)]
        }));
    }
    let resp = tokio::task::spawn_blocking(move || state.generator.generate(&ir))
        .await
        .map_err(task_failed)??;
    Ok(Json(IrResponse::new(req.model, &resp)).into_response())
}

fn stream_event(event: &StreamEventJson) -> SseEvent {
    SseEvent::json(event.name(), event)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn request() -> GenerateRequest {
        GenerateRequest {
            messages: vec![
                Message::text(Role::System, "Be brief."),
                Message::text(Role::User, "Hi"),
            ],
            tools: Vec::new(),
            max_tokens: 8,
            sampling: SamplingParams {
                temperature: 0.5,
                top_p: 0.75,
            },
            stop: vec!["\n".into()],
        }
    }

    #[test]
    fn request_json_round_trips() {
        let body = IrRequest::new("m", &request());
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(
            json,
            json!({
                "model": "m",
                "messages": [
                    { "role": "system", "content": "Be brief." },
                    { "role": "user", "content": "Hi" },
                ],
                "max_tokens": 8,
                "sampling": { "temperature": 0.5, "top_p": 0.75 },
                "stop": ["\n"],
            })
        );
        let back: IrRequest = serde_json::from_value(json).unwrap();
        assert_eq!(back.to_ir(), request());
    }

    fn tool(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: "Runs it.".into(),
            parameters: r#"{"type":"object","properties":{"command":{"type":"string"}}}"#.into(),
        }
    }

    fn tool_call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: r#"{"command":"ls"}"#.into(),
        }
    }

    /// A request after one tool call, as in `docs/tool-use.md`.
    fn tool_request() -> GenerateRequest {
        let mut call = Message::text(Role::Assistant, "");
        call.tool_calls = vec![tool_call("call_7", "run_command")];
        let mut result = Message::text(Role::Tool, "Cargo.toml");
        result.tool_call_id = Some("call_7".into());
        GenerateRequest {
            messages: vec![Message::text(Role::User, "What is here?"), call, result],
            tools: vec![tool("run_command")],
            ..request()
        }
    }

    #[test]
    fn tool_json_round_trips() {
        let body = IrRequest::new("m", &tool_request());
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(
            json["tools"],
            json!([{
                "name": "run_command",
                "description": "Runs it.",
                "parameters": {
                    "type": "object",
                    "properties": { "command": { "type": "string" } },
                },
            }])
        );
        assert_eq!(
            json["messages"][1],
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "id": "call_7", "name": "run_command", "arguments": { "command": "ls" } },
                ],
            })
        );
        assert_eq!(
            json["messages"][2],
            json!({ "role": "tool", "content": "Cargo.toml", "tool_call_id": "call_7" })
        );
        let back: IrRequest = serde_json::from_value(json).unwrap();
        assert_eq!(back.to_ir(), tool_request());
        assert_eq!(validate(&back.to_ir()), Ok(()));
    }

    #[test]
    fn tool_json_keeps_key_order() {
        let body: IrRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "Hi" }],
            "tools": [{ "name": "t", "parameters": { "type": "object", "properties": { "z": {}, "a": {} } } }],
            "max_tokens": 1,
        }))
        .unwrap();
        let ir = body.to_ir();
        assert_eq!(
            ir.tools[0].parameters,
            r#"{"type":"object","properties":{"z":{},"a":{}}}"#
        );
        assert_eq!(ir.tools[0].description, "");
    }

    #[test]
    fn ir_text_that_is_not_json_is_refused() {
        let mut req = tool_request();
        req.tools[0].parameters = "{nope".into();
        let back = serde_json::from_value::<IrRequest>(
            serde_json::to_value(IrRequest::new("m", &req)).unwrap(),
        )
        .unwrap();
        assert_eq!(back.tools[0].parameters, json!("{nope"));
        let err = validate(&back.to_ir()).unwrap_err();
        assert!(err.contains("tools[0].parameters"), "{err}");
    }

    #[test]
    fn tool_validation_rules() {
        type Break = fn(&mut GenerateRequest);
        let broken: [(Break, &str); 13] = [
            (|r| r.tools[0].name = String::new(), "tools[0].name"),
            (|r| r.tools[0].name = "a b".into(), "tools[0].name"),
            (|r| r.tools[0].name = "x".repeat(65), "tools[0].name"),
            (|r| r.tools.push(tool("run_command")), "defined twice"),
            (
                |r| r.tools[0].parameters = "[]".into(),
                "tools[0].parameters",
            ),
            (
                |r| r.messages[0].tool_calls = vec![tool_call("call_1", "run_command")],
                "only assistant messages have tool_calls",
            ),
            (
                |r| r.messages[1].tool_calls[0].id.clear(),
                "id must not be empty",
            ),
            (
                |r| r.messages[1].tool_calls[0].arguments = "1".into(),
                "arguments must be a JSON object",
            ),
            (
                |r| {
                    let dup = r.messages[1].tool_calls[0].clone();
                    r.messages[1].tool_calls.push(dup);
                },
                "used twice",
            ),
            (|r| r.messages[2].tool_call_id = None, "needs tool_call_id"),
            (
                |r| r.messages[2].tool_call_id = Some("call_8".into()),
                "not a call of the assistant message before it",
            ),
            (
                |r| r.messages[0].tool_call_id = Some("call_7".into()),
                "only tool messages",
            ),
            (
                |r| {
                    r.messages.pop();
                },
                "final assistant message",
            ),
        ];
        assert_eq!(validate(&tool_request()), Ok(()));
        for (breaks, expected) in broken {
            let mut req = tool_request();
            breaks(&mut req);
            let err = validate(&req).unwrap_err();
            assert!(err.contains(expected), "{expected}: {err}");
        }

        // A result answers only the nearest assistant message's calls.
        let mut req = tool_request();
        let result = req.messages.pop().unwrap();
        req.messages.push(Message::text(Role::User, "And?"));
        req.messages.push(result);
        assert!(validate(&req).unwrap_err().contains("messages[3]"));
        // Two results for two calls are fine.
        let mut req = tool_request();
        req.messages[1]
            .tool_calls
            .push(tool_call("call_8", "run_command"));
        let mut second = req.messages[2].clone();
        second.tool_call_id = Some("call_8".into());
        req.messages.push(second);
        assert_eq!(validate(&req), Ok(()));

        // An id may come back in a later message, as after a server
        // restart, and a call may name a tool no longer offered.
        let mut req = tool_request();
        req.messages
            .push(Message::text(Role::Assistant, "120 lines."));
        req.messages.push(Message::text(Role::User, "Again"));
        let mut again = req.messages[1].clone();
        again.tool_calls[0].name = "retired_tool".into();
        req.messages.push(again);
        req.messages.push(req.messages[2].clone());
        req.messages
            .push(Message::text(Role::Assistant, "Still 120."));
        assert_eq!(validate(&req), Ok(()));
    }

    #[test]
    fn tool_role_round_trips() {
        let m: MessageJson =
            serde_json::from_value(json!({ "role": "tool", "content": "42" })).unwrap();
        assert_eq!(Message::from(&m), Message::text(Role::Tool, "42"));
        assert_eq!(serde_json::to_value(&m).unwrap()["role"], "tool");
    }

    #[test]
    fn omitted_fields_take_ir_defaults() {
        let body: IrRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "Hi" }],
            "max_tokens": 1,
            "sampling": { "temperature": 0 },
        }))
        .unwrap();
        let ir = body.to_ir();
        assert_eq!(ir.sampling.temperature, 0.0);
        assert_eq!(ir.sampling.top_p, SamplingParams::default().top_p);
        assert!(ir.stop.is_empty());
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let err = serde_json::from_value::<IrRequest>(json!({
            "model": "m", "messages": [], "max_tokens": 1, "top_k": 5,
        }))
        .unwrap_err();
        assert!(err.to_string().contains("top_k"), "{err}");
    }

    #[test]
    fn response_json_round_trips() {
        let resp = GenerateResponse {
            message: Message::text(Role::Assistant, "Hello"),
            stop_reason: StopReason::StopSequence("\n".into()),
            usage: Usage {
                input_tokens: 3,
                output_tokens: 2,
            },
        };
        let json = serde_json::to_value(IrResponse::new("m", &resp)).unwrap();
        assert_eq!(
            json,
            json!({
                "model": "m",
                "message": { "role": "assistant", "content": "Hello" },
                "stop_reason": { "type": "stop_sequence", "sequence": "\n" },
                "usage": { "input_tokens": 3, "output_tokens": 2 },
            })
        );
        let back: IrResponse = serde_json::from_value(json).unwrap();
        assert_eq!(back.to_ir(), resp);
    }

    #[test]
    fn tool_use_response_and_event() {
        let mut message = Message::text(Role::Assistant, "Let me look.");
        message.tool_calls = vec![tool_call("call_7", "run_command")];
        let resp = GenerateResponse {
            message,
            stop_reason: StopReason::ToolUse,
            usage: Usage {
                input_tokens: 3,
                output_tokens: 2,
            },
        };
        let json = serde_json::to_value(IrResponse::new("m", &resp)).unwrap();
        assert_eq!(
            json["message"]["tool_calls"],
            json!([{ "id": "call_7", "name": "run_command", "arguments": { "command": "ls" } }])
        );
        assert_eq!(json["stop_reason"], json!({ "type": "tool_use" }));
        let back: IrResponse = serde_json::from_value(json).unwrap();
        assert_eq!(back.to_ir(), resp);

        let event = StreamEvent::ToolCall(tool_call("call_7", "run_command"));
        let wire = StreamEventJson::from(&event);
        let expected = json!({
            "type": "tool_call", "id": "call_7", "name": "run_command", "arguments": { "command": "ls" },
        });
        let sse = stream_event(&wire);
        assert_eq!(sse.name, Some("tool_call"));
        assert_eq!(sse.parsed(), expected);
        assert_eq!(
            serde_json::from_value::<StreamEventJson>(expected).unwrap(),
            wire
        );
    }

    #[test]
    fn stream_flag_defaults_off_and_is_omitted() {
        let body: IrRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "Hi" }],
            "max_tokens": 1,
        }))
        .unwrap();
        assert!(!body.stream);
        assert!(serde_json::to_value(&body).unwrap().get("stream").is_none());

        let mut body = IrRequest::new("m", &request());
        body.stream = true;
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["stream"], true);
        assert_eq!(serde_json::from_value::<IrRequest>(json).unwrap(), body);
    }

    #[test]
    fn stream_events_round_trip() {
        let cases = [
            (
                StreamEvent::TextDelta("Hel".into()),
                json!({ "type": "text_delta", "text": "Hel" }),
            ),
            (
                StreamEvent::Stop {
                    reason: StopReason::MaxTokens,
                    usage: Usage {
                        input_tokens: 3,
                        output_tokens: 2,
                    },
                },
                json!({
                    "type": "stop",
                    "stop_reason": { "type": "max_tokens" },
                    "usage": { "input_tokens": 3, "output_tokens": 2 },
                }),
            ),
        ];
        for (event, expected) in cases {
            let wire = StreamEventJson::from(&event);
            let sse = stream_event(&wire);
            assert_eq!(sse.name.unwrap(), expected["type"]);
            assert_eq!(sse.parsed(), expected);
            assert_eq!(
                serde_json::from_value::<StreamEventJson>(expected).unwrap(),
                wire
            );
        }

        let error = json!({
            "type": "error",
            "error": { "type": "internal", "message": "boom" },
        });
        let parsed: StreamEventJson = serde_json::from_value(error.clone()).unwrap();
        assert_eq!(parsed.name(), "error");
        assert_eq!(serde_json::to_value(&parsed).unwrap(), error);
    }

    #[test]
    fn error_body_shape() {
        let json = serde_json::to_value(ErrorBody::new(ErrorKind::NotFound, "nope")).unwrap();
        assert_eq!(
            json,
            json!({ "error": { "type": "not_found", "message": "nope" } })
        );
    }

    #[test]
    fn validation_rules() {
        assert_eq!(validate(&request()), Ok(()));

        type Break = fn(&mut GenerateRequest);
        let broken: [(Break, &str); 6] = [
            (|r| r.messages.clear(), "messages must not be empty"),
            (|r| r.messages.swap(0, 1), "messages[1]"),
            (|r| r.max_tokens = 0, "max_tokens"),
            (|r| r.sampling.temperature = -1.0, "temperature"),
            (|r| r.sampling.top_p = 0.0, "top_p"),
            (|r| r.stop.push(String::new()), "stop"),
        ];
        for (breaks, expected) in broken {
            let mut req = request();
            breaks(&mut req);
            let err = validate(&req).unwrap_err();
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn non_finite_temperature_is_rejected() {
        let mut req = request();
        req.sampling.temperature = f32::NAN;
        assert!(validate(&req).is_err());
    }
}

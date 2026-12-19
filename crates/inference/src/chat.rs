//! Chat generation types: a conversation in, a reply out.
//!
//! This is the internal representation (IR) that callers of a chat model
//! share, independent of any API: `inference-server` translates each HTTP
//! API's JSON into a [`GenerateRequest`] and renders a [`GenerateResponse`]
//! back. Its IR endpoint sends these types as JSON as they are, and that is
//! how `harness-core` reaches models; this crate stays free of serde and
//! HTTP. Value rules here are the loosest any API needs
//! (`temperature >= 0`, `0 < top_p <= 1`, `max_tokens >= 1`); each API
//! applies its own, tighter ranges.
//!
//! [`StopReason`] here is why a *reply* ended; [`crate::StopReason`] is the
//! engine's lower-level reason in tokens.

/// One turn of the conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Who wrote the message.
    pub role: Role,
    /// The text. May be empty for an assistant message that only calls
    /// tools.
    pub content: String,
    /// Calls the assistant made in this message, after its text. Empty for
    /// other roles.
    pub tool_calls: Vec<ToolCall>,
    /// For a [`Role::Tool`] message: the id of the call this is the result
    /// of. `None` for other roles.
    pub tool_call_id: Option<String>,
}

impl Message {
    /// A message of plain text, with no tool calls and no call id.
    pub fn text(role: Role, content: impl Into<String>) -> Self {
        Message {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// The author of a [`Message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Instructions that frame the whole conversation.
    System,
    /// The person talking to the model.
    User,
    /// The model.
    Assistant,
    /// The result of a tool call.
    Tool,
}

/// A tool the model may call.
///
/// JSON is carried as text: this crate has no serde, and the text is checked
/// to be a JSON object where it enters (the server's validation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// `[A-Za-z0-9_-]{1,64}`, unique within the request.
    pub name: String,
    /// What the tool does, for the model.
    pub description: String,
    /// JSON Schema of the arguments, as the JSON text of an object.
    pub parameters: String,
}

/// One call the model made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Assigned by the server, not the model; the matching [`Role::Tool`]
    /// message repeats it.
    pub id: String,
    /// The name of a tool in the request.
    pub name: String,
    /// The arguments, as the JSON text of an object.
    pub arguments: String,
}

/// One generation request, independent of the API it came in through.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    /// Conversation in order. At most one [`Role::System`] message, and only
    /// first. If the last message is [`Role::Assistant`], its text is a
    /// prefill that generation continues from.
    pub messages: Vec<Message>,
    /// Tools the model may call. Empty means none, and the prompt is the
    /// same as for a request without tools.
    pub tools: Vec<ToolSpec>,
    /// Upper bound on generated tokens.
    pub max_tokens: u32,
    /// How the next token is chosen.
    pub sampling: SamplingParams,
    /// Text sequences that end generation. Not included in the output.
    pub stop: Vec<String>,
}

/// Sampling parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// 0 means greedy (argmax).
    pub temperature: f32,
    /// Nucleus sampling mass, in (0, 1]. 1 turns it off.
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
        }
    }
}

/// The result of a [`GenerateRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateResponse {
    /// The reply, from [`Role::Assistant`]. Its content is the generated
    /// text, without a prefill, stop token or stop sequence. When it has
    /// tool calls, its content is the text before them, without trailing
    /// whitespace.
    pub message: Message,
    /// Why generation ended.
    pub stop_reason: StopReason,
    /// Token counts.
    pub usage: Usage,
}

/// Why generation ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// The model produced an end-of-turn token.
    EndTurn,
    /// `max_tokens` was reached.
    MaxTokens,
    /// This entry of [`GenerateRequest::stop`] matched.
    StopSequence(String),
    /// The model ended its turn after calling one or more tools: the
    /// reply's [`Message::tool_calls`] are complete and final.
    ToolUse,
}

/// One step of a streamed reply. Concatenating the [`StreamEvent::TextDelta`]
/// texts gives the [`GenerateResponse`] content of the same generation, and
/// the [`StreamEvent::ToolCall`]s are its tool calls, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// Newly generated text. Only complete UTF-8 is emitted.
    TextDelta(String),
    /// A complete tool call, sent after the last `TextDelta`.
    ToolCall(ToolCall),
    /// Generation ended. Always the last event.
    Stop {
        /// Why generation ended.
        reason: StopReason,
        /// Token counts.
        usage: Usage,
    },
}

/// Token counts of one generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    /// Tokens in the rendered prompt, prefill included.
    pub input_tokens: u32,
    /// Tokens generated, including any that a stop sequence cut from the
    /// text.
    pub output_tokens: u32,
}

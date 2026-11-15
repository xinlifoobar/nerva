//! The internal representation (IR) every API adapter translates to and from.
//!
//! Generation is written once against these types; each HTTP API only
//! converts its own JSON into a [`GenerateRequest`] and renders a
//! [`GenerateResponse`] back. Value rules here are the loosest any API needs
//! (`temperature >= 0`, `0 < top_p <= 1`, `max_tokens >= 1`); adapters apply
//! their own, tighter ranges.

/// One generation request, independent of the API it came in through.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    /// Conversation in order. At most one [`Role::System`] message, and only
    /// first. If the last message is [`Role::Assistant`], its text is a
    /// prefill that generation continues from.
    pub messages: Vec<Message>,
    /// Upper bound on generated tokens.
    pub max_tokens: u32,
    /// How the next token is chosen.
    pub sampling: SamplingParams,
    /// Text sequences that end generation. Not included in the output.
    pub stop: Vec<String>,
}

/// One turn of the conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Who wrote the message.
    pub role: Role,
    /// Text only for now. Becomes a list of content parts when images or tool
    /// calls are added.
    pub content: String,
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
    /// text, without a prefill, stop token or stop sequence.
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

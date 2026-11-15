//! Errors of the generation path, shared by every API adapter.

use std::fmt;

/// A chat template that does not compile, is missing, or fails to render a
/// conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateError(pub(crate) String);

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chat template: {}", self.0)
    }
}

impl std::error::Error for TemplateError {}

impl From<minijinja::Error> for TemplateError {
    fn from(e: minijinja::Error) -> Self {
        // The alternate form includes the template line that failed.
        TemplateError(format!("{e:#}"))
    }
}

/// Why a request could not be served.
#[derive(Debug)]
pub enum GenerateError {
    /// The prompt plus `max_tokens` does not fit in the context.
    ContextTooLong {
        /// Tokens in the rendered prompt.
        prompt_tokens: usize,
        /// Requested `max_tokens`.
        max_tokens: u32,
        /// The server's context length.
        context_len: usize,
    },
    /// The chat template could not render the conversation, for example
    /// because it raised an exception about the message order.
    Template(TemplateError),
    /// The engine failed.
    Engine(inference::Error),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GenerateError::ContextTooLong {
                prompt_tokens,
                max_tokens,
                context_len,
            } => write!(
                f,
                "prompt is {prompt_tokens} tokens; with max_tokens {max_tokens} \
                 it exceeds the context length of {context_len} tokens"
            ),
            GenerateError::Template(e) => e.fmt(f),
            GenerateError::Engine(e) => write!(f, "inference failed: {e}"),
        }
    }
}

impl std::error::Error for GenerateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GenerateError::Engine(e) => Some(e),
            GenerateError::Template(e) => Some(e),
            GenerateError::ContextTooLong { .. } => None,
        }
    }
}

impl From<inference::Error> for GenerateError {
    fn from(e: inference::Error) -> Self {
        GenerateError::Engine(e)
    }
}

impl From<TemplateError> for GenerateError {
    fn from(e: TemplateError) -> Self {
        GenerateError::Template(e)
    }
}

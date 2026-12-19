//! Error type for the inference crate.

use std::fmt;

/// Everything that can go wrong while loading or running a model.
#[derive(Debug)]
pub enum Error {
    /// Reading the model file failed.
    Io(std::io::Error),
    /// The file is not a well-formed GGUF file.
    InvalidGguf(String),
    /// A tensor uses a type this engine does not support.
    UnsupportedTensorType {
        /// Tensor name.
        tensor: String,
        /// Raw GGUF type id.
        type_id: u32,
    },
    /// A metadata key the model needs is missing or has the wrong type.
    MissingMetadata(String),
    /// A tensor the model needs is missing.
    MissingTensor(String),
    /// A tensor has a shape the model does not expect.
    ShapeMismatch {
        /// Tensor name.
        tensor: String,
        /// Expected dimensions, outermost first (`[rows, cols]`).
        expected: Vec<usize>,
        /// Actual dimensions, outermost first.
        actual: Vec<usize>,
    },
    /// A tensor's data does not match its type and shape.
    InvalidTensor(String),
    /// The model's hyperparameters are inconsistent.
    InvalidConfig(String),
    /// The model architecture is not supported.
    UnsupportedArchitecture(String),
    /// A token id is not in the vocabulary.
    InvalidToken(u32),
    /// The KV cache cannot hold the requested tokens.
    ContextOverflow {
        /// Cache capacity in tokens.
        capacity: usize,
        /// Tokens that would be stored after this call.
        requested: usize,
    },
    /// Loading a tokenizer, encoding or decoding failed. The `tokenizers`
    /// crate's own error is kept only as its message, so that its types stay
    /// out of this crate's public API.
    Tokenizer(String),
    /// Sampling parameters are out of range.
    InvalidSamplerParams(String),
    /// The prompt encodes to no tokens, so there is nothing to continue.
    EmptyPrompt,
    /// A chat template does not compile or cannot render a conversation,
    /// for example because it raised an exception about the message order.
    /// `minijinja`'s error is kept only as its message, like the tokenizer's.
    ChatTemplate(String),
    /// A CUDA driver or NVRTC call failed: no usable driver, no such device,
    /// an allocation that did not fit, or a kernel that did not compile.
    /// cudarc's error is kept only as its message, like the tokenizer's, so
    /// that cudarc's types stay out of this crate's public API. The variant
    /// is here whether or not the `cuda` feature is on, so the enum does not
    /// change shape with the feature.
    Cuda(String),
}

impl Error {
    /// Shorthand for [`Error::InvalidGguf`], used wherever file contents are checked.
    pub(crate) fn invalid_gguf(msg: impl Into<String>) -> Self {
        Error::InvalidGguf(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::InvalidGguf(msg) => write!(f, "invalid GGUF file: {msg}"),
            Error::UnsupportedTensorType { tensor, type_id } => {
                write!(f, "tensor `{tensor}` has unsupported GGUF type {type_id}")
            }
            Error::MissingMetadata(key) => {
                write!(f, "metadata key `{key}` is missing or has the wrong type")
            }
            Error::MissingTensor(name) => write!(f, "tensor `{name}` is missing"),
            Error::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor `{tensor}` has shape {actual:?}, expected {expected:?}"
            ),
            Error::InvalidTensor(msg) => write!(f, "invalid tensor: {msg}"),
            Error::InvalidConfig(msg) => write!(f, "invalid model configuration: {msg}"),
            Error::UnsupportedArchitecture(arch) => {
                write!(f, "unsupported model architecture `{arch}`")
            }
            Error::InvalidToken(t) => write!(f, "token id {t} is outside the vocabulary"),
            Error::ContextOverflow {
                capacity,
                requested,
            } => write!(
                f,
                "KV cache holds {capacity} tokens, but {requested} were requested"
            ),
            Error::Tokenizer(msg) => write!(f, "tokenizer error: {msg}"),
            Error::InvalidSamplerParams(msg) => write!(f, "invalid sampler parameters: {msg}"),
            Error::EmptyPrompt => write!(f, "the prompt is empty"),
            Error::ChatTemplate(msg) => write!(f, "chat template: {msg}"),
            Error::Cuda(msg) => write!(f, "CUDA error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Result type used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

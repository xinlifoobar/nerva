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
        /// Expected dimensions, innermost first (GGUF order).
        expected: Vec<u64>,
        /// Actual dimensions, innermost first (GGUF order).
        actual: Vec<u64>,
    },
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

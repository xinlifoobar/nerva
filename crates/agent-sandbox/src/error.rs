//! The crate's error type.

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Why a command could not be run. A command that runs and fails is not an
/// error: see [`Output::exit_code`](crate::Output::exit_code).
#[derive(Debug)]
pub enum SandboxError {
    /// An operating-system call failed.
    Io {
        /// What was being done.
        context: String,
        /// The underlying error.
        source: io::Error,
    },
    /// The path leaves the root once `..` and symlinks are resolved.
    OutsideRoot(PathBuf),
    /// The root given to [`Sandbox::new`](crate::Sandbox::new) is not a
    /// directory.
    RootNotADirectory(PathBuf),
}

impl SandboxError {
    pub(crate) fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::OutsideRoot(path) => {
                write!(f, "{} is outside the sandbox root", path.display())
            }
            Self::RootNotADirectory(path) => {
                write!(f, "sandbox root {} is not a directory", path.display())
            }
        }
    }
}

impl std::error::Error for SandboxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

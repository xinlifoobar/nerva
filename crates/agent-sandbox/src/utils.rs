//! Path helpers shared by the sandbox.

use std::path::{Path, PathBuf};

use crate::SandboxError;
use crate::sys::{self, Os};

/// `fs::canonicalize`, then the platform's simplest spelling of the result
/// (see [`Os::simplify_path`]).
pub(crate) fn canonicalize(path: &Path) -> Result<PathBuf, SandboxError> {
    let canonical = std::fs::canonicalize(path)
        .map_err(|e| SandboxError::io(format!("resolving {}", path.display()), e))?;
    Ok(sys::Current::simplify_path(canonical))
}

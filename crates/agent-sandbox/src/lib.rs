//! Sandboxed execution runtime for Nerva agent tools.
//!
//! [`Sandbox::run`] runs one command and returns what it did: its exit code,
//! its capped output, and whether it timed out or was cancelled. It owns the
//! command's whole process tree, so a timeout, a cancel or dropping the `run`
//! future ends everything the command started. The crate knows nothing about
//! tools or models.
//!
//! This is not a security boundary: the root only sets the working directory
//! and what [`Sandbox::resolve`] accepts. See `docs/tool-use.md`.

mod error;
mod run;
mod sys;
mod utils;

use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub use error::SandboxError;
use utils::canonicalize;

/// Where and how commands run. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Sandbox {
    /// Canonical, so `resolve` can compare paths by prefix.
    root: PathBuf,
    limits: Limits,
}

/// Bounds on one command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// The command and its whole tree are killed after this long.
    pub timeout: Duration,
    /// Bytes kept of each of stdout and stderr; the rest is read and dropped.
    pub max_output_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(60),
            max_output_bytes: 64 * 1024,
        }
    }
}

/// One command to run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommandSpec {
    /// The program, found on the sandbox `PATH` if it is not a path.
    pub program: String,
    /// Arguments, passed as they are (no shell).
    pub args: Vec<String>,
    /// Working directory relative to the root; checked with
    /// [`Sandbox::resolve`]. `None` is the root.
    pub cwd: Option<PathBuf>,
    /// Added to a cleared environment that keeps only a few variables of the
    /// parent (`PATH`, the home directory, `LANG`, and on Windows the system
    /// root and temp directories), so secrets in the user's environment do
    /// not reach commands.
    pub env: Vec<(String, String)>,
    /// Written to the child's stdin, which is then closed. `None` gives the
    /// child a null stdin, so a command that probes or waits for input gets
    /// end-of-file at once instead of hanging until the timeout.
    pub stdin: Option<Vec<u8>>,
}

/// What a command did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// `None` if the process was killed.
    pub exit_code: Option<i32>,
    /// Up to [`Limits::max_output_bytes`] of stdout.
    pub stdout: Vec<u8>,
    /// Up to [`Limits::max_output_bytes`] of stderr.
    pub stderr: Vec<u8>,
    /// Output was dropped: past the byte cap, or still unread when a process
    /// that escaped the kill kept the pipes open past the drain limit.
    pub truncated: bool,
    /// The command ran past [`Limits::timeout`] and was killed.
    pub timed_out: bool,
    /// `cancel` resolved before the command finished.
    pub cancelled: bool,
    /// Wall time from spawn to return.
    pub duration: Duration,
}

impl Sandbox {
    /// Commands run with `root` as their working directory, unless a request
    /// names a directory inside it.
    pub fn new(root: PathBuf, limits: Limits) -> Result<Self, SandboxError> {
        let canonical = canonicalize(&root)?;
        if !canonical.is_dir() {
            return Err(SandboxError::RootNotADirectory(root));
        }
        Ok(Self {
            root: canonical,
            limits,
        })
    }

    /// The canonical root.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The limits every command runs with.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// `path` resolved against the root. Refused if it leaves the root,
    /// after `..` and symlinks are resolved. The path must exist.
    pub fn resolve(&self, path: &Path) -> Result<PathBuf, SandboxError> {
        let resolved = canonicalize(&self.root.join(path))?;
        if resolved.starts_with(&self.root) {
            Ok(resolved)
        } else {
            Err(SandboxError::OutsideRoot(path.to_path_buf()))
        }
    }

    /// Runs `cmd` to completion, until the timeout, or until `cancel`
    /// resolves. Dropping the returned future kills the command too.
    ///
    /// Await it on a long-lived runtime thread, not inside `spawn_blocking`:
    /// on Linux the child is told to exit when the thread that spawned it
    /// exits (`PR_SET_PDEATHSIG` follows the thread, not the process).
    pub async fn run(
        &self,
        cmd: &CommandSpec,
        cancel: impl Future<Output = ()>,
    ) -> Result<Output, SandboxError> {
        run::run::<sys::Current>(self, cmd, cancel).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("agent-sandbox-unit-{name}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        dir
    }

    #[test]
    fn resolve_accepts_paths_inside_the_root() {
        let dir = temp_root("inside");
        let sandbox = Sandbox::new(dir.clone(), Limits::default()).unwrap();
        assert_eq!(
            sandbox.resolve(Path::new("sub")).unwrap(),
            sandbox.root().join("sub")
        );
        assert_eq!(
            sandbox.resolve(Path::new("sub/..")).unwrap(),
            sandbox.root()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resolve_refuses_paths_outside_the_root() {
        let dir = temp_root("outside");
        let sandbox = Sandbox::new(dir.join("sub"), Limits::default()).unwrap();
        assert!(matches!(
            sandbox.resolve(Path::new("..")),
            Err(SandboxError::OutsideRoot(_))
        ));
        assert!(matches!(
            sandbox.resolve(&dir),
            Err(SandboxError::OutsideRoot(_))
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resolve_refuses_missing_paths() {
        let dir = temp_root("missing");
        let sandbox = Sandbox::new(dir.clone(), Limits::default()).unwrap();
        assert!(matches!(
            sandbox.resolve(Path::new("nope")),
            Err(SandboxError::Io { .. })
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn root_must_be_a_directory() {
        let dir = temp_root("file");
        let file = dir.join("file.txt");
        std::fs::write(&file, "x").unwrap();
        assert!(matches!(
            Sandbox::new(file, Limits::default()),
            Err(SandboxError::RootNotADirectory(_))
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn root_has_no_verbatim_prefix() {
        let dir = temp_root("verbatim");
        let sandbox = Sandbox::new(dir.clone(), Limits::default()).unwrap();
        assert!(!sandbox.root().to_string_lossy().starts_with(r"\\?\"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

//! What `run` needs from the operating system, as traits with one
//! implementation per platform. `run` is written against these traits only,
//! so the platform code is the few calls that differ and nothing else.

use std::io;
use std::path::PathBuf;

use tokio::process::{Child, Command};

#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;

/// The implementation for the platform being built.
#[cfg(unix)]
pub(crate) type Current = unix::Unix;
/// The implementation for the platform being built.
#[cfg(windows)]
pub(crate) type Current = windows::Windows;

/// How to start a command so that its whole process tree can be ended.
pub(crate) trait Os {
    /// The handle on a running command's tree.
    type Tree: ProcessTree;

    /// Whether a cancelled command is asked to stop before it is killed,
    /// so it can clean up. Windows has no such signal for console
    /// processes, so there it is killed at once.
    const GRACEFUL_TERMINATE: bool;

    /// Variables copied from the parent into the cleared environment.
    const INHERITED_ENV: &'static [&'static str];

    /// Configures `cmd` before it is spawned.
    fn prepare(cmd: &mut Command);

    /// Takes hold of the tree of a child just spawned from a command that
    /// went through `prepare`. On error the caller kills the child.
    fn attach(child: &Child) -> io::Result<Self::Tree>;

    /// The simplest spelling of a canonical path that still names the same
    /// file, for use as a working directory and in comparisons.
    fn simplify_path(path: PathBuf) -> PathBuf;
}

/// A running command's process tree. Dropping it kills whatever is still in
/// it, so nothing outlives the `run` call that started it.
pub(crate) trait ProcessTree: Send {
    /// Asks every process in the tree to stop.
    fn terminate(&self) -> io::Result<()>;

    /// Kills every process in the tree now.
    fn kill(&self) -> io::Result<()>;
}

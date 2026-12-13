//! Unix: the command leads a new session, and its process group is the tree.
//!
//! The one place `unsafe` is needed is `pre_exec` and the libc calls around
//! it; each block says why it is sound.
#![allow(unsafe_code)]

use std::io;
use std::path::PathBuf;

use tokio::process::{Child, Command};

use super::{Os, ProcessTree};

/// The Unix implementation of [`Os`].
pub(crate) struct Unix;

impl Os for Unix {
    type Tree = Group;

    const GRACEFUL_TERMINATE: bool = true;

    const INHERITED_ENV: &'static [&'static str] = &["PATH", "HOME", "LANG"];

    fn prepare(cmd: &mut Command) {
        // Recorded before the fork: the child compares its parent with it.
        let parent = std::process::id();
        // SAFETY: the closure runs in the child between `fork` and `exec`,
        // where only async-signal-safe functions may be called. It calls
        // `setsid`, `prctl`, `getppid` and `_exit`, all async-signal-safe,
        // and builds an `io::Error` from errno, which does not allocate.
        unsafe {
            cmd.pre_exec(move || {
                // A new session and process group, so the whole tree can be
                // signalled, and no controlling terminal, so a command cannot
                // prompt on the user's TTY.
                if libc::setsid() == -1 {
                    return Err(io::Error::last_os_error());
                }
                die_with_parent(parent)
            });
        }
    }

    fn attach(child: &Child) -> io::Result<Group> {
        let pid = child
            .id()
            .ok_or_else(|| io::Error::other("the child has already been reaped"))?;
        // `setsid` made the child the leader of a group whose id is its pid.
        let pgid = libc::pid_t::try_from(pid).map_err(io::Error::other)?;
        Ok(Group { pgid })
    }

    /// Canonical Unix paths are already as simple as they get.
    fn simplify_path(path: PathBuf) -> PathBuf {
        path
    }
}

/// Asks Linux to send the child `SIGTERM` when Nerva dies, even by
/// `SIGKILL`. Runs in the child before `exec`; see `prepare`.
#[cfg(target_os = "linux")]
fn die_with_parent(parent: u32) -> io::Result<()> {
    // SAFETY: `prctl(PR_SET_PDEATHSIG, sig)` only sets a flag on the calling
    // process; the variadic argument is passed as the `unsigned long` the
    // kernel reads.
    if unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM as libc::c_ulong) } == -1 {
        return Err(io::Error::last_os_error());
    }
    // The parent may have died between `fork` and `prctl`, in which case no
    // signal will come: the child has been reparented, so exit now.
    // SAFETY: `getppid` cannot fail and has no preconditions.
    let ppid = unsafe { libc::getppid() };
    if u32::try_from(ppid).ok() != Some(parent) {
        // SAFETY: `_exit` ends the process without running anything of the
        // parent's copied state, which is what a forked child must do.
        unsafe { libc::_exit(1) }
    }
    Ok(())
}

/// Other Unixes have no parent-death signal; orphans there are accepted.
#[cfg(not(target_os = "linux"))]
fn die_with_parent(_parent: u32) -> io::Result<()> {
    Ok(())
}

/// The command's process group.
pub(crate) struct Group {
    pgid: libc::pid_t,
}

impl Group {
    fn signal(&self, signal: libc::c_int) -> io::Result<()> {
        // SAFETY: `killpg` only sends a signal. `pgid` is the group `setsid`
        // created for our child, and the kernel does not reuse it while any
        // process is still in the group. Once the leader is reaped and the
        // group is empty, the id could in principle be recycled before the
        // final kill; that window is a few microseconds at the end of `run`,
        // and a recycled id would have to belong to a new group leader.
        if unsafe { libc::killpg(self.pgid, signal) } == -1 {
            let err = io::Error::last_os_error();
            // An empty group is already as dead as we want it.
            if err.raw_os_error() != Some(libc::ESRCH) {
                return Err(err);
            }
        }
        Ok(())
    }
}

impl ProcessTree for Group {
    fn terminate(&self) -> io::Result<()> {
        self.signal(libc::SIGTERM)
    }

    fn kill(&self) -> io::Result<()> {
        self.signal(libc::SIGKILL)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        let _ = self.kill();
    }
}

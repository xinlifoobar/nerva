//! `Sandbox::run`: one command, from spawn to the end of its process tree.

use std::future::Future;
use std::io;
use std::pin::{Pin, pin};
use std::process::{ExitStatus, Stdio};
use std::time::{Duration, Instant};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};

use crate::sys::{Os, ProcessTree};
use crate::{CommandSpec, Output, Sandbox, SandboxError};

/// How long a cancelled command has to clean up before it is killed.
const CANCEL_GRACE: Duration = Duration::from_millis(500);

/// How long output is still read once the command has ended or been killed.
/// A process that escaped the kill (a double-forked daemon, or one that
/// called `setsid` itself) may hold the pipes open forever; past this, they
/// are dropped so it cannot keep the turn open.
const DRAIN_LIMIT: Duration = Duration::from_secs(2);

/// How long to wait for a killed child to be reaped. A kill takes effect at
/// once, so this only bounds a misbehaving OS rather than any real wait.
const REAP_LIMIT: Duration = Duration::from_secs(5);

/// How the command's wait ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Exited,
    TimedOut,
    Cancelled,
}

pub(crate) async fn run<O: Os>(
    sandbox: &Sandbox,
    spec: &CommandSpec,
    cancel: impl Future<Output = ()>,
) -> Result<Output, SandboxError> {
    let cwd = match &spec.cwd {
        Some(dir) => sandbox.resolve(dir)?,
        None => sandbox.root().to_path_buf(),
    };
    let limits = sandbox.limits();

    let mut command = Command::new(&spec.program);
    command.args(&spec.args).current_dir(&cwd).env_clear();
    for name in O::INHERITED_ENV {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command
        .envs(spec.env.iter().map(|(k, v)| (k, v)))
        .stdin(if spec.stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // The direct child dies with this future even if the tree kill
        // failed.
        .kill_on_drop(true);
    O::prepare(&mut command);

    let start = Instant::now();
    // Spawned on the thread awaiting `run`, never from `spawn_blocking`: see
    // `Sandbox::run` on `PR_SET_PDEATHSIG`.
    let mut child = command
        .spawn()
        .map_err(|e| SandboxError::io(format!("starting `{}`", spec.program), e))?;
    let tree = match O::attach(&child) {
        Ok(tree) => tree,
        Err(e) => {
            let _ = child.start_kill();
            return Err(SandboxError::io(
                format!("taking hold of `{}`", spec.program),
                e,
            ));
        }
    };

    let stdin = child.stdin.take();
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        return Err(SandboxError::io(
            "capturing output",
            io::Error::other("the child has no output pipes"),
        ));
    };
    let input = spec.stdin.as_deref();
    let mut out = Capture::new(limits.max_output_bytes);
    let mut err = Capture::new(limits.max_output_bytes);

    let (status, end, cut) = {
        // Writing stdin and reading both pipes run concurrently with the
        // wait, in this future rather than spawned tasks, so a child that
        // fills a pipe never blocks and dropping `run` drops them all.
        let mut io = pin!(async {
            let write = async move {
                if let (Some(mut pipe), Some(bytes)) = (stdin, input) {
                    // A child that exits without reading all its input
                    // closes the pipe; that is not an error. Dropping `pipe`
                    // closes the child's stdin.
                    let _ = pipe.write_all(bytes).await;
                }
            };
            tokio::join!(write, out.read_from(stdout), err.read_from(stderr));
        });
        let mut io_done = false;
        let mut cancel = pin!(cancel);
        let mut timeout = pin!(tokio::time::sleep(limits.timeout));

        let first = loop {
            tokio::select! {
                () = io.as_mut(), if !io_done => io_done = true,
                status = child.wait() => break Ok(status),
                () = &mut timeout => break Err(End::TimedOut),
                () = &mut cancel => break Err(End::Cancelled),
            }
        };
        let (status, end) = match first {
            Ok(status) => (Some(status), End::Exited),
            Err(end) => {
                let mut status = None;
                if end == End::Cancelled && O::GRACEFUL_TERMINATE {
                    let _ = tree.terminate();
                    status =
                        wait_draining(&mut child, io.as_mut(), &mut io_done, CANCEL_GRACE).await;
                }
                // Also after a graceful exit: what the command started may
                // still be running.
                let _ = tree.kill();
                if status.is_none() {
                    status = wait_draining(&mut child, io.as_mut(), &mut io_done, REAP_LIMIT).await;
                }
                (status, end)
            }
        };
        let status = status
            .transpose()
            .map_err(|e| SandboxError::io(format!("waiting for `{}`", spec.program), e))?;

        let cut = !io_done
            && tokio::time::timeout(DRAIN_LIMIT, io.as_mut())
                .await
                .is_err();
        (status, end, cut)
    };
    // Ends whatever the command left running, so nothing outlives `run`.
    drop(tree);

    Ok(Output {
        exit_code: match end {
            End::Exited => status.and_then(|s| s.code()),
            End::TimedOut | End::Cancelled => None,
        },
        truncated: out.truncated || err.truncated || cut,
        stdout: out.bytes,
        stderr: err.bytes,
        timed_out: end == End::TimedOut,
        cancelled: end == End::Cancelled,
        duration: start.elapsed(),
    })
}

/// Waits up to `limit` for `child` to exit, reading its output meanwhile so
/// it cannot block on a full pipe. `None` if it did not exit in time.
async fn wait_draining(
    child: &mut Child,
    mut io: Pin<&mut impl Future<Output = ()>>,
    io_done: &mut bool,
    limit: Duration,
) -> Option<io::Result<ExitStatus>> {
    let mut deadline = pin!(tokio::time::sleep(limit));
    loop {
        tokio::select! {
            () = io.as_mut(), if !*io_done => *io_done = true,
            status = child.wait() => return Some(status),
            () = &mut deadline => return None,
        }
    }
}

/// One output stream, kept up to a byte cap.
#[derive(Debug)]
struct Capture {
    bytes: Vec<u8>,
    cap: usize,
    truncated: bool,
}

impl Capture {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::new(),
            cap,
            truncated: false,
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        let room = self.cap - self.bytes.len();
        if chunk.len() > room {
            self.truncated = true;
        }
        self.bytes
            .extend_from_slice(&chunk[..chunk.len().min(room)]);
    }

    /// Reads `pipe` to its end. Bytes past the cap are read and dropped, so
    /// the child is never blocked on a full pipe. A read error ends the
    /// stream like end-of-file: closing our end makes the child's writes
    /// fail rather than block.
    async fn read_from(&mut self, mut pipe: impl AsyncRead + Unpin) {
        let mut buf = vec![0; 8192];
        loop {
            match pipe.read(&mut buf).await {
                Ok(0) | Err(_) => return,
                Ok(n) => self.push(&buf[..n]),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_keeps_bytes_up_to_the_cap() {
        let mut capture = Capture::new(5);
        capture.push(b"abc");
        assert!(!capture.truncated);
        capture.push(b"defg");
        capture.push(b"h");
        assert_eq!(capture.bytes, b"abcde");
        assert!(capture.truncated);
    }

    #[test]
    fn capture_exactly_at_the_cap_is_not_truncated() {
        let mut capture = Capture::new(3);
        capture.push(b"abc");
        capture.push(b"");
        assert_eq!(capture.bytes, b"abc");
        assert!(!capture.truncated);
    }
}

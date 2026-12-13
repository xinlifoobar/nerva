//! `Sandbox::run` against real commands of the platform.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use agent_sandbox::{CommandSpec, Limits, Sandbox, SandboxError};

/// A fresh directory under the system temp directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "agent-sandbox-test-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sandbox(dir: &TempDir, timeout: Duration) -> Sandbox {
    let limits = Limits {
        timeout,
        ..Limits::default()
    };
    Sandbox::new(dir.path().to_path_buf(), limits).unwrap()
}

/// A command run by the platform shell: `sh -c` on Unix, PowerShell on
/// Windows.
fn shell(script: &str) -> CommandSpec {
    if cfg!(windows) {
        CommandSpec {
            program: "powershell".into(),
            args: vec![
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-Command".into(),
                script.into(),
            ],
            ..CommandSpec::default()
        }
    } else {
        CommandSpec {
            program: "sh".into(),
            args: vec!["-c".into(), script.into()],
            ..CommandSpec::default()
        }
    }
}

fn program(program: &str, args: &[&str]) -> CommandSpec {
    CommandSpec {
        program: program.into(),
        args: args.iter().map(|a| (*a).into()).collect(),
        ..CommandSpec::default()
    }
}

/// A future that never resolves: the command is not cancelled.
fn never() -> std::future::Pending<()> {
    std::future::pending()
}

/// Resolves once `path` exists and is not empty.
async fn file_written(path: PathBuf) {
    loop {
        if std::fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn read_pid(path: &Path) -> u32 {
    std::fs::read_to_string(path)
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

/// A script that starts a grandchild that would outlive its parent, writes
/// the grandchild's pid to `pid.txt`, then waits for a minute.
///
/// The Windows script calls .NET directly, not cmdlets: loading a cmdlet's
/// module can take tens of seconds on a CI runner, which would make the
/// timing assertions test PowerShell rather than the sandbox. The grandchild
/// inherits stdout, as a real background process would.
fn orphaning_script() -> &'static str {
    if cfg!(windows) {
        "$i = [Diagnostics.ProcessStartInfo]::new('ping', '-n 60 127.0.0.1'); \
         $i.UseShellExecute = $false; $p = [Diagnostics.Process]::Start($i); \
         [IO.File]::WriteAllText('pid.txt', [string]$p.Id); \
         [Threading.Thread]::Sleep(60000)"
    } else {
        "sleep 60 & echo $! > pid.txt; wait"
    }
}

#[cfg(target_os = "linux")]
fn alive(pid: u32) -> bool {
    // A zombie has exited; it only waits for its new parent to reap it.
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat
            .rsplit_once(") ")
            .is_some_and(|(_, rest)| !rest.starts_with('Z')),
        Err(_) => false,
    }
}

#[cfg(windows)]
fn alive(pid: u32) -> bool {
    let out = std::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\""))
}

/// Whether `pid` is gone within a few seconds.
#[cfg(any(target_os = "linux", windows))]
async fn gone(pid: u32) -> bool {
    for _ in 0..50 {
        if !alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

/// Keeps the tree-kill tests from passing because `alive` always says no.
#[cfg(any(target_os = "linux", windows))]
#[test]
fn alive_sees_a_live_process() {
    assert!(alive(std::process::id()));
}

/// Time for the shell to start and write the grandchild's pid.
fn startup() -> Duration {
    if cfg!(windows) {
        Duration::from_secs(10)
    } else {
        Duration::from_secs(2)
    }
}

#[tokio::test]
async fn reports_exit_code_stdout_and_stderr() {
    let dir = TempDir::new("exit");
    let script = if cfg!(windows) {
        "[Console]::Out.Write('out'); [Console]::Error.Write('err'); exit 3"
    } else {
        "printf out; printf err >&2; exit 3"
    };
    let out = sandbox(&dir, Duration::from_secs(30))
        .run(&shell(script), never())
        .await
        .unwrap();
    assert_eq!(out.exit_code, Some(3));
    assert_eq!(out.stdout, b"out");
    assert_eq!(out.stderr, b"err");
    assert!(!out.truncated && !out.timed_out && !out.cancelled);
}

#[tokio::test]
async fn a_missing_program_is_an_error() {
    let dir = TempDir::new("missing");
    let err = sandbox(&dir, Duration::from_secs(30))
        .run(&program("nerva-no-such-program", &[]), never())
        .await
        .unwrap_err();
    assert!(matches!(err, SandboxError::Io { .. }), "{err}");
}

#[tokio::test]
async fn output_past_the_cap_is_dropped() {
    let dir = TempDir::new("cap");
    let script = if cfg!(windows) {
        "[Console]::Out.Write('x' * 200000)"
    } else {
        "head -c 200000 /dev/zero"
    };
    let out = sandbox(&dir, Duration::from_secs(30))
        .run(&shell(script), never())
        .await
        .unwrap();
    assert_eq!(out.exit_code, Some(0));
    assert_eq!(out.stdout.len(), Limits::default().max_output_bytes);
    assert!(out.truncated);
}

#[tokio::test]
async fn runs_in_a_directory_inside_the_root() {
    let dir = TempDir::new("cwd");
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    std::fs::write(dir.path().join("sub").join("marker.txt"), "x").unwrap();
    // `cmd`, not a PowerShell cmdlet: see `orphaning_script`.
    let mut cmd = if cfg!(windows) {
        program("cmd", &["/C", "dir", "/B"])
    } else {
        shell("ls")
    };
    cmd.cwd = Some("sub".into());
    let out = sandbox(&dir, Duration::from_secs(30))
        .run(&cmd, never())
        .await
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "marker.txt");
}

#[tokio::test]
async fn refuses_a_directory_outside_the_root() {
    let dir = TempDir::new("escape");
    std::fs::create_dir(dir.path().join("root")).unwrap();
    let sandbox = Sandbox::new(dir.path().join("root"), Limits::default()).unwrap();
    let mut cmd = shell("echo hi");
    cmd.cwd = Some("..".into());
    let err = sandbox.run(&cmd, never()).await.unwrap_err();
    assert!(matches!(err, SandboxError::OutsideRoot(_)), "{err}");
}

#[cfg(unix)]
#[tokio::test]
async fn refuses_a_symlink_out_of_the_root() {
    let dir = TempDir::new("symlink");
    std::fs::create_dir(dir.path().join("root")).unwrap();
    std::fs::create_dir(dir.path().join("outside")).unwrap();
    std::os::unix::fs::symlink(dir.path().join("outside"), dir.path().join("root/link")).unwrap();
    let sandbox = Sandbox::new(dir.path().join("root"), Limits::default()).unwrap();
    assert!(matches!(
        sandbox.resolve(Path::new("link")),
        Err(SandboxError::OutsideRoot(_))
    ));
}

/// A program that copies stdin to stdout.
fn copy_stdin() -> CommandSpec {
    if cfg!(windows) {
        program("sort", &[])
    } else {
        program("cat", &[])
    }
}

#[tokio::test]
async fn no_stdin_is_end_of_file_at_once() {
    let dir = TempDir::new("nostdin");
    let start = Instant::now();
    let out = sandbox(&dir, Duration::from_secs(30))
        .run(&copy_stdin(), never())
        .await
        .unwrap();
    assert_eq!(out.exit_code, Some(0));
    assert!(out.stdout.is_empty());
    assert!(start.elapsed() < Duration::from_secs(10));
}

#[tokio::test]
async fn stdin_is_written_then_closed() {
    let dir = TempDir::new("stdin");
    let mut cmd = copy_stdin();
    cmd.stdin = Some(b"hi\n".to_vec());
    let out = sandbox(&dir, Duration::from_secs(30))
        .run(&cmd, never())
        .await
        .unwrap();
    assert_eq!(out.exit_code, Some(0));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hi");
}

#[tokio::test]
async fn the_environment_is_cleared() {
    // Cargo sets this in the test process; it must not reach the command.
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some());
    let dir = TempDir::new("env");
    let mut cmd = if cfg!(windows) {
        program("cmd", &["/C", "set"])
    } else {
        program("env", &[])
    };
    cmd.env = vec![("NERVA_TEST_VAR".into(), "hello".into())];
    let out = sandbox(&dir, Duration::from_secs(30))
        .run(&cmd, never())
        .await
        .unwrap();
    let env = String::from_utf8_lossy(&out.stdout);
    assert!(env.contains("NERVA_TEST_VAR=hello"), "{env}");
    assert!(!env.contains("CARGO_MANIFEST_DIR="), "{env}");
    assert!(env.to_uppercase().contains("PATH="), "{env}");
}

#[cfg(any(target_os = "linux", windows))]
#[tokio::test]
async fn timeout_kills_the_whole_tree() {
    let dir = TempDir::new("timeout");
    let timeout = startup();
    let start = Instant::now();
    let out = sandbox(&dir, timeout)
        .run(&shell(orphaning_script()), never())
        .await
        .unwrap();
    assert!(out.timed_out && !out.cancelled);
    assert_eq!(out.exit_code, None);
    assert!(start.elapsed() < timeout + Duration::from_secs(5));
    let pid = read_pid(&dir.path().join("pid.txt"));
    assert!(gone(pid).await, "grandchild {pid} outlived the timeout");
}

#[cfg(any(target_os = "linux", windows))]
#[tokio::test]
async fn cancel_kills_the_whole_tree() {
    let dir = TempDir::new("cancel");
    let pid_file = dir.path().join("pid.txt");
    let start = Instant::now();
    let out = sandbox(&dir, Duration::from_secs(60))
        .run(&shell(orphaning_script()), file_written(pid_file.clone()))
        .await
        .unwrap();
    assert!(out.cancelled && !out.timed_out);
    assert_eq!(out.exit_code, None);
    assert!(start.elapsed() < startup() + Duration::from_secs(5));
    let pid = read_pid(&pid_file);
    assert!(gone(pid).await, "grandchild {pid} outlived the cancel");
}

#[cfg(any(target_os = "linux", windows))]
#[tokio::test]
async fn dropping_the_run_kills_the_whole_tree() {
    let dir = TempDir::new("drop");
    let pid_file = dir.path().join("pid.txt");
    let sandbox = sandbox(&dir, Duration::from_secs(60));
    let cmd = shell(orphaning_script());
    tokio::select! {
        out = sandbox.run(&cmd, never()) => panic!("the command finished: {out:?}"),
        () = file_written(pid_file.clone()) => {}
    }
    let pid = read_pid(&pid_file);
    assert!(gone(pid).await, "grandchild {pid} outlived the dropped run");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_cancelled_command_gets_to_clean_up() {
    let dir = TempDir::new("trap");
    let cmd =
        shell("trap 'echo cleaned > marker.txt; exit 0' TERM; echo 1 > ready.txt; sleep 60 & wait");
    let out = sandbox(&dir, Duration::from_secs(60))
        .run(&cmd, file_written(dir.path().join("ready.txt")))
        .await
        .unwrap();
    assert!(out.cancelled);
    let marker = std::fs::read_to_string(dir.path().join("marker.txt")).unwrap();
    assert_eq!(marker.trim(), "cleaned");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn an_escaped_process_holding_the_pipes_does_not_keep_run_open() {
    let dir = TempDir::new("escaped");
    // `setsid` puts the background process in a session of its own, out of
    // reach of the group kill, still holding stdout.
    let cmd = shell("setsid sh -c 'echo $$ > escaped.txt; exec sleep 60' & sleep 0.5");
    let start = Instant::now();
    let out = sandbox(&dir, Duration::from_secs(60))
        .run(&cmd, never())
        .await
        .unwrap();
    let elapsed = start.elapsed();
    let escaped = read_pid(&dir.path().join("escaped.txt"));
    let _ = std::process::Command::new("kill")
        .args(["-9", &escaped.to_string()])
        .status();
    assert_eq!(out.exit_code, Some(0));
    assert!(out.truncated);
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
}

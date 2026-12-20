//! The official tools against a real directory and the platform shell.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use harness_core::sandbox::{Limits, Sandbox};
use harness_core::tool::{Tool, ToolContext, ToolOutput};
use harness_plugin::{ReadFile, RunCommand, official_tools};
use serde_json::{Value, json};
use tokio::sync::watch;

/// A fresh directory under the system temp directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "harness-plugin-test-{}-{}",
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

/// A context in `dir` that is never cancelled: its sender is dropped.
fn context(dir: &TempDir, timeout: Duration) -> ToolContext {
    let limits = Limits {
        timeout,
        ..Limits::default()
    };
    ToolContext {
        sandbox: Sandbox::new(dir.path().to_path_buf(), limits).unwrap(),
        cancel: watch::channel(false).1,
    }
}

async fn call(tool: &dyn Tool, args: Value, cx: &ToolContext) -> ToolOutput {
    tool.call(args, cx).await
}

#[test]
fn official_tools_have_valid_specs() {
    let tools = official_tools();
    let names: Vec<String> = tools.iter().map(|t| t.spec().name).collect();
    assert_eq!(names, ["read_file", "run_command"]);
    for t in &tools {
        let schema: Value = serde_json::from_str(&t.spec().parameters).unwrap();
        assert_eq!(schema["type"], "object");
    }
    assert!(!ReadFile.needs_approval());
    assert!(RunCommand.needs_approval());
}

#[tokio::test]
async fn read_file_reads_numbered_lines() {
    let dir = TempDir::new();
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/a.txt"), "one\ntwo\nthree\n").unwrap();
    let cx = context(&dir, Duration::from_secs(10));

    let out = call(&ReadFile, json!({ "path": "src/a.txt" }), &cx).await;
    assert_eq!(out, ToolOutput::ok("1\tone\n2\ttwo\n3\tthree"));
    let out = call(
        &ReadFile,
        json!({ "path": "src/a.txt", "offset": 2, "limit": 1 }),
        &cx,
    )
    .await;
    assert_eq!(
        out,
        ToolOutput::ok("2\ttwo\n[1 more lines; read on with offset 3]")
    );
}

#[tokio::test]
async fn read_file_refuses_what_it_cannot_read() {
    let dir = TempDir::new();
    std::fs::write(dir.path().join("bin"), [0xff, 0xfe, 0x00]).unwrap();
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    let cx = context(&dir, Duration::from_secs(10));
    for (args, needle) in [
        (json!({ "path": "../outside.txt" }), "cannot read"),
        (json!({ "path": "missing.txt" }), "cannot read"),
        (json!({ "path": "bin" }), "not UTF-8"),
        (json!({ "path": "sub" }), "is a directory"),
        (json!({ "path": 3 }), "`path` must be a string"),
        (json!({ "path": "bin", "limit": "x" }), "`limit`"),
    ] {
        let out = call(&ReadFile, args.clone(), &cx).await;
        assert!(out.is_error, "{args}: {out:?}");
        assert!(out.content.contains(needle), "{args}: {out:?}");
    }
}

#[tokio::test]
async fn run_command_reports_output_and_exit_code() {
    let dir = TempDir::new();
    std::fs::write(dir.path().join("marker.txt"), "x").unwrap();
    // Generous: on a busy Windows runner, starting PowerShell alone has taken
    // close to 30 s while the other tests start it too.
    let cx = context(&dir, Duration::from_secs(120));

    // Runs in the root, so it sees the file there.
    let list = if cfg!(windows) {
        "Get-ChildItem -Name"
    } else {
        "ls"
    };
    let out = call(&RunCommand, json!({ "command": list }), &cx).await;
    assert!(!out.is_error, "{out:?}");
    assert!(out.content.starts_with("exit code: 0"), "{out:?}");
    assert!(out.content.contains("marker.txt"), "{out:?}");

    let fail = if cfg!(windows) {
        "[Console]::Error.WriteLine('bad'); exit 3"
    } else {
        "echo bad >&2; exit 3"
    };
    let out = call(&RunCommand, json!({ "command": fail }), &cx).await;
    assert!(out.is_error);
    assert!(out.content.starts_with("exit code: 3"), "{}", out.content);
    assert!(out.content.contains("stderr:\nbad"), "{}", out.content);
}

#[tokio::test]
async fn run_command_reports_a_timeout() {
    let dir = TempDir::new();
    let cx = context(&dir, Duration::from_secs(1));
    let sleep = if cfg!(windows) {
        "Start-Sleep -Seconds 30"
    } else {
        "sleep 30"
    };
    let out = call(&RunCommand, json!({ "command": sleep }), &cx).await;
    assert!(out.is_error);
    assert!(
        out.content.contains("[timed out after 1 s"),
        "{}",
        out.content
    );
}

#[tokio::test]
async fn run_command_stops_when_cancelled() {
    let dir = TempDir::new();
    let (tx, rx) = watch::channel(false);
    let cx = ToolContext {
        cancel: rx,
        ..context(&dir, Duration::from_secs(60))
    };
    let sleep = if cfg!(windows) {
        "Start-Sleep -Seconds 30"
    } else {
        "sleep 30"
    };
    let canceller = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(500)).await;
        tx.send(true).unwrap();
        // Keep the sender until the command has stopped.
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    let started = std::time::Instant::now();
    let out = call(&RunCommand, json!({ "command": sleep }), &cx).await;
    canceller.abort();
    assert!(out.is_error);
    assert!(
        out.content.contains("[cancelled by the user]"),
        "{}",
        out.content
    );
    assert!(started.elapsed() < Duration::from_secs(20));
}

//! `run_command`: a shell command in the sandbox.

use harness_core::provider::ToolSpec;
use harness_core::sandbox::{CommandSpec, Output};
use harness_core::tool::{Tool, ToolContext, ToolFuture, ToolOutput};
use serde_json::{Value, json};

/// The shell, as named to the model, which writes commands in its syntax.
const SHELL: &str = if cfg!(windows) { "PowerShell" } else { "sh" };

/// Runs a command line with the platform shell (`sh -c` on Unix, PowerShell
/// on Windows) in the sandbox, and returns its exit code, stdout and stderr.
/// It can change anything the user can, so every call needs approval.
#[derive(Debug, Clone, Copy, Default)]
pub struct RunCommand;

impl Tool for RunCommand {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "run_command".into(),
            description: format!(
                "Run a command line with {SHELL} in the workspace root and return its \
                 exit code, stdout and stderr. Write the command in {SHELL} syntax. \
                 It has no stdin, and it is killed after a timeout."
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": format!("The {SHELL} command line.")
                    }
                },
                "required": ["command"]
            })
            .to_string(),
        }
    }

    fn needs_approval(&self) -> bool {
        true
    }

    fn call<'a>(&'a self, args: Value, cx: &'a ToolContext) -> ToolFuture<'a> {
        Box::pin(async move {
            let Some(command) = args["command"].as_str() else {
                return ToolOutput::error("`command` must be a string");
            };
            match cx.sandbox.run(&shell(command), cx.cancelled()).await {
                Ok(output) => report(&output, cx.sandbox.limits().timeout.as_secs()),
                Err(e) => ToolOutput::error(format!("could not run the command: {e}")),
            }
        })
    }
}

/// `command` as the platform shell runs it.
fn shell(command: &str) -> CommandSpec {
    let (program, args) = if cfg!(windows) {
        // PowerShell writes to a pipe in the console's code page unless told
        // otherwise; UTF-8 keeps non-ASCII output intact.
        let script = format!("[Console]::OutputEncoding = [Text.Encoding]::UTF8; {command}");
        (
            "powershell",
            vec![
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-Command".into(),
                script,
            ],
        )
    } else {
        ("sh", vec!["-c".into(), command.into()])
    };
    CommandSpec {
        program: program.into(),
        args,
        ..CommandSpec::default()
    }
}

/// What the model reads about a finished command.
fn report(output: &Output, timeout_secs: u64) -> ToolOutput {
    let mut text = match output.exit_code {
        Some(code) => format!("exit code: {code}"),
        None => "exit code: none (killed)".to_owned(),
    };
    if output.timed_out {
        text.push_str(&format!(
            "\n[timed out after {timeout_secs} s and was killed]"
        ));
    }
    if output.cancelled {
        text.push_str("\n[cancelled by the user]");
    }
    if output.truncated {
        text.push_str("\n[output was cut]");
    }
    for (name, bytes) in [("stdout", &output.stdout), ("stderr", &output.stderr)] {
        if !bytes.is_empty() {
            text.push_str(&format!(
                "\n{name}:\n{}",
                String::from_utf8_lossy(bytes).trim_end()
            ));
        }
    }
    let failed = output.exit_code != Some(0) || output.timed_out || output.cancelled;
    ToolOutput {
        content: text,
        is_error: failed,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn output(exit_code: Option<i32>, stdout: &str, stderr: &str) -> Output {
        Output {
            exit_code,
            stdout: stdout.into(),
            stderr: stderr.into(),
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration: Duration::ZERO,
        }
    }

    #[test]
    fn reports_exit_code_and_streams() {
        assert_eq!(
            report(&output(Some(0), "hi\n", ""), 60),
            ToolOutput::ok("exit code: 0\nstdout:\nhi")
        );
        assert_eq!(
            report(&output(Some(2), "", "bad\n"), 60),
            ToolOutput::error("exit code: 2\nstderr:\nbad")
        );
        let mut killed = output(None, "", "");
        killed.timed_out = true;
        killed.truncated = true;
        assert_eq!(
            report(&killed, 5),
            ToolOutput::error(
                "exit code: none (killed)\n[timed out after 5 s and was killed]\n[output was cut]"
            )
        );
    }
}

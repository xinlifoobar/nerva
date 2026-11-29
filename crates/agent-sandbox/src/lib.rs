//! Sandboxed execution runtime for Nerva agent tools.
//!
//! This crate will own command execution, process lifecycle, filesystem
//! isolation, timeouts and resource limits. See `docs/architecture.md`.
//! Nothing is implemented yet.

/// Truncates captured command output to at most `max` bytes, appending a marker
/// when anything was cut, so tool results stay within the context budget.
pub fn truncate_output(output: &str, max: usize) -> String {
    if output.len() < max {
        return output.to_string();
    }
    let mut cut = output[..max + 1].to_string();
    cut.push_str("\n[output truncated]");
    cut
}

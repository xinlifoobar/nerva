//! `read_file`: a text file inside the sandbox root, as numbered lines.

use std::path::Path;

use harness_core::provider::ToolSpec;
use harness_core::tool::{Tool, ToolContext, ToolFuture, ToolOutput};
use serde_json::{Value, json};

/// Lines returned when the call gives no `limit`.
const DEFAULT_LIMIT: usize = 2000;

/// Reads a UTF-8 text file inside the sandbox root and returns its lines
/// numbered from 1, as `N\tline`. Optional `offset` (first line, from 1)
/// and `limit` (most lines) read part of a long file. It changes nothing,
/// so it needs no approval.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadFile;

impl Tool for ReadFile {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read_file".into(),
            description: "Read a UTF-8 text file in the workspace. Returns its lines \
                          numbered from 1, as `N<TAB>line`. Use `offset` and `limit` \
                          to read part of a long file."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The file, relative to the workspace root."
                    },
                    "offset": {
                        "type": "integer",
                        "description": "The first line to read, from 1. Default 1."
                    },
                    "limit": {
                        "type": "integer",
                        "description": format!("The most lines to read. Default {DEFAULT_LIMIT}.")
                    }
                },
                "required": ["path"]
            })
            .to_string(),
        }
    }

    fn needs_approval(&self) -> bool {
        false
    }

    fn call<'a>(&'a self, args: Value, cx: &'a ToolContext) -> ToolFuture<'a> {
        Box::pin(async move {
            match read(&args, cx).await {
                Ok(text) => ToolOutput::ok(text),
                Err(why) => ToolOutput::error(why),
            }
        })
    }
}

async fn read(args: &Value, cx: &ToolContext) -> Result<String, String> {
    let path = args["path"].as_str().ok_or("`path` must be a string")?;
    let offset = count_arg(args, "offset", 1)?.max(1);
    let limit = count_arg(args, "limit", DEFAULT_LIMIT)?;
    let resolved = cx
        .sandbox
        .resolve(Path::new(path))
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    if resolved.is_dir() {
        return Err(format!("{path} is a directory, not a file"));
    }
    let bytes = tokio::fs::read(&resolved)
        .await
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    let text = String::from_utf8(bytes).map_err(|_| format!("{path} is not UTF-8 text"))?;
    Ok(numbered(&text, offset, limit))
}

/// The integer argument `name`, or `default` if it is absent.
fn count_arg(args: &Value, name: &str, default: usize) -> Result<usize, String> {
    match &args[name] {
        Value::Null => Ok(default),
        v => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("`{name}` must be a non-negative integer")),
    }
}

/// Lines `offset..offset + limit` of `text` (from 1), numbered, with a note
/// when lines are left out after them.
fn numbered(text: &str, offset: usize, limit: usize) -> String {
    let total = text.lines().count();
    if total == 0 {
        return "(empty file)".into();
    }
    if offset > total {
        return format!("(the file has {total} lines; offset {offset} is past its end)");
    }
    let mut out: Vec<String> = text
        .lines()
        .enumerate()
        .skip(offset - 1)
        .take(limit)
        .map(|(i, line)| format!("{}\t{line}", i + 1))
        .collect();
    let last = offset - 1 + out.len();
    if last < total {
        out.push(format!(
            "[{} more lines; read on with offset {}]",
            total - last,
            last + 1
        ));
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_lines_from_the_offset() {
        let text = "a\nb\nc\nd\n";
        assert_eq!(numbered(text, 1, 10), "1\ta\n2\tb\n3\tc\n4\td");
        assert_eq!(
            numbered(text, 2, 2),
            "2\tb\n3\tc\n[1 more lines; read on with offset 4]"
        );
        assert_eq!(
            numbered(text, 9, 2),
            "(the file has 4 lines; offset 9 is past its end)"
        );
        assert_eq!(numbered("", 1, 2), "(empty file)");
        assert_eq!(numbered("x\r\ny", 1, 5), "1\tx\n2\ty");
    }

    #[test]
    fn count_args() {
        let args = json!({ "offset": 3, "limit": -1 });
        assert_eq!(count_arg(&args, "offset", 1), Ok(3));
        assert_eq!(count_arg(&args, "missing", 7), Ok(7));
        assert!(count_arg(&args, "limit", 1).is_err());
    }
}

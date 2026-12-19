//! What a line typed at the prompt means.

use harness_core::session::Approval;

/// Help for the chat commands.
pub const HELP: &str = "\
commands:
  /help           show this help
  /clear          forget the current session's turns
  /new            start a new session and switch to it
  /sessions       list sessions (* marks the current one)
  /switch ID      switch to session ID
  /quit, /exit    leave (Ctrl-D also works)

Anything else is sent to the model. It can read files in the work directory,
and run commands there once you allow each one: y (this once), n (no), or
a (this tool, for the rest of the session). Ctrl-C stops the current turn;
at the prompt it leaves.";

/// One line of input.
#[derive(Debug, PartialEq, Eq)]
pub enum Input<'a> {
    /// Blank: nothing to do.
    Empty,
    /// Text for the model.
    Message(&'a str),
    /// A command.
    Command(Command<'a>),
}

/// A chat command, written with a leading `/`.
#[derive(Debug, PartialEq, Eq)]
pub enum Command<'a> {
    /// `/help`
    Help,
    /// `/quit` or `/exit`
    Quit,
    /// `/clear`
    Clear,
    /// `/new`
    New,
    /// `/sessions`
    Sessions,
    /// `/switch ID`
    Switch(&'a str),
    /// Not a command, or used wrongly; the text says why.
    Invalid(String),
}

/// Parses a line, without its trailing newline.
pub fn parse_line(line: &str) -> Input<'_> {
    let line = line.trim();
    let Some(rest) = line.strip_prefix('/') else {
        return if line.is_empty() {
            Input::Empty
        } else {
            Input::Message(line)
        };
    };
    let mut words = rest.split_whitespace();
    let name = words.next().unwrap_or("");
    let args: Vec<&str> = words.collect();
    let no_args = |cmd| {
        if args.is_empty() {
            cmd
        } else {
            Command::Invalid(format!("/{name} takes no arguments"))
        }
    };
    Input::Command(match name {
        "help" => no_args(Command::Help),
        "quit" | "exit" => no_args(Command::Quit),
        "clear" => no_args(Command::Clear),
        "new" => no_args(Command::New),
        "sessions" => no_args(Command::Sessions),
        "switch" => match args[..] {
            [id] => Command::Switch(id),
            _ => Command::Invalid("usage: /switch ID".into()),
        },
        _ => Command::Invalid(format!("unknown command /{name}; try /help")),
    })
}

/// The answer to "may this call run?", or `None` if the line is not one.
pub fn parse_approval(line: &str) -> Option<Approval> {
    match line.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Some(Approval::Allow),
        "n" | "no" => Some(Approval::Deny),
        "a" | "always" => Some(Approval::AllowForSession),
        _ => None,
    }
}

/// The first `max_lines` lines of a tool result, and how many were left
/// out.
pub fn preview(content: &str, max_lines: usize) -> (Vec<&str>, usize) {
    let lines: Vec<&str> = content.lines().collect();
    let shown = lines.len().min(max_lines);
    (lines[..shown].to_vec(), lines.len() - shown)
}

/// Trims a reply that arrives in pieces, as `str::trim` would trim it
/// whole: whitespace before the first text is dropped, and whitespace is
/// held back until more text follows it, so trailing whitespace is never
/// printed.
#[derive(Debug, Default)]
pub struct TrimStream {
    started: bool,
    pending: String,
}

impl TrimStream {
    /// Adds a piece; returns what can be printed now, if anything.
    pub fn push(&mut self, piece: &str) -> Option<String> {
        let piece = if self.started {
            piece
        } else {
            piece.trim_start()
        };
        let text = piece.trim_end();
        if text.is_empty() {
            if self.started {
                self.pending.push_str(piece);
            }
            return None;
        }
        self.started = true;
        let mut out = std::mem::take(&mut self.pending);
        out.push_str(text);
        self.pending.push_str(&piece[text.len()..]);
        Some(out)
    }

    /// Whether any text has been returned yet.
    pub fn started(&self) -> bool {
        self.started
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trim_all(pieces: &[&str]) -> String {
        let mut t = TrimStream::default();
        pieces.iter().filter_map(|p| t.push(p)).collect()
    }

    #[test]
    fn trim_stream_matches_trim() {
        let cases: [&[&str]; 6] = [
            &["Hello", ", ", "world", "!"],
            &["\n\n", "  Hi", " there", "\n"],
            &["a", " ", " ", "b", "\n\n"],
            &["  ", "\n"],
            &[],
            &["x y \t", "z"],
        ];
        for pieces in cases {
            assert_eq!(trim_all(pieces), pieces.concat().trim(), "{pieces:?}");
        }
        let mut t = TrimStream::default();
        assert_eq!(t.push("  "), None);
        assert!(!t.started());
        assert_eq!(t.push(" a "), Some("a".into()));
        assert!(t.started());
    }

    #[test]
    fn approvals() {
        assert_eq!(parse_approval("y\n"), Some(Approval::Allow));
        assert_eq!(parse_approval(" YES "), Some(Approval::Allow));
        assert_eq!(parse_approval("n"), Some(Approval::Deny));
        assert_eq!(parse_approval("a"), Some(Approval::AllowForSession));
        assert_eq!(parse_approval("always"), Some(Approval::AllowForSession));
        for bad in ["", "maybe", "ya"] {
            assert_eq!(parse_approval(bad), None, "{bad}");
        }
    }

    #[test]
    fn previews() {
        assert_eq!(preview("a\nb\nc", 5), (vec!["a", "b", "c"], 0));
        assert_eq!(preview("a\nb\nc", 2), (vec!["a", "b"], 1));
        assert_eq!(preview("", 2), (vec![], 0));
    }

    #[test]
    fn messages_and_blank_lines() {
        assert_eq!(parse_line(""), Input::Empty);
        assert_eq!(parse_line("   \t"), Input::Empty);
        assert_eq!(
            parse_line("  hello there \n"),
            Input::Message("hello there")
        );
        // A slash later in the line is just text.
        assert_eq!(parse_line("a/b"), Input::Message("a/b"));
    }

    #[test]
    fn commands() {
        let cmd = |s| match parse_line(s) {
            Input::Command(c) => c,
            other => panic!("{s}: {other:?}"),
        };
        assert_eq!(cmd("/help"), Command::Help);
        assert_eq!(cmd("/quit"), Command::Quit);
        assert_eq!(cmd(" /exit "), Command::Quit);
        assert_eq!(cmd("/clear"), Command::Clear);
        assert_eq!(cmd("/new"), Command::New);
        assert_eq!(cmd("/sessions"), Command::Sessions);
        assert_eq!(cmd("/switch abc"), Command::Switch("abc"));
        for bad in ["/", "/nope", "/switch", "/switch a b", "/quit now"] {
            assert!(matches!(cmd(bad), Command::Invalid(_)), "{bad}");
        }
    }
}

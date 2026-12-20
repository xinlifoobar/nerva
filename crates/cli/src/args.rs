//! Command-line flags.

use std::path::PathBuf;

use harness_core::provider::SamplingParams;
use harness_core::session::SessionConfig;

/// The usage text for `--help` and flag errors.
pub const USAGE: &str = "\
usage: nerva --model NAME [options]

Chat with a model served by a running nerva-server. The model can read
files and, with your approval for each command, run commands in the work
directory.

options:
  --model NAME      the model name the server was started with (its --name)
  --server URL      the server's base URL (default http://127.0.0.1:8080)
  --system TEXT     system prompt for every session
  --max-tokens N    most tokens per reply (default 1024)
  --temperature F   sampling temperature, 0 for greedy (default {temperature})
  --workdir DIR     the directory the model's tools work in (default: the
                    current directory)
  -h, --help        show this help
  -V, --version     show the version

Type /help in the chat for its commands.";

/// What the user asked for on the command line.
#[derive(Debug, PartialEq)]
pub enum Cli {
    /// Print [`USAGE`].
    Help,
    /// Print the version.
    Version,
    /// Start chatting.
    Chat(Args),
}

/// Flags for a chat.
#[derive(Debug, PartialEq)]
pub struct Args {
    /// The server's base URL.
    pub server: String,
    /// The model name to send.
    pub model: String,
    /// The config each new session starts with.
    pub config: SessionConfig,
    /// Where tools read files and run commands.
    pub workdir: PathBuf,
}

/// The usage text with defaults filled in.
pub fn usage() -> String {
    USAGE.replace(
        "{temperature}",
        &SamplingParams::default().temperature.to_string(),
    )
}

/// Parses the flags after the program name.
pub fn parse(args: &[String]) -> Result<Cli, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(Cli::Help);
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        return Ok(Cli::Version);
    }
    let mut server = "http://127.0.0.1:8080".to_owned();
    let mut model = None;
    let mut config = SessionConfig::default();
    let mut workdir = PathBuf::from(".");
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let bad = || format!("invalid value for {flag}: {value}");
        match flag.as_str() {
            "--server" => server = value.clone(),
            "--model" => model = Some(value.clone()),
            "--system" => config.system = Some(value.clone()),
            "--workdir" => workdir = PathBuf::from(value),
            "--max-tokens" => match value.parse() {
                Ok(n) if n > 0 => config.max_tokens = n,
                _ => return Err(bad()),
            },
            "--temperature" => match value.parse::<f32>() {
                Ok(t) if t.is_finite() && t >= 0.0 => config.sampling.temperature = t,
                _ => return Err(bad()),
            },
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    let model = model.ok_or("--model is required: the name nerva-server serves")?;
    Ok(Cli::Chat(Args {
        server,
        model,
        config,
        workdir,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_strs(s: &[&str]) -> Result<Cli, String> {
        parse(&s.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn defaults() {
        let Cli::Chat(a) = parse_strs(&["--model", "qwen"]).unwrap() else {
            panic!("expected a chat");
        };
        assert_eq!(a.server, "http://127.0.0.1:8080");
        assert_eq!(a.model, "qwen");
        assert_eq!(a.config, SessionConfig::default());
        assert_eq!(a.workdir, PathBuf::from("."));
    }

    #[test]
    fn options() {
        let Cli::Chat(a) = parse_strs(&[
            "--server",
            "http://h:1",
            "--model",
            "m",
            "--system",
            "Be brief.",
            "--max-tokens",
            "64",
            "--temperature",
            "0",
            "--workdir",
            "/tmp/w",
        ])
        .unwrap() else {
            panic!("expected a chat");
        };
        assert_eq!(a.server, "http://h:1");
        assert_eq!(a.config.system.as_deref(), Some("Be brief."));
        assert_eq!(a.config.max_tokens, 64);
        assert_eq!(a.config.sampling.temperature, 0.0);
        assert_eq!(a.workdir, PathBuf::from("/tmp/w"));
    }

    #[test]
    fn help_and_version() {
        assert_eq!(parse_strs(&["--model", "m", "-h"]), Ok(Cli::Help));
        assert_eq!(parse_strs(&["--version"]), Ok(Cli::Version));
        assert!(usage().contains("default"));
        assert!(!usage().contains("{temperature}"));
    }

    #[test]
    fn errors() {
        for bad in [
            &[][..],
            &["--model"],
            &["--model", "m", "--max-tokens", "0"],
            &["--model", "m", "--max-tokens", "x"],
            &["--model", "m", "--temperature", "-1"],
            &["--model", "m", "--temperature", "nan"],
            &["--model", "m", "--top-k", "5"],
        ] {
            assert!(parse_strs(bad).is_err(), "{bad:?}");
        }
    }
}

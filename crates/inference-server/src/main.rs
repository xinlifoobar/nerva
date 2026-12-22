//! `nerva-server`: serve a GGUF model over the Messages API and the IR endpoint.

use std::error::Error;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use inference::gguf::GgufFile;
use inference::{ChatTemplate, Tokenizer};
use inference_server::{AppState, Generator, router};

const USAGE: &str = "\
usage: nerva-server <model.gguf> [options]

options:
  --tokenizer FILE      the model's tokenizer.json (default: tokenizer.json
                        next to the model file)
  --chat-template FILE  Jinja chat template (default: the one in the model
                        file's metadata)
  --name NAME           model name clients send as `model` (default: GGUF
                        file stem)
  --ctx N               context length in tokens, prompt included (default 4096)
  --addr ADDR           address to listen on (default 127.0.0.1:8080)
  --threads N           compute threads (default: half the logical CPUs)

Serves POST /v1/messages (Messages API), POST /v1/chat/completions (Chat
Completions API) and POST /nerva/v1/generate (the IR as JSON, used by
harness-core), whole or streamed as server-sent events with `stream: true`.";

#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    tokenizer: PathBuf,
    chat_template: Option<PathBuf>,
    name: String,
    ctx: usize,
    addr: SocketAddr,
    threads: Option<usize>,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let [model, rest @ ..] = args else {
        return Err("expected <model.gguf>".into());
    };
    let mut a = Args {
        model: model.clone(),
        // `parent` of a bare file name is "", so this is `tokenizer.json`
        // in the current directory then.
        tokenizer: Path::new(model)
            .parent()
            .unwrap_or(Path::new(""))
            .join("tokenizer.json"),
        chat_template: None,
        name: Path::new(model)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| model.clone()),
        ctx: 4096,
        addr: SocketAddr::from(([127, 0, 0, 1], 8080)),
        threads: None,
    };
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let bad = || format!("invalid value for {flag}: {value}");
        match flag.as_str() {
            "--tokenizer" => a.tokenizer = value.into(),
            "--chat-template" => a.chat_template = Some(value.into()),
            "--name" => a.name = value.clone(),
            "--ctx" => a.ctx = value.parse().map_err(|_| bad())?,
            "--addr" => a.addr = value.parse().map_err(|_| bad())?,
            "--threads" => match value.parse() {
                Ok(n) if n > 0 => a.threads = Some(n),
                _ => return Err(bad()),
            },
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if a.ctx == 0 {
        return Err("--ctx must be at least 1".into());
    }
    Ok(a)
}

/// Half the logical CPUs. Decode is limited by memory bandwidth, which a few
/// cores saturate; beyond that, each extra thread adds synchronisation cost,
/// and on hybrid CPUs the slower efficiency cores hold up every parallel
/// step. See `generate`, which uses the same default.
fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))
}

async fn run(a: Args) -> Result<(), Box<dyn Error>> {
    // Model compute runs on rayon's global pool, separate from tokio's
    // threads that handle HTTP.
    rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads.unwrap_or_else(default_threads))
        .build_global()?;
    let gguf = GgufFile::open(&a.model)?;
    let tokenizer = Tokenizer::from_file(&a.tokenizer)
        .map_err(|e| format!("loading {}: {e}", a.tokenizer.display()))?;
    let tokenizer = Arc::new(tokenizer);
    let source = match &a.chat_template {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .map_err(|e| format!("reading {}: {e}", path.display()))?,
        ),
        None => None,
    };
    let template = ChatTemplate::from_source(&gguf, &tokenizer, source.as_deref())?;
    let model = inference::load(&gguf)?;
    let state = Arc::new(AppState {
        model_name: a.name,
        generator: Generator::new(model, tokenizer, template, a.ctx),
    });
    let listener = tokio::net::TcpListener::bind(a.addr).await?;
    let addr = listener.local_addr()?;
    eprintln!(
        "serving `{}` on http://{addr}/v1/messages, http://{addr}/v1/chat/completions and http://{addr}{}",
        state.model_name,
        inference_server::ir::PATH,
    );
    axum::serve(listener, router(state)).await?;
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let args = match parse_args(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(args).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_defaults_and_options() {
        let a = parse_args(&args(&["dir/Qwen3-0.6B.gguf"])).unwrap();
        assert_eq!(a.name, "Qwen3-0.6B");
        assert_eq!(a.tokenizer, Path::new("dir/tokenizer.json"));
        assert_eq!(a.chat_template, None);
        let a = parse_args(&args(&["m.gguf"])).unwrap();
        assert_eq!(a.tokenizer, Path::new("tokenizer.json"));
        assert_eq!(
            (a.ctx, a.addr.to_string().as_str(), a.threads),
            (4096, "127.0.0.1:8080", None)
        );

        let a = parse_args(&args(&[
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--chat-template",
            "c.jinja",
            "--name",
            "qwen",
            "--ctx",
            "512",
            "--addr",
            "0.0.0.0:9000",
            "--threads",
            "3",
        ]))
        .unwrap();
        assert_eq!((a.name.as_str(), a.ctx), ("qwen", 512));
        assert_eq!(a.tokenizer, Path::new("t.json"));
        assert_eq!(a.chat_template.as_deref(), Some(Path::new("c.jinja")));
        assert_eq!(a.addr.to_string(), "0.0.0.0:9000");
        assert_eq!(a.threads, Some(3));
    }

    #[test]
    fn rejects_bad_arguments() {
        for bad in [
            &[][..],
            &["m.gguf", "--ctx"],
            &["m.gguf", "--ctx", "x"],
            &["m.gguf", "--ctx", "0"],
            &["m.gguf", "--addr", "nowhere"],
            &["m.gguf", "--bogus", "1"],
            &["m.gguf", "--chat-template"],
            &["m.gguf", "--threads", "0"],
            &["m.gguf", "--threads", "x"],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }
}

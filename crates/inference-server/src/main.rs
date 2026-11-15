//! `nerva-server`: serve a Qwen3 GGUF model over the Messages API.

use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use inference::gguf::GgufFile;
use inference::{Model, Tokenizer};
use inference_server::{AppState, ChatTemplate, Generator, router};

const USAGE: &str = "\
usage: nerva-server <model.gguf> <tokenizer.json> [options]

options:
  --name NAME   model name clients send as `model` (default: GGUF file stem)
  --ctx N       context length in tokens, prompt included (default 4096)
  --addr ADDR   address to listen on (default 127.0.0.1:8080)

Serves POST /v1/messages (Messages API, non-streaming, text only). Prompts
are written with the chat template in the GGUF file's metadata.";

#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    tokenizer: String,
    name: String,
    ctx: usize,
    addr: SocketAddr,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let [model, tokenizer, rest @ ..] = args else {
        return Err("expected <model.gguf> <tokenizer.json>".into());
    };
    let mut a = Args {
        model: model.clone(),
        tokenizer: tokenizer.clone(),
        name: Path::new(model)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| model.clone()),
        ctx: 4096,
        addr: SocketAddr::from(([127, 0, 0, 1], 8080)),
    };
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let bad = || format!("invalid value for {flag}: {value}");
        match flag.as_str() {
            "--name" => a.name = value.clone(),
            "--ctx" => a.ctx = value.parse().map_err(|_| bad())?,
            "--addr" => a.addr = value.parse().map_err(|_| bad())?,
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if a.ctx == 0 {
        return Err("--ctx must be at least 1".into());
    }
    Ok(a)
}

async fn run(a: Args) -> Result<(), Box<dyn Error>> {
    let gguf = GgufFile::open(&a.model)?;
    let tokenizer = Arc::new(Tokenizer::from_file(&a.tokenizer)?);
    let template = ChatTemplate::from_gguf(&gguf, &tokenizer)?;
    let model = Arc::new(Model::from_source(&gguf)?);
    let state = Arc::new(AppState {
        model_name: a.name,
        generator: Generator::new(model, tokenizer, template, a.ctx),
    });
    let listener = tokio::net::TcpListener::bind(a.addr).await?;
    eprintln!(
        "serving `{}` on http://{}/v1/messages",
        state.model_name,
        listener.local_addr()?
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
        let a = parse_args(&args(&["dir/Qwen3-0.6B.gguf", "t.json"])).unwrap();
        assert_eq!(a.name, "Qwen3-0.6B");
        assert_eq!(
            (a.ctx, a.addr.to_string().as_str()),
            (4096, "127.0.0.1:8080")
        );

        let a = parse_args(&args(&[
            "m.gguf",
            "t.json",
            "--name",
            "qwen",
            "--ctx",
            "512",
            "--addr",
            "0.0.0.0:9000",
        ]))
        .unwrap();
        assert_eq!((a.name.as_str(), a.ctx), ("qwen", 512));
        assert_eq!(a.addr.to_string(), "0.0.0.0:9000");
    }

    #[test]
    fn rejects_bad_arguments() {
        for bad in [
            &["m.gguf"][..],
            &["m.gguf", "t.json", "--ctx"],
            &["m.gguf", "t.json", "--ctx", "x"],
            &["m.gguf", "t.json", "--ctx", "0"],
            &["m.gguf", "t.json", "--addr", "nowhere"],
            &["m.gguf", "t.json", "--bogus", "1"],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }
}

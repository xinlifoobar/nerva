//! `generate`: run a Qwen3 GGUF model on a prompt and stream the output.
//!
//! The prompt is used as is; write a chat template into it by hand if the
//! model expects one. Greedy decoding is the default, so runs are
//! deterministic and can be compared with llama.cpp.

use std::error::Error;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::ops::ControlFlow;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use inference::{Engine, GenerateParams, Model, RouteTrace, Sampler, Tokenizer};

const USAGE: &str = "\
usage: generate <model.gguf> <tokenizer.json> <prompt> [options]

options:
  --max-tokens N    tokens to generate (default 128)
  --temperature T   0 is greedy (default 0)
  --top-p P         nucleus sampling mass, in (0, 1] (default 1)
  --seed S          random seed for sampling (default 0)
  --ctx N           context length in tokens, prompt included (default 2048)
  --threads N       compute threads (default: half the logical CPUs)
  --device D        cpu or cuda (default cpu)
  --route-counts F  write each (layer, expert) use count to F, as JSON
  --route-trace F   write every token's routing to F, as JSON Lines

--device cuda needs the binary to be built with the `cuda` feature. It reports
which GPU it got and which path it took: for a Qwen3 dense model whose every
matrix is Q4_0 it runs the whole step on the device, and otherwise just the LM
head, which needs output.weight to be Q4_0. Logits differ from a CPU run in the
last few digits, because the kernels sum a row in a different order. --ctx sizes
the KV cache the device keeps, so asking for more context costs VRAM whether or
not the prompt uses it. It cannot be combined with the routing options.

Generation also stops at the model's EOS token, <|im_end|> or <|endoftext|>.
The two routing options need a Mixture-of-Experts model; they report the
architecture otherwise.";

/// Tokens that end a reply or document, by name. The model's own EOS token
/// is added to these.
const STOP_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// Where the kernels run.
#[derive(Debug, PartialEq, Clone, Copy)]
enum DeviceKind {
    Cpu,
    Cuda,
}

#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    tokenizer: String,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    ctx: usize,
    threads: Option<usize>,
    device: DeviceKind,
    route_counts: Option<String>,
    route_trace: Option<String>,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let [model, tokenizer, prompt, rest @ ..] = args else {
        return Err("expected <model.gguf> <tokenizer.json> <prompt>".into());
    };
    let mut a = Args {
        model: model.clone(),
        tokenizer: tokenizer.clone(),
        prompt: prompt.clone(),
        max_tokens: 128,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        ctx: 2048,
        threads: None,
        device: DeviceKind::Cpu,
        route_counts: None,
        route_trace: None,
    };
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let bad = || format!("invalid value for {flag}: {value}");
        match flag.as_str() {
            "--max-tokens" => a.max_tokens = value.parse().map_err(|_| bad())?,
            "--temperature" => a.temperature = value.parse().map_err(|_| bad())?,
            "--top-p" => a.top_p = value.parse().map_err(|_| bad())?,
            "--seed" => a.seed = value.parse().map_err(|_| bad())?,
            "--ctx" => a.ctx = value.parse().map_err(|_| bad())?,
            "--device" => {
                a.device = match value.as_str() {
                    "cpu" => DeviceKind::Cpu,
                    "cuda" => DeviceKind::Cuda,
                    _ => return Err(bad()),
                }
            }
            "--route-counts" => a.route_counts = Some(value.clone()),
            "--route-trace" => a.route_trace = Some(value.clone()),
            "--threads" => match value.parse() {
                Ok(n) if n > 0 => a.threads = Some(n),
                _ => return Err(bad()),
            },
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(a)
}

/// Half the logical CPUs. Decode is limited by memory bandwidth, which a few
/// cores saturate; beyond that, each extra thread adds synchronisation cost,
/// and on hybrid CPUs the slower efficiency cores hold up every parallel
/// step. On a 22-thread Core Ultra this lands in the measured best range
/// (8 to 12 threads), while all 22 threads were about 25% slower.
fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))
}

/// Opens the GPU, reports it on stderr, and loads the model onto it. Blocks
/// whose weights the device's kernels cannot read stay on the CPU, as do the
/// experts.
///
/// The device is opened before the file is read so that an unusable one is
/// reported at once rather than after a long load.
#[cfg(feature = "cuda")]
fn load_model_cuda(a: &Args) -> Result<Loaded, Box<dyn Error>> {
    let device = inference::Device::cuda(0)?;
    eprintln!("{}", device.describe()?);
    if a.route_counts.is_some() || a.route_trace.is_some() {
        // There is no traced-and-on-a-device loader: attaching either needs
        // the concrete architecture, and the registry does one at a time.
        return Err("--device cuda cannot be combined with the routing options".into());
    }
    // `--ctx` sizes the KV cache the device keeps, so the two agree by
    // construction: the engine below is built with the same number.
    let model = inference::load_on_file(&a.model, &device, a.ctx)?;
    // Which path actually runs is worth saying: "--device cuda" places the LM
    // head for every architecture, but only a resident one runs the layers
    // there too, and the difference is two orders of magnitude.
    eprintln!(
        "{}",
        if model.fully_on_device() {
            "every operation of a step runs on the device"
        } else {
            "the LM head runs on the device; the layers run on the host"
        }
    );
    Ok((model, None))
}

/// Without the feature there is no CUDA code in this binary at all, so the
/// flag reports that instead of failing later for an unrelated-looking reason.
#[cfg(not(feature = "cuda"))]
fn load_model_cuda(_: &Args) -> Result<Loaded, Box<dyn Error>> {
    Err("built without the `cuda` feature; rebuild with --features cuda".into())
}

/// A model to run, and the trace attached to it if one was asked for.
type Loaded = (Arc<dyn Model>, Option<Arc<RouteTrace>>);

/// The model to run, and the trace attached to it if either routing option
/// was given.
///
/// Which architectures can be traced is [`inference::load_traced_file`]'s
/// business, not this binary's; a file that cannot be fails there, naming
/// its architecture, instead of generating with the routing options silently
/// doing nothing. Detail is kept only for `--route-trace`, since the counts
/// alone answer `--route-counts` and do not grow with the run.
fn load_model(a: &Args) -> Result<Loaded, Box<dyn Error>> {
    if a.route_counts.is_none() && a.route_trace.is_none() {
        return Ok((inference::load_file(&a.model)?, None));
    }
    let (model, trace) = inference::load_traced_file(&a.model, a.route_trace.is_some())?;
    Ok((model, Some(trace)))
}

/// A routing output file: where it goes, and what to write it with.
type RouteFile<'a> = (&'a str, BufWriter<File>);

/// Creates a routing output file, if one was asked for, keeping its path for
/// the line printed once it is written.
///
/// Created before generating, because a path that cannot be written would
/// otherwise be found only at the very end, throwing away the whole run's
/// routing.
fn route_file(path: &Option<String>) -> Result<Option<RouteFile<'_>>, Box<dyn Error>> {
    path.as_deref()
        .map(|path| {
            // Named in the error: there are two routing paths, and the
            // operating system reports neither.
            let file = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
            Ok((path, BufWriter::new(file)))
        })
        .transpose()
}

fn run(a: &Args) -> Result<(), Box<dyn Error>> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads.unwrap_or_else(default_threads))
        .build_global()?;
    let (model, trace) = if a.device == DeviceKind::Cuda {
        load_model_cuda(a)?
    } else {
        load_model(a)?
    };
    let counts_file = route_file(&a.route_counts)?;
    let trace_file = route_file(&a.route_trace)?;
    let tokenizer = Arc::new(Tokenizer::from_file(&a.tokenizer)?);
    let mut sampler = Sampler::new(a.temperature, a.top_p, a.seed)?;
    let params = GenerateParams {
        max_tokens: a.max_tokens,
        // The model's own EOS token as well as the named ones, so a model
        // whose reply ends with some other token still stops.
        stop_tokens: STOP_TOKENS
            .iter()
            .filter_map(|t| tokenizer.token_id(t))
            .chain(model.info().eos_token)
            .collect(),
    };

    let mut stdout = io::stdout().lock();
    let mut write_err = None;
    let start = Instant::now();
    // When the first text arrives, the prompt has been run and one token
    // sampled; splitting there separates prefill from decode speed.
    let mut first_text = None;
    let out = Engine::new(model, tokenizer, a.ctx).generate(
        &a.prompt,
        &params,
        &mut sampler,
        |text| {
            first_text.get_or_insert_with(Instant::now);
            // Stop generating once stdout fails (e.g. a closed pipe); the
            // error is reported after.
            match stdout
                .write_all(text.as_bytes())
                .and_then(|()| stdout.flush())
            {
                Ok(()) => ControlFlow::Continue(()),
                Err(e) => {
                    write_err = Some(e);
                    ControlFlow::Break(())
                }
            }
        },
    )?;
    let end = Instant::now();
    let secs = (end - start).as_secs_f64();
    if let Some(e) = write_err {
        return Err(e.into());
    }
    writeln!(stdout)?;
    eprintln!(
        "{} prompt + {} generated tokens in {secs:.2} s, stop: {:?}",
        out.prompt_tokens,
        out.tokens.len(),
        out.stop
    );
    if let Some(trace) = &trace {
        trace.write_summary(&mut io::stderr())?;
        // Flushed by hand: dropping a `BufWriter` discards the error from
        // its last write, which is the one that says the file is short.
        if let Some((path, mut out)) = counts_file {
            trace.write_counts(&mut out)?;
            out.flush()?;
            eprintln!("routing counts written to {path}");
        }
        if let Some((path, mut out)) = trace_file {
            trace.write_detail(&mut out)?;
            out.flush()?;
            eprintln!("routing trace written to {path}");
        }
    }
    if let Some(first) = first_text {
        let prefill = (first - start).as_secs_f64();
        let decode = (end - first).as_secs_f64();
        eprintln!(
            "prefill {:.2} tokens/s, decode {:.2} tokens/s",
            out.prompt_tokens as f64 / prefill,
            out.tokens.len().saturating_sub(1) as f64 / decode
        );
    }
    Ok(())
}

fn main() -> ExitCode {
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
    match run(&args) {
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
        let a = parse_args(&args(&["m.gguf", "t.json", "Hi"])).unwrap();
        assert_eq!((a.max_tokens, a.temperature, a.top_p), (128, 0.0, 1.0));
        assert_eq!((a.seed, a.ctx, a.prompt.as_str()), (0, 2048, "Hi"));
        assert_eq!((a.route_counts, a.route_trace), (None, None));
        assert_eq!(a.device, DeviceKind::Cpu);

        let a = parse_args(&args(&[
            "m.gguf",
            "t.json",
            "Hi",
            "--max-tokens",
            "5",
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--seed",
            "42",
            "--ctx",
            "64",
            "--threads",
            "3",
            "--device",
            "cuda",
        ]))
        .unwrap();
        assert_eq!((a.max_tokens, a.temperature, a.top_p), (5, 0.7, 0.9));
        assert_eq!((a.seed, a.ctx, a.threads), (42, 64, Some(3)));
        assert_eq!(a.device, DeviceKind::Cuda);
    }

    #[test]
    fn rejects_bad_arguments() {
        for bad in [
            &["m.gguf", "t.json"][..],
            &["m.gguf", "t.json", "Hi", "--seed"],
            &["m.gguf", "t.json", "Hi", "--seed", "x"],
            &["m.gguf", "t.json", "Hi", "--bogus", "1"],
            &["m.gguf", "t.json", "Hi", "--threads", "0"],
            &["m.gguf", "t.json", "Hi", "--device", "gpu"],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }
}

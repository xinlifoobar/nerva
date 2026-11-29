//! `kernel-bench`: time the CPU matrix-vector kernel on synthetic weights.
//!
//! The matrices have the shapes of Qwen3-0.6B's projections and LM head, so
//! the numbers line up with what `generate` runs for every token. Each case
//! reports time per call and weight bytes read per second. Decode reads
//! every weight once per token, so the second number is what limits it.
//!
//! The calls run inside the rayon pool, as `Model::forward` does, so pool
//! overhead is counted the same way as in the model.

use std::error::Error;
use std::hint::black_box;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use half::{bf16, f16};
use inference::TensorType;
use inference::ops::cpu;

const USAGE: &str = "\
usage: kernel-bench [options]

options:
  --threads N[,N...]   thread counts to run (default: 1, half the logical
                       CPUs, and all of them)
  --dtype D[,D...]     weight types: q4_0, q8_0, bf16 (default: q4_0,q8_0)

Times cpu::matvec on random weights shaped like Qwen3-0.6B's matrices.";

/// Matrices to time: name, rows, columns.
const SHAPES: [(&str, usize, usize); 4] = [
    ("attn_q", 2048, 1024),
    ("ffn_gate", 3072, 1024),
    ("ffn_down", 1024, 3072),
    ("lm_head", 151_936, 1024),
];

/// Each case runs at least this long, so short calls are averaged over many
/// iterations and the result is stable.
const MIN_TIME: Duration = Duration::from_millis(300);

#[derive(Debug, PartialEq)]
struct Args {
    threads: Vec<usize>,
    dtypes: Vec<TensorType>,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut threads = vec![1, (all / 2).max(1), all];
    threads.dedup();
    let mut a = Args {
        threads,
        dtypes: vec![TensorType::Q4_0, TensorType::Q8_0],
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let bad = || format!("invalid value for {flag}: {value}");
        match flag.as_str() {
            "--threads" => {
                a.threads = value
                    .split(',')
                    .map(|n| n.parse().ok().filter(|&n| n > 0))
                    .collect::<Option<_>>()
                    .ok_or_else(bad)?;
            }
            "--dtype" => {
                a.dtypes = value
                    .split(',')
                    .map(|d| match d {
                        "q4_0" => Some(TensorType::Q4_0),
                        "q8_0" => Some(TensorType::Q8_0),
                        "bf16" => Some(TensorType::BF16),
                        _ => None,
                    })
                    .collect::<Option<_>>()
                    .ok_or_else(bad)?;
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(a)
}

/// Deterministic pseudo-random bytes, so runs are comparable.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
}

/// Random weights of `rows × cols` in `dtype`, laid out as in a GGUF file.
fn weights(dtype: TensorType, rows: usize, cols: usize) -> Vec<u8> {
    let mut rng = Lcg(rows as u32 ^ cols as u32);
    let n = rows * cols;
    match dtype {
        TensorType::F32 => (0..n).flat_map(|_| rng.unit().to_le_bytes()).collect(),
        TensorType::F16 => (0..n)
            .flat_map(|_| f16::from_f32(rng.unit()).to_le_bytes())
            .collect(),
        TensorType::BF16 => (0..n)
            .flat_map(|_| bf16::from_f32(rng.unit()).to_le_bytes())
            .collect(),
        TensorType::Q4_0 | TensorType::Q8_0 => {
            let data_bytes = dtype.block_bytes() - 2;
            let mut out = Vec::with_capacity(n / 32 * dtype.block_bytes());
            for _ in 0..n / 32 {
                out.extend(f16::from_f32(0.01 + 0.01 * rng.unit().abs()).to_le_bytes());
                // Q8_0 values stay within ±127, as llama.cpp writes them.
                out.extend((0..data_bytes).map(|_| (rng.unit() * 127.0) as i8 as u8));
            }
            out
        }
    }
}

fn name(dtype: TensorType) -> &'static str {
    match dtype {
        TensorType::Q4_0 => "q4_0",
        TensorType::Q8_0 => "q8_0",
        TensorType::BF16 => "bf16",
        TensorType::F32 => "f32",
        TensorType::F16 => "f16",
    }
}

/// Mean time of one `matvec` call on `pool`.
fn time(
    pool: &rayon::ThreadPool,
    dtype: TensorType,
    w: &[u8],
    x: &[f32],
    out: &mut [f32],
) -> Duration {
    pool.install(|| {
        // One warm-up call pages the weights in and wakes the workers.
        cpu::matvec(dtype, w, x, out);
        let start = Instant::now();
        let mut iters = 0u32;
        while iters < 3 || start.elapsed() < MIN_TIME {
            cpu::matvec(dtype, black_box(w), black_box(x), out);
            black_box(&mut *out);
            iters += 1;
        }
        start.elapsed() / iters
    })
}

fn run(a: &Args) -> Result<(), Box<dyn Error>> {
    println!(
        "{:<6} {:<9} {:>15} {:>9} {:>11} {:>8}",
        "dtype", "matrix", "shape", "threads", "us/call", "GB/s"
    );
    for &dtype in &a.dtypes {
        for (matrix, rows, cols) in SHAPES {
            let w = weights(dtype, rows, cols);
            let mut rng = Lcg(7);
            let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
            let mut out = vec![0.0; rows];
            for &threads in &a.threads {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()?;
                let t = time(&pool, dtype, &w, &x, &mut out);
                println!(
                    "{:<6} {:<9} {:>15} {:>9} {:>11.1} {:>8.1}",
                    name(dtype),
                    matrix,
                    format!("{rows}x{cols}"),
                    threads,
                    t.as_secs_f64() * 1e6,
                    w.len() as f64 / t.as_secs_f64() / 1e9,
                );
            }
        }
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
    fn parses_options() {
        let a = parse_args(&args(&["--threads", "1,4", "--dtype", "q4_0,bf16"])).unwrap();
        assert_eq!(a.threads, [1, 4]);
        assert_eq!(a.dtypes, [TensorType::Q4_0, TensorType::BF16]);

        let d = parse_args(&[]).unwrap();
        assert_eq!(d.threads[0], 1);
        assert_eq!(d.dtypes, [TensorType::Q4_0, TensorType::Q8_0]);
    }

    #[test]
    fn rejects_bad_options() {
        for bad in [
            &["--threads"][..],
            &["--threads", "0"],
            &["--threads", "2,x"],
            &["--dtype", "f32"],
            &["--bogus", "1"],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn weights_have_the_size_of_their_type() {
        for dtype in [TensorType::Q4_0, TensorType::Q8_0, TensorType::BF16] {
            let w = weights(dtype, 3, 64);
            assert_eq!(Some(w.len()), dtype.bytes_for(3 * 64), "{dtype:?}");
        }
    }
}

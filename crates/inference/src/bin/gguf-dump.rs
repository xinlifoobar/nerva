//! `gguf-dump`: print the contents of a GGUF file.
//!
//! Shows the header, metadata key/value pairs and tensor info entries,
//! hex-dumps the raw data of a single tensor, and decodes a tensor's blocks
//! (scales, stored integers and the values the engine computes with). The
//! file is memory-mapped, so only the pages shown are read, even for multi-GB
//! model files.

use std::error::Error;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use half::f16;
use inference::TensorType;
use inference::gguf::{GgufFile, Header, TensorInfo, Value};
use inference::ops::cpu;

const USAGE: &str = "\
usage: gguf-dump <file> [command]

commands:
  (none)                                    header, metadata and tensor table
  kv                                        metadata key/value pairs only
  tensors                                   tensor table only
  hex <name|index> [--offset N] [--len N]   hex dump of one tensor's data
                                            (--offset is relative to the tensor,
                                            --len defaults to 256)
  blocks <name|index> [--from N] [--count N]
                                            decode blocks of one tensor: scale d,
                                            stored integers q and values x
                                            (Q4_0: x = d*(q-8); Q8_0: x = d*q).
                                            Plain float types have 1 element per
                                            block. --count defaults to 8

N may be decimal or 0x-prefixed hex.";

/// Default number of bytes shown by `hex`.
const DEFAULT_HEX_LEN: u64 = 256;
/// Default number of blocks shown by `blocks`.
const DEFAULT_BLOCK_COUNT: u64 = 8;
/// Elements per output line in `blocks`.
const ELEMS_PER_LINE: usize = 8;
/// Strings longer than this many characters are truncated in the KV listing.
const MAX_STRING_CHARS: usize = 120;
/// Arrays show at most this many elements in the KV listing.
const MAX_ARRAY_ELEMS: usize = 8;
const HEX_BYTES_PER_LINE: usize = 16;

#[derive(Debug, PartialEq)]
enum Command {
    All,
    Kv,
    Tensors,
    Hex {
        tensor: String,
        offset: u64,
        len: u64,
    },
    Blocks {
        tensor: String,
        from: u64,
        count: u64,
    },
}

#[derive(Debug, PartialEq)]
struct Args {
    path: PathBuf,
    command: Command,
}

fn n_elements(t: &TensorInfo) -> Option<u64> {
    t.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
}

fn value_type_name(v: &Value) -> &'static str {
    match v {
        Value::U8(_) => "u8",
        Value::I8(_) => "i8",
        Value::U16(_) => "u16",
        Value::I16(_) => "i16",
        Value::U32(_) => "u32",
        Value::I32(_) => "i32",
        Value::U64(_) => "u64",
        Value::I64(_) => "i64",
        Value::F32(_) => "f32",
        Value::F64(_) => "f64",
        Value::Bool(_) => "bool",
        Value::String(_) => "string",
        Value::Array(_) => "array",
    }
}

fn main() -> ExitCode {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let mut out = BufWriter::new(io::stdout().lock());
    let result = run(&args, &mut out).and_then(|()| Ok(out.flush()?));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        // Piping into `head` closes stdout early; that is not a failure.
        Err(e) if is_broken_pipe(e.as_ref()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {}: {e}", args.path.display());
            ExitCode::FAILURE
        }
    }
}

fn is_broken_pipe(e: &(dyn Error + 'static)) -> bool {
    e.downcast_ref::<io::Error>()
        .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    let mut args = args.into_iter();
    let path = match args.next() {
        Some(a) if a == "-h" || a == "--help" => return Err("help requested".into()),
        Some(a) => PathBuf::from(a),
        None => return Err("missing <file>".into()),
    };
    let command = match args.next().as_deref() {
        None => Command::All,
        Some("kv") => Command::Kv,
        Some("tensors") => Command::Tensors,
        Some("hex") => {
            let tensor = args.next().ok_or("hex needs a tensor name or index")?;
            let [offset, len] =
                parse_flags(&mut args, [("--offset", 0), ("--len", DEFAULT_HEX_LEN)])?;
            Command::Hex {
                tensor,
                offset,
                len,
            }
        }
        Some("blocks") => {
            let tensor = args.next().ok_or("blocks needs a tensor name or index")?;
            let [from, count] =
                parse_flags(&mut args, [("--from", 0), ("--count", DEFAULT_BLOCK_COUNT)])?;
            Command::Blocks {
                tensor,
                from,
                count,
            }
        }
        Some(other) => return Err(format!("unknown command {other:?}")),
    };
    if let Some(extra) = args.next() {
        return Err(format!("unexpected argument {extra:?}"));
    }
    Ok(Args { path, command })
}

/// Parses the remaining `--flag N` pairs; `flags` gives each allowed flag and
/// its default. Returns the values in the order of `flags`.
fn parse_flags<const N: usize>(
    args: &mut impl Iterator<Item = String>,
    flags: [(&str, u64); N],
) -> Result<[u64; N], String> {
    let mut values = flags.map(|(_, default)| default);
    while let Some(flag) = args.next() {
        let i = flags
            .iter()
            .position(|(name, _)| *name == flag)
            .ok_or(format!("unknown option {flag:?}"))?;
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        values[i] = parse_number(&value).ok_or(format!("invalid number {value:?}"))?;
    }
    Ok(values)
}

fn parse_number(s: &str) -> Option<u64> {
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => s.parse().ok(),
    }
}

fn run(args: &Args, out: &mut impl Write) -> Result<(), Box<dyn Error>> {
    let file = GgufFile::open(&args.path)?;
    let header = file.header();

    match &args.command {
        Command::All => {
            write_header(out, header, file.len())?;
            writeln!(out)?;
            write_kv(out, header)?;
            writeln!(out)?;
            write_tensors(out, header)?;
        }
        Command::Kv => write_kv(out, header)?,
        Command::Tensors => write_tensors(out, header)?,
        Command::Hex {
            tensor,
            offset,
            len,
        } => {
            let tensors = header.tensors();
            let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
            let index = find_tensor(&names, tensor)?;
            let info = &tensors[index];
            let data = file.data(info);
            // Clamp the requested window to the tensor's bytes.
            let from = usize::try_from(*offset)
                .unwrap_or(usize::MAX)
                .min(data.len());
            let to = from
                .saturating_add(usize::try_from(*len).unwrap_or(usize::MAX))
                .min(data.len());
            let base = info.offset();

            writeln!(
                out,
                "tensor {index}: {} {} {} ({} bytes at {:#x})",
                info.name,
                info.ggml_type,
                format_shape(&info.dims),
                info.size(),
                base,
            )?;
            writeln!(
                out,
                "showing {:#x}..{:#x} ({} bytes)",
                base + from,
                base + to,
                to - from
            )?;
            write_hex(out, &data[from..to], (base + from) as u64)?;
        }
        Command::Blocks {
            tensor,
            from,
            count,
        } => {
            let tensors = header.tensors();
            let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
            let index = find_tensor(&names, tensor)?;
            let info = &tensors[index];
            let dtype = info
                .dtype()
                .map_err(|e| format!("{e}; use `hex` to see its raw bytes"))?;
            writeln!(
                out,
                "tensor {index}: {} {} {} ({} bytes at {:#x})",
                info.name,
                info.ggml_type,
                format_shape(&info.dims),
                info.size(),
                info.offset(),
            )?;
            let to_usize = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
            write_blocks(
                out,
                dtype,
                file.data(info),
                info.offset() as u64,
                to_usize(*from),
                to_usize(*count),
            )?;
        }
    }
    Ok(())
}

/// Writes blocks `from..from + count` of tensor data `data` (clamped to the
/// tensor) decoded as `dtype`. `base` is the file offset of `data[0]`.
///
/// Values come from the engine's own [`cpu::decode`], so they are exactly
/// what the engine computes with.
fn write_blocks(
    out: &mut impl Write,
    dtype: TensorType,
    data: &[u8],
    base: u64,
    from: usize,
    count: usize,
) -> io::Result<()> {
    let (block_bytes, block_size) = (dtype.block_bytes(), dtype.block_size());
    let total = data.len() / block_bytes;
    let from = from.min(total);
    let to = from.saturating_add(count).min(total);
    writeln!(
        out,
        "showing blocks {from}..{to} of {total} ({block_size} element(s), {block_bytes} bytes per block)"
    )?;
    let offset = |block: usize| base + (block * block_bytes) as u64;

    if block_size == 1 {
        // Plain floats: lines of consecutive elements. Decode one line at a
        // time, so memory stays fixed however large `--count` is.
        let mut x = [0.0; ELEMS_PER_LINE];
        for i in (from..to).step_by(ELEMS_PER_LINE) {
            let xs = &mut x[..ELEMS_PER_LINE.min(to - i)];
            cpu::decode(dtype, &data[i * block_bytes..], xs);
            writeln!(out, "{:012x}  [{i}]  x {}", offset(i), format_floats(xs))?;
        }
        return Ok(());
    }

    let mut x = vec![0.0; block_size];
    for i in from..to {
        let block = &data[i * block_bytes..(i + 1) * block_bytes];
        cpu::decode(dtype, block, &mut x);
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        writeln!(out, "block {i}  @{:#x}  d={d}", offset(i))?;
        let q = stored_ints(dtype, &block[2..]);
        for (line, (qs, xs)) in q
            .chunks(ELEMS_PER_LINE)
            .zip(x.chunks(ELEMS_PER_LINE))
            .enumerate()
        {
            let start = line * ELEMS_PER_LINE;
            let qs: Vec<String> = qs.iter().map(|q| format!(" {q:>4}")).collect();
            writeln!(
                out,
                "  [{start:>2}..{:>2}]  q{}  x {}",
                start + qs.len(),
                qs.concat(),
                format_floats(xs)
            )?;
        }
    }
    Ok(())
}

/// The integers a quantised block stores after its scale, in element order.
/// Q4_0 nibbles are shown as stored (0–15), before the `- 8`.
fn stored_ints(dtype: TensorType, qs: &[u8]) -> Vec<i32> {
    match dtype {
        TensorType::Q8_0 => qs.iter().map(|&q| i32::from(q as i8)).collect(),
        // Low nibbles are elements 0–15, high nibbles 16–31.
        TensorType::Q4_0 => qs
            .iter()
            .map(|q| i32::from(q & 0x0f))
            .chain(qs.iter().map(|q| i32::from(q >> 4)))
            .collect(),
        TensorType::F32 | TensorType::F16 | TensorType::BF16 => Vec::new(),
    }
}

fn format_floats(xs: &[f32]) -> String {
    xs.iter().map(|x| format!(" {x:>10.6}")).collect()
}

fn write_header(out: &mut impl Write, h: &Header, file_size: usize) -> io::Result<()> {
    writeln!(out, "GGUF version  {}", h.version())?;
    writeln!(out, "file size     {file_size} bytes")?;
    writeln!(out, "metadata      {} entries", h.metadata().len())?;
    writeln!(out, "tensors       {}", h.tensors().len())?;
    writeln!(out, "alignment     {}", h.alignment())?;
    writeln!(out, "data offset   {:#x}", h.data_offset())
}

fn write_kv(out: &mut impl Write, h: &Header) -> io::Result<()> {
    let key_width = h.metadata().iter().map(|(k, _)| k.len()).max().unwrap_or(0);
    for (key, value) in h.metadata() {
        writeln!(
            out,
            "{key:<key_width$}  {:<6}  {}",
            value_type_name(value),
            format_value(value)
        )?;
    }
    Ok(())
}

fn format_value(v: &Value) -> String {
    use Value as V;
    match v {
        V::U8(x) => x.to_string(),
        V::I8(x) => x.to_string(),
        V::U16(x) => x.to_string(),
        V::I16(x) => x.to_string(),
        V::U32(x) => x.to_string(),
        V::I32(x) => x.to_string(),
        V::F32(x) => x.to_string(),
        V::Bool(x) => x.to_string(),
        V::U64(x) => x.to_string(),
        V::I64(x) => x.to_string(),
        V::F64(x) => x.to_string(),
        V::String(s) => {
            // Debug formatting quotes and escapes newlines, so chat templates
            // and tokens stay on one line.
            let mut chars = s.chars();
            let head: String = chars.by_ref().take(MAX_STRING_CHARS).collect();
            if chars.next().is_some() {
                format!("{head:?}… ({} chars)", s.chars().count())
            } else {
                format!("{head:?}")
            }
        }
        V::Array(values) => {
            // The parser does not keep the declared item type, so an empty
            // array shows `?`.
            let elem_type = values.first().map_or("?", value_type_name);
            let shown: Vec<String> = values
                .iter()
                .take(MAX_ARRAY_ELEMS)
                .map(format_value)
                .collect();
            let more = if values.len() > MAX_ARRAY_ELEMS {
                ", …"
            } else {
                ""
            };
            format!(
                "[{}; {}] [{}{more}]",
                elem_type,
                values.len(),
                shown.join(", ")
            )
        }
    }
}

fn write_tensors(out: &mut impl Write, h: &Header) -> io::Result<()> {
    let idx_width = h.tensors().len().saturating_sub(1).to_string().len().max(3);
    writeln!(
        out,
        "{:>idx_width$}  {:<8}  {:<24}  {:>12}  {:>12}  {:>12}  {:>12}  name",
        "idx", "type", "shape", "elements", "bytes", "offset", "abs offset"
    )?;
    for (i, t) in h.tensors().iter().enumerate() {
        // `offset` is relative to the data section, as stored in the file.
        let rel = t.offset() as u64 - h.data_offset();
        writeln!(
            out,
            "{i:>idx_width$}  {:<8}  {:<24}  {:>12}  {:>12}  {:>12}  {:>12}  {}",
            t.ggml_type.name(),
            format_shape(&t.dims),
            format_opt(n_elements(t)),
            t.size(),
            format!("{rel:#x}"),
            format!("{:#x}", t.offset()),
            t.name,
        )?;
    }
    Ok(())
}

fn format_shape(dims: &[u64]) -> String {
    let dims: Vec<String> = dims.iter().map(u64::to_string).collect();
    format!("[{}]", dims.join(", "))
}

fn format_opt(v: Option<u64>) -> String {
    v.map_or_else(|| "?".into(), |v| v.to_string())
}

/// Index of the tensor `sel` names, by name or by index.
fn find_tensor(names: &[&str], sel: &str) -> Result<usize, String> {
    // Names win over indices, so a tensor literally named "3" is reachable.
    if let Some(i) = names.iter().position(|&n| n == sel) {
        return Ok(i);
    }
    sel.parse::<usize>()
        .ok()
        .filter(|&i| i < names.len())
        .ok_or_else(|| format!("no tensor named {sel:?} (and not a valid index)"))
}

/// Writes `data` in xxd style. `base` is the file offset of `data[0]`.
fn write_hex(out: &mut impl Write, data: &[u8], base: u64) -> io::Result<()> {
    for (i, chunk) in data.chunks(HEX_BYTES_PER_LINE).enumerate() {
        let offset = base + (i * HEX_BYTES_PER_LINE) as u64;
        let mut hex = String::with_capacity(HEX_BYTES_PER_LINE * 3 + 1);
        for (j, b) in chunk.iter().enumerate() {
            if j == HEX_BYTES_PER_LINE / 2 {
                hex.push(' ');
            }
            hex.push_str(&format!("{b:02x} "));
        }
        let ascii: String = chunk
            .iter()
            .map(|&b| {
                if b.is_ascii_graphic() || b == b' ' {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        // Width of a full line: 3 chars per byte plus the mid-line gap.
        let width = HEX_BYTES_PER_LINE * 3 + 1;
        writeln!(out, "{offset:012x}  {hex:<width$} |{ascii}|")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Result<Args, String> {
        parse_args(s.split_whitespace().map(String::from))
    }

    #[test]
    fn parses_commands() {
        assert_eq!(args("m.gguf").unwrap().command, Command::All);
        assert_eq!(args("m.gguf kv").unwrap().command, Command::Kv);
        assert_eq!(args("m.gguf tensors").unwrap().command, Command::Tensors);
        assert_eq!(
            args("m.gguf hex blk.0.w --offset 0x20 --len 64").unwrap(),
            Args {
                path: "m.gguf".into(),
                command: Command::Hex {
                    tensor: "blk.0.w".into(),
                    offset: 32,
                    len: 64
                },
            }
        );
        assert_eq!(
            args("m.gguf hex 3").unwrap().command,
            Command::Hex {
                tensor: "3".into(),
                offset: 0,
                len: DEFAULT_HEX_LEN
            }
        );
    }

    #[test]
    fn parses_blocks() {
        assert_eq!(
            args("m.gguf blocks w --from 0x10 --count 2")
                .unwrap()
                .command,
            Command::Blocks {
                tensor: "w".into(),
                from: 16,
                count: 2
            }
        );
        assert_eq!(
            args("m.gguf blocks 1").unwrap().command,
            Command::Blocks {
                tensor: "1".into(),
                from: 0,
                count: DEFAULT_BLOCK_COUNT
            }
        );
        assert!(args("m.gguf blocks").is_err());
        // Each command only takes its own flags.
        assert!(args("m.gguf blocks w --len 4").is_err());
        assert!(args("m.gguf hex w --count 4").is_err());
    }

    fn blocks(dtype: TensorType, data: &[u8], from: usize, count: usize) -> Vec<String> {
        let mut out = Vec::new();
        write_blocks(&mut out, dtype, data, 0x100, from, count).unwrap();
        String::from_utf8(out)
            .unwrap()
            .lines()
            .map(String::from)
            .collect()
    }

    #[test]
    fn blocks_shows_q4_0_scale_nibbles_and_values() {
        // Block 1 of two: d = 0.5, byte i holds element i (low nibble) and
        // element i + 16 (high nibble).
        let mut data = vec![0u8; 18];
        data.extend(f16::from_f32(0.5).to_le_bytes());
        data.extend((0..16u8).map(|i| (15 - i) << 4 | i));
        let lines = blocks(TensorType::Q4_0, &data, 1, 5);
        assert_eq!(
            lines[0],
            "showing blocks 1..2 of 2 (32 element(s), 18 bytes per block)"
        );
        assert_eq!(lines[1], "block 1  @0x112  d=0.5");
        assert!(
            lines[2].starts_with("  [ 0.. 8]  q    0    1    2    3"),
            "{}",
            lines[2]
        );
        assert!(lines[2].ends_with("  x   -4.000000  -3.500000  -3.000000  -2.500000  -2.000000  -1.500000  -1.000000  -0.500000"), "{}", lines[2]);
        assert!(
            lines[4].starts_with("  [16..24]  q   15   14"),
            "{}",
            lines[4]
        );
        assert!(
            lines[4].contains("x    3.500000   3.000000"),
            "{}",
            lines[4]
        );
        assert_eq!(lines.len(), 6);
    }

    #[test]
    fn blocks_shows_q8_0_signed_values() {
        let mut data = f16::from_f32(2.0).to_le_bytes().to_vec();
        data.extend((0..32).map(|i: i32| (i * 8 - 127) as i8 as u8));
        let lines = blocks(TensorType::Q8_0, &data, 0, 1);
        assert_eq!(lines[1], "block 0  @0x100  d=2");
        assert!(
            lines[2].starts_with("  [ 0.. 8]  q -127 -119 -111"),
            "{}",
            lines[2]
        );
        assert!(
            lines[2].contains("x  -254.000000 -238.000000"),
            "{}",
            lines[2]
        );
    }

    #[test]
    fn blocks_decodes_bf16() {
        let data: Vec<u8> = [1.0f32, -0.009277, 0.5]
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        let lines = blocks(TensorType::BF16, &data, 0, 8);
        assert_eq!(
            lines[0],
            "showing blocks 0..3 of 3 (1 element(s), 2 bytes per block)"
        );
        assert_eq!(
            lines[1],
            "000000000100  [0]  x    1.000000  -0.009277   0.500000"
        );
    }

    #[test]
    fn blocks_lists_plain_floats_by_element() {
        let data: Vec<u8> = (0..10)
            .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
            .collect();
        let lines = blocks(TensorType::F32, &data, 1, 100);
        assert_eq!(
            lines[0],
            "showing blocks 1..10 of 10 (1 element(s), 4 bytes per block)"
        );
        assert!(
            lines[1].starts_with("000000000104  [1]  x    0.250000"),
            "{}",
            lines[1]
        );
        assert!(
            lines[2].starts_with("000000000124  [9]  x    2.250000"),
            "{}",
            lines[2]
        );
        assert_eq!(lines.len(), 3);
        // Past the end shows nothing.
        assert_eq!(blocks(TensorType::F32, &data, 50, 1).len(), 1);
    }

    #[test]
    fn rejects_bad_args() {
        assert!(args("").is_err());
        assert!(args("m.gguf nope").is_err());
        assert!(args("m.gguf hex").is_err());
        assert!(args("m.gguf hex t --len").is_err());
        assert!(args("m.gguf hex t --len zz").is_err());
        assert!(args("m.gguf hex t --bogus 1").is_err());
        assert!(args("m.gguf kv extra").is_err());
    }

    #[test]
    fn hex_dump_full_and_partial_lines() {
        let data: Vec<u8> = (0x3c..0x3c + 20).chain([0x00, 0xff]).collect();
        let mut out = Vec::new();
        write_hex(&mut out, &data, 0x100).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "000000000100  3c 3d 3e 3f 40 41 42 43  44 45 46 47 48 49 4a 4b  |<=>?@ABCDEFGHIJK|"
        );
        assert_eq!(
            lines[1],
            "000000000110  4c 4d 4e 4f 00 ff                                 |LMNO..|"
        );
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn formats_values_with_truncation() {
        assert_eq!(format_value(&Value::String("a\nb".into())), "\"a\\nb\"");
        let long = "x".repeat(MAX_STRING_CHARS + 5);
        let shown = format_value(&Value::String(long));
        assert!(shown.ends_with(&format!("… ({} chars)", MAX_STRING_CHARS + 5)));

        let arr = Value::Array((0..10).map(Value::I32).collect());
        assert_eq!(format_value(&arr), "[i32; 10] [0, 1, 2, 3, 4, 5, 6, 7, …]");
        assert_eq!(format_value(&Value::Array(vec![])), "[?; 0] []");
    }

    #[test]
    fn finds_tensor_by_name_then_index() {
        let names = ["a", "0"];
        assert_eq!(find_tensor(&names, "0"), Ok(1));
        assert_eq!(find_tensor(&names, "a"), Ok(0));
        assert_eq!(find_tensor(&names, "1"), Ok(1));
        assert!(find_tensor(&names, "7").is_err());
    }
}

//! `gguf-dump`: print the contents of a GGUF file.
//!
//! Shows the header, metadata key/value pairs and tensor info entries, and
//! hex-dumps the raw data of a single tensor. Only the requested byte range is
//! read, so it works on multi-GB model files.

use std::error::Error;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use inference::gguf::{RawHeader, RawTensorInfo, Value};

const USAGE: &str = "\
usage: gguf-dump <file> [command]

commands:
  (none)                                   header, metadata and tensor table
  kv                                       metadata key/value pairs only
  tensors                                  tensor table only
  hex <name|index> [--offset N] [--len N]  hex dump of one tensor's data
                                           (N may be decimal or 0x-prefixed hex;
                                           --offset is relative to the tensor,
                                           --len defaults to 256)";

/// Default number of bytes shown by `hex`.
const DEFAULT_HEX_LEN: u64 = 256;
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
}

#[derive(Debug, PartialEq)]
struct Args {
    path: PathBuf,
    command: Command,
}

/// ggml type name and `(elements per block, bytes per block)`, from
/// `GGML_QUANT_SIZES` in llama.cpp's `gguf-py/gguf/constants.py`. The viewer
/// lists every type, not only the ones the engine can compute with.
fn ggml_type(id: u32) -> Option<(&'static str, u64, u64)> {
    const QK_K: u64 = 256;
    Some(match id {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", QK_K, 84),
        11 => ("Q3_K", QK_K, 110),
        12 => ("Q4_K", QK_K, 144),
        13 => ("Q5_K", QK_K, 176),
        14 => ("Q6_K", QK_K, 210),
        15 => ("Q8_K", QK_K, 292),
        16 => ("IQ2_XXS", QK_K, 66),
        17 => ("IQ2_XS", QK_K, 74),
        18 => ("IQ3_XXS", QK_K, 98),
        19 => ("IQ1_S", QK_K, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", QK_K, 110),
        22 => ("IQ2_S", QK_K, 82),
        23 => ("IQ4_XS", QK_K, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", QK_K, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", QK_K, 54),
        35 => ("TQ2_0", QK_K, 66),
        39 => ("MXFP4", 32, 17),
        40 => ("NVFP4", 64, 36),
        41 => ("Q1_0", 128, 18),
        42 => ("Q2_0", 64, 18),
        43 => ("F8_E4M3", 1, 1),
        _ => return None,
    })
}

fn type_name(id: u32) -> String {
    ggml_type(id).map_or_else(|| format!("type#{id}"), |(name, _, _)| name.into())
}

fn n_elements(t: &RawTensorInfo) -> Option<u64> {
    t.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
}

/// Size of a tensor's data, or `None` if the type is unknown, the innermost
/// dimension is not a whole number of blocks, or the size overflows.
fn n_bytes(t: &RawTensorInfo) -> Option<u64> {
    let (_, block_elems, block_bytes) = ggml_type(t.type_id)?;
    // ggml quantises along the innermost dimension, so only it must be
    // block-aligned.
    if t.dims.first().copied().unwrap_or(1) % block_elems != 0 {
        return None;
    }
    (n_elements(t)? / block_elems).checked_mul(block_bytes)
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
            let mut offset = 0;
            let mut len = DEFAULT_HEX_LEN;
            while let Some(flag) = args.next() {
                let target = match flag.as_str() {
                    "--offset" => &mut offset,
                    "--len" => &mut len,
                    _ => return Err(format!("unknown option {flag:?}")),
                };
                let value = args.next().ok_or(format!("{flag} needs a value"))?;
                *target = parse_number(&value).ok_or(format!("invalid number {value:?}"))?;
            }
            Command::Hex {
                tensor,
                offset,
                len,
            }
        }
        Some(other) => return Err(format!("unknown command {other:?}")),
    };
    if let Some(extra) = args.next() {
        return Err(format!("unexpected argument {extra:?}"));
    }
    Ok(Args { path, command })
}

fn parse_number(s: &str) -> Option<u64> {
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => s.parse().ok(),
    }
}

fn run(args: &Args, out: &mut impl Write) -> Result<(), Box<dyn Error>> {
    let gguf = RawHeader::open(&args.path)?;
    let mut file = File::open(&args.path)?;
    let file_size = file.metadata()?.len();

    match &args.command {
        Command::All => {
            write_header(out, &gguf, file_size)?;
            writeln!(out)?;
            write_kv(out, &gguf)?;
            writeln!(out)?;
            write_tensors(out, &gguf)?;
        }
        Command::Kv => write_kv(out, &gguf)?,
        Command::Tensors => write_tensors(out, &gguf)?,
        Command::Hex {
            tensor,
            offset,
            len,
        } => {
            let (index, info) = find_tensor(&gguf, tensor)?;
            // A tensor of unknown type has no known size; let it run to the
            // end of the file so its bytes can still be inspected.
            let start = gguf.data_offset.saturating_add(info.offset);
            let end = n_bytes(info)
                .and_then(|n| start.checked_add(n))
                .unwrap_or(file_size.max(start));
            let range = start..end;
            let from = range.start.saturating_add(*offset).min(range.end);
            let to = from.saturating_add(*len).min(range.end).min(file_size);

            writeln!(
                out,
                "tensor {index}: {} {} {} ({} bytes at {:#x})",
                info.name,
                type_name(info.type_id),
                format_shape(&info.dims),
                format_opt(n_bytes(info)),
                range.start,
            )?;
            writeln!(
                out,
                "showing {:#x}..{:#x} ({} bytes)",
                from,
                to,
                to.saturating_sub(from)
            )?;
            let mut data = Vec::new();
            if to > from {
                file.seek(SeekFrom::Start(from))?;
                (&mut file).take(to - from).read_to_end(&mut data)?;
            }
            write_hex(out, &data, from)?;
        }
    }
    Ok(())
}

fn write_header(out: &mut impl Write, f: &RawHeader, file_size: u64) -> io::Result<()> {
    writeln!(out, "GGUF version  {}", f.version)?;
    writeln!(out, "file size     {file_size} bytes")?;
    writeln!(out, "metadata      {} entries", f.metadata.len())?;
    writeln!(out, "tensors       {}", f.tensors.len())?;
    writeln!(out, "alignment     {}", f.alignment)?;
    writeln!(out, "data offset   {:#x}", f.data_offset)
}

fn write_kv(out: &mut impl Write, f: &RawHeader) -> io::Result<()> {
    let key_width = f.metadata.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
    for (key, value) in &f.metadata {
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

fn write_tensors(out: &mut impl Write, f: &RawHeader) -> io::Result<()> {
    let idx_width = f.tensors.len().saturating_sub(1).to_string().len().max(3);
    writeln!(
        out,
        "{:>idx_width$}  {:<8}  {:<24}  {:>12}  {:>12}  {:>12}  {:>12}  name",
        "idx", "type", "shape", "elements", "bytes", "offset", "abs offset"
    )?;
    for (i, t) in f.tensors.iter().enumerate() {
        let abs = f
            .data_offset
            .checked_add(t.offset)
            .map(|a| format!("{a:#x}"));
        writeln!(
            out,
            "{i:>idx_width$}  {:<8}  {:<24}  {:>12}  {:>12}  {:>12}  {:>12}  {}",
            type_name(t.type_id),
            format_shape(&t.dims),
            format_opt(n_elements(t)),
            format_opt(n_bytes(t)),
            format!("{:#x}", t.offset),
            abs.as_deref().unwrap_or("?"),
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

fn find_tensor<'a>(f: &'a RawHeader, sel: &str) -> Result<(usize, &'a RawTensorInfo), String> {
    // Names win over indices, so a tensor literally named "3" is reachable.
    if let Some(found) = f.tensors.iter().enumerate().find(|(_, t)| t.name == sel) {
        return Ok(found);
    }
    sel.parse::<usize>()
        .ok()
        .and_then(|i| f.tensors.get(i).map(|t| (i, t)))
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
    fn computes_sizes_for_block_types() {
        let t = |dims: Vec<u64>, type_id| RawTensorInfo {
            name: "t".into(),
            dims,
            type_id,
            offset: 0,
        };
        assert_eq!(n_bytes(&t(vec![64, 10], 0)), Some(2560));
        // Q4_0: 256 elements = 8 blocks of 18 bytes.
        assert_eq!(n_bytes(&t(vec![64, 4], 2)), Some(8 * 18));
        assert_eq!(n_bytes(&t(vec![64], 30)), Some(128));
        // Innermost dimension not a whole number of Q8_0 blocks.
        assert_eq!(n_bytes(&t(vec![33, 32], 8)), None);
        assert_eq!(n_bytes(&t(vec![4], 999)), None);
        assert_eq!(type_name(999), "type#999");
    }

    #[test]
    fn finds_tensor_by_name_then_index() {
        let t = |name: &str| RawTensorInfo {
            name: name.into(),
            dims: vec![1],
            type_id: 0,
            offset: 0,
        };
        let f = RawHeader {
            version: 3,
            metadata: vec![],
            tensors: vec![t("a"), t("0")],
            alignment: 32,
            data_offset: 32,
        };
        assert_eq!(find_tensor(&f, "0").unwrap().0, 1);
        assert_eq!(find_tensor(&f, "a").unwrap().0, 0);
        assert_eq!(find_tensor(&f, "1").unwrap().1.name, "0");
        assert!(find_tensor(&f, "7").is_err());
    }
}

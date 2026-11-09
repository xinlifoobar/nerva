//! GGUF file header parsing.
//!
//! A GGUF file is a little-endian header (magic, version, metadata key/value
//! pairs, tensor info entries) followed by an aligned tensor data section. This
//! module reads the header only. Tensor data is located by
//! [`GgufFile::tensor_data_range`] and read by the caller, so a multi-GB model
//! never has to be loaded just to inspect it.
//!
//! Format reference: `docs/gguf.md` in the llama.cpp repository.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::ops::Range;
use std::path::Path;

/// `GGUF` as a little-endian `u32`.
const MAGIC: u32 = u32::from_le_bytes(*b"GGUF");

/// Alignment of the tensor data section when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Metadata key that overrides [`DEFAULT_ALIGNMENT`].
pub const ALIGNMENT_KEY: &str = "general.alignment";

/// ggml supports at most 4 dimensions; more means a corrupt file.
const MAX_DIMS: u32 = 4;

/// llama.cpp never writes nested arrays deeper than this. The limit exists so
/// a corrupt file cannot overflow the stack through recursion.
const MAX_ARRAY_DEPTH: usize = 4;

/// Upper bound on up-front `Vec` reservations. Counts come from the file and
/// may be garbage; larger collections still work, they just grow as they are
/// read, and a truncated file fails with EOF before memory runs out.
const MAX_PREALLOC: usize = 1 << 16;

/// Errors produced while parsing a GGUF header.
#[derive(Debug)]
pub enum GgufError {
    /// Underlying I/O failure, including a file that ends too early.
    Io(io::Error),
    /// The file does not start with the `GGUF` magic.
    BadMagic(u32),
    /// The version is not 2 or 3.
    UnsupportedVersion(u32),
    /// The file looks like a big-endian GGUF, which is not supported.
    BigEndian,
    /// A string is not valid UTF-8.
    InvalidUtf8,
    /// A metadata value has a type id outside the GGUF spec.
    UnknownValueType(u32),
    /// Arrays are nested deeper than [`MAX_ARRAY_DEPTH`].
    ArrayTooDeep,
    /// A tensor declares more than 4 dimensions.
    TooManyDims {
        /// Tensor name.
        tensor: String,
        /// Declared dimension count.
        n_dims: u32,
    },
    /// `general.alignment` is zero, not a power of two, or not an integer.
    InvalidAlignment,
    /// A size or offset computation overflowed `u64`.
    Overflow,
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                write!(f, "unexpected end of file (truncated GGUF?)")
            }
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::BadMagic(m) => write!(f, "not a GGUF file (magic {m:#010x})"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version {v} (supported: 2, 3)")
            }
            Self::BigEndian => write!(f, "big-endian GGUF files are not supported"),
            Self::InvalidUtf8 => write!(f, "string is not valid UTF-8"),
            Self::UnknownValueType(t) => write!(f, "unknown metadata value type {t}"),
            Self::ArrayTooDeep => write!(f, "metadata arrays nested too deeply"),
            Self::TooManyDims { tensor, n_dims } => {
                write!(
                    f,
                    "tensor {tensor:?} has {n_dims} dimensions (max {MAX_DIMS})"
                )
            }
            Self::InvalidAlignment => {
                write!(f, "{ALIGNMENT_KEY} must be a non-zero power of two")
            }
            Self::Overflow => write!(f, "size or offset overflows u64"),
        }
    }
}

impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Type id of a metadata value, as stored in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    /// `u8`
    U8,
    /// `i8`
    I8,
    /// `u16`
    U16,
    /// `i16`
    I16,
    /// `u32`
    U32,
    /// `i32`
    I32,
    /// `f32`
    F32,
    /// `bool`
    Bool,
    /// UTF-8 string
    String,
    /// Array of values of one type
    Array,
    /// `u64`
    U64,
    /// `i64`
    I64,
    /// `f64`
    F64,
}

impl ValueType {
    fn from_id(id: u32) -> Result<Self, GgufError> {
        Ok(match id {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return Err(GgufError::UnknownValueType(id)),
        })
    }

    /// Short lowercase name, e.g. `u32` or `string`.
    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::Bool => "bool",
            Self::String => "string",
            Self::Array => "array",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F64 => "f64",
        }
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    /// `u8`
    U8(u8),
    /// `i8`
    I8(i8),
    /// `u16`
    U16(u16),
    /// `i16`
    I16(i16),
    /// `u32`
    U32(u32),
    /// `i32`
    I32(i32),
    /// `f32`
    F32(f32),
    /// `bool`
    Bool(bool),
    /// UTF-8 string
    String(String),
    /// Array; `elem_type` is kept so empty arrays still report their type.
    Array {
        /// Declared element type.
        elem_type: ValueType,
        /// Elements, all of `elem_type`.
        values: Vec<MetadataValue>,
    },
    /// `u64`
    U64(u64),
    /// `i64`
    I64(i64),
    /// `f64`
    F64(f64),
}

impl MetadataValue {
    /// The value's type id.
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::U8(_) => ValueType::U8,
            Self::I8(_) => ValueType::I8,
            Self::U16(_) => ValueType::U16,
            Self::I16(_) => ValueType::I16,
            Self::U32(_) => ValueType::U32,
            Self::I32(_) => ValueType::I32,
            Self::F32(_) => ValueType::F32,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Array { .. } => ValueType::Array,
            Self::U64(_) => ValueType::U64,
            Self::I64(_) => ValueType::I64,
            Self::F64(_) => ValueType::F64,
        }
    }

    /// The value as `u64` if it is a non-negative integer of any width.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
}

/// A ggml tensor element type id.
///
/// Kept as a raw id so that files using types this crate does not know still
/// parse; only their byte size is unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlType(pub u32);

impl GgmlType {
    /// `F32`
    pub const F32: Self = Self(0);
    /// `F16`
    pub const F16: Self = Self(1);
    /// `Q4_0`
    pub const Q4_0: Self = Self(2);
    /// `Q8_0`
    pub const Q8_0: Self = Self(8);
    /// `BF16`
    pub const BF16: Self = Self(30);

    /// Name as used by llama.cpp, or `None` for an unknown id.
    pub fn name(self) -> Option<&'static str> {
        self.info().map(|(name, _, _)| name)
    }

    /// `(elements per block, bytes per block)`, or `None` for an unknown id.
    pub fn block_layout(self) -> Option<(u64, u64)> {
        self.info().map(|(_, elems, bytes)| (elems, bytes))
    }

    /// Mirrors `GGML_QUANT_SIZES` in llama.cpp's `gguf-py/gguf/constants.py`.
    fn info(self) -> Option<(&'static str, u64, u64)> {
        const QK_K: u64 = 256;
        Some(match self.0 {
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
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => write!(f, "type#{}", self.0),
        }
    }
}

/// One tensor info entry from the header.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// Tensor name, e.g. `blk.0.attn_q.weight`.
    pub name: String,
    /// Dimensions in ggml order: `dims[0]` is the innermost (contiguous) one.
    pub dims: Vec<u64>,
    /// Element type.
    pub ggml_type: GgmlType,
    /// Offset of the data, relative to [`GgufFile::data_offset`].
    pub offset: u64,
}

impl TensorInfo {
    /// Total number of elements, or `None` on overflow.
    pub fn n_elements(&self) -> Option<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }

    /// Size of the tensor data in bytes.
    ///
    /// `None` if the type is unknown, the innermost dimension is not a whole
    /// number of blocks, or the size overflows.
    pub fn n_bytes(&self) -> Option<u64> {
        let (block_elems, block_bytes) = self.ggml_type.block_layout()?;
        // ggml quantises along the innermost dimension, so only it must be
        // block-aligned; checking the total element count would accept
        // shapes llama.cpp rejects.
        let inner = self.dims.first().copied().unwrap_or(1);
        if inner % block_elems != 0 {
            return None;
        }
        (self.n_elements()? / block_elems).checked_mul(block_bytes)
    }
}

/// A parsed GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    /// Format version (2 or 3).
    pub version: u32,
    /// Metadata key/value pairs, in file order.
    pub metadata: Vec<(String, MetadataValue)>,
    /// Tensor info entries, in file order.
    pub tensors: Vec<TensorInfo>,
    /// Alignment of the tensor data section.
    pub alignment: u64,
    /// Absolute file offset where tensor data starts.
    pub data_offset: u64,
}

impl GgufFile {
    /// Opens and parses the header of the GGUF file at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        Self::read(BufReader::new(File::open(path)?))
    }

    /// Parses a GGUF header from `r`, which must be positioned at the start of
    /// the file.
    pub fn read<R: Read + Seek>(mut r: R) -> Result<Self, GgufError> {
        let magic = read_u32(&mut r)?;
        if magic != MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = read_u32(&mut r)?;
        // A big-endian writer stores a small version like 3 as 0x03000000.
        if version > 0xFFFF && version & 0xFFFF == 0 {
            return Err(GgufError::BigEndian);
        }
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let n_tensors = read_u64(&mut r)?;
        let n_kv = read_u64(&mut r)?;

        let mut metadata = Vec::with_capacity(prealloc(n_kv));
        for _ in 0..n_kv {
            let key = read_string(&mut r)?;
            let ty = ValueType::from_id(read_u32(&mut r)?)?;
            let value = read_value(&mut r, ty, 0)?;
            metadata.push((key, value));
        }

        let mut tensors = Vec::with_capacity(prealloc(n_tensors));
        for _ in 0..n_tensors {
            let name = read_string(&mut r)?;
            let n_dims = read_u32(&mut r)?;
            if n_dims > MAX_DIMS {
                return Err(GgufError::TooManyDims {
                    tensor: name,
                    n_dims,
                });
            }
            let dims = (0..n_dims)
                .map(|_| read_u64(&mut r))
                .collect::<io::Result<Vec<_>>>()?;
            let ggml_type = GgmlType(read_u32(&mut r)?);
            let offset = read_u64(&mut r)?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let alignment = match metadata.iter().find(|(k, _)| k == ALIGNMENT_KEY) {
            None => DEFAULT_ALIGNMENT,
            Some((_, v)) => v
                .as_u64()
                .filter(|a| a.is_power_of_two())
                .ok_or(GgufError::InvalidAlignment)?,
        };
        let header_end = r.stream_position()?;
        let data_offset = header_end
            .checked_next_multiple_of(alignment)
            .ok_or(GgufError::Overflow)?;

        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
        })
    }

    /// Looks up a metadata value by key.
    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata
            .iter()
            .find_map(|(k, v)| (k == key).then_some(v))
    }

    /// Absolute byte range of a tensor's data in the file.
    ///
    /// `None` if the tensor's size is unknown (see [`TensorInfo::n_bytes`]) or
    /// the range overflows.
    pub fn tensor_data_range(&self, tensor: &TensorInfo) -> Option<Range<u64>> {
        let start = self.data_offset.checked_add(tensor.offset)?;
        let end = start.checked_add(tensor.n_bytes()?)?;
        Some(start..end)
    }
}

fn prealloc(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX).min(MAX_PREALLOC)
}

fn read_array<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0u8; N];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    read_array(r).map(u32::from_le_bytes)
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    read_array(r).map(u64::from_le_bytes)
}

fn read_string(r: &mut impl Read) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    // `take` + `read_to_end` grows the buffer as bytes arrive, so a garbage
    // length on a short file fails with EOF instead of a huge allocation.
    let mut buf = Vec::with_capacity(prealloc(len));
    r.take(len).read_to_end(&mut buf)?;
    if buf.len() as u64 != len {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
    }
    String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
}

fn read_value(r: &mut impl Read, ty: ValueType, depth: usize) -> Result<MetadataValue, GgufError> {
    use MetadataValue as V;
    Ok(match ty {
        ValueType::U8 => V::U8(u8::from_le_bytes(read_array(r)?)),
        ValueType::I8 => V::I8(i8::from_le_bytes(read_array(r)?)),
        ValueType::U16 => V::U16(u16::from_le_bytes(read_array(r)?)),
        ValueType::I16 => V::I16(i16::from_le_bytes(read_array(r)?)),
        ValueType::U32 => V::U32(u32::from_le_bytes(read_array(r)?)),
        ValueType::I32 => V::I32(i32::from_le_bytes(read_array(r)?)),
        ValueType::F32 => V::F32(f32::from_le_bytes(read_array(r)?)),
        ValueType::Bool => V::Bool(u8::from_le_bytes(read_array(r)?) != 0),
        ValueType::String => V::String(read_string(r)?),
        ValueType::U64 => V::U64(u64::from_le_bytes(read_array(r)?)),
        ValueType::I64 => V::I64(i64::from_le_bytes(read_array(r)?)),
        ValueType::F64 => V::F64(f64::from_le_bytes(read_array(r)?)),
        ValueType::Array => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(GgufError::ArrayTooDeep);
            }
            let elem_type = ValueType::from_id(read_u32(r)?)?;
            let n = read_u64(r)?;
            let mut values = Vec::with_capacity(prealloc(n));
            for _ in 0..n {
                values.push(read_value(r, elem_type, depth + 1)?);
            }
            V::Array { elem_type, values }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Minimal GGUF writer, just enough to build test files in memory.
    #[derive(Default)]
    struct Writer {
        buf: Vec<u8>,
    }

    impl Writer {
        fn u32(&mut self, v: u32) -> &mut Self {
            self.buf.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn u64(&mut self, v: u64) -> &mut Self {
            self.buf.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn str(&mut self, s: &str) -> &mut Self {
            self.u64(s.len() as u64);
            self.buf.extend_from_slice(s.as_bytes());
            self
        }
        fn header(&mut self, version: u32, n_tensors: u64, n_kv: u64) -> &mut Self {
            self.u32(MAGIC).u32(version).u64(n_tensors).u64(n_kv)
        }
        fn value(&mut self, v: &MetadataValue) -> &mut Self {
            use MetadataValue as V;
            match v {
                V::U8(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::I8(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::U16(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::I16(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::U32(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::I32(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::F32(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::Bool(x) => self.buf.push(u8::from(*x)),
                V::String(s) => {
                    self.str(s);
                }
                V::U64(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::I64(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::F64(x) => self.buf.extend_from_slice(&x.to_le_bytes()),
                V::Array { elem_type, values } => {
                    self.u32(type_id(*elem_type)).u64(values.len() as u64);
                    for e in values {
                        self.value(e);
                    }
                }
            }
            self
        }
        fn kv(&mut self, key: &str, v: &MetadataValue) -> &mut Self {
            self.str(key).u32(type_id(v.value_type())).value(v)
        }
        fn tensor(&mut self, name: &str, dims: &[u64], ty: GgmlType, offset: u64) -> &mut Self {
            self.str(name).u32(dims.len() as u32);
            for &d in dims {
                self.u64(d);
            }
            self.u32(ty.0).u64(offset)
        }
        fn parse(&self) -> Result<GgufFile, GgufError> {
            GgufFile::read(Cursor::new(&self.buf))
        }
    }

    fn type_id(t: ValueType) -> u32 {
        (0..=12)
            .find(|&id| ValueType::from_id(id).ok() == Some(t))
            .expect("every ValueType has an id")
    }

    fn all_value_kinds() -> Vec<(&'static str, MetadataValue)> {
        use MetadataValue as V;
        vec![
            ("t.u8", V::U8(200)),
            ("t.i8", V::I8(-5)),
            ("t.u16", V::U16(60000)),
            ("t.i16", V::I16(-300)),
            ("t.u32", V::U32(4_000_000_000)),
            ("t.i32", V::I32(-70000)),
            ("t.f32", V::F32(1.5)),
            ("t.bool", V::Bool(true)),
            ("t.string", V::String("héllo".into())),
            ("t.u64", V::U64(u64::MAX)),
            ("t.i64", V::I64(i64::MIN)),
            ("t.f64", V::F64(-2.25)),
            (
                "t.nested",
                V::Array {
                    elem_type: ValueType::Array,
                    values: vec![
                        V::Array {
                            elem_type: ValueType::String,
                            values: vec![V::String("a".into()), V::String("bc".into())],
                        },
                        V::Array {
                            elem_type: ValueType::I32,
                            values: vec![],
                        },
                    ],
                },
            ),
        ]
    }

    #[test]
    fn round_trips_metadata_and_tensors() {
        let kvs = all_value_kinds();
        let mut w = Writer::default();
        w.header(3, 3, kvs.len() as u64);
        for (k, v) in &kvs {
            w.kv(k, v);
        }
        w.tensor("tok_embd.weight", &[64, 10], GgmlType::F32, 0)
            .tensor("blk.0.ffn.weight", &[64, 4], GgmlType::Q4_0, 2560)
            .tensor("norm.weight", &[64], GgmlType::BF16, 2560 + 144);
        let header_end = w.buf.len() as u64;

        let f = w.parse().unwrap();
        assert_eq!(f.version, 3);
        assert_eq!(f.metadata.len(), kvs.len());
        for ((k, v), (ek, ev)) in f.metadata.iter().zip(&kvs) {
            assert_eq!(k, ek);
            assert_eq!(v, ev);
        }
        assert_eq!(
            f.get("t.string"),
            Some(&MetadataValue::String("héllo".into()))
        );
        assert_eq!(f.get("missing"), None);

        assert_eq!(f.alignment, DEFAULT_ALIGNMENT);
        assert_eq!(f.data_offset, header_end.next_multiple_of(32));
        assert_eq!(f.data_offset % 32, 0);

        let t = &f.tensors;
        assert_eq!(t[0].name, "tok_embd.weight");
        assert_eq!(t[0].dims, vec![64, 10]);
        assert_eq!(t[0].n_elements(), Some(640));
        assert_eq!(t[0].n_bytes(), Some(2560));
        // Q4_0: 256 elements = 8 blocks of 18 bytes.
        assert_eq!(t[1].n_bytes(), Some(8 * 18));
        assert_eq!(t[2].n_bytes(), Some(128));
        assert_eq!(
            f.tensor_data_range(&t[1]),
            Some(f.data_offset + 2560..f.data_offset + 2560 + 144)
        );
    }

    #[test]
    fn honours_custom_alignment() {
        let mut w = Writer::default();
        w.header(2, 0, 1).kv(ALIGNMENT_KEY, &MetadataValue::U32(64));
        let f = w.parse().unwrap();
        assert_eq!(f.version, 2);
        assert_eq!(f.alignment, 64);
        assert_eq!(f.data_offset, (w.buf.len() as u64).next_multiple_of(64));
    }

    #[test]
    fn rejects_bad_alignment() {
        let mut w = Writer::default();
        w.header(3, 0, 1).kv(ALIGNMENT_KEY, &MetadataValue::U32(48));
        assert!(matches!(w.parse(), Err(GgufError::InvalidAlignment)));
    }

    #[test]
    fn unknown_type_and_misaligned_shape_have_no_size() {
        let unknown = TensorInfo {
            name: "x".into(),
            dims: vec![4],
            ggml_type: GgmlType(999),
            offset: 0,
        };
        assert_eq!(unknown.n_bytes(), None);
        assert_eq!(unknown.ggml_type.to_string(), "type#999");

        let misaligned = TensorInfo {
            ggml_type: GgmlType::Q8_0,
            dims: vec![33, 32],
            ..unknown
        };
        assert_eq!(misaligned.n_bytes(), None);
    }

    #[test]
    fn rejects_bad_magic() {
        let err = GgufFile::read(Cursor::new(b"GGML\x03\0\0\0")).unwrap_err();
        assert!(matches!(err, GgufError::BadMagic(_)));
    }

    #[test]
    fn rejects_old_and_big_endian_versions() {
        let mut w = Writer::default();
        w.header(1, 0, 0);
        assert!(matches!(w.parse(), Err(GgufError::UnsupportedVersion(1))));

        let mut w = Writer::default();
        w.header(3u32.swap_bytes(), 0, 0);
        assert!(matches!(w.parse(), Err(GgufError::BigEndian)));
    }

    #[test]
    fn truncated_file_is_eof() {
        let mut w = Writer::default();
        w.header(3, 1, 0).tensor("t", &[8], GgmlType::F32, 0);
        w.buf.truncate(w.buf.len() - 3);
        match w.parse() {
            Err(GgufError::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof),
            other => panic!("expected EOF, got {other:?}"),
        }
    }

    #[test]
    fn huge_string_length_fails_without_allocating() {
        let mut w = Writer::default();
        w.header(3, 0, 1).u64(u64::MAX).u32(0);
        assert!(matches!(w.parse(), Err(GgufError::Io(_))));
    }

    #[test]
    fn rejects_unknown_value_type() {
        let mut w = Writer::default();
        w.header(3, 0, 1).str("k").u32(13);
        assert!(matches!(w.parse(), Err(GgufError::UnknownValueType(13))));
    }

    #[test]
    fn rejects_too_many_dims_and_deep_arrays() {
        let mut w = Writer::default();
        w.header(3, 1, 0)
            .tensor("t", &[1, 1, 1, 1, 1], GgmlType::F32, 0);
        assert!(matches!(
            w.parse(),
            Err(GgufError::TooManyDims { n_dims: 5, .. })
        ));

        let mut w = Writer::default();
        w.header(3, 0, 1).str("k").u32(9);
        for _ in 0..=MAX_ARRAY_DEPTH {
            w.u32(9).u64(1);
        }
        assert!(matches!(w.parse(), Err(GgufError::ArrayTooDeep)));
    }

    #[test]
    fn rejects_invalid_utf8() {
        let mut w = Writer::default();
        w.header(3, 0, 1).u64(2);
        w.buf.extend_from_slice(&[0xff, 0xfe]);
        assert!(matches!(w.parse(), Err(GgufError::InvalidUtf8)));
    }
}

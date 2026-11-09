//! Reading GGUF model files.
//!
//! GGUF is a little-endian binary format: a header, a list of typed metadata
//! key/value pairs, a tensor index, and then the tensor data, aligned so it can
//! be memory-mapped and used in place. The layout is simple enough that we parse
//! it ourselves instead of adding a dependency.
//!
//! Spec: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::error::{Error, Result};

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

/// A ggml tensor element type, as stored in a GGUF tensor index entry.
///
/// Every type ggml defines is accepted, so any GGUF file can be opened and
/// inspected. Whether this engine can compute with a type is a separate
/// question, answered by [`TensorInfo::dtype`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlType {
    id: u32,
    name: &'static str,
    block_size: u64,
    type_size: u64,
}

impl GgmlType {
    /// 32-bit float.
    pub const F32: GgmlType = GgmlType::known(0);
    /// IEEE 754 half precision.
    pub const F16: GgmlType = GgmlType::known(1);
    /// bfloat16.
    pub const BF16: GgmlType = GgmlType::known(30);

    /// For the constants above; evaluated at compile time, so a wrong id fails
    /// the build rather than panicking at run time.
    const fn known(id: u32) -> Self {
        match GgmlType::from_id(id) {
            Some(t) => t,
            None => panic!("not a ggml type id"),
        }
    }

    /// Looks up a ggml type id (`enum ggml_type` in ggml.h). `None` for ids
    /// ggml does not define.
    pub const fn from_id(id: u32) -> Option<Self> {
        // (name, elements per block, bytes per block), mirroring
        // `GGML_QUANT_SIZES` in llama.cpp's gguf-py/gguf/constants.py.
        const QK_K: u64 = 256;
        let (name, block_size, type_size) = match id {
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
        };
        Some(GgmlType {
            id,
            name,
            block_size,
            type_size,
        })
    }

    /// The ggml type id.
    pub fn id(self) -> u32 {
        self.id
    }

    /// The name llama.cpp uses, e.g. `BF16` or `Q4_K`.
    pub fn name(self) -> &'static str {
        self.name
    }

    /// Elements per block: 1 for plain types, 32 or 256 for most quantised ones.
    pub fn block_size(self) -> u64 {
        self.block_size
    }

    /// Bytes per block.
    pub fn type_size(self) -> u64 {
        self.type_size
    }
}

impl GgmlType {
    /// The engine type this GGUF type maps to, if the engine can compute with
    /// it. The mapping lives on the GGUF side so that [`TensorType`] stays
    /// independent of any one file format.
    pub fn tensor_type(self) -> Option<TensorType> {
        match self {
            GgmlType::F32 => Some(TensorType::F32),
            GgmlType::F16 => Some(TensorType::F16),
            GgmlType::BF16 => Some(TensorType::BF16),
            _ => None,
        }
    }
}

impl std::fmt::Display for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

/// Element type of a tensor this engine can compute with.
///
/// This is the engine's own type, not a file-format type: each format maps
/// its types onto it (GGUF through [`GgmlType::tensor_type`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorType {
    /// 32-bit float.
    F32,
    /// IEEE 754 half precision.
    F16,
    /// bfloat16.
    BF16,
}

impl TensorType {
    /// Size of one element in bytes.
    pub fn element_size(self) -> usize {
        match self {
            TensorType::F32 => 4,
            TensorType::F16 | TensorType::BF16 => 2,
        }
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `uint8`.
    U8(u8),
    /// `int8`.
    I8(i8),
    /// `uint16`.
    U16(u16),
    /// `int16`.
    I16(i16),
    /// `uint32`.
    U32(u32),
    /// `int32`.
    I32(i32),
    /// `uint64`.
    U64(u64),
    /// `int64`.
    I64(i64),
    /// `float32`.
    F32(f32),
    /// `float64`.
    F64(f64),
    /// `bool`.
    Bool(bool),
    /// UTF-8 string.
    String(String),
    /// Array of values of one type.
    Array(Vec<Value>),
}

impl Value {
    /// The value as an unsigned integer, if it is a non-negative integer of any width.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as a float, if it is a float.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v.into()),
            Value::F64(v) => Some(v),
            _ => None,
        }
    }

    /// The value as a string slice, if it is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
}

/// Where a tensor lives in the file and what it holds.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// Tensor name, e.g. `blk.0.attn_q.weight`.
    pub name: String,
    /// Element type, as stored. See [`TensorInfo::dtype`] for whether the
    /// engine supports it.
    pub ggml_type: GgmlType,
    /// Dimensions, innermost (contiguous) first, as GGUF stores them. A PyTorch
    /// weight of shape `[out, in]` has `dims == [in, out]`.
    pub dims: Vec<u64>,
    /// Absolute byte offset of the data in the file. Private so that only the
    /// parser, which checked it against the file length, can set it.
    offset: usize,
    /// Size of the data in bytes.
    size: usize,
}

impl TensorInfo {
    /// Absolute byte offset of the data in the file.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Size of the data in bytes.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The element type, if this engine can compute with it.
    pub fn dtype(&self) -> Result<TensorType> {
        self.ggml_type
            .tensor_type()
            .ok_or_else(|| Error::UnsupportedTensorType {
                tensor: self.name.clone(),
                type_id: self.ggml_type.id(),
            })
    }
}

/// Parsed header of a GGUF file: metadata and tensor index, both in file order.
#[derive(Debug, Clone)]
pub struct Header {
    version: u32,
    alignment: u64,
    data_offset: u64,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    /// Tensor name to position in `tensors`.
    index: HashMap<String, usize>,
}

impl Header {
    /// Parses the header of a GGUF file held in `bytes` and checks that every
    /// tensor has a known ggml type, is aligned, and lies inside `bytes`.
    ///
    /// Layout, all little-endian. A string is a `u64` byte length followed by
    /// that many UTF-8 bytes, with no terminator.
    ///
    /// ```text
    /// magic          4 bytes, "GGUF"
    /// version        u32, 2 or 3
    /// tensor_count   u64
    /// kv_count       u64
    ///
    /// kv_count times:
    ///   key          string
    ///   value_type   u32 (0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32,
    ///                     7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64)
    ///   value        sized by value_type; an array is
    ///                u32 item type, u64 count, then the items
    ///
    /// tensor_count times:
    ///   name         string
    ///   n_dims       u32
    ///   dims         u64 × n_dims, innermost (contiguous) dimension first
    ///   type         u32, a ggml type id (0 F32, 1 F16, 30 BF16, ...)
    ///   offset       u64, from the start of the data section
    ///
    /// padding        zeros up to a multiple of general.alignment (default 32)
    /// data section   tensor data; every offset is also a multiple of the alignment
    /// ```
    ///
    /// Only the metadata and the tensor index are read here. Tensor data is
    /// left in place, so parsing never touches the bulk of the file.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader { bytes, pos: 0 };
        if r.take(4)? != MAGIC {
            return Err(Error::invalid_gguf("bad magic"));
        }
        let version = r.u32()?;
        // v1 used 32-bit counts; v2 and v3 have the same little-endian layout
        // (v3 only added big-endian files, which we do not accept).
        if !(2..=3).contains(&version) {
            return Err(Error::invalid_gguf(format!(
                "unsupported version {version}"
            )));
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;

        let mut metadata: Vec<(String, Value)> = Vec::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            let type_id = r.u32()?;
            let value = r.value(type_id)?;
            // Lookups return the first match, so a repeated key would be
            // ambiguous; llama.cpp rejects these files too.
            if metadata.iter().any(|(k, _)| *k == key) {
                return Err(Error::invalid_gguf(format!(
                    "duplicate metadata key `{key}`"
                )));
            }
            metadata.push((key, value));
        }

        let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v)) => v
                .as_u64()
                .filter(|a| a.is_power_of_two())
                .ok_or_else(|| Error::invalid_gguf("general.alignment must be a power of two"))?,
            None => DEFAULT_ALIGNMENT,
        };

        let mut entries = Vec::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 4 {
                return Err(Error::invalid_gguf(format!(
                    "tensor `{name}` has {n_dims} dimensions"
                )));
            }
            let dims = (0..n_dims).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let type_id = r.u32()?;
            let offset = r.u64()?;
            entries.push((name, dims, type_id, offset));
        }

        let data_offset = (r.pos as u64).next_multiple_of(alignment);
        let mut tensors = Vec::new();
        let mut index = HashMap::new();
        for (name, dims, type_id, offset) in entries {
            let ggml_type = GgmlType::from_id(type_id).ok_or_else(|| {
                Error::invalid_gguf(format!("tensor `{name}` has unknown ggml type {type_id}"))
            })?;
            if offset % alignment != 0 {
                return Err(Error::invalid_gguf(format!(
                    "tensor `{name}` is not aligned"
                )));
            }
            // ggml quantises along the innermost dimension, so it must hold a
            // whole number of blocks.
            if dims.first().copied().unwrap_or(1) % ggml_type.block_size() != 0 {
                return Err(Error::invalid_gguf(format!(
                    "tensor `{name}`: innermost dimension is not a multiple of the {ggml_type} block size"
                )));
            }
            let elements = dims
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                .ok_or_else(|| Error::invalid_gguf(format!("tensor `{name}` is too large")))?;
            let size = (elements / ggml_type.block_size())
                .checked_mul(ggml_type.type_size())
                .ok_or_else(|| Error::invalid_gguf(format!("tensor `{name}` is too large")))?;
            let start = data_offset
                .checked_add(offset)
                .ok_or_else(|| Error::invalid_gguf(format!("tensor `{name}` offset overflows")))?;
            let end = start
                .checked_add(size)
                .ok_or_else(|| Error::invalid_gguf(format!("tensor `{name}` offset overflows")))?;
            if end > bytes.len() as u64 {
                return Err(Error::invalid_gguf(format!(
                    "tensor `{name}` extends past end of file"
                )));
            }
            if index.insert(name.clone(), tensors.len()).is_some() {
                return Err(Error::invalid_gguf(format!("duplicate tensor `{name}`")));
            }
            tensors.push(TensorInfo {
                name,
                ggml_type,
                dims,
                // Both fit in usize: they are bounded by `bytes.len()`.
                offset: start as usize,
                size: size as usize,
            });
        }

        Ok(Header {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            index,
        })
    }

    /// Format version (2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Alignment of the data section (`general.alignment`, default 32).
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Absolute byte offset where the data section starts.
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Metadata key/value pairs, in file order.
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// A metadata value, by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find_map(|(k, v)| (k == key).then_some(v))
    }

    /// Tensor index entries, in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Index entry of a tensor, by name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// A metadata value that must be present and be a non-negative integer.
    pub fn require_u64(&self, key: &str) -> Result<u64> {
        self.get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::MissingMetadata(key.into()))
    }

    /// A metadata value that must be present and be a float.
    pub fn require_f32(&self, key: &str) -> Result<f32> {
        self.get(key)
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| Error::MissingMetadata(key.into()))
    }

    /// A metadata value that must be present and be a string.
    pub fn require_str(&self, key: &str) -> Result<&str> {
        self.get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| Error::MissingMetadata(key.into()))
    }

    /// A tensor the model needs: it must exist, have `shape` (given outermost
    /// dimension first, `[rows, cols]` for a matrix, as PyTorch writes it), and
    /// have a type this engine can compute with.
    ///
    /// GGUF stores dimensions innermost first, so a `[rows, cols]` matrix has
    /// `dims == [cols, rows]`. Callers never need to know that; a mismatch is
    /// reported in GGUF order, matching what GGUF tools print.
    pub fn require_tensor(&self, name: &str, shape: &[u64]) -> Result<&TensorInfo> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| Error::MissingTensor(name.into()))?;
        if !info.dims.iter().eq(shape.iter().rev()) {
            return Err(Error::ShapeMismatch {
                tensor: name.into(),
                expected: shape.iter().rev().copied().collect(),
                actual: info.dims.clone(),
            });
        }
        info.dtype()?;
        Ok(info)
    }
}

/// A memory-mapped GGUF file.
pub struct GgufFile {
    mmap: Mmap,
    header: Header,
}

impl GgufFile {
    /// Memory-maps and parses the file at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only and we only hand out `&[u8]` views of
        // it. Like every mmap-based loader we assume nobody truncates or rewrites
        // the model file while it is loaded; doing so is a user error that can
        // crash the process, which we accept to avoid copying gigabytes of weights.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        let header = Header::parse(&mmap)?;
        Ok(GgufFile { mmap, header })
    }

    /// The parsed header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Size of the file in bytes.
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    /// Whether the file is empty. Always false for a parsed file; provided
    /// alongside [`GgufFile::len`] by convention.
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// See [`Header::require_u64`].
    pub fn require_u64(&self, key: &str) -> Result<u64> {
        self.header.require_u64(key)
    }

    /// See [`Header::require_f32`].
    pub fn require_f32(&self, key: &str) -> Result<f32> {
        self.header.require_f32(key)
    }

    /// See [`Header::require_str`].
    pub fn require_str(&self, key: &str) -> Result<&str> {
        self.header.require_str(key)
    }

    /// See [`Header::require_tensor`].
    pub fn require_tensor(&self, name: &str, shape: &[u64]) -> Result<&TensorInfo> {
        self.header.require_tensor(name, shape)
    }

    /// See [`Header::tensor_info`].
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.header.tensor_info(name)
    }

    /// The raw data of the tensor that `info` describes.
    ///
    /// # Panics
    ///
    /// If `info` comes from another file. It must be one returned by this file's
    /// [`GgufFile::tensor_info`], whose range the parser already checked.
    pub fn data(&self, info: &TensorInfo) -> &[u8] {
        &self.mmap[info.offset..info.offset + info.size]
    }

    /// Looks up a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let info = self.header.tensor_info(name)?;
        Some(TensorView {
            ggml_type: info.ggml_type,
            dims: &info.dims,
            data: self.data(info),
        })
    }
}

/// A borrowed view of one tensor's data inside a [`GgufFile`].
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    /// Element type.
    pub ggml_type: GgmlType,
    /// Dimensions, innermost first.
    pub dims: &'a [u64],
    /// Raw little-endian bytes.
    pub data: &'a [u8],
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| Error::invalid_gguf("unexpected end of file"))?;
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn len(&mut self) -> Result<usize> {
        let n = self.u64()?;
        // A length can never exceed the bytes left, which also stops a corrupt
        // length from triggering a huge allocation.
        usize::try_from(n)
            .ok()
            .filter(|n| *n <= self.bytes.len() - self.pos)
            .ok_or_else(|| Error::invalid_gguf("length exceeds file size"))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec())
            .map_err(|_| Error::invalid_gguf("string is not UTF-8"))
    }

    fn value(&mut self, type_id: u32) -> Result<Value> {
        Ok(match type_id {
            0 => Value::U8(u8::from_le_bytes(self.array()?)),
            1 => Value::I8(i8::from_le_bytes(self.array()?)),
            2 => Value::U16(u16::from_le_bytes(self.array()?)),
            3 => Value::I16(i16::from_le_bytes(self.array()?)),
            4 => Value::U32(u32::from_le_bytes(self.array()?)),
            5 => Value::I32(i32::from_le_bytes(self.array()?)),
            6 => Value::F32(f32::from_le_bytes(self.array()?)),
            7 => match self.array::<1>()?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => return Err(Error::invalid_gguf(format!("invalid bool {b}"))),
            },
            8 => Value::String(self.string()?),
            9 => {
                let item_type = self.u32()?;
                if item_type == 9 {
                    // Nested arrays are allowed by the spec but never used by
                    // llama.cpp; rejecting them bounds recursion depth.
                    return Err(Error::invalid_gguf("nested arrays are not supported"));
                }
                let n = self.len()?;
                let items = (0..n)
                    .map(|_| self.value(item_type))
                    .collect::<Result<Vec<_>>>()?;
                Value::Array(items)
            }
            10 => Value::U64(u64::from_le_bytes(self.array()?)),
            11 => Value::I64(i64::from_le_bytes(self.array()?)),
            12 => Value::F64(f64::from_le_bytes(self.array()?)),
            t => return Err(Error::invalid_gguf(format!("unknown metadata type {t}"))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds GGUF files in memory for tests.
    struct Builder {
        version: u32,
        kvs: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl Builder {
        fn new() -> Self {
            Builder {
                version: 3,
                kvs: Vec::new(),
                tensors: Vec::new(),
            }
        }

        fn kv(mut self, key: &str, type_id: u32, payload: Vec<u8>) -> Self {
            self.kvs.push((key.into(), type_id, payload));
            self
        }

        fn tensor(mut self, name: &str, dims: &[u64], type_id: u32, data: Vec<u8>) -> Self {
            self.tensors
                .push((name.into(), dims.to_vec(), type_id, data));
            self
        }

        fn build(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&self.version.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for (key, type_id, payload) in &self.kvs {
                put_str(&mut out, key);
                out.extend_from_slice(&type_id.to_le_bytes());
                out.extend_from_slice(payload);
            }
            let mut offset = 0u64;
            let mut offsets = Vec::new();
            for (name, dims, type_id, data) in &self.tensors {
                put_str(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&type_id.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
                offsets.push(offset);
                offset = (offset + data.len() as u64).next_multiple_of(DEFAULT_ALIGNMENT);
            }
            out.resize(out.len().next_multiple_of(DEFAULT_ALIGNMENT as usize), 0);
            let data_start = out.len();
            for ((_, _, _, data), off) in self.tensors.iter().zip(offsets) {
                out.resize(data_start + off as usize, 0);
                out.extend_from_slice(data);
            }
            out
        }
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn str_payload(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        put_str(&mut v, s);
        v
    }

    fn sample() -> Builder {
        let mut arr = 4u32.to_le_bytes().to_vec();
        arr.extend_from_slice(&2u64.to_le_bytes());
        arr.extend_from_slice(&7u32.to_le_bytes());
        arr.extend_from_slice(&9u32.to_le_bytes());
        Builder::new()
            .kv("general.architecture", 8, str_payload("qwen3"))
            .kv("x.count", 4, 28u32.to_le_bytes().to_vec())
            .kv("x.eps", 6, 1e-6f32.to_le_bytes().to_vec())
            .kv("x.flag", 7, vec![1])
            .kv("x.list", 9, arr)
            .tensor(
                "a",
                &[3],
                0,
                [1.0f32, 2.0, 3.0]
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect(),
            )
            .tensor(
                "b",
                &[2, 2],
                30,
                vec![0x80, 0x3f, 0, 0x40, 0x40, 0x40, 0x80, 0x40],
            )
    }

    #[test]
    fn parses_metadata_and_tensors() {
        let bytes = sample().build();
        let h = Header::parse(&bytes).unwrap();
        assert_eq!(h.version(), 3);
        assert_eq!(h.alignment(), DEFAULT_ALIGNMENT);
        assert_eq!(
            h.get("general.architecture").unwrap().as_str(),
            Some("qwen3")
        );
        assert_eq!(h.get("x.count").unwrap().as_u64(), Some(28));
        assert_eq!(h.get("x.eps").unwrap().as_f64(), Some(f64::from(1e-6f32)));
        assert_eq!(h.get("x.flag"), Some(&Value::Bool(true)));
        assert_eq!(
            h.get("x.list"),
            Some(&Value::Array(vec![Value::U32(7), Value::U32(9)]))
        );
        assert_eq!(h.get("x.nope"), None);

        let a = h.tensor_info("a").unwrap();
        assert_eq!(
            (a.dtype().unwrap(), a.dims.as_slice(), a.size()),
            (TensorType::F32, &[3][..], 12)
        );
        // The first tensor's data starts right at the data section.
        assert_eq!(a.offset() as u64, h.data_offset());
        assert_eq!(&bytes[a.offset()..a.offset() + 4], &1.0f32.to_le_bytes());
        let b = h.tensor_info("b").unwrap();
        assert_eq!(
            (b.dtype().unwrap(), b.dims.as_slice(), b.size()),
            (TensorType::BF16, &[2, 2][..], 8)
        );
        assert_eq!(b.offset() % 32, 0);
        assert_eq!(&bytes[b.offset()..b.offset() + 2], &[0x80, 0x3f]);
    }

    #[test]
    fn keeps_file_order() {
        let h = Header::parse(&sample().build()).unwrap();
        let keys: Vec<&str> = h.metadata().iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "general.architecture",
                "x.count",
                "x.eps",
                "x.flag",
                "x.list"
            ]
        );
        let names: Vec<&str> = h.tensors().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = sample().build();
        bytes[0] = b'X';
        assert!(matches!(Header::parse(&bytes), Err(Error::InvalidGguf(_))));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut b = sample();
        b.version = 1;
        assert!(matches!(
            Header::parse(&b.build()),
            Err(Error::InvalidGguf(_))
        ));
    }

    #[test]
    fn rejects_truncated_file() {
        let bytes = sample().build();
        for len in [0, 10, 40, bytes.len() - 1] {
            assert!(
                matches!(Header::parse(&bytes[..len]), Err(Error::InvalidGguf(_))),
                "len {len}"
            );
        }
    }

    #[test]
    fn quantised_tensors_parse_but_are_not_computable() {
        // Q4_0 (type 2): 64 elements = 2 blocks of 18 bytes. Q4_K (type 12):
        // one 256-element block of 144 bytes.
        let bytes = Builder::new()
            .tensor("q", &[64], 2, vec![0; 36])
            .tensor("k", &[256], 12, vec![0; 144])
            .build();
        let h = Header::parse(&bytes).unwrap();
        let q = h.tensor_info("q").unwrap();
        assert_eq!((q.ggml_type.name(), q.size()), ("Q4_0", 36));
        assert_eq!(h.tensor_info("k").unwrap().size(), 144);
        // Loading a model still fails on them, with the same error as before.
        assert!(matches!(
            h.require_tensor("q", &[64]),
            Err(Error::UnsupportedTensorType { type_id: 2, .. })
        ));
    }

    #[test]
    fn supported_types_agree_with_ggml_sizes() {
        for t in [GgmlType::F32, GgmlType::F16, GgmlType::BF16] {
            let dtype = t.tensor_type().unwrap();
            assert_eq!(t.block_size(), 1, "{t}");
            assert_eq!(t.type_size(), dtype.element_size() as u64, "{t}");
        }
        assert_eq!(GgmlType::from_id(2).unwrap().tensor_type(), None);
    }

    #[test]
    fn rejects_unknown_type_and_partial_blocks() {
        let unknown = Builder::new().tensor("u", &[4], 999, vec![0; 4]).build();
        assert!(matches!(
            Header::parse(&unknown),
            Err(Error::InvalidGguf(_))
        ));
        // 33 is not a whole number of 32-element Q8_0 blocks.
        let partial = Builder::new().tensor("p", &[33], 8, vec![0; 68]).build();
        assert!(matches!(
            Header::parse(&partial),
            Err(Error::InvalidGguf(_))
        ));
    }

    #[test]
    fn rejects_duplicate_keys() {
        let bytes = Builder::new()
            .kv("k", 4, 1u32.to_le_bytes().to_vec())
            .kv("k", 4, 2u32.to_le_bytes().to_vec())
            .build();
        assert!(matches!(Header::parse(&bytes), Err(Error::InvalidGguf(_))));
    }

    #[test]
    fn rejects_huge_length() {
        let bytes = Builder::new()
            .kv("s", 8, u64::MAX.to_le_bytes().to_vec())
            .build();
        assert!(matches!(Header::parse(&bytes), Err(Error::InvalidGguf(_))));
    }

    #[test]
    fn require_returns_typed_values() {
        let h = Header::parse(&sample().build()).unwrap();
        assert_eq!(h.require_str("general.architecture").unwrap(), "qwen3");
        assert_eq!(h.require_u64("x.count").unwrap(), 28);
        assert_eq!(h.require_f32("x.eps").unwrap(), 1e-6);
    }

    #[test]
    fn require_rejects_missing_keys_and_wrong_types() {
        fn missing<T>(r: Result<T>, key: &str) -> bool {
            matches!(r, Err(Error::MissingMetadata(k)) if k == key)
        }
        let h = Header::parse(&sample().build()).unwrap();
        assert!(missing(h.require_u64("x.nope"), "x.nope"));
        assert!(missing(h.require_f32("x.nope"), "x.nope"));
        assert!(missing(h.require_str("x.nope"), "x.nope"));
        // Present, but not the requested type.
        assert!(missing(h.require_u64("x.eps"), "x.eps"));
        assert!(missing(h.require_f32("x.count"), "x.count"));
        assert!(missing(h.require_str("x.flag"), "x.flag"));
        assert!(missing(h.require_u64("x.list"), "x.list"));
    }

    #[test]
    fn require_tensor_takes_outermost_first() {
        let h = Header::parse(&sample().build()).unwrap();
        // "a" is stored with dims [3]; "b" with dims [2, 2].
        assert_eq!(h.require_tensor("a", &[3]).unwrap().dims, [3]);
        assert_eq!(
            h.require_tensor("b", &[2, 2]).unwrap().dtype().unwrap(),
            TensorType::BF16
        );

        let wide = Builder::new().tensor("w", &[4, 2], 0, vec![0; 32]).build();
        let h = Header::parse(&wide).unwrap();
        // GGUF dims [4, 2] mean 2 rows of 4.
        assert!(h.require_tensor("w", &[2, 4]).is_ok());
        assert!(matches!(
            h.require_tensor("w", &[4, 2]),
            Err(Error::ShapeMismatch { expected, actual, .. })
                if expected == [2, 4] && actual == [4, 2]
        ));
    }

    #[test]
    fn require_tensor_rejects_missing_and_wrong_rank() {
        let h = Header::parse(&sample().build()).unwrap();
        assert!(matches!(
            h.require_tensor("nope", &[3]),
            Err(Error::MissingTensor(n)) if n == "nope"
        ));
        assert!(matches!(
            h.require_tensor("a", &[3, 1]),
            Err(Error::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn checks_alignment() {
        let with_alignment = |type_id, payload: Vec<u8>| {
            Builder::new()
                .kv("general.alignment", type_id, payload)
                .build()
        };

        assert!(Header::parse(&with_alignment(4, 64u32.to_le_bytes().to_vec())).is_ok());
        for bad in [
            with_alignment(4, 0u32.to_le_bytes().to_vec()),
            with_alignment(4, 48u32.to_le_bytes().to_vec()),
            with_alignment(5, (-32i32).to_le_bytes().to_vec()),
            with_alignment(8, str_payload("32")),
        ] {
            assert!(matches!(Header::parse(&bad), Err(Error::InvalidGguf(_))));
        }
    }
}

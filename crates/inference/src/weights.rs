//! Format-independent model weights.
//!
//! The engine sees a model only through [`ModelSource`]: metadata values and
//! weight [`Tensor`]s looked up by name. Each file format implements the trait
//! ([`GgufFile`](crate::gguf::GgufFile) today), so nothing past loading
//! depends on how the weights were stored.

use std::ops::Range;
use std::sync::Arc;

use crate::error::{Error, Result};

/// Element type of a tensor this engine can compute with.
///
/// This is the engine's own type, not a file-format type: each format maps
/// its types onto it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorType {
    /// 32-bit float.
    F32,
    /// IEEE 754 half precision.
    F16,
    /// bfloat16.
    BF16,
    /// 8-bit blocks of 32 elements: an f16 scale `d`, then 32 `i8` values
    /// `q`. Element value `d * q`.
    Q8_0,
    /// 4-bit blocks of 32 elements: an f16 scale `d`, then 16 bytes whose low
    /// nibbles hold elements 0–15 and high nibbles elements 16–31. Element
    /// value `d * (q - 8)`.
    Q4_0,
}

impl TensorType {
    /// Elements per block: 1 for plain floats, 32 for the quantised types.
    pub fn block_size(self) -> usize {
        match self {
            TensorType::F32 | TensorType::F16 | TensorType::BF16 => 1,
            TensorType::Q8_0 | TensorType::Q4_0 => 32,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            TensorType::F32 => 4,
            TensorType::F16 | TensorType::BF16 => 2,
            TensorType::Q8_0 => 34,
            TensorType::Q4_0 => 18,
        }
    }

    /// Bytes that hold `n` elements. `None` if `n` is not a whole number of
    /// blocks, or the size overflows.
    pub fn bytes_for(self, n: usize) -> Option<usize> {
        if !n.is_multiple_of(self.block_size()) {
            return None;
        }
        (n / self.block_size()).checked_mul(self.block_bytes())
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

    /// The value as a bool, if it is a bool.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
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

/// A metadata value does not have the type it was converted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrongValueType;

impl TryFrom<&Value> for u64 {
    type Error = WrongValueType;

    /// Accepts a non-negative integer of any width.
    fn try_from(v: &Value) -> std::result::Result<Self, WrongValueType> {
        v.as_u64().ok_or(WrongValueType)
    }
}

impl TryFrom<&Value> for f32 {
    type Error = WrongValueType;

    /// Accepts `F32`, and `F64` rounded to `f32`.
    fn try_from(v: &Value) -> std::result::Result<Self, WrongValueType> {
        v.as_f64().map(|v| v as f32).ok_or(WrongValueType)
    }
}

impl<'a> TryFrom<&'a Value> for &'a str {
    type Error = WrongValueType;

    fn try_from(v: &'a Value) -> std::result::Result<Self, WrongValueType> {
        v.as_str().ok_or(WrongValueType)
    }
}

impl TryFrom<&Value> for Vec<u64> {
    type Error = WrongValueType;

    /// Accepts an array whose elements all convert to `u64`.
    fn try_from(v: &Value) -> std::result::Result<Self, WrongValueType> {
        match v {
            Value::Array(items) => items.iter().map(u64::try_from).collect(),
            _ => Err(WrongValueType),
        }
    }
}

impl TryFrom<&Value> for Vec<bool> {
    type Error = WrongValueType;

    /// Accepts an array of bools.
    fn try_from(v: &Value) -> std::result::Result<Self, WrongValueType> {
        match v {
            Value::Array(items) => items
                .iter()
                .map(|v| v.as_bool().ok_or(WrongValueType))
                .collect(),
            _ => Err(WrongValueType),
        }
    }
}

/// A shared, read-only byte buffer that tensors point into: a memory-mapped
/// file, or plain memory.
pub type SharedBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// A weight tensor: element type, shape and data.
///
/// It holds a shared handle to the buffer its bytes live in, so a model can
/// keep tensors without borrowing from, or keeping, the source that produced
/// them. Cloning is cheap and never copies the data.
#[derive(Clone)]
pub struct Tensor {
    dtype: TensorType,
    shape: Vec<usize>,
    buf: SharedBytes,
    range: Range<usize>,
}

impl Tensor {
    /// A tensor of `dtype` and `shape` (outermost dimension first, `[rows, cols]`
    /// for a matrix) whose data is `buf[range]`.
    ///
    /// Fails if `range` lies outside `buf` or does not hold exactly the
    /// elements `shape` describes. For a block type, every row (innermost
    /// dimension) must be a whole number of blocks, so rows can be addressed
    /// independently.
    pub fn new(
        dtype: TensorType,
        shape: Vec<usize>,
        buf: SharedBytes,
        range: Range<usize>,
    ) -> Result<Self> {
        let whole_rows = shape
            .last()
            .is_none_or(|d| d.is_multiple_of(dtype.block_size()));
        let expected = shape
            .iter()
            .try_fold(1usize, |acc, d| acc.checked_mul(*d))
            .and_then(|n| dtype.bytes_for(n))
            .filter(|_| whole_rows);
        if expected != Some(range.len()) {
            return Err(Error::InvalidTensor(format!(
                "{} bytes do not hold a {dtype:?} tensor of shape {shape:?}",
                range.len()
            )));
        }
        if range.start > range.end || range.end > (*buf).as_ref().len() {
            return Err(Error::InvalidTensor(format!(
                "byte range {range:?} is outside the buffer"
            )));
        }
        Ok(Tensor {
            dtype,
            shape,
            buf,
            range,
        })
    }

    /// Element type.
    pub fn dtype(&self) -> TensorType {
        self.dtype
    }

    /// Dimensions, outermost first.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Raw little-endian element data.
    pub fn bytes(&self) -> &[u8] {
        &(*self.buf).as_ref()[self.range.clone()]
    }

    /// Entry `index` of the outermost dimension, as a tensor of the remaining
    /// dimensions.
    ///
    /// This is how a model reads one expert out of a stacked MoE weight: GGUF
    /// stores a layer's experts as one tensor of shape
    /// `[n_experts, rows, cols]`, and each expert's own `[rows, cols]` matrix
    /// is a contiguous run of it. Rows are whole blocks, so every entry starts
    /// on a block boundary and the matmul kernels take the slice unchanged.
    ///
    /// Fails if the tensor has one dimension or fewer, or `index` is past the
    /// outermost one.
    pub fn entry(&self, index: usize) -> Result<Self> {
        let (&outer, shape) = self
            .shape
            .split_first()
            .ok_or_else(|| Error::InvalidTensor("a scalar tensor has no entries".into()))?;
        if shape.is_empty() {
            return Err(Error::InvalidTensor(
                "a one-dimensional tensor has no entries".into(),
            ));
        }
        if index >= outer {
            return Err(Error::InvalidTensor(format!(
                "entry {index} is outside a tensor of shape {:?}",
                self.shape
            )));
        }
        // `Tensor::new` checked that the whole tensor's bytes divide evenly
        // among the entries, so this is exact.
        let bytes = self.range.len() / outer;
        let start = self.range.start + index * bytes;
        Tensor::new(
            self.dtype,
            shape.to_vec(),
            self.buf.clone(),
            start..start + bytes,
        )
    }
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("range", &self.range)
            .finish_non_exhaustive()
    }
}

/// Where a model's metadata and weights come from.
///
/// Metadata keys and tensor names are the engine's canonical names, which
/// follow llama.cpp's scheme (`qwen3.block_count`, `blk.0.attn_q.weight`). A
/// source for another format maps its own names onto them.
pub trait ModelSource {
    /// A metadata value, if present.
    fn metadata(&self, key: &str) -> Option<&Value>;

    /// A tensor, by name. `Ok(None)` if there is none;
    /// [`Error::UnsupportedTensorType`] if it is stored in a type the engine
    /// cannot compute with.
    ///
    /// The source owns its tensors and lends them, so a lookup builds
    /// nothing. Clone one to keep it; that never copies the data.
    fn tensor(&self, name: &str) -> Result<Option<&Tensor>>;

    /// A metadata value that must be present and convert to `T`; otherwise
    /// [`Error::MissingMetadata`].
    ///
    /// ```no_run
    /// # use inference::ModelSource;
    /// # fn f(src: &impl ModelSource) -> inference::Result<()> {
    /// let layers: u64 = src.require("qwen3.block_count")?;
    /// let arch: &str = src.require("general.architecture")?;
    /// # Ok(()) }
    /// ```
    // `Self: Sized` keeps the trait dyn-compatible despite the generic method.
    fn require<'a, T: TryFrom<&'a Value>>(&'a self, key: &str) -> Result<T>
    where
        Self: Sized,
    {
        self.metadata(key)
            .and_then(|v| T::try_from(v).ok())
            .ok_or_else(|| Error::MissingMetadata(key.into()))
    }

    /// A tensor the model needs: it must exist and have `shape` (outermost
    /// dimension first, `[rows, cols]` for a matrix, as PyTorch writes it).
    fn require_tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let t = self
            .tensor(name)?
            .ok_or_else(|| Error::MissingTensor(name.into()))?;
        if t.shape() != shape {
            return Err(Error::ShapeMismatch {
                tensor: name.into(),
                expected: shape.to_vec(),
                actual: t.shape().to_vec(),
            });
        }
        Ok(t.clone())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// A source with one F32 tensor `w` of shape `[2, 3]` and a few metadata keys.
    struct Source {
        metadata: HashMap<&'static str, Value>,
        tensors: HashMap<&'static str, Tensor>,
    }

    fn source() -> Source {
        let data: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let buf: SharedBytes = Arc::new(data);
        let w = Tensor::new(TensorType::F32, vec![2, 3], buf, 0..24).unwrap();
        Source {
            metadata: HashMap::from([
                ("count", Value::U32(28)),
                ("eps", Value::F32(1e-6)),
                ("name", Value::String("qwen3".into())),
                ("flag", Value::Bool(true)),
            ]),
            tensors: HashMap::from([("w", w)]),
        }
    }

    impl ModelSource for Source {
        fn metadata(&self, key: &str) -> Option<&Value> {
            self.metadata.get(key)
        }

        fn tensor(&self, name: &str) -> Result<Option<&Tensor>> {
            Ok(self.tensors.get(name))
        }
    }

    #[test]
    fn values_convert_by_type() {
        assert_eq!(u64::try_from(&Value::I32(7)), Ok(7));
        assert_eq!(u64::try_from(&Value::I32(-1)), Err(WrongValueType));
        assert_eq!(u64::try_from(&Value::F32(1.0)), Err(WrongValueType));
        assert_eq!(f32::try_from(&Value::F64(0.5)), Ok(0.5));
        assert_eq!(f32::try_from(&Value::U8(1)), Err(WrongValueType));
        assert_eq!(<&str>::try_from(&Value::String("a".into())), Ok("a"));
        assert_eq!(<&str>::try_from(&Value::Bool(true)), Err(WrongValueType));
    }

    #[test]
    fn arrays_convert_by_element_type() {
        let ints = Value::Array(vec![Value::I32(0), Value::U32(4)]);
        assert_eq!(Vec::<u64>::try_from(&ints), Ok(vec![0, 4]));
        let bools = Value::Array(vec![Value::Bool(false), Value::Bool(true)]);
        assert_eq!(Vec::<bool>::try_from(&bools), Ok(vec![false, true]));
        // Every element must convert, and a scalar is not an array.
        let mixed = Value::Array(vec![Value::U32(1), Value::Bool(true)]);
        assert_eq!(Vec::<u64>::try_from(&mixed), Err(WrongValueType));
        assert_eq!(Vec::<bool>::try_from(&ints), Err(WrongValueType));
        assert_eq!(Vec::<u64>::try_from(&Value::U32(1)), Err(WrongValueType));
    }

    #[test]
    fn require_returns_typed_values() {
        let s = source();
        assert_eq!(s.require::<u64>("count").unwrap(), 28);
        assert_eq!(s.require::<f32>("eps").unwrap(), 1e-6);
        assert_eq!(s.require::<&str>("name").unwrap(), "qwen3");
    }

    #[test]
    fn require_rejects_missing_keys_and_wrong_types() {
        fn missing<T>(r: Result<T>, key: &str) -> bool {
            matches!(r, Err(Error::MissingMetadata(k)) if k == key)
        }
        let s = source();
        assert!(missing(s.require::<u64>("nope"), "nope"));
        assert!(missing(s.require::<u64>("eps"), "eps"));
        assert!(missing(s.require::<f32>("count"), "count"));
        assert!(missing(s.require::<&str>("flag"), "flag"));
    }

    #[test]
    fn require_tensor_checks_shape() {
        let s = source();
        let w = s.require_tensor("w", &[2, 3]).unwrap();
        assert_eq!((w.dtype(), w.shape()), (TensorType::F32, &[2, 3][..]));
        assert_eq!(&w.bytes()[4..8], &1.0f32.to_le_bytes());
        assert!(matches!(
            s.require_tensor("nope", &[2, 3]),
            Err(Error::MissingTensor(n)) if n == "nope"
        ));
        assert!(matches!(
            s.require_tensor("w", &[3, 2]),
            Err(Error::ShapeMismatch { expected, actual, .. })
                if expected == [3, 2] && actual == [2, 3]
        ));
        assert!(matches!(
            s.require_tensor("w", &[6]),
            Err(Error::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn tensor_new_checks_size_and_bounds() {
        let buf: SharedBytes = Arc::new(vec![0u8; 16]);
        let t = Tensor::new(TensorType::BF16, vec![2, 2], buf.clone(), 8..16).unwrap();
        assert_eq!(t.bytes().len(), 8);
        // Wrong length for the shape.
        assert!(matches!(
            Tensor::new(TensorType::F32, vec![2, 2], buf.clone(), 0..8),
            Err(Error::InvalidTensor(_))
        ));
        // Right length, but past the end of the buffer.
        assert!(matches!(
            Tensor::new(TensorType::F32, vec![2, 2], buf, 8..24),
            Err(Error::InvalidTensor(_))
        ));
    }

    #[test]
    fn entry_slices_the_outermost_dimension() {
        // Three 2x32 Q4_0 matrices, as GGUF stores a layer's experts.
        let rows = 2 * 18;
        let buf: SharedBytes = Arc::new((0..3 * rows).map(|i| i as u8).collect::<Vec<u8>>());
        let t = Tensor::new(TensorType::Q4_0, vec![3, 2, 32], buf, 0..3 * rows).unwrap();
        let e = t.entry(1).unwrap();
        assert_eq!((e.dtype(), e.shape()), (TensorType::Q4_0, &[2, 32][..]));
        assert_eq!(e.bytes(), &t.bytes()[rows..2 * rows]);
        // An entry of an entry is one row.
        assert_eq!(e.entry(0).unwrap().shape(), &[32]);
    }

    #[test]
    fn entry_rejects_flat_tensors_and_bad_indices() {
        let buf: SharedBytes = Arc::new(vec![0u8; 16]);
        let t = Tensor::new(TensorType::F32, vec![2, 2], buf.clone(), 0..16).unwrap();
        assert!(matches!(t.entry(2), Err(Error::InvalidTensor(_))));
        let flat = Tensor::new(TensorType::F32, vec![4], buf, 0..16).unwrap();
        assert!(matches!(flat.entry(0), Err(Error::InvalidTensor(_))));
    }

    #[test]
    fn block_types_need_whole_blocks_per_row() {
        assert_eq!(TensorType::Q4_0.bytes_for(64), Some(36));
        assert_eq!(TensorType::Q8_0.bytes_for(32), Some(34));
        assert_eq!(TensorType::Q8_0.bytes_for(33), None);
        assert_eq!(TensorType::BF16.bytes_for(3), Some(6));

        let buf: SharedBytes = Arc::new(vec![0u8; 4 * 18]);
        let t = Tensor::new(TensorType::Q4_0, vec![2, 64], buf.clone(), 0..72).unwrap();
        assert_eq!(t.bytes().len(), 72);
        // 2 × 48 = 96 elements is 3 whole blocks, but each row of 48 is not.
        assert!(matches!(
            Tensor::new(TensorType::Q4_0, vec![2, 48], buf, 0..54),
            Err(Error::InvalidTensor(_))
        ));
    }
}

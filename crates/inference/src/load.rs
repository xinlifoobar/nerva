//! Weights as a model asks for them: a name and a shape in, a checked tensor
//! or a float vector out.
//!
//! [`ModelSource`] answers by name alone, so without these every
//! architecture would repeat the same GGUF naming and the same shape checks.
//! They run while a model is being built, in its `from_source`; what runs per
//! token is [`crate::layers`].

use crate::error::Result;
use crate::ops::cpu;
use crate::weights::{ModelSource, Tensor};

/// Weight matrices are [`Tensor`]s of shape `[rows, cols]`, checked on load.
pub(crate) type Matrix = Tensor;

/// `blk.{block}.{name}.weight`, the GGUF name of a per-layer tensor.
pub(crate) fn blk(block: usize, name: &str) -> String {
    format!("blk.{block}.{name}.weight")
}

/// A weight matrix, which must exist and have shape `[rows, cols]`.
pub(crate) fn matrix(
    src: &impl ModelSource,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Matrix> {
    src.require_tensor(name, &[rows, cols])
}

/// Reads a 1-D tensor of `len` elements into a float vector.
pub(crate) fn vector(src: &impl ModelSource, name: &str, len: usize) -> Result<Vec<f32>> {
    floats(src, name, &[len])
}

/// Reads a tensor of `shape` into a row-major float vector. For small
/// tensors the model reads element by element, such as norms and LFM3's
/// convolution weights.
pub(crate) fn floats(src: &impl ModelSource, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = src.require_tensor(name, shape)?;
    let mut out = vec![0.0; shape.iter().product()];
    cpu::decode(t.dtype(), t.bytes(), &mut out);
    Ok(out)
}

/// The embedding matrix and the LM head.
///
/// A model that ties its head to its embeddings may ship no `output.weight`;
/// its head is then the embedding matrix, which costs nothing to share
/// because a [`Tensor`] only points at the bytes.
pub(crate) fn lm_head(
    src: &impl ModelSource,
    vocab_size: usize,
    hidden_size: usize,
) -> Result<(Matrix, Matrix)> {
    let embd = matrix(src, "token_embd.weight", vocab_size, hidden_size)?;
    let output = if src.tensor("output.weight")?.is_some() {
        matrix(src, "output.weight", vocab_size, hidden_size)?
    } else {
        embd.clone()
    };
    Ok((embd, output))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::weights::{TensorType, Value};

    /// Tensors by name and no metadata, which is all these helpers read.
    struct Source(HashMap<&'static str, Tensor>);

    impl ModelSource for Source {
        fn metadata(&self, _key: &str) -> Option<&Value> {
            None
        }

        fn tensor(&self, name: &str) -> Result<Option<&Tensor>> {
            Ok(self.0.get(name))
        }
    }

    /// An F32 tensor of `shape` whose elements count up from `first`, so two
    /// of them can be told apart by their bytes.
    fn counting(shape: &[usize], first: usize) -> Tensor {
        let n: usize = shape.iter().product();
        let bytes: Vec<u8> = (first..first + n)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let len = bytes.len();
        Tensor::new(TensorType::F32, shape.to_vec(), Arc::new(bytes), 0..len).unwrap()
    }

    #[test]
    fn a_tied_head_shares_the_embedding_bytes() {
        let src = Source(HashMap::from([("token_embd.weight", counting(&[3, 2], 0))]));
        let (embd, output) = lm_head(&src, 3, 2).unwrap();
        assert_eq!(output.shape(), [3, 2]);
        assert_eq!(output.bytes(), embd.bytes());
    }

    #[test]
    fn a_head_of_its_own_wins_over_the_embeddings() {
        let src = Source(HashMap::from([
            ("token_embd.weight", counting(&[3, 2], 0)),
            ("output.weight", counting(&[3, 2], 100)),
        ]));
        let (embd, output) = lm_head(&src, 3, 2).unwrap();
        assert_ne!(output.bytes(), embd.bytes());
    }

    #[test]
    fn floats_decode_in_row_major_order() {
        let src = Source(HashMap::from([("w", counting(&[2, 3], 0))]));
        assert_eq!(
            floats(&src, "w", &[2, 3]).unwrap(),
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        // The shape is checked, not merely the element count.
        assert!(floats(&src, "w", &[6]).is_err());
    }

    #[test]
    fn vector_reads_a_one_dimensional_tensor() {
        let src = Source(HashMap::from([("n", counting(&[3], 0))]));
        assert_eq!(vector(&src, "n", 3).unwrap(), [0.0, 1.0, 2.0]);
    }

    #[test]
    fn names_a_per_layer_tensor_the_way_gguf_does() {
        assert_eq!(blk(7, "ffn_gate"), "blk.7.ffn_gate.weight");
    }
}

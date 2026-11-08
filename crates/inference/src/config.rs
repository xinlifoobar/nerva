//! Model hyperparameters.

use crate::error::{Error, Result};
use crate::gguf::GgufFile;

/// Hyperparameters of a Qwen3 dense model, read from GGUF metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Width of the feed-forward hidden layer.
    pub intermediate_size: usize,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of key/value heads (grouped-query attention).
    pub n_kv_heads: usize,
    /// Size of one attention head.
    pub head_dim: usize,
    /// Number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// Context length the model was trained for.
    pub max_context: usize,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// Epsilon used by every RMSNorm.
    pub rms_norm_eps: f32,
}

impl Config {
    /// Reads the configuration from a GGUF file's metadata.
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let md = file.metadata();
        let arch = md
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::MissingMetadata("general.architecture".into()))?;
        if arch != "qwen3" {
            return Err(Error::UnsupportedArchitecture(arch.into()));
        }

        let int = |key: &str| -> Result<usize> {
            let full = format!("{arch}.{key}");
            md.get(&full)
                .and_then(|v| v.as_u64())
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or(Error::MissingMetadata(full))
        };
        let float = |key: &str| -> Result<f32> {
            let full = format!("{arch}.{key}");
            md.get(&full)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or(Error::MissingMetadata(full))
        };

        let n_heads = int("attention.head_count")?;
        let n_kv_heads = int("attention.head_count_kv")?;
        if n_heads % n_kv_heads != 0 {
            return Err(Error::InvalidGguf(format!(
                "{n_heads} query heads cannot be grouped over {n_kv_heads} KV heads"
            )));
        }
        let head_dim = int("attention.key_length")?;
        if head_dim % 2 != 0 || int("attention.value_length")? != head_dim {
            return Err(Error::InvalidGguf(
                "head size must be even and equal for keys and values".into(),
            ));
        }

        let embd = file
            .tensor("token_embd.weight")
            .ok_or_else(|| Error::MissingTensor("token_embd.weight".into()))?;
        let vocab_size = match embd.dims {
            [_, vocab] => usize::try_from(*vocab)
                .map_err(|_| Error::InvalidGguf("vocabulary too large".into()))?,
            _ => {
                return Err(Error::InvalidGguf(
                    "token_embd.weight must be two-dimensional".into(),
                ));
            }
        };

        Ok(Config {
            n_layers: int("block_count")?,
            hidden_size: int("embedding_length")?,
            intermediate_size: int("feed_forward_length")?,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_context: int("context_length")?,
            rope_theta: float("rope.freq_base")?,
            rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
        })
    }
}

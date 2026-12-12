//! Model architectures behind one [`Model`] trait, and [`load`], which picks
//! the architecture from the model's metadata.

pub mod lfm3;
pub mod qwen3;

use std::path::Path;
use std::sync::Arc;

use crate::cache::{Cache, LayerCacheSpec};
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::weights::ModelSource;

use lfm3::Lfm3;
use qwen3::Qwen3;

/// What callers need to know about a loaded model, whatever its architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Architecture name, as in `general.architecture`.
    pub architecture: String,
    /// Number of rows of logits per position.
    pub vocab_size: usize,
    /// Context length the model was trained for.
    pub max_context: usize,
    /// The end-of-sequence token id the file declares, if any.
    ///
    /// `None` for a file without tokenizer metadata, such as the test
    /// fixtures. Callers stop generating on this token, so a new
    /// architecture does not need its stop token added to a list.
    pub eos_token: Option<u32>,
}

/// The `tokenizer.ggml.eos_token_id` of a model file.
///
/// Read here rather than in each architecture: the token is a property of the
/// model's tokenizer, not of its layers. GGUF writes it as a `u32`.
fn eos_token(src: &impl ModelSource) -> Option<u32> {
    src.require::<u64>("tokenizer.ggml.eos_token_id")
        .ok()
        .and_then(|id| u32::try_from(id).ok())
}

/// A loaded model of any architecture, used through `Arc<dyn Model>` so that
/// callers pick the architecture at run time from the file.
pub trait Model: Send + Sync {
    /// Architecture name, vocabulary size, context length and EOS token.
    fn info(&self) -> &ModelInfo;

    /// What each layer keeps per sequence.
    fn cache_specs(&self) -> &[LayerCacheSpec];

    /// An empty cache for `capacity` tokens.
    fn new_cache(&self, capacity: usize) -> Cache {
        Cache::new(self.cache_specs(), capacity)
    }

    /// Runs `tokens` through the model, continuing after the tokens already in
    /// `cache`, and appends them to the cache.
    ///
    /// Returns the logits of every input position, row-major
    /// `[tokens.len()][vocab_size]`. Nothing is added to the cache on error.
    fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>>;
}

/// Loads a model from any source, choosing the architecture from
/// `general.architecture`.
///
/// This is the registry of architectures. It is a function rather than a
/// trait method because constructors are not object-safe.
pub fn load(src: &impl ModelSource) -> Result<Arc<dyn Model>> {
    let arch: &str = src.require("general.architecture")?;
    match arch {
        "qwen3" => Ok(Arc::new(Qwen3::from_source(src)?)),
        "lfm3" => Ok(Arc::new(Lfm3::from_source(src)?)),
        _ => Err(Error::UnsupportedArchitecture(arch.into())),
    }
}

/// Loads a model from a GGUF file. See [`load`].
pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<dyn Model>> {
    load(&GgufFile::open(path)?)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::weights::{Tensor, Value};

    /// A source with metadata only; the EOS token is read from metadata.
    struct Source(HashMap<&'static str, Value>);

    impl ModelSource for Source {
        fn metadata(&self, key: &str) -> Option<&Value> {
            self.0.get(key)
        }

        fn tensor(&self, _name: &str) -> Result<Option<&Tensor>> {
            Ok(None)
        }
    }

    #[test]
    fn eos_token_comes_from_metadata() {
        let src = Source(HashMap::from([(
            "tokenizer.ggml.eos_token_id",
            Value::U32(124900),
        )]));
        assert_eq!(eos_token(&src), Some(124900));
    }

    #[test]
    fn eos_token_is_none_without_tokenizer_metadata() {
        assert_eq!(eos_token(&Source(HashMap::new())), None);
    }
}

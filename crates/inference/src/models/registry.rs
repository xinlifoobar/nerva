//! Which architecture a file holds, and the one place that knows them all.

use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::weights::ModelSource;

use super::Model;
use super::lfm3::Lfm3;
use super::qwen3::Qwen3;
use super::qwen3moe::Qwen3Moe;

/// Loads a model from any source, choosing the architecture from
/// `general.architecture`.
///
/// This is the registry of architectures. Loading one is
/// [`Model::from_source`], but picking which one cannot be: the
/// architecture is only known from the metadata, after which the type is
/// fixed, so the match lives here and returns `Arc<dyn Model>`.
pub fn load(src: &impl ModelSource) -> Result<Arc<dyn Model>> {
    let arch: &str = src.require("general.architecture")?;
    match arch {
        "qwen3" => Ok(Arc::new(Qwen3::from_source(src)?)),
        "qwen3moe" => Ok(Arc::new(Qwen3Moe::from_source(src)?)),
        "lfm3" => Ok(Arc::new(Lfm3::from_source(src)?)),
        _ => Err(Error::UnsupportedArchitecture(arch.into())),
    }
}

/// Loads a model from a GGUF file. See [`load`].
pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<dyn Model>> {
    load(&GgufFile::open(path)?)
}

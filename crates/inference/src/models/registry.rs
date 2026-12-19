//! Which architecture a file holds, and the one place that knows them all.

use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::weights::ModelSource;

use crate::trace::RouteTrace;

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

/// Loads a model with its LM head on `cuda`, choosing the architecture as
/// [`load`] does.
///
/// Separate from [`load`] for the same reason [`load_traced`] is: attaching
/// a device is the architecture's own builder, and `Arc<dyn Model>` has
/// erased the type by the time `load` returns. The weight upload and the
/// kernel compile happen inside, so a device that rejects either is reported
/// here rather than on the first token.
#[cfg(feature = "cuda")]
pub fn load_cuda(src: &impl ModelSource, cuda: &crate::ops::cuda::Cuda) -> Result<Arc<dyn Model>> {
    let arch: &str = src.require("general.architecture")?;
    match arch {
        "qwen3" => Ok(Arc::new(Qwen3::from_source(src)?.with_cuda(cuda)?)),
        "qwen3moe" => Ok(Arc::new(Qwen3Moe::from_source(src)?.with_cuda(cuda)?)),
        "lfm3" => Ok(Arc::new(Lfm3::from_source(src)?.with_cuda(cuda)?)),
        _ => Err(Error::UnsupportedArchitecture(arch.into())),
    }
}

/// Loads a model from a GGUF file onto `cuda`. See [`load_cuda`].
#[cfg(feature = "cuda")]
pub fn load_cuda_file(
    path: impl AsRef<Path>,
    cuda: &crate::ops::cuda::Cuda,
) -> Result<Arc<dyn Model>> {
    load_cuda(&GgufFile::open(path)?, cuda)
}

/// Loads a Mixture-of-Experts model with a [`RouteTrace`] attached, sized
/// from its own configuration. `detail` also keeps every token's choice, not
/// just the counts ([`RouteTrace::with_detail`]).
///
/// Separate from [`load`] rather than an argument to it, because attaching a
/// trace needs the concrete architecture: `Arc<dyn Model>` has erased it by
/// the time `load` returns, and the method that attaches one is the
/// architecture's own. The match therefore belongs here, beside the match
/// that picks an architecture in the first place, so that adding an
/// architecture means editing one file.
///
/// An architecture that does not route fails with
/// [`Error::UnsupportedArchitecture`], rather than loading and then recording
/// nothing.
pub fn load_traced(
    src: &impl ModelSource,
    detail: bool,
) -> Result<(Arc<dyn Model>, Arc<RouteTrace>)> {
    let arch: &str = src.require("general.architecture")?;
    match arch {
        "qwen3moe" => {
            let model = Qwen3Moe::from_source(src)?;
            let c = model.config();
            let trace = RouteTrace::new(c.n_layers, c.n_experts);
            let trace = Arc::new(if detail { trace.with_detail() } else { trace });
            Ok((Arc::new(model.with_route_trace(Arc::clone(&trace))), trace))
        }
        _ => Err(Error::UnsupportedArchitecture(arch.into())),
    }
}

/// Loads a traced model from a GGUF file. See [`load_traced`].
pub fn load_traced_file(
    path: impl AsRef<Path>,
    detail: bool,
) -> Result<(Arc<dyn Model>, Arc<RouteTrace>)> {
    load_traced(&GgufFile::open(path)?, detail)
}

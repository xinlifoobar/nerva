//! Which architecture a file holds, and the one place that knows them all.

use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::ops::placement::Device;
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
    Ok(load_boxed(src)?.into())
}

/// The architecture match, and the only one.
///
/// Returns a `Box` rather than an `Arc` so a caller can still take `&mut` and
/// run a builder -- [`load_on`] places the model on a device this way. Once it
/// becomes an `Arc<dyn Model>` nothing can change it, which is the point: a
/// model is immutable by the time it is shared.
///
/// Keeping this to one place is llama.cpp's discipline rather than an
/// invention. Its `llama_model_mapping` is a single ~190-arm switch over
/// `llm_arch`, and everything that varies per architecture after it --
/// `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph` -- is a pure
/// virtual on `llama_model_base`. Adding an architecture should mean one arm
/// here and one `impl Model`, never a second arm somewhere else.
fn load_boxed(src: &impl ModelSource) -> Result<Box<dyn Model>> {
    let arch: &str = src.require("general.architecture")?;
    match arch {
        "qwen3" => Ok(Box::new(Qwen3::from_source(src)?)),
        "qwen3moe" => Ok(Box::new(Qwen3Moe::from_source(src)?)),
        "lfm3" => Ok(Box::new(Lfm3::from_source(src)?)),
        _ => Err(Error::UnsupportedArchitecture(arch.into())),
    }
}

/// Loads a model from a GGUF file. See [`load`].
pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<dyn Model>> {
    load(&GgufFile::open(path)?)
}

/// Loads a model and places its blocks on `device`, choosing the architecture
/// as [`load`] does.
///
/// Shares [`load`]'s architecture match rather than repeating it: placement is
/// [`Model::place`], a trait method, so this only has to build the model and
/// then ask it to move. Uploads and kernel compiles happen inside `place`, so a
/// device that refuses to allocate or compile is reported here rather than on
/// the first token; a weight whose type the device's kernels cannot read leaves
/// that block on the host instead.
///
/// [`load_traced`] still has a match of its own, and that is not the same
/// duplication: it supports one architecture, and its body differs -- it reads
/// the config to size a [`RouteTrace`] before building.
pub fn load_on(
    src: &impl ModelSource,
    device: &Device,
    max_positions: usize,
) -> Result<Arc<dyn Model>> {
    let mut model = load_boxed(src)?;
    model.place(device, max_positions)?;
    Ok(model.into())
}

/// Loads a model from a GGUF file onto `device`. See [`load_on`].
pub fn load_on_file(
    path: impl AsRef<Path>,
    device: &Device,
    max_positions: usize,
) -> Result<Arc<dyn Model>> {
    load_on(&GgufFile::open(path)?, device, max_positions)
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

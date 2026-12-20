//! Local LLM inference engine for Nerva.
//!
//! Runs models on the CPU, with weights in `F32`, `F16`, `BF16`, `Q8_0` or
//! `Q4_0`. Every architecture implements the [`Model`] trait: Qwen3 dense
//! models ([`Qwen3`]), Qwen3 Mixture-of-Experts models ([`Qwen3Moe`])
//! and LFM3 ([`Lfm3`]). [`load`] reads a model
//! from any [`ModelSource`] and picks the architecture from its metadata;
//! GGUF files ([`gguf::GgufFile`]) are the one source today, and
//! [`load_file`] opens one directly. A model keeps per-sequence state in a
//! [`Cache`]. [`Tokenizer`] turns text into token ids and back, using the
//! model's `tokenizer.json`, and [`ChatTemplate`] renders a conversation of
//! [`Message`]s into a prompt with the model's own Jinja template; [`chat`]
//! has the API-independent request and response types around it.
//! [`Engine`] generates text with a [`Sampler`],
//! streaming it as it goes. See `docs/inference.md` for the design and the
//! milestones still to come (MoE, CUDA).
//!
//! ```no_run
//! use std::ops::ControlFlow;
//! use std::sync::Arc;
//!
//! use inference::{Engine, GenerateParams, Sampler, Tokenizer};
//!
//! let model = inference::load_file("Qwen3-0.6B-BF16.gguf")?;
//! let tokenizer = Arc::new(Tokenizer::from_file("tokenizer.json")?);
//! let params = GenerateParams {
//!     max_tokens: 32,
//!     stop_tokens: tokenizer.token_id("<|im_end|>").into_iter().collect(),
//! };
//! let mut engine = Engine::new(model, tokenizer, 512);
//! engine.generate("Hello,", &params, &mut Sampler::greedy(), |text| {
//!     print!("{text}");
//!     ControlFlow::Continue(())
//! })?;
//! # Ok::<(), inference::Error>(())
//! ```

pub mod cache;
pub mod chat;
pub mod chat_template;
pub mod engine;
pub mod error;
pub mod gguf;
mod layers;
mod load;
pub mod models;
pub mod moe;
pub mod ops;
pub mod sampler;
pub mod tokenizer;
pub mod tool_call;
pub mod trace;
pub mod weights;

pub use cache::{Cache, LayerCacheSpec};
pub use chat::{Message, Role};
pub use chat_template::ChatTemplate;
pub use engine::{Engine, GenerateParams, Generation, StopReason};
pub use error::{Error, Result};
pub use models::lfm3::{LayerKind, Lfm3, Lfm3Config};
pub use models::qwen3::{Qwen3, Qwen3Config};
pub use models::qwen3moe::{Qwen3Moe, Qwen3MoeConfig};
pub use models::{
    Model, ModelInfo, Scratch, load, load_file, load_on, load_on_file, load_traced,
    load_traced_file,
};
pub use ops::placement::Device;
pub use sampler::Sampler;
pub use tokenizer::Tokenizer;
pub use tool_call::ToolCallFormat;
pub use trace::RouteTrace;
pub use weights::{ModelSource, Tensor, TensorType};

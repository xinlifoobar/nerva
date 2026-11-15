//! Local LLM inference engine for Nerva.
//!
//! Runs Qwen3 dense models on the CPU, with weights in `F32`, `F16`, `BF16`,
//! `Q8_0` or `Q4_0`. A model is loaded from any [`ModelSource`]; GGUF files
//! ([`gguf::GgufFile`]) are the one source today, and [`Model::load`] opens
//! one directly. [`Tokenizer`] turns text into token ids and back, using the
//! model's `tokenizer.json`, and [`ChatTemplate`] renders a conversation of
//! [`Message`]s into a prompt with the model's own Jinja template; [`chat`]
//! has the API-independent request and response types around it.
//! [`Engine`] generates text with a [`Sampler`],
//! streaming it as it goes. See `docs/inference.md` for the design and the
//! milestones still to come (fast CPU kernels, MoE, CUDA).
//!
//! ```no_run
//! use std::ops::ControlFlow;
//! use std::sync::Arc;
//!
//! use inference::{Engine, GenerateParams, Model, Sampler, Tokenizer};
//!
//! let model = Arc::new(Model::load("Qwen3-0.6B-BF16.gguf")?);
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

pub mod chat;
pub mod chat_template;
pub mod config;
pub mod engine;
pub mod error;
pub mod gguf;
pub mod kv_cache;
pub mod model;
pub mod ops;
pub mod sampler;
pub mod tokenizer;
pub mod weights;

pub use chat::{Message, Role};
pub use chat_template::ChatTemplate;
pub use config::Config;
pub use engine::{Engine, GenerateParams, Generation, StopReason};
pub use error::{Error, Result};
pub use kv_cache::KvCache;
pub use model::Model;
pub use sampler::Sampler;
pub use tokenizer::Tokenizer;
pub use weights::{ModelSource, Tensor, TensorType};

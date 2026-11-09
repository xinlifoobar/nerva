//! Local LLM inference engine for Nerva.
//!
//! Loads Qwen3 dense models from GGUF files and runs them on the CPU. See
//! `docs/inference.md` for the design and the milestones still to come
//! (quantised kernels, MoE, CUDA).
//!
//! ```no_run
//! use inference::{KvCache, Model};
//!
//! let model = Model::load("Qwen3-0.6B-BF16.gguf")?;
//! let mut cache = KvCache::new(model.config(), 512);
//! let logits = model.forward(&[9707, 11, 1879], &mut cache)?;
//! # Ok::<(), inference::Error>(())
//! ```

pub mod config;
pub mod error;
pub mod gguf;
pub mod kv_cache;
pub mod model;
pub mod ops;

pub use config::Config;
pub use error::{Error, Result};
pub use kv_cache::KvCache;
pub use model::Model;

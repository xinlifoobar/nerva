//! HTTP server for the Nerva inference engine.
//!
//! Serves one loaded model, whole or streamed as server-sent events, through
//! three endpoints over one internal representation (IR,
//! [`inference::chat`]):
//!
//! - `POST /v1/messages`, the Messages API, for outside clients;
//! - `POST /v1/chat/completions`, the Chat Completions API, for outside
//!   clients, with tool calls;
//! - `POST /nerva/v1/generate`, the IR itself as JSON ([`ir`]), for Nerva's
//!   own clients. `harness-core` reaches local models through it.
//!
//! Each adapter only converts JSON to and from the IR; the conversation is
//! then rendered with the model's own Jinja chat template
//! ([`inference::ChatTemplate`]) and run by a [`Generator`], so every API
//! shares the generation path. See `docs/inference-server.md` for the design.
//!
//! ```no_run
//! use std::sync::Arc;
//!
//! use inference::gguf::GgufFile;
//! use inference::{ChatTemplate, Tokenizer};
//! use inference_server::{AppState, Generator, router};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let gguf = GgufFile::open("Qwen3-0.6B.gguf")?;
//! let tokenizer = Arc::new(Tokenizer::from_file("tokenizer.json")?);
//! let template = ChatTemplate::from_source(&gguf, &tokenizer, None)?;
//! let model = inference::load(&gguf)?;
//! let state = Arc::new(AppState {
//!     model_name: "Qwen3-0.6B".into(),
//!     generator: Generator::new(model, tokenizer, template, 4096),
//! });
//! let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
//! axum::serve(listener, router(state)).await?;
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use axum::Router;
use axum::routing::post;

mod chat;
pub mod error;
pub mod generate;
pub mod ir;
mod messages;
mod sse;

pub use error::GenerateError;

pub use generate::{Generator, Prepared};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// What every request handler shares.
pub struct AppState {
    /// The name clients must send as `model`, echoed back in responses.
    pub model_name: String,
    /// Runs generation on the loaded model.
    pub generator: Generator,
}

/// The server's routes.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/messages", post(messages::create_message))
        .route("/v1/chat/completions", post(chat::create_chat_completion))
        .route(ir::PATH, post(ir::generate))
        .with_state(state)
}

/// A unique response id, `prefix` then hex digits: start time of the process
/// plus a counter, so ids differ across restarts and within one run.
fn unique_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static START: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let start = *START.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    });
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}{start:016x}{n:08x}")
}

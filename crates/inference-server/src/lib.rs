//! HTTP server for the Nerva inference engine.
//!
//! Serves one loaded model through the Messages API (`POST /v1/messages`),
//! non-streaming and text only. The request is translated to an internal
//! representation ([`ir`]), rendered with Qwen3's chat template
//! ([`template`]) and run by a [`Generator`]; the API adapter only converts
//! JSON to and from the IR, so more APIs can share the generation path. See
//! `docs/inference-server.md` for the design and the milestones still to
//! come (streaming, Chat Completions).
//!
//! ```no_run
//! use std::sync::Arc;
//!
//! use inference::{Model, Tokenizer};
//! use inference_server::{AppState, Generator, router};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Arc::new(Model::load("Qwen3-0.6B.gguf")?);
//! let tokenizer = Arc::new(Tokenizer::from_file("tokenizer.json")?);
//! let state = Arc::new(AppState {
//!     model_name: "Qwen3-0.6B".into(),
//!     generator: Generator::new(model, tokenizer, 4096),
//! });
//! let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
//! axum::serve(listener, router(state)).await?;
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use axum::Router;
use axum::routing::post;

pub mod generate;
pub mod ir;
mod messages;
pub mod template;

pub use generate::{GenerateError, Generator};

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
        .with_state(state)
}

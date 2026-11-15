//! HTTP server for the Nerva inference engine.
//!
//! Serves one loaded model through the Messages API (`POST /v1/messages`),
//! non-streaming and text only. The request is translated to an internal
//! representation ([`ir`]), rendered with the model's own Jinja chat
//! template ([`ChatTemplate`]) and run by a [`Generator`]; the API adapter only converts
//! JSON to and from the IR, so more APIs can share the generation path. See
//! `docs/inference-server.md` for the design and the milestones still to
//! come (streaming, Chat Completions).
//!
//! ```no_run
//! use std::sync::Arc;
//!
//! use inference::gguf::GgufFile;
//! use inference::{Model, Tokenizer};
//! use inference_server::{AppState, ChatTemplate, Generator, router};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let gguf = GgufFile::open("Qwen3-0.6B.gguf")?;
//! let tokenizer = Arc::new(Tokenizer::from_file("tokenizer.json")?);
//! let template = ChatTemplate::from_gguf(&gguf, &tokenizer, None)?;
//! let model = Arc::new(Model::from_source(&gguf)?);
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

pub mod error;
pub mod generate;
pub mod ir;
mod messages;
pub mod template;

pub use error::{GenerateError, TemplateError};
pub use generate::Generator;
pub use template::ChatTemplate;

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

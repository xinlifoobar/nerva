//! Core agent harness for Nerva.
//!
//! This crate will own the agent runtime: providers, events, the ReAct loop,
//! planning, session storage, tool runtime and context management.
//! See `docs/architecture.md`.
//!
//! So far it has these pieces:
//!
//! - [`provider::ServerProvider`] calls a model through `inference-server`'s
//!   IR endpoint. The harness reaches models only that way; it does not link
//!   the inference engine itself.
//! - [`session::Sessions`] holds in-memory conversations keyed by
//!   [`session::SessionId`]; each [`session::Session`] keeps its history and
//!   runs each user turn as the agent loop: model call, tool calls, model
//!   call, until the model answers in text.
//! - [`tool::Tool`] is what a tool is, and [`tool::Toolbox`] the set of them
//!   a session may call, with the sandbox they run in ([`sandbox`]).

pub mod provider;
pub mod session;
pub mod tool;

/// The `agent-sandbox` types tools use, so that tool crates reach processes
/// and files through `harness-core` and never depend on the sandbox
/// themselves.
pub mod sandbox {
    pub use agent_sandbox::{CommandSpec, Limits, Output, Sandbox, SandboxError};
}

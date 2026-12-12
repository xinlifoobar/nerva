//! Core agent harness for Nerva.
//!
//! This crate will own the agent runtime: providers, events, the ReAct loop,
//! planning, session storage, tool runtime and context management.
//! See `docs/architecture.md`.
//!
//! So far it has two pieces:
//!
//! - [`provider::ServerProvider`] calls a model through `inference-server`'s
//!   IR endpoint. The harness reaches models only that way; it does not link
//!   the inference engine itself.
//! - [`session::Sessions`] holds in-memory conversations keyed by
//!   [`session::SessionId`]; each [`session::Session`] keeps its history and
//!   sends new turns through a provider.

pub mod provider;
pub mod session;

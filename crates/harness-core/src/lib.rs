//! Core agent harness for Nerva.
//!
//! This crate will own the agent runtime: providers, events, the ReAct loop,
//! planning, session storage, tool runtime and context management.
//! See `docs/architecture.md`.
//!
//! So far it has one piece: [`provider::ServerProvider`], which calls a
//! model through `inference-server`'s IR endpoint. The harness reaches
//! models only that way; it does not link the inference engine itself.

pub mod provider;

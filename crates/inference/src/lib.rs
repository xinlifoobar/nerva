//! Local LLM inference engine for Nerva.
//!
//! This crate will own model loading, tokenization, attention, KV cache,
//! dense and MoE execution, sampling and request scheduling.
//! See `docs/architecture.md` and `docs/inference.md`.
//!
//! Implemented so far: [`gguf`], the GGUF header parser, and the `gguf-dump`
//! binary that inspects GGUF files with it.

pub mod gguf;

# Nerva Architecture

This document describes the long-term role of each crate and how they are expected
to depend on each other. It deliberately leaves out implementation details: those
are decided in the PRs that build each part.

## Goals

- **Local-first**: inference runs on the user's machine by default. Remote providers
  are an optional addition, not a requirement.
- **Safe tool use**: anything an agent executes goes through a sandbox with explicit
  limits.
- **Modular**: each crate can be built, tested and reasoned about on its own.
- **Incremental**: the system grows in small steps. Structure is added when real code
  needs it.

## Crates

### `harness-core`

The agent runtime. Expected to cover:

- **Providers**: a way to call a model, backed by the local `inference` engine first
  and optionally by remote APIs.
- **Events**: the stream of what happens during a run (model output, tool calls,
  results, errors), consumed by front ends such as `cli`.
- **ReAct loop and planning**: the reason, act, observe cycle, and plan creation and tracking.
- **Session store**: saving and restoring conversations and agent state.
- **Tool runtime**: invoking tools and routing execution to `agent-sandbox`.
- **Context management**: deciding what fits in the model's context window.

### `harness-plugin`

The official plugin collection. Expected to cover the plugin API, tool registration
and discovery, plugin lifecycle (load, initialize, shut down) and the first-party
tools that ship with Nerva. It builds on `harness-core` and does not change its internals.

### `inference`

A Rust LLM inference engine for local models, both dense and Mixture-of-Experts.
Expected to cover model loading, tokenization, chat templates, attention, KV
cache, MoE expert execution, sampling and request scheduling. It knows nothing
about agents, tools or sessions: it turns a conversation into a prompt with the
model's own template, and token input into token output.
See [inference.md](inference.md) for the design of the first version, and
[model-support.md](model-support.md) for how it supports more than one model
architecture.

### `inference-server`

An HTTP server (binary `nerva-server`) that exposes `inference` through the
Messages API, and later the Chat Completions API, both translated to one
internal representation. It depends only on `inference` and holds no agent
logic. See [inference-server.md](inference-server.md) for the design.

### `cli`

The `nerva` binary, the user-facing client. Expected to cover an interactive
REPL/TUI, streaming output, session management, and visualization of tool calls and
plans. It is a thin front end over the harness crates and holds no agent logic of its own.

### `agent-sandbox`

The runtime for agent tools and code execution. Expected to cover command execution,
process lifecycle, filesystem isolation, timeouts and resource limits. It has no
knowledge of models or agents. It runs what it is asked to run, within the limits it
is given.

## Dependency direction

```text
                 ┌──────────────────┐   ┌──────────────────┐
                 │       cli        │   │ inference-server │  (binary: nerva-server)
                 └───┬──────────┬───┘   └────────┬─────────┘
   (binary: nerva)   │          │                │
                     ▼          │                │
           ┌──────────────────┐ │                │
           │  harness-plugin  │ │                │
           └────────┬─────────┘ │                │
                    ▼           ▼                │
                 ┌──────────────────┐            │
                 │   harness-core   │            │
                 └───┬──────────┬───┘            │
                     ▼          ▼                │
           ┌───────────┐  ┌───────────────┐      │
           │ inference │  │ agent-sandbox │      │
           └─────▲─────┘  └───────────────┘      │
                 └───────────────────────────────┘
```

Rules:

1. Dependencies only point downward. No cycles.
2. `inference` and `agent-sandbox` are leaves: they depend on no other Nerva crate.
3. `cli` depends only on the harness crates. It reaches inference and the sandbox
   through `harness-core`.
4. `inference-server` depends only on `inference`, and nothing depends on it.
5. Shared types live in the lowest crate that needs them. No catch-all "common" crate
   is created ahead of time.

These edges are the intended direction. They get added to the `Cargo.toml` files
only when code actually needs them.

## Current state

`inference` loads Qwen3 dense and LFM3 models from GGUF and generates text with them on
the CPU (see [inference.md](inference.md#milestones)). `inference-server` serves
it over the non-streaming Messages API (milestone S1 in
[inference-server.md](inference-server.md#milestones)). The other crates are still bootstrap
only: a minimal entry point (`lib.rs` with crate docs, or `main.rs` for `cli`). See the [README roadmap](../README.md#roadmap) for the planned order of work.

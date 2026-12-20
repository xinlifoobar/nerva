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

- **Providers**: a way to call a model. Local models are reached through
  `inference-server`: the harness sends an IR request to its
  `POST /nerva/v1/generate` endpoint over HTTP (`provider::ServerProvider`).
  Remote APIs can be added later as other providers.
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
about agents, tools, sessions, HTTP or API formats: it turns a conversation into
a prompt with the model's own template, and token input into token output. The
API-independent chat types (the IR: `inference::chat`) live here because the
chat template renders them.
See [inference.md](inference.md) for the design of the first version, and
[model-support.md](model-support.md) for how it supports more than one model
architecture.

### `inference-server`

An HTTP server (binary `nerva-server`) that exposes `inference` through the
Messages API, later the Chat Completions API, and an IR endpoint
(`POST /nerva/v1/generate`) whose JSON is the internal representation itself.
All of them are translated to one IR and share one generation path. The IR's
JSON wire types (`inference_server::ir`) live here, so the server and
`harness-core` parse and write the same format. It depends only on `inference`
and holds no agent logic. See [inference-server.md](inference-server.md) for the
design.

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
           ┌──────────────────┐
           │       cli        │  (binary: nerva)
           └───┬──────────┬───┘
               ▼          │
     ┌──────────────────┐ │
     │  harness-plugin  │ │
     └────────┬─────────┘ │
              ▼           ▼
           ┌──────────────────┐
           │   harness-core   │
           └───┬──────────┬───┘
               ▼          ▼
 ┌──────────────────┐  ┌───────────────┐
 │ inference-server │  │ agent-sandbox │
 └────────┬─────────┘  └───────────────┘
          │  (binary: nerva-server)
          ▼
     ┌───────────┐
     │ inference │
     └───────────┘
```

Rules:

1. Dependencies only point downward. No cycles.
2. `inference` and `agent-sandbox` are leaves: they depend on no other Nerva crate.
3. `cli` depends only on the harness crates. It reaches models and the sandbox
   through `harness-core`.
4. `harness-core` reaches models only through `inference-server`. At run time it
   is an HTTP client of a running `nerva-server` (`POST /nerva/v1/generate`); at
   build time it depends on the `inference-server` crate only for the IR and its
   JSON wire types, never on `inference` directly.
5. `inference-server` depends only on `inference`. It knows nothing about agents.
6. Shared types live in the lowest crate that needs them. No catch-all "common" crate
   is created ahead of time.

These edges are the intended direction. They get added to the `Cargo.toml` files
only when code actually needs them. Every edge above is wired up today.

## Current state

`inference` loads Qwen3 dense, Qwen3 MoE and LFM3 models from GGUF and generates
text with them on the CPU; the first CUDA kernels — LM head, QK norm and RoPE,
decode attention — are in behind the optional `cuda` feature
(see [inference.md](inference.md#milestones)). `inference-server`
serves it over the Messages API and the IR endpoint, whole or streamed as
server-sent events (milestones S1, S1.5 and S2 in
[inference-server.md](inference-server.md#milestones)).
`harness-core` has `provider::ServerProvider`, which calls a model through the
IR endpoint, whole or streamed, and `session::Sessions`, in-memory conversations keyed by
`SessionId` and owned by the front end (no global state). A session's turn is the agent
loop: with a `tool::Toolbox`, the model's tool calls run (after the front end approves
them where a tool asks for it) and their results go back to the model until it answers
in text. `cli` is a plain line
REPL over those sessions: multi-turn chat, printing replies as they stream in, with `/new`,
`/switch` and `/clear`; its sessions have the official tools in `--workdir`, show each call
and a preview of its result, ask before each command (`y`, `n`, or `a` for the session), and
Ctrl-C cancels a running turn. `agent-sandbox` runs one command at a time with a
timeout, capped output, a cleared environment and a kill of the whole process
tree (process groups on Unix, Job Objects on Windows); tools reach it through the
`Toolbox` sandbox, which `harness-core` re-exports.
`harness-plugin` has the first official tools, `read_file` and `run_command`
(`official_tools()`); the plugin API itself is not built yet. Tool use across all crates is
designed in [tool-use.md](tool-use.md), and the IR endpoint serves it; the Messages API
side is still design. See the [README roadmap](../README.md#roadmap) for the planned order
of work, and the repository's open
[issues](https://github.com/xinlifoobar/nerva/issues) for what is left of each milestone.

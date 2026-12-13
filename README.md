# Nerva

**A local-first personal agent runtime, written in Rust.**

Nerva is a long-term project to build a personal AI agent that runs on your own
machine. Local models are the main source of inference, agent tools run in a
sandbox, and the whole stack lives in one Rust workspace.

> **Status: early.** The `inference` crate loads Qwen3 dense and LFM3 models from GGUF and
> generates text with them on the CPU (see [docs/inference.md](docs/inference.md)).
> `inference-server` serves it over the Messages API and over an endpoint that
> takes and returns the internal representation (IR) as JSON, whole or
> streamed ([docs/inference-server.md](docs/inference-server.md)).
> `harness-core` calls models through that IR endpoint, and `cli` is a chat
> REPL over it. `agent-sandbox` runs commands with a timeout, capped output
> and a kill of the whole process tree; `harness-plugin` is still empty. Tool
> use is designed in [docs/tool-use.md](docs/tool-use.md).

## Principles

- **Rust-first**: one Cargo workspace, shared toolchain and lints.
- **Local-first**: local models are the primary inference backend. Remote providers are optional.
- **Modular**: each crate has one job, and dependencies only point one way (no cycles).
- **MVP-first**: build only what the next step needs. No speculative abstractions.
- **Few dependencies**: add a third-party crate only when it is clearly needed.

## Architecture overview

| Crate | Path | Kind | Long-term responsibility |
|---|---|---|---|
| `harness-core` | `crates/harness-core` | lib | Agent runtime: providers (models via `inference-server`), events, ReAct loop, planning, session store, tool runtime, context management |
| `harness-plugin` | `crates/harness-plugin` | lib | Official plugins: plugin API, tool registration and discovery, plugin lifecycle |
| `inference` | `crates/inference` | lib | Local LLM inference engine: model loading, tokenizer, chat template, attention, KV cache, dense/MoE execution, sampling, scheduling |
| `inference-server` | `crates/inference-server` | lib + bin (`nerva-server`) | HTTP server for `inference`: Messages API (Chat Completions later) and the IR endpoint `harness-core` uses, over one shared IR |
| `cli` | `crates/cli` | bin (`nerva`) | CLI/TUI client: interactive REPL, streaming output, session management, tool-call and plan visualization |
| `agent-sandbox` | `crates/agent-sandbox` | lib | Tool and code execution runtime: command execution, process lifecycle, filesystem isolation, timeouts, resource limits |

Dependency direction (`harness-core ──► inference-server ──► inference` is wired up;
the other edges are added when code needs them):

```text
cli ──► harness-plugin ──► harness-core ──► inference-server ──► inference
 │                              ▲      └──► agent-sandbox
 └──────────────────────────────┘
```

`inference` and `agent-sandbox` are leaf crates. They never depend on the harness crates.
`inference-server` depends only on `inference`. `harness-core` reaches models only
through it, over HTTP. See [docs/architecture.md](docs/architecture.md) for details.

## Repository layout

```text
nerva/
├── Cargo.toml              # workspace definition, shared package metadata, deps and lints
├── rust-toolchain.toml     # pinned Rust toolchain
├── rustfmt.toml, clippy.toml
├── crates/
│   ├── harness-core/
│   ├── harness-plugin/
│   ├── inference/
│   ├── inference-server/
│   ├── cli/
│   └── agent-sandbox/
├── docs/                   # architecture.md, inference.md, inference-server.md, model-support.md, tool-use.md
├── scripts/                # Python dev tooling, e.g. reference logits for tests
├── .devcontainer/          # GPU dev container (see .devcontainer/README.md)
├── .github/                # CI workflows, Dependabot config and PR template
├── AGENTS.md               # guide for coding agents
├── CONTRIBUTING.md
└── SECURITY.md             # how to report a vulnerability
```

## Quick start

Requirements: [rustup](https://rustup.rs). The toolchain version in
`rust-toolchain.toml` is installed automatically on first use.

```bash
git clone https://github.com/xinlifoobar/nerva.git
cd nerva
cargo run -p cli -- --help
```

Inspect a GGUF model file (metadata, tensor table, hex dump of a tensor, and
its decoded blocks: quantisation scales, stored integers and values):

```bash
cargo run -p inference --bin gguf-dump -- model.gguf
cargo run -p inference --bin gguf-dump -- model.gguf hex token_embd.weight --len 64
cargo run -p inference --bin gguf-dump -- model.gguf blocks token_embd.weight --count 2
```

Generate text from a Qwen3 GGUF model, given the model's `tokenizer.json`
(greedy by default; `--help` lists the sampling options):

```bash
cargo run --release -p inference --bin generate -- model.gguf tokenizer.json "The capital of France is"
```

Serve a model over the Messages API (`POST /v1/messages`) and the IR endpoint
(`POST /nerva/v1/generate`), text only, whole or streamed (`"stream": true`,
server-sent events), and call it. The model's `tokenizer.json` is read from next to the
GGUF file and the chat template from its metadata; `--tokenizer` and
`--chat-template` point elsewhere, and `--help` lists all options:

```bash
cargo run --release -p inference-server -- model.gguf --name Qwen3-0.6B
```

```bash
curl -s localhost:8080/v1/messages -H 'content-type: application/json' -d '{"model": "Qwen3-0.6B", "max_tokens": 128, "messages": [{"role": "user", "content": "Name three primes."}]}'
```

```bash
curl -sN localhost:8080/v1/messages -H 'content-type: application/json' -d '{"model": "Qwen3-0.6B", "max_tokens": 128, "stream": true, "messages": [{"role": "user", "content": "Name three primes."}]}'
```

```bash
curl -s localhost:8080/nerva/v1/generate -H 'content-type: application/json' -d '{"model": "Qwen3-0.6B", "max_tokens": 128, "messages": [{"role": "user", "content": "Name three primes."}]}'
```

Chat with it in the terminal. `--model` is the server's `--name`; each reply
is printed as it is generated. `/help` lists the commands (`/new`, `/sessions`,
`/switch ID`, `/clear`, `/quit`). Sessions are kept in memory only:

```bash
cargo run -p cli -- --model Qwen3-0.6B --system "Be brief."
```

## Build and check

These are the same checks CI runs. All four must pass before a change is merged.

```bash
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

Release build: `cargo build --workspace --release`.

Some `inference` tests compare against reference outputs made with Python
scripts. You only need Python to regenerate those or to run the `#[ignore]`d
real-model tests; see [CONTRIBUTING.md](CONTRIBUTING.md#python-scripts).

## Roadmap

1. **Bootstrap** (done): workspace, tooling, docs, CI.
2. **Sandbox and harness foundations** (in progress): command execution with timeouts in `agent-sandbox`; events, sessions and a minimal ReAct loop in `harness-core`. Command execution in `agent-sandbox` (tool-use milestone T1) is done. The model provider and in-memory sessions keyed by id are done: `harness-core` calls models through `inference-server`'s IR endpoint. Tool calling, the sandbox and the agent loop are designed in [docs/tool-use.md](docs/tool-use.md).
3. **Plugins**: plugin API, tool registration and a first set of official tools in `harness-plugin`.
4. **CLI/TUI** (in progress): interactive REPL with streaming output and tool-call/plan views in `cli`. A plain line REPL for multi-turn chat with streamed replies is done.
5. **Inference, dense models** (in progress): model loading, tokenizer, attention, KV cache and sampling in `inference`. GGUF loading, a CPU forward pass that matches `transformers`, and the tokenizer are done.
6. **Inference, MoE and scheduling**: expert execution and request scheduling.
7. **Inference server** (in progress): Messages and Chat Completions HTTP APIs, plus the IR endpoint the harness uses, over one shared IR, in the `inference-server` crate. The Messages API and IR endpoint, whole or streamed, are done. See [docs/inference-server.md](docs/inference-server.md).

The order may change as the project develops. Each step lands in small, reviewable PRs.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Coding agents should read [AGENTS.md](AGENTS.md) first.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this work, as defined in the Apache-2.0 license, shall be dual
licensed as above, without any additional terms or conditions.

# Nerva

**A local-first personal agent runtime, written in Rust.**

Nerva is a long-term project to build a personal AI agent that runs on your own
machine. Local models are the main source of inference, agent tools run in a
sandbox, and the whole stack lives in one Rust workspace.

> **Status: early.** The `inference` crate loads Qwen3 dense, Qwen3 MoE and LFM3 models from
> GGUF and generates text with them on the CPU, with the first CUDA kernels in
> (see [docs/inference.md](docs/inference.md)).
> `inference-server` serves it over the Messages API and over an endpoint that
> takes and returns the internal representation (IR) as JSON, whole or
> streamed ([docs/inference-server.md](docs/inference-server.md)).
> `harness-core` calls models through that IR endpoint and runs an agent turn:
> the model's tool calls run and their results go back to it until it answers.
> `agent-sandbox` runs commands with a timeout, capped output and a kill of the
> whole process tree, and `harness-plugin` has the first tools, `read_file` and
> `run_command`. `cli` is a chat REPL that shows each call and asks before
> running a command. Tool use is designed in
> [docs/tool-use.md](docs/tool-use.md); only the Messages API side of it
> ([#92](https://github.com/xinlifoobar/nerva/issues/92)) is still design.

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
| `inference-server` | `crates/inference-server` | lib + bin (`nerva-server`) | HTTP server for `inference`: Messages API, Chat Completions API and the IR endpoint `harness-core` uses, over one shared IR |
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

Serve a model over the Messages API (`POST /v1/messages`), the Chat Completions
API (`POST /v1/chat/completions`) and the IR endpoint
(`POST /nerva/v1/generate`), whole or streamed (`"stream": true`,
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
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{"model": "Qwen3-0.6B", "messages": [{"role": "user", "content": "Name three primes."}]}'
```

```bash
curl -s localhost:8080/nerva/v1/generate -H 'content-type: application/json' -d '{"model": "Qwen3-0.6B", "max_tokens": 128, "messages": [{"role": "user", "content": "Name three primes."}]}'
```

Chat with it in the terminal. `--model` is the server's `--name`; each reply
is printed as it is generated. `/help` lists the commands (`/new`, `/sessions`,
`/switch ID`, `/clear`, `/quit`). The model can read files and run commands in
`--workdir` (the current directory by default); each command is shown and waits
for your `y`, `n` or `a`, and Ctrl-C cancels a turn. Sessions are kept in
memory only:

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
2. **Sandbox and harness foundations** (done): command execution with a timeout, capped output and a process-tree kill in `agent-sandbox`; events, sessions and the agent loop in `harness-core`, which calls models through `inference-server`'s IR endpoint. Still open: planning ([#94](https://github.com/xinlifoobar/nerva/issues/94)), saved sessions ([#95](https://github.com/xinlifoobar/nerva/issues/95)), context management ([#96](https://github.com/xinlifoobar/nerva/issues/96)) and OS-level isolation ([#98](https://github.com/xinlifoobar/nerva/issues/98)). Designed in [docs/tool-use.md](docs/tool-use.md).
3. **Plugins** (in progress): the first official tools, `read_file` and `run_command`, are done. The plugin API, registration and discovery are [#93](https://github.com/xinlifoobar/nerva/issues/93).
4. **CLI/TUI** (in progress): a plain line REPL for multi-turn chat with streamed replies, tool calls and approval is done. The TUI with tool-call and plan views is [#97](https://github.com/xinlifoobar/nerva/issues/97).
5. **Inference, dense models** (done): GGUF loading, a CPU forward pass that matches `transformers`, quantised kernels, the tokenizer, sampling and generation. More architectures and quantisation formats are [#99](https://github.com/xinlifoobar/nerva/issues/99).
6. **Inference, MoE and the GPU** (in progress): Qwen3-30B-A3B runs its router and experts on the CPU, and the first CUDA kernels are in ([#88](https://github.com/xinlifoobar/nerva/issues/88)). The hot-expert cache is [#89](https://github.com/xinlifoobar/nerva/issues/89) and the SSD tier [#90](https://github.com/xinlifoobar/nerva/issues/90).
7. **Inference server** (in progress): the Messages API, the Chat Completions API and the IR endpoint, whole or streamed, are done, and Chat Completions and the IR endpoint serve tool calls. Tool use in the Messages API is [#92](https://github.com/xinlifoobar/nerva/issues/92). See [docs/inference-server.md](docs/inference-server.md).

The order may change as the project develops. Each step lands in small, reviewable PRs,
and the open [issues](https://github.com/xinlifoobar/nerva/issues) track what is left of each.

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

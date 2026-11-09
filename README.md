# Nerva

**A local-first personal agent runtime, written in Rust.**

Nerva is a long-term project to build a personal AI agent that runs on your own
machine. Local models are the main source of inference, agent tools run in a
sandbox, and the whole stack lives in one Rust workspace.

> **Status: bootstrap.** The repository has its workspace, tooling, docs and CI
> in place. No agent, plugin, inference, CLI or sandbox features exist yet.

## Principles

- **Rust-first**: one Cargo workspace, shared toolchain and lints.
- **Local-first**: local models are the primary inference backend. Remote providers are optional.
- **Modular**: each crate has one job, and dependencies only point one way (no cycles).
- **MVP-first**: build only what the next step needs. No speculative abstractions.
- **Few dependencies**: add a third-party crate only when it is clearly needed.

## Architecture overview

| Crate | Path | Kind | Long-term responsibility |
|---|---|---|---|
| `harness-core` | `crates/harness-core` | lib | Agent runtime: providers, events, ReAct loop, planning, session store, tool runtime, context management |
| `harness-plugin` | `crates/harness-plugin` | lib | Official plugins: plugin API, tool registration and discovery, plugin lifecycle |
| `inference` | `crates/inference` | lib | Local LLM inference engine: model loading, tokenizer, attention, KV cache, dense/MoE execution, sampling, scheduling |
| `cli` | `crates/cli` | bin (`nerva`) | CLI/TUI client: interactive REPL, streaming output, session management, tool-call and plan visualization |
| `agent-sandbox` | `crates/agent-sandbox` | lib | Tool and code execution runtime: command execution, process lifecycle, filesystem isolation, timeouts, resource limits |

Intended dependency direction (not wired up yet):

```text
cli ──► harness-plugin ──► harness-core ──► inference
 │                              ▲      └──► agent-sandbox
 └──────────────────────────────┘
```

`inference` and `agent-sandbox` are leaf crates. They never depend on the harness crates.
See [docs/architecture.md](docs/architecture.md) for details.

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
│   ├── cli/
│   └── agent-sandbox/
├── docs/architecture.md
├── .devcontainer/          # GPU dev container (see .devcontainer/README.md)
├── .github/                # CI workflow and PR template
├── AGENTS.md               # guide for coding agents
└── CONTRIBUTING.md
```

## Quick start

Requirements: [rustup](https://rustup.rs). The toolchain version in
`rust-toolchain.toml` is installed automatically on first use.

```bash
git clone https://github.com/xinlifoobar/nerva.git
cd nerva
cargo run -p cli        # prints "nerva 0.0.0"
```

Inspect a GGUF model file (metadata, tensor table, hex dump of a tensor):

```bash
cargo run -p inference --bin gguf-dump -- model.gguf
cargo run -p inference --bin gguf-dump -- model.gguf hex token_embd.weight --len 64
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

## Roadmap

1. **Bootstrap** (done): workspace, tooling, docs, CI.
2. **Sandbox and harness foundations**: command execution with timeouts in `agent-sandbox`; events, sessions and a minimal ReAct loop in `harness-core`.
3. **Plugins**: plugin API, tool registration and a first set of official tools in `harness-plugin`.
4. **CLI/TUI**: interactive REPL with streaming output and tool-call/plan views in `cli`.
5. **Inference, dense models**: model loading, tokenizer, attention, KV cache and sampling in `inference`.
6. **Inference, MoE and scheduling**: expert execution and request scheduling.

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

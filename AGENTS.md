# AGENTS.md

Repository guide for coding agents (Codex, Claude Code and others) working on Nerva.
Human contributors should read [CONTRIBUTING.md](CONTRIBUTING.md). The rules here
match it and add a few agent-specific constraints.

## What this repository is

Nerva is a local-first personal agent runtime written in Rust, organized as one
Cargo workspace. It is in an early stage: most crates have no code yet. Read
[docs/architecture.md](docs/architecture.md) before making structural changes.

## Repository map

| Crate | Path | Owns |
|---|---|---|
| `harness-core` | `crates/harness-core` | Agent runtime: providers (models via `inference-server`), events, ReAct loop, planning, session store, tool runtime, context management |
| `harness-plugin` | `crates/harness-plugin` | Plugin API, tool registration and discovery, plugin lifecycle, official plugins |
| `inference` | `crates/inference` | Local LLM inference: model loading, tokenizer, chat template, attention, KV cache, dense/MoE execution, sampling, scheduling |
| `inference-server` | `crates/inference-server` | `nerva-server` binary: HTTP APIs (Messages, and the IR endpoint harness-core calls) over a shared IR, request validation |
| `cli` | `crates/cli` | `nerva` binary: REPL/TUI, streaming output, session management, tool-call and plan visualization |
| `agent-sandbox` | `crates/agent-sandbox` | Command execution, process lifecycle, filesystem isolation, timeouts, resource limits |

## Architecture boundaries

Allowed dependency direction (arrows point at dependencies):

```text
cli              -> harness-plugin, harness-core
harness-plugin   -> harness-core
harness-core     -> inference-server, agent-sandbox
inference-server -> inference
inference        -> (no internal crates)
agent-sandbox    -> (no internal crates)
```

- Never create a dependency cycle or point an arrow the other way.
- `inference` and `agent-sandbox` must stay usable on their own. They never import
  harness, plugin or CLI types.
- UI code (terminal rendering, input handling) lives only in `cli`.
- Process spawning and OS isolation live only in `agent-sandbox`. Other crates go through it.
- Model math, weights handling and the model's prompt format (tokenizer, chat
  template) live only in `inference`. API formats and HTTP serving live only in
  `inference-server`.
- `harness-core` reaches models only through `inference-server`: it sends IR
  requests to the server's `POST /nerva/v1/generate` endpoint over HTTP, using
  the JSON types in `inference_server::ir`. It never calls `inference` directly.
- Do not add a new crate, or move responsibilities between crates, unless the task
  explicitly asks for it. If you think a boundary is wrong, say so instead of changing it.

## Rules: do not over-engineer

- Implement only what the task asks for. No speculative features, extension points
  or config options.
- No placeholder implementations, `todo!()`/`unimplemented!()` stubs, mock services
  or empty traits "for later".
- Don't add a trait until there are at least two real implementations, or a test
  that needs the seam.
- Before you add a trait, struct or module, look for one that already does the
  job. Two definitions of the same thing cost more than one slightly wider one:
  reuse it, widen a field's visibility, or add a provided method, rather than
  defining a parallel abstraction next to it. Say in your summary what you
  reused and what you added.
- When the seam does appear, write it once. Several types repeating the same
  function body (the same constructor, the same `load`) is the signal; the fix
  is a trait with that body as a provided method, not a copy in each type.
- Put a type where its own code lives, not where its user lives, and keep its
  fields as private as its users allow. A type used by one module belongs in
  that module.
- Don't add a third-party dependency unless the task needs it. If you add one, put it
  in `[workspace.dependencies]` and explain why in your summary.
- Keep diffs minimal. Don't reformat, rename or refactor unrelated code.
- Don't edit `rust-toolchain.toml`, the workspace lints or CI unless the task is about them.

## Code conventions

- Edition 2024. Toolchain pinned in `rust-toolchain.toml`.
- Shared lints in the root `Cargo.toml`: `unsafe_code = "deny"`, `missing_docs = "warn"`,
  `clippy::all = "warn"`, and CI treats all warnings as errors.
- Document public items. Explain *why* in comments, not *what*.
- Return `Result` from library code. No `unwrap()`/`expect()` outside tests unless an
  invariant makes failure impossible, with a comment saying so.
- Any `unsafe` needs a scoped `#[allow(unsafe_code)]` and a `// SAFETY:` comment.

## Workflow

1. Read the relevant crate and `docs/architecture.md` before editing.
2. Make the smallest change that fully solves the task, with tests.
3. Run all checks (below) and fix every failure before you report the task as done.
4. Update README / CONTRIBUTING / AGENTS / docs when you change structure, commands or boundaries.
5. Commit with Conventional Commits (`feat(cli): ...`, `fix(agent-sandbox): ...`), on a
   branch, never directly on `main`.

## Required commands

All four must pass before you finish:

```bash
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

`inference`'s `cuda` feature is off by default and none of the four build it,
so add `cargo check -p inference --features cuda --all-targets` when you touch
it. That needs no GPU or CUDA toolkit; the tests that do are `#[ignore]`d and
run with `cargo test -p inference --features cuda -- --ignored`.
`inference-server` has a `cuda` feature that only passes that one through, so
check it too (`cargo check -p inference-server --features cuda --all-targets`)
when you touch the server's model loading.

Run a single crate with `-p <crate>`, for example `cargo test -p harness-core`.
The CLI runs with `cargo run -p cli -- --help`. The GGUF inspector runs with
`cargo run -p inference --bin gguf-dump -- <file.gguf> [kv|tensors|hex <tensor>|blocks <tensor>]`,
and text generation with
`cargo run --release -p inference --bin generate -- <file.gguf> <tokenizer.json> <prompt>`,
and the Messages API server with
`cargo run --release -p inference-server -- <file.gguf> [--tokenizer FILE] [--chat-template FILE] [--name NAME] [--ctx N] [--addr ADDR] [--threads N] [--device cpu|cuda]`,
and the chat REPL against that server with
`cargo run -p cli -- --model NAME [--server URL] [--system TEXT] [--max-tokens N] [--temperature F] [--workdir DIR]`.

## Python

Python is for dev tooling under `scripts/` only. The Rust build and CI never
run it. Pin packages in `scripts/requirements.txt`; setup is in CONTRIBUTING.md.

## Tests

- Unit tests next to the code (`#[cfg(test)] mod tests`). Integration tests in `crates/<crate>/tests/`.
- Tests must be deterministic and must not use the network or real model weights.
  Put tests that need a local model behind `#[ignore]`.
- Never delete or weaken an existing test to make a change pass.
- Files in `crates/*/tests/fixtures/` are generated by scripts under `scripts/`.
  Regenerate them; never edit them by hand.

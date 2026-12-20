# Contributing to Nerva

Thanks for helping build Nerva. This guide covers setup, coding standards and how
changes get merged. Coding agents should also read [AGENTS.md](AGENTS.md).

## Development environment

1. Install [rustup](https://rustup.rs).
2. Clone the repository. The toolchain pinned in `rust-toolchain.toml`
   (with `rustfmt` and `clippy`) is installed automatically by the first `cargo` command.
3. Check that everything builds:

   ```bash
   cargo check --workspace
   ```

Any editor works. rust-analyzer is recommended.

Python is optional. It is only needed for the scripts under `scripts/`; see
[Python scripts](#python-scripts).

A dev container with NVIDIA GPU access, the CUDA toolkit, the Hugging Face CLI,
Claude Code and SSH access (`ssh nerva-dev`) is also available. See
[.devcontainer/README.md](.devcontainer/README.md) for host requirements, resource
limits, mounts and SSH setup.

## Workspace structure

All code lives in `crates/`. See [README.md](README.md#architecture-overview) for what
each crate is for and [docs/architecture.md](docs/architecture.md) for the allowed
dependency direction. Do not add a new crate without discussing it in an issue first.

## Coding standards

- Format with `cargo fmt --all`. Formatting rules are in `rustfmt.toml`.
- Code must be clean under `cargo clippy --workspace --all-targets -- -D warnings`.
- Lints are set once in the root `Cargo.toml` (`[workspace.lints]`). Every crate
  uses `[lints] workspace = true`. Do not override them per crate without a written reason.
- `unsafe` is denied workspace-wide. If a crate (for example `inference`) really needs
  it, allow it in the smallest scope possible, with a `// SAFETY:` comment, and explain why in the PR.
- Public items need doc comments (`missing_docs` is on).
- Library code returns errors and does not panic: no `unwrap()`/`expect()` outside
  tests, unless an invariant makes failure impossible and a comment says why.
- Keep modules small and focused. Write the code the current feature needs, not
  abstractions for features that might come later.

## Dependency management

- Declare every third-party dependency once, in `[workspace.dependencies]` in the
  root `Cargo.toml`. Member crates reference it with `name.workspace = true`.
- Prefer the standard library. Add a new crate only when it is clearly better than
  writing the code yourself, and say why in the PR description.
- Prefer mature, well-maintained crates with permissive licenses compatible with
  `MIT OR Apache-2.0`.
- Turn off default features you don't need.
- Commit `Cargo.lock` changes along with the change that caused them.

## Python scripts

Nerva itself is pure Rust. Python is only used for developer tooling under
`scripts/`, mainly to produce reference outputs that the Rust tests compare
against. You don't need it to build or test the workspace.

| Script | What it does |
|---|---|
| `scripts/inference/reference_logits.py` | Converts a Hugging Face model to GGUF with llama.cpp and saves the logits `transformers` computes for it, plus llama.cpp's logits for the quantised copies |
| `scripts/inference/chat_template_fixtures.py` | Renders conversations with and without tools with each model's chat template through `transformers`, for the byte-for-byte template tests |
| `scripts/inference/llama_logits/` | C++ program, built by `reference_logits.py`, that runs llama.cpp's CPU backend on a GGUF file and saves its logits |

Setup (Python 3.10 or later; the dev container has it):

```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
```

`reference_logits.py` also needs a llama.cpp checkout, for `convert_hf_to_gguf.py`
and to build `scripts/inference/llama_logits` (llama.cpp's CPU backend, for the
quantised references). Building it needs a C++17 compiler; CMake comes from
`requirements.txt`. Use the commit the current fixtures were generated with, so the converter output
doesn't drift:

```bash
git init /data/llama.cpp
git -C /data/llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp f477f795cb071baf5b8af6488378366a72034ac4
git -C /data/llama.cpp checkout FETCH_HEAD
```

Then pass `--llama-cpp /data/llama.cpp` to the script. It builds into
`/data/llama.cpp/build-nerva-llama-logits`. Its docstring has the full usage.
In the dev container, keep the venv in the repository and llama.cpp under `/data`:
both are host mounts and survive a container rebuild, while the home directory
does not. Outside the container any path works.

When you change a script:

- Pin every package in `scripts/requirements.txt` to an exact version. If you
  bump one, or the llama.cpp commit above, regenerate the fixtures in the same PR.
- Keep scripts out of the Rust build and test path. CI does not install Python.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional scope>): <short summary>
```

- Types: `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`.
- Scope is usually a crate name: `feat(agent-sandbox): add command timeout`.
- Write the summary in the imperative mood, in lower case, with no trailing period.
- Keep each commit focused on one logical change.

## Pull requests

1. Branch from `main` (`feat/...`, `fix/...`, `docs/...`, `chore/...`). Never push to `main` directly.
2. Keep PRs small and focused on one change.
3. Fill in the PR template: summary, affected crates, test evidence.
4. All CI checks must pass. Update docs when behavior or structure changes.
5. Squash-merge with a Conventional Commit title.

## Testing

Run all four checks locally before opening a PR. CI runs the same ones:

```bash
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

`inference`'s `cuda` feature is off by default, so those four never build it.
CI checks it separately, and so should you when you touch it:

```bash
cargo check -p inference --features cuda --all-targets
```

It needs no GPU and no CUDA toolkit: `cudarc` loads the driver at run time.
The tests that do need a GPU are `#[ignore]`d; run them with
`cargo test -p inference --features cuda -- --ignored`.

- Unit tests go in a `#[cfg(test)] mod tests` next to the code they test.
- Integration tests go in `crates/<crate>/tests/`.
- Tests must be deterministic and must not need network access or model weights.
  Gate any test that needs a local model behind `#[ignore]` and document how to run it.
- Add a test that would have caught the bug for every fix.

### Model tests

The `inference` tests compare our logits with `transformers`, and the quantised
models also with llama.cpp:

- `crates/inference/tests/qwen3_tiny.rs` and `lfm3_tiny.rs` run in CI against
  a random 2-layer Qwen3 and 4-layer LFM3 model in
  `crates/inference/tests/fixtures/`: for each, a BF16 file plus `Q8_0` and
  `Q4_0` copies, each with its `transformers` reference logits, and llama.cpp
  logits for the two quantised files (about 1.2 MB in all). The fixtures are
  generated, not hand-edited: rerun
  `.venv/bin/python scripts/inference/reference_logits.py --llama-cpp /data/llama.cpp tiny crates/inference/tests/fixtures`
  and commit all sixteen files. `.gitignore` excludes `*.gguf` and `*.bin` everywhere
  else, so check `git status` shows them.
- `crates/inference/tests/qwen3_reference.rs` checks a real model and is
  `#[ignore]`d. To run it against Qwen3-0.6B:

  ```bash
  hf download Qwen/Qwen3-0.6B
  .venv/bin/python scripts/inference/reference_logits.py --llama-cpp /data/llama.cpp \
      model ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/* /data/qwen3-0.6b
  NERVA_QWEN3_DIR=/data/qwen3-0.6b cargo test -p inference --release -- --ignored
  ```

  The script also writes `model-q8_0.*` and `model-q4_0.*` and copies the
  model's `tokenizer.json`, and the same command runs their tests.
  `NERVA_QWEN3_DIR=/data/qwen3-0.6b cargo test -p inference-server --release -- --ignored`
  sends a Messages API request to the same model. The three GGUF files take about 2.5 GB, so write
  them outside the repository.

## License

By contributing, you agree that your contributions are dual licensed under
`MIT OR Apache-2.0`, as described in [README.md](README.md#license).

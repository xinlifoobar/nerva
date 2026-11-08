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

- Unit tests go in a `#[cfg(test)] mod tests` next to the code they test.
- Integration tests go in `crates/<crate>/tests/`.
- Tests must be deterministic and must not need network access or model weights.
  Gate any test that needs a local model behind `#[ignore]` and document how to run it.
- Add a test that would have caught the bug for every fix.

## License

By contributing, you agree that your contributions are dual licensed under
`MIT OR Apache-2.0`, as described in [README.md](README.md#license).

## Summary

<!-- What does this PR change, and why? -->

## Affected crates

- [ ] `harness-core`
- [ ] `harness-plugin`
- [ ] `inference`
- [ ] `cli`
- [ ] `agent-sandbox`
- [ ] Workspace / tooling / CI / docs only

## Checklist

- [ ] PR title follows Conventional Commits (`type(scope): summary`)
- [ ] Respects the crate dependency direction in `docs/architecture.md`
- [ ] No new third-party dependency, or the reason is explained below
- [ ] Tests added or updated for behavior changes
- [ ] Docs (README / CONTRIBUTING / AGENTS / docs/) updated if structure or commands changed

## Test evidence

```text
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

<!-- Paste results or note anything not run. -->

## Notes for reviewers

<!-- New dependencies, risks, follow-ups. -->

# Contributing to byva-v1

Thank you for considering contributing! This project builds a small bilingual
(Indonesian + English) language model entirely from scratch, with a 100% Rust
production stack (D-0022). These guidelines explain how the project is run so
your contribution fits in.

## How decisions are made

Architectural and method decisions are recorded in `docs/DECISIONS.md`
(D-0001..D-0030) as short ADRs with status, date, rationale, and consequences.
If your change touches something a decision covers, either work within the
decision or propose a revision in your PR description. New cross-cutting
behavior should propose a new `D-00xx` entry.

## Truthfulness rule (D-0008) — please read twice

- Reports must distinguish *implemented*, *tested*, and *not-yet-validated*
  work.
- Never claim a result that was not actually run. Failed gates are recorded
  as failures, honestly, including performance non-wins (see
  `docs/PERFORMANCE.md` for many recorded examples).
- A failing gate blocks the next phase unless an explicit exception is
  documented and approved.

## Development setup

Requirements:

- Rust stable >= 1.89 (pinned by `rust-toolchain.toml`; edition 2024)
- Python 3.12+ (stdlib only for dataset generators/tests; no pip installs
  required)

Build and test:

```bash
cargo build --workspace --release
cargo test --workspace --release
python3 -m unittest discover -s training/tests
```

## The pre-commit gate (mandatory for every commit)

Every commit that changes code must pass, locally, the full gate:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo doc --workspace
python3 -m unittest discover -s training/tests
```

CI runs the same gate. PRs are only merged with CI green.

## Code conventions

- Typed errors via `thiserror`; no `unwrap`/`expect` in library code.
- No new dependencies without a recorded decision; the runtime/training path
  is intentionally dependency-light (see D-0022).
- `unsafe` is narrowly scoped and always carries a `// Safety:` comment.
- SIMD code follows the tier discipline (D-0022 Rev 2): process-wide runtime
  feature detection, mandatory scalar fallback, fixed accumulation order per
  path, and tolerance (not bit-exactness) tests whenever a tier reorders
  reductions.
- Performance changes must include measured before/after numbers (medians of
  repeated interleaved runs; the reference sandbox shows 15-30% machine
  noise). Non-wins are valuable — record them in `docs/PERFORMANCE.md`
  instead of hiding them.
- Temporary benchmarks (`zz_temp*`) must never be committed.

## Checkpoints, corpora, artifacts

Training checkpoints, corpora, and generated datasets never enter Git
(D-0007). Tokenizer artifacts under `artifacts/` are the exception: they are
committed with provenance manifests (D-0017).

## Commit and PR style

- Phase-scoped commits with a short imperative subject, e.g.
  `autodiff: AVX-512 GEMM tier (slice 10) + MSRV 1.89`.
- Update `docs/PERFORMANCE.md` (measurements) and, when applicable,
  `CHANGELOG.md` (user-visible changes) as part of the change.
- PR descriptions: summary of the change, how it was verified, and honest
  notes on anything that did not work.

## Licensing

By contributing, you agree that your contributions are licensed under both
the MIT License and the Apache License 2.0 (dual license, D-0023).

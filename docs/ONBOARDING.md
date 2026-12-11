# Onboarding

This is the short path from a fresh clone to a working environment, plus the
project rules you must know before contributing. For the full documentation
map see the [docs index](README.md).

## What BYVA is

BYVA is a language model built from random initialization, end to end, in this
repository: deterministic BPE tokenizer, verified datasets, PyTorch reference
trainer, pure-Rust trainer (`ne2410`), native Rust inference runtime, and
`byva-cli`. The project goal is to build the model itself. Additional training
methods (the `ne2410-hybrid-pytorch` track, alternative optimizers) exist for
comparison and are labeled by their measured status, never presented as the
product.

## Ground rules (read before contributing)

1. **Truthfulness (D-0008).** A gate is passed only when its checks actually
   ran and the results are recorded. Non-wins and failures are recorded as
   failures. Never upgrade a target into a claim without a measured run behind
   it.
2. **Claims vs measured results.** `docs/PERFORMANCE.md` records measured
   results only, each with its recorded environment. Proposals and targets
   (budgets, gate goals) are hypotheses until a measured run backs them. See
   the "Claims vs measured results" section at the top of
   [PERFORMANCE.md](PERFORMANCE.md).
3. **Artifact hygiene (D-0007).** Corpora, shards, and checkpoints do not go
   into Git. Commit code, docs, and small versioned artifacts (such as the
   tokenizer artifact and its manifest) only.
4. **Preregistration.** Formal A/B benchmarks are written down (hypothesis,
   gates, disposition rule) before the runs execute. See the preregistration
   sections in `docs/TRANSFORMER_BLOCK_AUDIT.md` for worked examples.
5. **No em-dash.** The character U+2014 (em-dash) is rejected by CI in every
   tracked file. Use a comma, colon, parentheses, or a new sentence instead.
   En-dash (U+2013) is allowed, for example in numeric ranges.
6. **PR target.** Pull requests target the `byva/implementation` branch.
7. **Commit message style.** Short prefixes such as `docs:`, `fix:`,
   `chore:`, `exp(p6):`, `bench(p6):` (the number is the phase or effort).

## Setup

1. Install stable Rust; the exact channel is pinned in `rust-toolchain.toml`
   (MSRV 1.89, edition 2024). Make sure `rustfmt` and `clippy` components are
   installed.
2. Python 3 is only needed for the training utilities and Python-side tests.
   The recorded runs used PyTorch 2.15.0+cpu; numpy is not required.

## Verify your environment

~~~bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo doc --workspace --no-deps
~~~

All five must pass. CI runs the same checks plus a `cargo-deny` advisories
job.

## First training run (smoke)

The fastest end-to-end taste of the trainer is the CPU smoke run on the
synthetic stream, no shards or tokenizer needed:

~~~bash
python3 training/train.py --smoke
~~~

This uses the `tiny` frozen configuration (D-0013) with byte-level ids
(D-0015). Useful flags: `--steps`, `--seq-len`, `--batch-size`, and the
D-0034 selectors: `--method pytorch|ne2410-hybrid-pytorch` (track names,
D-0033) or the fine-grained `--optimizer adamw|adamw-rust|adamw-rust-batch`
(the two `adamw-rust` variants are the EXPERIMENT ONLY hybrid track, see
[TRAINING_METHODS.md](TRAINING_METHODS.md)). Checkpoint output takes
`--checkpoint` or its alias `--out`.

## The native (Rust) path

With a shard directory built by `training/build_shards.py` and the committed
tokenizer artifact:

~~~bash
byva-cli train --shards <dir with manifest.json> \
  --tokenizer artifacts/tokenizer/byva-tokenizer-v1.json --out <ckpt> \
  --method ne2410-native
byva-cli convert --checkpoint <ckpt> --out <weights.byva>
byva-cli generate --weights <weights.byva> \
  --tokenizer artifacts/tokenizer/byva-tokenizer-v1.json --prompt "halo"
~~~

`byva-cli train` uses the `ne2410-native` track (`--method` accepts only
that name; `--optimizer adamw|signtrust` selects the in-track optimizer).
Its measured throughput status is the recorded K6 FAIL in
[TRANSFORMER_BLOCK_AUDIT.md](TRANSFORMER_BLOCK_AUDIT.md); it is kept as a
comparison track, not as the default.

## Where things live

- `crates/` : the Rust workspace (see the crate table in the root README).
- `training/` : PyTorch trainer, hybrid kernels, benches, research notes.
- `artifacts/tokenizer/` : committed BPE 32k artifact + training manifest.
- `docs/` : decisions, phase reports, measured numbers (see the
  [docs index](README.md)).

## Where decisions live

Every architectural decision is recorded in
[DECISIONS.md](DECISIONS.md) as a D-entry (D-0001 onward). If you change
something a decision covers, update or amend the decision in the same change
rather than leaving the docs behind.

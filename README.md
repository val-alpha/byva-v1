# BYVA

[![Rust CI](https://github.com/val-alpha/byva-v1/actions/workflows/ci.yml/badge.svg?branch=byva%2Fimplementation)](https://github.com/val-alpha/byva-v1/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.1.0-blue)](https://github.com/val-alpha/byva-v1/releases/tag/v0.1.0)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)](LICENSE-MIT)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-orange)](rust-toolchain.toml)
[![Edition](https://img.shields.io/badge/rust%20edition-2024-orange)](Cargo.toml)

BYVA is an experimental language model project built from random initialization, with a native Rust inference runtime and a versioned conversation/token format.

> Project status: **v0.1.0 tagged release** (2026-12-04). End-to-end stack, deterministic BPE 32k tokenizer, pure-Rust trainer (`ne2410`, parity-gated vs PyTorch), native inference runtime (decode 180 tok/s single-thread fp32), `byva-convert` (torch.save checkpoints parsed without Python), and `byva-cli`. Pretraining campaigns are recorded honestly in `docs/PHASE6_REPORT.md`; known failures (K6 trainer throughput, tool-call emergence at tested scale) are recorded as failures per D-0008. See [CHANGELOG.md](CHANGELOG.md), the [v0.1.0 release notes](docs/RELEASE_NOTES_v0.1.0.md), and the [model card](docs/MODEL_CARD.md) (honest measured results, known failures, and limitations per D-0008).

## Inspiration

BYVA (byv) was created by [@val-alpha](https://github.com/val-alpha) and draws its inspiration from two songs from *La La Land* (2016): **"Mia & Sebastian's Theme"** and **"City of Stars"**. Both are about dreams and the future, chasing something you believe in before anyone else sees it, and paying for that dream with patience, persistence, and a little recklessness.

This project carries that spirit into engineering: build the thing from scratch, from random initialization, step by gated step, even when the target feels far away, the way Sebastian keeps playing, and the way "City of Stars" asks whether the dream is worth it and answers by singing anyway.

## Project constraints

- Pretraining starts from randomly initialized parameters. No third-party model checkpoints or weights are used.
- The model architecture, tokenizer, BYVA conversation format, checkpoint container, and Rust inference runtime are developed in this repository.
- Inference is implemented in Rust. PyTorch is permitted only as a thin training-time tensor/autograd tool.
- Public datasets are admitted only after source, license, and suitability review.
- Hardware acceleration is capability-detected; CPU remains the correctness baseline and fallback.
- Decisions and deviations are recorded in docs/DECISIONS.md.

## Workspace crates

| Crate | Responsibility |
|---|---|
| byva-tokenizer | Deterministic byte-level BPE tokenizer |
| byva-format | BYVA message renderer, streaming parser, and tool-call conversion |
| byva-model | Shared model configuration and architecture definitions |
| byva-runtime | Native Rust inference, sampling, KV cache, and compute backends |
| byva-convert | Training-checkpoint to native .byva conversion |
| byva-tensor | Tensor storage and elementwise primitives for the trainer |
| byva-autodiff | Reverse-mode autodiff engine with SIMD kernel tiers |
| byva-data | Streaming dataset/shard pipeline for training |
| byva-trainer | `ne2410` pretraining/SFT trainer (D-0022) |
| byva-cli | User-facing command-line interface |

Training utilities will live under training/ and are not part of the Rust inference runtime.

## Development

Install stable Rust with rustfmt and clippy components. The toolchain channel is recorded in rust-toolchain.toml.

~~~bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo doc --workspace --no-deps
~~~

## Hardware and training

The initial training target is a Colab NVIDIA T4 (16 GB) using FP16 and gradient accumulation. CUDA, Vulkan, Metal, and CPU support will be added and validated in later phases. A backend is not considered supported merely because its feature flag or dependency exists.

Training methods and their standardized names (`pytorch`, `ne2410-hybrid-pytorch`, `ne2410-native`, D-0033) are documented in [docs/TRAINING_METHODS.md](docs/TRAINING_METHODS.md), including the status of each track: the default stays torch AdamW and the hybrid track remains EXPERIMENT ONLY.

## Phase tracking

Implementation proceeds through gated phases. Completion reports distinguish code added, tests actually run, and work that remains. See docs/DECISIONS.md for initial engineering decisions.

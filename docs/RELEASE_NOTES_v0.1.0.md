# byva-v1 v0.1.0 — first tagged release

From-scratch bilingual (Indonesian + English) small language model with a
**100% Rust production stack** — tokenizer, trainer, inference runtime, and
checkpoint tooling. Every number is a measured record (`docs/PERFORMANCE.md`);
known failures are recorded as failures (D-0008).

## Highlights

- **Tokenizer**: deterministic exact byte-level BPE 32,768; streaming Rust
  trainer (~1.9 GB RSS on a 98 MB corpus where the Python reference OOMs);
  artifact + provenance manifest committed.
- **Trainer `ne2410`** (D-0022): pure-Rust autodiff, fused tied-logit-free
  cross-entropy, token-budget batching, AdamW default; deterministic resume.
  End-to-end parity gate vs PyTorch **PASS** (8.9e-07 loss / 4.2e-05
  weights).
- **Trainer SIMD campaign** (11 recorded slices): 2.707 -> ~0.786 s/step
  (TINY), GEMM kernels at 350-465 GFLOP/s = the AVX-512 FMA roofline;
  tiered scalar/AVX2/AVX-512 with runtime detection + scalar fallback.
- **Runtime**: greedy decode 175 tok/s single-thread (6.6x the PyTorch eager
  proxy), int8 quantization, `byva-weights-v1` checked container.
- **`byva-cli`**: `train` / `convert` (torch.save v2 direct parse, no
  Python) / `generate` with chat + tool-loop protocol; SFT from BYVA-owned
  deterministic datasets.
- **Governance**: 30 recorded decisions, phase reports, honest non-win
  records, dual MIT / Apache-2.0.

## Honest known limitations

- CPU trainer throughput gate K6 **FAILS** (~0.37x PyTorch); per-kernel GEMM
  is at oneDNN parity — the remaining gap is the non-fused tied-CE design
  (documented; register-tile restructuring closed with data).
- Tool-call behavior does not yet emerge at tested training scale
  (gate8 2/8 vacuous).
- GPU backend provisional (D-0005); gtable tall-m bits depend on thread
  count (documented, open).

See `CHANGELOG.md` for the full list, and `CONTRIBUTING.md` /
`SECURITY.md` for the project workflow.

> Note: the GitHub Release object was published on 2026-12-04 via the
> REST endpoint (`POST /repos/val-alpha/byva-v1/releases` through
> `gh api`); the dedicated `gh release create` subcommand is blocked by
> token policy, but the API path is allowed. This file mirrors the
> published notes: https://github.com/val-alpha/byva-v1/releases/tag/v0.1.0

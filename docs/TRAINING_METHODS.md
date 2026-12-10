# Training methods

The project goal is building the model end to end; the training path does
not have to be 100 percent Rust. Additional training methods exist for
comparison only. This page standardizes the method names (D-0033) and
points each name at its real entry point, flags, status, and measured
record. Measured numbers below are copied from the primary records in
`docs/TRANSFORMER_BLOCK_AUDIT.md` and `docs/PERFORMANCE.md`; each row
cites its source experiment.

## The three tracks

| Method name | Entry point | Flags | Status | Measured record |
|---|---|---|---|---|
| `pytorch` | `training/train.py` | `--optimizer adamw` (default) | Official default, numerical reference for every A/B | Baseline arm in P4, P5, and P6 |
| `ne2410-hybrid-pytorch` | `training/train.py` | `--optimizer adamw-rust` (per-tensor kernel, P5), `--optimizer adamw-rust-batch` (batched kernel, P6) | EXPERIMENT ONLY | P5: window median ratio 0.927/0.863 (TINY) and 0.901/0.924 (SMALL) vs `pytorch`, roughly 8 to 14 percent faster at the window median. P6 vs P5: SMALL ratio 0.983/0.965 (2 to 4 percent faster), TINY 1.003/0.974 (no measurable edge); parity bit-identical (loss and weight diff exactly 0.0 in all 20 pairs) |
| `ne2410-native` | `byva-cli train` (D-0022) | `--optimizer adamw\|signtrust` | Not default; K6 FAIL recorded honestly | P4 head-to-head vs `pytorch`: TINY ratio 1.891/1.871, SMALL ratio 2.353/2.383 (slower, gap widens with scale); parity PASS in all windows |

## What each track actually runs

- `pytorch`: pure PyTorch trainer (`training/train.py`). torch AdamW,
  torch autograd, torch GEMMs. This is the default and the numerical
  reference.
- `ne2410-hybrid-pytorch`: the PyTorch trainer with the AdamW update
  replaced by a Rust kernel compiled as a cdylib and loaded via ctypes
  (`training/rust_ops/adamw_rust.rs`, wrapper `training/rust_adamw.py`).
  The kernel writes directly into torch CPU tensor memory (zero-copy
  `data_ptr()`), one call per tensor (P5) or one batched call per step
  (P6). Forward, backward, data, and everything else stay PyTorch.
  CPU fp32 only; fp16 and CUDA are rejected in these modes.
- `ne2410-native`: the pure Rust trainer (`byva-cli train`, D-0022)
  built on `byva_autodiff`, with `OptimizerKind::AdamW` or
  `OptimizerKind::SignTrust` in `crates/autodiff/src/optim.rs`.
  No Python and no PyTorch anywhere in the loop.

## Status discipline

- The `ne2410-hybrid-pytorch` track is EXPERIMENT ONLY by owner
  instruction. No adoption, no default change, no claim in
  `docs/PERFORMANCE.md`, and no K6/D-0022 implication is attached to its
  results. This label stays attached to the name until the owner changes
  the status through a documented decision in `docs/DECISIONS.md`.
- The default optimizer remains torch AdamW (`--optimizer adamw`).
- For planned CPU training runs, the P5 per-tensor mode is the reference
  hybrid mode; the batched mode is a SMALL-shape variant with a measured
  2 to 4 percent edge there and no measurable edge at TINY (P6 record).
- The `ne2410-native` K6 throughput gate (at least 2x PyTorch) is FAIL
  at the current record (P4) and that failure stays recorded honestly;
  the track remains a long-term research path.

## CLI notes (D-0034)

- `training/train.py` takes `--method pytorch|ne2410-hybrid-pytorch` as
  the front-door selector by the standard names above. It is mutually
  exclusive with the fine-grained `--optimizer` flag, which stays for
  backward compatibility and for the batched hybrid variant
  (`--optimizer adamw-rust-batch`). With neither flag, the default
  remains torch AdamW.
- `byva-cli train` takes `--method ne2410-native` (the only valid
  value; the subcommand itself is that track) and keeps `--optimizer
  adamw|signtrust` for the in-track optimizer.
- Checkpoint output: `training/train.py` accepts `--checkpoint` and its
  alias `--out`; `byva-cli train` uses `--out`. The earlier
  inconsistency (only `--checkpoint` on one side, only `--out` on the
  other) is resolved by D-0034.
- D-0022 originally mentioned a `--method ne2410` flag that did not
  exist in the actual CLI; its Revision 3 records the correction.

## Sources

- P4 head-to-head (K6 FAIL record): `docs/TRANSFORMER_BLOCK_AUDIT.md`,
  section "P4 head-to-head PyTorch re-run + non-TINY evidence"; PR #32.
- P5 hybrid optimizer mode (8 to 14 percent): same document, section
  "P5 results (2026-12-07, EXPERIMENT ONLY, after amendment 1)"; PR #33.
- P6 batched kernel (SMALL 2 to 4 percent, TINY no edge, bit-identical
  parity): same document, section "P6 results (2026-12-07, EXPERIMENT
  ONLY)"; PR #34.
- Naming standard: D-0033 in `docs/DECISIONS.md`.

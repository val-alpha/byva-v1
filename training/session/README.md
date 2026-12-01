# Colab session tools (2026-12-01, T4 run #7 + behavior pipeline)

Session-local drivers used for the real T4 run and the first behavior
pipeline (see docs/PHASE3_REPORT.md last addendum). Preserved here so the
work survives Colab runtime resets; none of this is imported by CI.

- `sft_gpu.py` — GPU SFT driver mirroring `crates/trainer/src/sft.rs`
  semantics (render_stream, example-aligned windows, masked loss
  `sum(l*w)/sum(w)`, fresh optimizer). Dataset sources: `--sft-data`
  (jsonl), `--tools` (built-in D-0027 set), `--tools-v3` (varied-operand
  set, gate pairs excluded).
- `gate8_check.py` — 8-check behavior gate driver reusing the
  `bench_tools.py` evaluators against a converted weights file.
- `run_byva_cached.py` — generic launcher: patches the three resume-on-CUDA
  bugs (superseded by PR #14 in-tree fixes, kept for older checkouts) and
  adds token-stream caching with a corpus+tokenizer fingerprint.
- `fetch_fresh.py` / `eval_fresh.py` — doc-level generalization diagnostic:
  fetch fresh docs (offsets beyond the training corpus) from the same five
  sources and eval checkpoint loss on them (vs the window-level val split).
- `pretrain_d192.py` — non-frozen-config pretraining driver for the
  d192/6L capacity point (9,147,264 params: d192/6L/8H/ffn768/seq 1024).
  Reconstructed after the 2026-12-01 session driver was lost with its
  runtime; config was read back from the completed checkpoint
  `ckpt-d192-6l-final-10k.pt` (user's Drive). Semantics mirror
  `training/train.py` (same resume/token-cache conventions); the frozen
  tiny/small configs are untouched.

D-0007 holds: no corpus, checkpoints, or weights are committed here.

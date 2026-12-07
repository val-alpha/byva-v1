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

## Phase-4 corpus pipeline (2026-12-02, reconstructed after runtime loss)

The original three scripts only lived in /content/byva-work and were lost
with the runtime; rebuilt from the phase-4 spec and re-verified against the
live HF hub (2026-12-02):

- `fetch_corpus_v2_parquet.py` — 5-source corpus fetcher (c4-id, wiki-id,
  wiki-en, fw2-ind, fw-edu) with per-source doc budgets (12k/12k/10k/8k/8k)
  and a global offset >= 2500 per source so nothing overlaps the phase-3
  corpus. c4 parts stream through an incremental gzip decoder (download
  stops at budget); parquet files are downloaded whole (HTTP-Range
  resumable) and read with pyarrow (required, not vendored). Reruns resume
  from state.json without double-counting. Verified file counts: c4-id =
  1024 parts (`c4-id.tfrecord-NNNNN-of-01024.json.gz` — the earlier 00512
  guess 404s), wikipedia en=41/id=3, fineweb-2 ind_Latn/train=32,
  fineweb-edu sample/10BT=14 (000..013).
- `build_cache_parallel.py` — 2-worker pre-encoder from a shard directory
  to a `--token-cache` payload. Imports fingerprint/atomic-save helpers
  from `train.py` itself (`byva-token-stream-v1`, json.dumps sort_keys,
  torch.int32, .pt.tmp rename), so format drift is impossible by
  construction; fingerprint mismatch rebuilds, matching cache is a no-op.
  Verified byte-parity against train.py's single-process
  `bpe_token_stream`.
- `backup_loop4.sh` — checkpoint backup loop for Drive: rolling
  `${PREFIX}-latest.pt` every LOOP seconds (default 120) plus tagged
  `${PREFIX}-stepNNNN.pt` every 1000 steps (step read from the ckpt v2
  payload). Target: the shared folder mounted at
  `/content/drive/MyDrive/byva (1)`.

D-0007 holds: no corpus, checkpoints, or weights are committed here.

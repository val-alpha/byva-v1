# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- P2 graph-glue bundle measured and closed as FAIL/mixed (D-0008,
  2026-12-07): REA level-1 + level-2 attribution decomposed the TB7
  residual bucket (trainer-loop glue only ~45-50 ms/~8-9%; propagate
  bookkeeping ~= 0; largest glue item = `Graph::reshape` copying every
  input TWICE, 64 calls/step = 44.6-53.6 ms/step). One opt-in mechanism
  implemented exactly as preregistered -
  `BYVA_TRAIN_RESHAPE_SINGLE_COPY=1` (move the already-fresh
  `Tensor::reshape` buffer into the node instead of copying it again;
  bit-identical by construction). Interleaved A/B (5 pairs x 40 steps
  TINY seed 1, shared binary, all flags pinned on both arms, two
  windows): parity BIT-IDENTICAL (0.000e+00 / 0.000e+00, 11,571,712
  params, both windows) but p50 ratios 0.903 / 0.955 (-9.7% / -4.5%) -
  below the preregistered 10% both-windows gate. Flag stays opt-in
  (default OFF), nothing reverted; new harness
  `training/bench_p2_glue_ab.py` and result JSONs under
  `training/research/p2_glue/`.
- P1 CE-chain bundle measured and closed as FAIL (D-0008, 2026-12-07):
  two opt-in mechanisms implemented exactly as preregistered -
  `BYVA_TRAIN_CE_PROBS_ARENA=1` (bounded global pool for the ~128 MB
  per-step blocked-CE probs buffer, Drop-recycle, cap 2 x >= 16 M cells)
  and `BYVA_TRAIN_GTABLE_ROW_MAJOR=1` (faer nn-form gtable GEMM into a
  row-major [k, n] scratch + transpose, the study's bit-identical v2
  variant). Interleaved A/B (5 pairs x 40 steps TINY seed 1, shared
  binary, all flags pinned on both arms, two windows): parity
  BIT-IDENTICAL (0.000e+00 / 0.000e+00, 11,571,712 params, both
  windows) but p50 ratios 0.953 / 0.972 (-4.7% / -2.8%) - below the
  preregistered 10% gate and the 5% PARTIAL band in both windows.
  Flags stay opt-in (default OFF), nothing reverted; new harness
  `training/bench_ce_bundle_ab.py` and result JSONs under
  `training/research/p1_ce_bundle/`.
- TB7 REA re-attribution of the default state (identification only,
  2026-12-07): CE chain ~206-237 ms (~40% of ~528.5 ms step), per-layer
  x4 GEMMs ~107 ms, residual graph-glue bucket ~175-204 ms (~35%),
  memcpy oracle 11.1-16.9 GB/s. Measured NO-GO dispositions (D-0008):
  fusion softmax->wgrad (<= 1.4-2.2% of step; explains the Path F1
  NON-WIN precedent) and TB7 cache-blocked softmax standalone (ceiling
  1.9-4.2%). Preregistration for the next session recorded in
  `docs/TRANSFORMER_BLOCK_AUDIT.md`: P1 CE-chain bundle (probs arena
  reuse + gtable kernel study), P2 residual/graph-glue bundle.
- Production defaults flip + CE nn-form adoption (transformer-block audit
  chain, 2026-12-07): the three previously opt-in paths become defaults
  with `=0` escape hatches - `BYVA_TRAIN_GEMM_BACKEND` (faer GEMM, D-0031),
  `BYVA_TRAIN_GRAPH_ARENA` (TB4 persistent arena, D-0031), and
  `BYVA_TRAIN_LN_AVX2` (TB5 AVX2 LayerNorm, D-0031). New preregistered
  CE nn-form tied-CE kernels (`ce_logits_nn_form` / `ce_gtable_nn_form`,
  faer nn-form calls whose dst is the production row-major buffer) adopt
  the default CE path via `BYVA_TRAIN_CE_NN_FORM` (D-0032). Preregistered
  interleaved A/Bs (5 pairs x 40 steps, TINY, seed 1, shared release
  binary, every differing flag pinned on both arms; two independent
  windows per A/B, confirming): defaults flip p50 ratios 0.798 / 0.769
  (+20.2% / +23.1%) with parity 3.322e-04 loss / 3.163e-04 weight; CE
  nn-form p50 ratios 0.883 / 0.878 (+11.7% / +12.2%) with BIT-IDENTICAL
  parity (0.000e+00 both, both windows) across 11,571,712 params. Combined same-window
  TINY full-step p50 750.7 -> 528.5 ms/step (~0.70x); vs the recorded
  PyTorch baseline the trainer ratio improves from ~0.48x to ~0.56x - K6
  (>=2x) remains FAIL (D-0008). New harnesses
  `training/bench_defaults_flip_ab.py` and `training/bench_ce_nnform_ab.py`;
  committed result JSONs under `training/research/tb6_ce_nnform/`; TB6
  closed at identification and the packed-panel wgrad candidate rejected
  (2-4x worse in the REA micro-bench). See `docs/DECISIONS.md`,
  `docs/TRANSFORMER_BLOCK_AUDIT.md`, `docs/PERFORMANCE.md`.

### Added

- Governance hardening (2026-12-07): model card `docs/MODEL_CARD.md`
  (honest v0.1.0 record: measured smoke-scale results, known failures K3/K6,
  NOT RUN gates, limitations, ethical notes); `CODE_OF_CONDUCT.md`
  (Contributor Covenant 2.1); `deny.toml` + a new `deny` CI job running
  cargo-deny (advisories, licenses, bans, sources) via the SHA-pinned
  `EmbarkStudios/cargo-deny-action` v2.1.5; `docs/RELATED_WORK.md`
  (external performance research notes with per-entry verification level);
  and an artifact backup policy section in `docs/DATA.md` (D-0007, honest
  single-copy risk statement). README now links the model card.
  Known limitation, recorded honestly: code-coverage reporting was reviewed
  and deliberately deferred (CI fragility); fuzz targets are checked in CI
  but not run on a schedule; benchmarks stay manual per D-0010.
- TB4+TB5 combined execution (transformer-block audit, 2026-12-06): opt-in
  flags `BYVA_TRAIN_GRAPH_ARENA=1` (persistent per-spec leaf buffers +
  persistent flat grads written in place in `train_step`; bit-identical to
  the legacy path by construction and verified at production scale) and
  `BYVA_TRAIN_LN_AVX2=1` (AVX2 LayerNorm forward 2-pass / backward 3-pass
  kernels with a fixed 16-row-block grid; thread-count independent;
  parity-gated f64 fold noise). Interleaved A/B vs the adopted faer state:
  0.949 / 0.944 p50 ratios (+5.1% / +5.6%, +31-35 ms/step) with parity
  5.2e-06 / 4.8e-06 across 11,571,712 params - ADOPTED as OPT-IN per the
  preregistered rule, defaults stay OFF. New harness
  `training/bench_tb45_ab.py`. See `docs/TRANSFORMER_BLOCK_AUDIT.md` and
  `docs/PERFORMANCE.md`.
- TB3 softmax ILP4 sweep (transformer-block-audit bundle, 2026-12-04):
  opt-in flag `BYVA_TRAIN_SOFTMAX_ILP4=1` routes the fast tied-CE forward
  sweep through a 2-pass unroll-x4 kernel with four independent f64 partial
  sums folded pairwise (max pass bit-identical; only the f64 fold order
  changes). REA variant sweep selected it BEFORE the A/B (-12-13% standalone;
  the preregistered single-pass online variant measured slower and the
  f32-fold variant failed the accuracy gate). End-to-end A/B vs the adopted
  faer backend: ratio 0.973 p50 with PERFECT parity (0.000e+00 loss and
  weight diffs, 11,571,712 params) - NON-WIN per the preregistered rule,
  flag stays default-OFF; TB1/TB2 verified already covered by the faer
  backend flag. See `docs/TRANSFORMER_BLOCK_AUDIT.md` and
  `training/bench_softmax_ilp4_ab.py`.
- TB4 loader/bookkeeping attribution (measurement-only, 2026-12-05):
  per-step trainer shell measured at production shapes - the bucket is
  concrete memcpy/free work (~35 ms/step: 46 MB whole-parameter leaf copy
  ~14 ms, graph drop cycle ~17.6 ms, flat grads copy ~3.5 ms), not shard
  decode (the corpus is preloaded). Persistent-arena fix preregistered as
  a candidate (~5%, below the 10% gate alone) and NOT executed. See
  `docs/TRANSFORMER_BLOCK_AUDIT.md`.
- Transformer block audit (measurement-only, 2026-12-04): corrected step
  decomposition via slope method on the production graph (block ~70-100
  ms/step vs PyTorch 56.5 ms; embed+tied-CE intercept ~340-360 ms is the
  true largest bucket; earlier "~550 ms block" figure recorded as a
  subtraction-artifact correction), robust ffn_out backward anomaly
  (14-16 ms vs 5-6 ms symmetric twin, ~8x torch), and preregistered
  optimization paths TB1-TB5 with fixed decision rules.
  See `docs/TRANSFORMER_BLOCK_AUDIT.md` and the PERFORMANCE.md section.
- TB3 decomposition addendum (same day): production tied-CE timed with
  the GEMM backend toggled (legacy 315.5 vs faer 225.9 ms fwd+bwd);
  post-faer non-GEMM is dominated by the forward softmax statistics
  sweep (~75-90 ms; already fully AVX2, structural headroom only);
  revised TB3 (fused single-pass max+exp+sum, ~50-60 ms/step expected)
  and a preregistered TB1+TB2+TB3 bundle option (~16-21% combined).
- Opt-in pure-Rust GEMM backend for the trainer (`faer` 0.24, MIT OR
  Apache-2.0, D-0022-safe): compile-time feature `faer-gemm` (pass-through
  on byva-trainer/byva-cli) + runtime flag `BYVA_TRAIN_GEMM_BACKEND=faer`
  routes the three f32 batched GEMM forms (nn/nt/wgrad) through faer with
  fixed-width block determinism (bit-identical across thread counts per the
  binding rule). A/B (5 interleaved pairs x 40 steps, TINY protocol): p50
  ratio 0.815 (18.5% faster, +140.4 ms/step, matching the Stage-0 GEMM
  deficit prediction), parity PASS (loss 3.374e-04 / weights 3.211e-04 vs
  gates 5e-3/1e-3) -> adopted OPT-IN, default build unchanged. Includes
  `training/bench_gemm_backend_ab.py` harness and a documented faer 0.24.4
  strided-dst kernel hazard (wrong results/heap corruption) with the
  view-construction contract that avoids it.
- `docs/PROPOSAL_RUST_TRAINING.md` — new "Prior art for the other components"
  section (2026-12-04 web survey): records published prior art for K2
  (tied-logit-free CE: mgmalek 2023, Liger-Kernel arXiv:2410.10989, Apple CCE
  arXiv:2411.09009), K4 (token-budget batching / sequence packing, e.g.
  arXiv:2107.02027 and production frameworks), K1 (compiled-step direction),
  and cross-thread determinism (Megatron deterministic mode, RepDL
  arXiv:2510.09180) — ne2410 stays an independent implementation with cited
  prior art, not a novelty claim.
- `training/research/hybrid_adamw/` — exploratory reference material for a
  hybrid training step: a dependency-free Rust AdamW cdylib
  (`adamw_rust.rs`) updating torch tensor memory in-place (zero-copy via
  ctypes) while PyTorch+MKL keeps the GEMM/autograd/CE parts, plus the
  interleaved timing harness (`bench_hybrid.py`), a 300-step parity harness
  (`parity300.py`) with its recorded log, and results (hybrid +10-15%
  per step, 4/4 rounds; parity aligned through the tested horizon, param
  diff saturates at 3.6e-3 rel 6.6e-4). Not wired into the BYVA trainer;
  kept for future reference.
- `BYVA_TRAIN_FUSED_CE=1` experiment flag (default OFF): routes the tied-CE
  f32 backward through the column-partitioned, cache-resident fused kernel
  (`fused_ce_backward`, bit-identical across thread counts per the binding
  determinism rule), plus `training/bench_fused_ce_ab.py` — an interleaved
  A/B harness (legacy vs fused, paired numeric checkpoint comparison with
  the parity gates) implementing the `docs/PATH_F_FUSED_CE_PROPOSAL.md`
  protocol. Measured NON-WIN (p50 ratio 1.042, parity weight gate marginal
  miss 1.054e-3 vs 1e-3): Path F1 closed, flag stays default-OFF.
- `docs/PATH_F_FUSED_CE_PROPOSAL.md` — design + experiment plan for the fused
  tied-CE backward (column-partitioned, cache-resident; variants F1/F2/F3,
  binding determinism requirements, and a decision rule agreed before
  running). Path F is the only remaining route toward the K6 throughput gate
  after the bf16 probs non-win.
- `BYVA_TRAIN_BF16_PROBS=1` experiment flag (default OFF): stores the tied-CE
  probability cache as bf16 with inline widening in the GEMM kernels, plus
  `training/bench_bf16_ab.py` — an interleaved A/B harness (f32 vs bf16,
  paired numeric checkpoint comparison) implementing the
  `docs/BF16_PROBS_PROPOSAL.md` protocol.
- `BYVA_TRAIN_THREADS=N` override for the trainer's parallel partition width
  (default: automatic detection), enabling reproducible runs and
  thread-count A/B benchmarks.

### Fixed

- Cross-thread-count determinism in the tied-CE GEMM dispatchers: the same
  output row could take the FMA vector path under one thread partition and
  the scalar edge sweep under another (chunk-relative edge assignment), so
  gradients differed in the last bits across thread counts (measured up to
  ~1.2e-9 on ghidden, ~2.3e-10 on gtable). Dispatcher partitioning is now
  aligned to the kernels' batch-local 6-row tile grid; results are
  bit-identical across partition widths (unit-tested) and end-to-end runs at
  different `BYVA_TRAIN_THREADS` produce byte-identical checkpoints.

### Performance (recorded non-win)

- bf16 probs A/B executed: arm B is 7.1% slower p50 and loses in 5/5
  interleaved pairs; Path P (low-precision probs cache) is closed as a
  non-win, Path F (fused tied-CE) remains the only route toward K6. Full
  numbers and interpretation in `docs/PERFORMANCE.md`.

## [0.1.0] - 2026-12-04

First tagged release of **byva-v1**: a from-scratch, bilingual (Indonesian +
English) small language model with a 100% Rust production stack — tokenizer,
training, inference runtime, and checkpoint tooling, with no Python/PyTorch
dependency on the production path (D-0022). Every number below is a measured
record (`docs/PERFORMANCE.md`, `docs/PHASE*_REPORT.md`); known failures are
recorded as failures, not claims (D-0008).

### Added

- **Tokenizer** (`byva-tokenizer`): deterministic exact byte-level BPE,
  vocabulary 32,768 (D-0017/D-0018); streaming Rust trainer for large corpora
  (D-0021, ~1.9 GB peak RSS on a ~98 MB corpus where the reference Python
  trainer OOMs); production artifact committed with a training manifest
  (5.01 bytes/token on its own corpus).
- **Training method `ne2410`** (D-0022, user-named): pure-Rust trainer built on
  `byva-tensor`, `byva-autodiff`, `byva-data`, `byva-trainer` — compiled static
  step program, fused tied-logit-free cross-entropy (logits never
  materialized), constant-FLOPs token-budget batching, AdamW default with
  decoupled weight decay and global-norm clipping; deterministic resume
  (`byva-train-rust-checkpoint-v1`).
- **SignTrust optimizer** (D-0022): BYVA's own sign-based optimizer with
  per-layer trust ratio, selectable via `--optimizer signtrust`. Its recorded
  gate FAILED at TINY (honest record); it stays a non-default flag pending
  re-evaluation at larger batch sizes.
- **Inference runtime** (`byva-runtime`): greedy decode with preallocated KV
  cache and no per-token allocation; int8 weight quantization; tiered SIMD
  backends (scalar / AVX2+FMA / AVX-512) behind runtime feature detection with
  a mandatory scalar fallback. Measured TINY fp32 greedy decode: 175 tok/s
  single-thread vs the PyTorch eager proxy's 26.6 tok/s (6.6x).
- **`byva-weights-v1`** container format (D-0024): little-endian, versioned
  header, canonical tensor order, checked parsing with a full typed error
  taxonomy; `byva-convert` parses `torch.save` v2 checkpoints directly
  (zip + pickle), no Python converter required.
- **`byva-cli`**: `train`, `convert`, `generate` (chat/tool-loop protocol with
  special-token schema: system/user/assistant/tool/think/call/result), SFT
  from BYVA-owned JSONL datasets (`--sft-data`).
- **Data pipeline** (`byva-data`): JSONL streaming, NFC normalization, dedup,
  SHA-256 shard manifests, resumable shard building.
- **BYVA-owned dataset generators** (stdlib-only, deterministic, no external
  data): pretraining corpus fetcher, tools-v3 SFT dataset, chat-v1 SFT dataset
  (byte-identical output across machines, verified).
- **Trainer SIMD campaign** (11 recorded slices, `docs/PERFORMANCE.md`):
  AVX2+FMA GEMM tier, AVX-512 16-lane tier, packed-panel CE kernels, parallel
  AdamW, zero-copy grad accumulation. Trainer step time 2.707 -> ~0.786 s/step
  (TINY protocol) with an end-to-end numerical parity gate vs PyTorch PASSING
  at 8.9e-07 (loss) / 4.2e-05 (weights); GEMM kernels measured at
  350-465 GFLOP/s, at the AVX-512 FMA roofline.
- **Decision governance**: 30 recorded decisions (D-0001..D-0030) with
  revisions, including MSRV 1.89 (D-0004 amendment) and dual MIT/Apache-2.0
  licensing (D-0009/D-0023).
- **Fuzzing**: cargo-fuzz targets (including the `byva-convert` torch.save
  pickle parser) and a proptest gradcheck for the autodiff engine, plus a
  deterministic adversarial battery for the untrusted-input parsers.

### Known limitations (honest record)

- **CPU trainer throughput gate K6 FAILS** (`>= 2x PyTorch`): currently
  ~0.37x PyTorch on the same machine. Per-kernel GEMM efficiency is at
  parity with oneDNN (~97-100%); the remaining gap is concentrated in the
  non-fused tied-CE design (128 MB cached probabilities) and is documented
  as closed for register-tile restructuring (eleventh slice).
- Tool-call / identity behavior does not yet emerge at tested training scale
  (gate8 2/8 vacuous, effectively 0/8) — recorded, not claimed otherwise.
- GPU backend (wgpu/cudarc) is provisional per D-0005: compiled-in and
  runtime-detected only; no recorded validated GPU run yet.
- gtable tall-m results depend on thread count (bit-stable per thread count;
  documented, open future work).

[0.1.0]: https://github.com/val-alpha/byva-v1/releases/tag/v0.1.0

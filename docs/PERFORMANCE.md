# Performance Baseline: CPU Only

First recorded performance baseline for BYVA tokenizer and format components.
Numbers are single-session medians from Criterion on this specific machine; treat
them as relative baselines for regression tracking, not absolute product claims.

## Claims vs measured results

Everything in this file is a **measured result**: it was produced by a run
recorded here or in a linked report, with its environment (date, toolchain,
CPU, cores) written down. The following separation applies across the whole
repository and this file is the reference for it:

- A **measured result** is a number backed by a recorded run (Criterion
  output, benchmark JSON, console log in `training/research/`, or a phase
  report). It is always reproducible from the stated environment.
- A **target** (for example the D-0019 decode budgets, or the K6 throughput
  goal) is a goal written before measurement. Targets are labeled as targets
  wherever they appear.
- A **claim** is the statement that a target was met. A claim is only
  legitimate when it cites the measured result that backs it, in this file or
  a linked report. The D-0019 TINY budget, for example, is claimed met by the
  runtime below because the int8 + AVX2 measurement backs it.
- **Proposals** (`PATH_F_FUSED_CE_PROPOSAL.md`, `BF16_PROBS_PROPOSAL.md`,
  `PROPOSAL_RUST_TRAINING.md`) contain hypotheses and plans. Their numbers,
  when present, are expectations or preregistered gates, never results.
- **Non-wins are recorded as non-wins** (D-0008). A failed gate or a lost A/B
  arm is kept in the record with its numbers, not silently dropped.

## Environment of the recorded run

- Date: 2026-11-26
- Toolchain: stable rustc 1.100.0, criterion 0.7, `bench` profile (optimized)
- CPU: Intel(R) Xeon(R) 6985P-C @ 2.30GHz, 5 cores visible to the sandbox
- GPU: none detected, no `nvidia-smi`, no `/dev/dri`, no `/dev/kfd`, no VGA/3D
  PCI devices. Per D-0005 a backend is not "supported" until validated on real
  hardware, so no GPU numbers exist yet.

## Reproduce

~~~bash
cargo bench --workspace
~~~

Criterion stores its baselines under `target/criterion/`.

## Tokenizer (small-model table: 8,192 merges, ~8.6k vocab)

| Benchmark | Input | Median | Throughput |
|---|---|---|---|
| tokenizer_encode | 576 B text | 17.3 µs | 31.8 MiB/s |
| tokenizer_decode | 576 B / 576 tokens | 12.3 µs | 44.7 MiB/s |
| tokenizer_load (JSON artifact parse + validate) | 8k merges (~200 KB JSON) | 397 µs | 505 MiB/s |

Notes:
- Encode covers NFC normalization + BPE with the small merge table.
- Decode expands every token to bytes and validates UTF-8.
- Production artifacts (32k–48k vocab) will be slower to load; the load benchmark
  uses `from_merges` because `from_artifact` intentionally rejects sub-32k tables.

## Format: renderer, streaming parser, OpenAI conversion

Conversation fixture: system + (user → assistant[think, tool call] → tool result →
assistant[text]) per turn, tool definitions present; byte-level tokenizer with an
empty merge table.

| Benchmark | Workload | Median | Throughput |
|---|---|---|---|
| format_render | 1 turn (~403 tokens out) | 8.8 µs | n/a |
| format_render | 8 turns (~2,153 tokens out) | 46.9 µs | n/a |
| format_parse | 1 turn, 403 tokens streamed | 7.3 µs | 55.3 M events/s |
| format_parse | 8 turns, 2,153 tokens streamed | 52.7 µs | 40.9 M events/s |
| format_openai | events_to_openai, 8 turns | 2.6 µs | n/a |

Streaming-parser throughput is per token fed (each push expands tokens to bytes,
maintains parser state, and emits deltas).

## Tokenizer: production 32,768-vocab artifact (D-0017)

Recorded 2026-11-28 on the same environment (Xeon 6985P-C, stable rustc,
criterion 0.7). These use the committed
`artifacts/tokenizer/byva-tokenizer-v1.json` (32,465 merges) via `from_artifact`,
i.e. the real production table, not the synthetic 8k one.

| Benchmark | Input | Median | Throughput |
|---|---|---|---|
| tokenizer_encode | 576 B text, 32k table → 240 tokens | 49.1 µs | 11.7 MiB/s |
| tokenizer_decode | 576 B / 240 tokens, 32k table | 7.7 µs | 74.8 MiB/s |
| tokenizer_load (`from_artifact`: JSON parse + full validation) | 32,465 merges (~823 KB JSON) | 1.86 ms | 453 MiB/s |

Notes:
- Production encode is ~2.8× slower than the 8k table (deeper merge chains to
  inspect), but produces 240 vs 576 tokens on the same text, the 2.4×
  compression is what matters downstream: fewer tokens into the model.
- Load is a one-time cost per process and stays under 2 ms at production size.
- Same 576 B bilingual sample as the 8k baseline for direct comparison.

## Decoder reference proxy (PyTorch, training-side, NOT the D-0019 claim)

Recorded 2026-11-28, same environment. `training/bench_decode.py` on the
TINY checkpoint (11.7M params, fp32, greedy, no KV cache, full forward per
token), PyTorch CPU, `torch.set_num_threads(1)`, prompt 128 + 128 new tokens,
median of 5 runs:

| Model | Threads | Median throughput |
|---|---|---|
| TINY (PyTorch reference) | 1 | 26.6 tok/s |

This is the training-side baseline only. The D-0019 budget (TINY >= 200
tok/s single-thread fp32 greedy) is claimed met exclusively by the Rust
runtime measured with the Phase 7 harness; the reference implementation is
~7.5x below budget, which is the headroom the Rust decode loop (incremental
context, allocation-free per-token path) must recover and exceed.

Reproduce:

~~~bash
python3 training/bench_decode.py --checkpoint <ckpt.pt>
~~~

## Rust runtime decode, fp32 scalar (Phase 5, D-0023)

Recorded 2026-11-28 on the same environment (Xeon 6985P-C, stable rustc
1.100.0, criterion 0.7, release build). TINY configuration (11.7M params,
D-0013) with synthetic SplitMix64 fixture weights (D-0023), scalar fp32
backend, preallocated KV cache, greedy, single thread. Measured via
`cargo bench -p byva-runtime --bench decode_bench` (64-token prompt prefill
excluded from timing, 64 greedy decode tokens per iteration, 100 samples):

| Model | Backend | Median per token | Throughput |
|---|---|---|---|
| TINY | scalar fp32 | 5.70 ms | 175 tok/s (174.4–176.4) |

Notes:
- 6.6x above the PyTorch reference proxy (26.6 tok/s, above), which had no KV
  cache and re-ran the full forward per token.
- The D-0019 budget (TINY >= 200 tok/s) is NOT claimed here; the formal claim
  belongs to the Phase 7 harness. The remaining ~14% gap is expected to close
  with the int8 default path and SIMD backend (D-0019), which are not built
  yet at Phase 5.
- Logits projection (tied embeddings, 32,768 x 256 fp32 = 33.5 MB streamed
  per token) dominates the scalar decode cost; this bounds the scalar fp32
  ceiling and motivates the int8 default path.

## Rust runtime decode, int8 + widening SIMD (Phase 7, D-0019/D-0026)

Recorded 2026-11-28 on the same environment. Same TINY fixture and bench
protocol (`cargo bench -p byva-runtime --bench decode_bench -- --sample-size
20`):

| Model | Backend | Median per token | Throughput |
|---|---|---|---|
| TINY | scalar fp32 (Phase 5 baseline) | 5.70 ms | 175 tok/s (174.4–176.4) |
| TINY | scalar fp32 (re-measured, Phase 7) | 5.52 ms | 179.9–182.2 tok/s |
| TINY | scalar int8 (pre-SIMD, superseded) | 5.67 ms | ~176 tok/s (+1.4% slower than fp32) |
| TINY | **int8 + AVX2/FMA widening** | **82.11 ms** / 64 tokens → 1.283 ms/token | **769.6–787.7 tok/s** |

- The scalar int8 row is kept as an honest negative intermediate result: a
  scalar `f32::from(i8) * activation` loop costs the same as the fp32 `dot`
  (already auto-vectorized by LLVM); the 4x bandwidth cut of 1-byte weights
  is only realized with widening conversion in vector registers.
- With the AVX2+FMA widening backend the int8 path is ~4.3x faster than
  fp32 and meets the D-0019 budget (TINY >= 200 tok/s) at ~3.9x above the
  bar; the formal claim is recorded in D-0026 and `docs/PHASE7_REPORT.md`.
- Quality: teacher-forced CE on the real Phase 6 SFT weights, fp32 0.049713
  vs int8 0.049761 (delta 0.000047, threshold 0.05); identity recall via
  `generate --precision int8 --chat` decodes the exact byva/BYV sentences.

## What is deliberately absent

- GPU benchmarks: no GPU in this environment; will be recorded only after
  capability detection and validation on actual hardware (Phase 5/7).
- Dataset/shard benchmarks: Phase 2 and later.
- SIMD and quantized-path numbers for the **trainer**: training-side SIMD
  and int8/int4 training paths remain open work (the recorded SIMD/int8
  numbers above are runtime decode only, Phase 7).

## Trainer step baseline: PyTorch reference vs ne2410 Rust trainer (R4, D-0022)

- Date: 2026-11-28
- Toolchain: torch 2.15.0+cpu (5 threads, Python 3.12.14); Rust release build
  (rustc 1.100.0), scalar fp32 autodiff tape, one graph per step
- CPU: Intel(R) Xeon(R) 6985P-C @ 2.30GHz, 5 cores visible to the sandbox
- Config: TINY (D-0013, 11,670,016 params), seq 128, batch 8, exactly 1024
  tokens/step, AdamW lr 1e-3 / weight decay 1e-2 / eps 1e-8 / betas 0.9+0.999
- Parity context: same shards, same initial weights, same explicit batches;
  max abs loss diff 1.237e-06 over 4 steps, max abs final-weight diff
  8.36e-05 (harness: `training/parity_rust_ne2410.py`)

| Trainer | s/step | Notes |
|---|---|---|
| PyTorch reference (`training/train.py` math) | **0.386** | median-of-run mean over 4 steps; BLAS-backed |
| ne2410 Rust trainer (R3/R4 state) | **~19.9** | marginal over 20 steps incl. CLI overhead; scalar tape, per-step graph allocation, no SIMD/fusion |

Notes:
- This is the R5 (K1/K2) starting point, not a gate result. The ne2410
  throughput bar (≥ 2× the PyTorch baseline at equal tokens/step) is claimed
  only in R5 with the fused compiled step, zero-alloc path, and
  tied-logit-free CE in place.
- The PyTorch baseline supersedes the earlier proxy figure (26.6 tok/s decode,
  above) for training-step comparisons; that proxy measured greedy decode
  without KV cache, a different workload.

## Trainer step throughput: ne2410 K2 fused kernels (R5, D-0022)

- Date: 2026-11-28
- Toolchain: Rust release build (rustc 1.100.0), fused f32 kernels in
  `crates/autodiff/src/graph.rs`; torch 2.15.0+cpu (5 threads, Python
  3.12.14) for the reference
- CPU: Intel(R) Xeon(R) 6985P-C @ 2.30GHz, 5 cores visible to the sandbox
- Config: TINY (11,670,016 params), seq 128, exactly 1024 tokens/step,
  40 steps (eval steps excluded from step-time samples), AdamW lr 1e-3,
  weight decay 1e-2 (harness: `training/bench_ne2410.py`)

| Trainer | mean s/step | p50 | p99 | Notes |
|---|---|---|---|---|
| PyTorch reference | **0.275** | 0.278 | 0.299 | AVX-512 MKL; 0.28-0.39 across sessions |
| ne2410 (R3/R4 scalar tape) | ~19.9 | - | - | R4 starting point |
| ne2410 AdamW (R5, K2) | **2.628** | 2.533 | 3.401 | fused threaded kernels, f32 accumulation |
| ne2410 SignTrust (R5, K2) | **2.673** | 2.687 | 3.276 | optimizer cost ~80 ms/step |

K2 kernel work (deterministic, thread-count independent):

- f32 accumulation with fixed sequential order per output element; parallelism
  only over disjoint output rows/elements (fixed partition), so results are
  bit-identical for any thread count. Parity gate after the rewrite: max abs
  loss diff 8.900e-07, final-weight diff 5.903e-05 (both improved vs R4's
  f64-accumulated 1.237e-06 / 8.36e-05).
- Cross-entropy: per-row stats cached in forward (max/sum/loss), backward
  split into two parallel passes (hidden grads, then embedding-table grads);
  tied-logit-free (full `[tokens, vocab]` logits never materialized). The R4
  backward wrote the 33.5 MB `gtable` once per row (~34 GB of traffic/step).
- Matmuls: axpy-form over a transposed operand (`batched_nt_rows` now
  transposes to `[k, n]` and reuses the NN kernel). Kernel micro-benchmark
  (1024x256x768, release): dot form 10.3 G MAC/s aggregate -> axpy form
  38.5 G MAC/s (NT) and 42.4 G MAC/s (NN); single-thread `dot_f32` 5.5
  G MAC/s. Step time 19.9 -> ~4.5 (first fusion round) -> ~2.5 s/step.
- Allocations: per-step graph leaf-copy + value collection measured at
  ~25 ms of a ~2.5 s step (~1%); the full K1 tape-replay program/arena
  (zero-alloc step) is deferred as not the bottleneck.

Gate results (D-0022/K6, honest record):

- **Throughput gate FAIL: 0.10x** vs PyTorch (bar >= 2x). Portable safe Rust
  (SSE2-baseline auto-vectorization) measures ~42 G MAC/s aggregate vs
  PyTorch's AVX-512 MKL dispatch. Recorded for D-0022 revision 1: options are
  explicit SIMD/intrinsics or a GPU backend (candidate R7 work), a revised
  gate definition, or a D-0008 documented exception. Direction decided in
  D-0022 Revision 2 (2026-11-28): explicit SIMD/intrinsics, validated by the
  Phase 7 runtime harness (widening SIMD gave 4.3x decode on this machine).
- **SignTrust gate FAIL at TINY**: held-out loss at 40 steps, equal wall-clock
  (AdamW lr 1e-3 wd 1e-2: 4.4478; SignTrust evals worsen monotonically after
  step 10 on this synthetic corpus): lr 2.5e-4 (0.25x) -> 4.8041, 5e-4 (0.5x)
  -> 5.8373, 1e-3 (1x) -> 5.4549, 2e-3 (2x) -> 6.5643; weight decay 5x/10x at
  the two lower lrs -> 5.8226 / 4.7831 (no trend change). Consistent with the
  small-batch caution (arXiv:2509.01440): batch 8. SignTrust stays a
  non-default flag; re-evaluation deferred to a larger-batch/corpus setting.
- p99 step latency recorded above (3.401 s AdamW / 3.276 s SignTrust) next to
  the means, per the K6 latency discipline row.

## Trainer axpy kernels: AVX2 widening (D-0022 Rev 2, first slice)

- Date: 2026-12-02. Toolchain: rustc 1.100.0 release; same sandbox
  (Xeon 6985P-C, 5 cores) as the R5 baseline above.
- Scope: the elementwise `slot += s * row` axpy inner loops of the
  batched matmul forward/backward kernels and the tied-CE backward now
  dispatch to an AVX2 path (`axpy_row`) when the CPU supports `avx2`;
  `BYVA_TRAIN_SIMD=0` forces the scalar path for A/B runs. The AVX2 path
  uses separate mul+add (no FMA) with 1:1 lane mapping, so accumulation
  order and per-op rounding are unchanged: results are bit-identical to
  the scalar path by construction, and `dot_f32` reduction kernels stay
  scalar (wider reductions would change rounding order).
- Protocol: TINY, 1024 tokens/step, 40 steps, AdamW lr 1e-3 wd 1e-2,
  seed 1, log-every 1 (step-1 warmup excluded from samples).
- Bit-identity verification: the scalar and AVX2 runs produced
  **identical loss histories for all 40 steps** and the final
  checkpoints match with **max abs weight diff 0.0**. Unit tests pin the
  AVX2-vs-scalar bit identity across sizes 1..1000 and the kernel against
  a naive sequential reference.

| Trainer | mean s/step | p50 | p99 |
|---|---|---|---|
| ne2410 scalar (BYVA_TRAIN_SIMD=0) | **2.791** | 2.754 | 3.018 |
| ne2410 AVX2 axpy (default) | **2.399** | 2.406 | 2.529 |
| PyTorch reference (same session) | 0.317 | - | - |

Gate results (honest record):

- AVX2 axpy slice: **1.16x** over the scalar path on mean step time, a
  real but modest gain; the K6 throughput gate (>= 2x PyTorch) remains
  **FAIL** at **0.13x** (7.6x slower). The remaining gap is dominated by
  memory-bound transfer at these tile sizes, the scalar dot-form
  reductions, and MKL's AVX-512 dispatch.
- Follow-up candidates (recorded, not started): FMA accumulation
  (requires a tolerance-based parity decision, breaks bit-identity with
  the scalar path), SIMD dot-form reductions (same constraint),
  elementwise kernel widening (gelu/softmax/layer-norm backward).

## Trainer GEMM tier: register-blocked AVX2+FMA + blocked tied-CE (D-0022 Rev 2, second slice)

- Date: 2026-12-03. Toolchain: rustc 1.100.0 release; same sandbox
  (Xeon 6985P-C, 5 cores, AVX2+FMA).
- Scope, two escalations stacked:
  1. **Blocked tied-CE fast path**: the vocab table streams once per
     128-row block instead of once per row, and the forward exponentials
     are cached (`probs`, capped at 512 MiB) for reuse by the backward.
     Forward and `ghidden` stay bit-identical to the streaming path by
     construction; `gtable` picks up a small documented rounding
     difference (probabilities come from the forward sweep instead of a
     dot-product recompute). The cache is bounded and `BYVA_TRAIN_SIMD=0`
     restores the full legacy path.
  2. **`gemm` FMA tier**: register-tiled AVX2+FMA kernels
     (`nn` / `nt` / `wgrad`) with fixed output partitions and
     register-private accumulators, wired under every dense op and the
     CE forward/backward. `BYVA_TRAIN_FMA=0` keeps the bit-identical
     axpy tier; `BYVA_TRAIN_SIMD=0` forces scalar everywhere. FMA
     reorders the reduction, so this tier is deterministic and
     thread-count independent but NOT bit-identical to the legacy path;
     tests switch to tolerance asserts when the tier is active.
- Kernel notes: `nt` vectorizes over the contiguous `k` dimension with
  8-lane accumulators and a fixed horizontal-sum tree (the naive
  column-vectorized form is incorrect for row-major `b`); `nn` uses
  512-wide k-blocking with read-modify-write output tiles; `wgrad` is a
  pure outer-product register tile. Kernel tests exercise full tiles,
  scalar edge tiles, and `k` above the block width.
- Protocol: TINY, 1024 tokens/step, 40 steps, AdamW lr 1e-3 wd 1e-2,
  seed 1, log-every 1 (step-1 warmup excluded from samples).

| Trainer | p50 s/step | vs legacy scalar |
|---|---|---|
| scalar (BYVA_TRAIN_SIMD=0) | 2.707 | 1.00x |
| blocked-CE axpy tier (previous slice) | 2.020 | 1.34x |
| **blocked-CE + FMA tier (default)** | **1.184** | **2.29x** |
| PyTorch reference (same session) | 0.300 | - |

- Numerical parity vs PyTorch (fresh, 40 steps, FMA tier active):
  **PASS**, max abs loss diff 3.8e-06 (gate 5e-03), max abs final
  weight diff 6.5e-05 (gate 1e-03). Both Rust tiers also agree with each
  other to the printed loss precision (final step loss 4.0092).
- Gate status (honest record): the K6 throughput gate (>= 2x PyTorch)
  remains **FAIL** at **0.25x** (3.9x slower than PyTorch's 0.300
  s/step). Isolation probe at the FMA tier: attention+ffn ≈ 0.394
  s/step (3-layer delta), CE + overhead ≈ 0.656 s/step. The remaining
  gap is GEMM efficiency: the kernels sustain roughly ~60 GFLOPS versus
  MKL's near-peak ~200+ GFLOPS on this CPU; the scalar `exp` sweep over
  the 33.5M cached probabilities is the other known cost.
- Next candidates (recorded, not started): packed register-blocked GEMM
  panels (6x16 form, 4-deep k unroll), vectorized AVX2 `exp` for the CE
  softmax sweep, vectorized max/sum scans.

## Trainer GEMM tier round 2: AVX2 softmax/erf + wgrad reshape (D-0022 Rev 2, third slice)

Third acceleration slice, same TINY protocol (1024 tokens/step, 40 steps,
AdamW lr 1e-3 wd 1e-2, seed 1, step-1 warmup excluded, p50 over runs).

- `softmax_avx2` (CE): the 33.5M-probability sweep now runs a degree-5
  AVX2 `exp` (XNNPACK `rr2`-style reduction, constants from the published
  polynomial; max rel err ~1.7e-7) with vectorized max scans and 8-lane
  tree partials folded into the f64 sum. Replaces the scalar `f32::exp`
  sweep (previously measured ~113 ms/step in isolation).
- CE kernels widened to 6x16 register tiles (`nn_rows`, `nt_rows`,
  `wgrad_rows`); the scalar fallback tile was removed. `nt` vectorizes
  over `k` (the row-major-`b`-column form is incorrect, caught by test).
- `gelu_avx2`: exact-erf GELU forward/backward elementwise kernels
  (Abramowitz & Stegun 7.1.26 erf, abs err <= 1.5e-7; `exp(-x^2)` reuses
  the degree-5 `exp8`). Measured in isolation through the public graph
  API: scalar f64-erf path 33 ms/step (4 layers) -> 18 ms/step vectorized.
  The earlier "GELU dominates" hypothesis (~200 ms/step) was wrong - the
  libm erf sweep is far cheaper than first estimated; recorded here so
  the wrong estimate is not repeated.
- `wgrad` loop order: `jt` outer, `lt` middle, `i` inner in 128-row
  blocks, so the strided `a` column tile stays L1-resident across the
  `lt` sweep. A/B (same machine state): 311-421 ms -> 216-241 ms for the
  CE gtable shape.
- `wgrad` tall-`m` fast path: for `m >= 128` the operand `a` is
  materialized transposed (8x8 in-register AVX2 transpose, parallel over
  row blocks) and the op reuses the `nn` kernel, which sustains ~2x the
  outer-product kernel's throughput. A/B (same machine state): CE gtable
  216-241 ms -> 132-146 ms (~118-130 GFLOPS).
- Measured NON-win (kept as a record): transposing `b` to route the CE
  forward `nt` through the `nn` kernel did not improve time - with
  `k=256` small the nn sweep re-reads all of `b` from L3/DRAM per row
  tile regardless of layout, so the transpose pass is pure overhead.
  The direct `nt` kernel remains the CE forward path.

| Trainer | p50 s/step | vs legacy scalar |
|---|---|---|
| scalar (BYVA_TRAIN_SIMD=0) | 2.707 | 1.00x |
| blocked-CE axpy tier | 2.020 | 1.34x |
| FMA tier, slice 2 (previous) | 1.184 | 2.29x |
| **FMA tier, slice 3 (this)** | **~1.11** | **~2.4x** |
| PyTorch reference (same session) | 0.313 | - |

- Numerical parity vs PyTorch (fresh workdir, 40 steps): **PASS** -
  max abs loss diff 1.1e-05 (gate 5e-03), max abs final weight diff
  4.4e-05 (gate 1e-03). Final-step training loss identical to slice 2
  (4.0092): the AVX2 polynomial paths stay inside every tolerance gate.
- Gate status (honest record): K6 (>= 2x PyTorch) still **FAIL**
  (~0.28x). Machine noise on this shared host is +/-10% run to run;
  all slice-3 claims above are same-session A/B pairs.
- Remaining profile (measured, layers=1 vs layers=4 deltas + isolated
  kernels): CE matmuls ~450 ms/step (nt ~150 ms at ~105-130 GFLOPS is
  the largest single kernel), attention block ~80 ms/layer (causal
  softmax still scalar; heads/reshape copies), FFN ~70 ms/layer,
  CE softmax now AVX2.
- Next candidates: AVX2 causal softmax (attention), packed-panel `nt`
  (6x16 tiles cannot go wider without spills; needs a BLAS-style packed
  micro-kernel), AdamW update fusion, gradient-accumulation copies.

## Trainer probe: per-batch transpose spawn storm fix (D-0022 Rev 2, fourth slice)

Fourth acceleration slice, same TINY protocol (1024 tokens/step, 40 steps,
AdamW lr 1e-3 wd 1e-2, seed 1, log-every 1, step-1 warmup excluded, p50 over
runs).

- Plan-vs-measurement (recorded honestly): the profile suspicion entering
  this slice was "excess thread spawns inside `for_each_chunk_mut`". The
  chunk arithmetic was re-derived and the suspicion **disproved** - `chunk >=
  per_thread` already caps the spawn count at ~`available_parallelism()` per
  call, so no change was made there.
- Real root cause (isolated with temporary kernel benches on the attention
  backward shape, 64 batches of [128, 32] x [128, 32]): the tall-`m` wgrad
  fast path called the single-matrix `transpose_f32` **once per batch**, and
  each call spawns ~`threads` scope threads of its own - 64 batches x ~4
  tasks ~= 256 spawns for 1 MB of transposing. Measured: transpose alone
  7.78 ms, the `nn` kernel it feeds only 0.81 ms, whole `wgrad` op 11.18 ms.
- Fix: `transpose_f32_batched` transposes ALL batches inside ONE parallel
  region (~`threads` spawns total, global 8-row-block work split); the
  single-matrix helper was removed. A/B (same machine state): `wgrad` op
  11.18 -> 1.45 ms (7.7x); graph-level backward `nt bwd attn scores`
  12.2-13.9 -> 3.97-4.07 ms (~3.2x).
- Trainer A/B: AdamW p50 s/step across runs 1.048 / 1.025 / 1.032 (median
  ~1.032) vs 1.113 entering the slice, i.e. **~7%**. Final train loss
  4.0092, bit-identical to slices 2 and 3.
- Numerical parity vs PyTorch (fresh workdir, 40 steps): **PASS** - max abs
  loss diff 1.141e-05 (gate 5e-03), max abs final weight diff 4.352e-05
  (gate 1e-03).
- Gate status (honest record): K6 (>= 2x PyTorch) still **FAIL** (~0.28x,
  PyTorch p50 0.296-0.299 s/step same session).
- Next candidates: unchanged from slice 3 (CE `nt` ~150 ms/step, scalar
  causal softmax, packed-panel GEMM, AdamW fusion).

## Trainer probe: causal-softmax forward parallelization (D-0022 Rev 2, fifth slice)

Fifth acceleration slice, same TINY protocol (1024 tokens/step, 40 steps,
AdamW lr 1e-3 wd 1e-2, seed 1, log-every 1, step-1 warmup excluded, p50 over
runs).

- Change: `causal_softmax` forward was a single-threaded scalar sweep over
  every causal prefix. Rows are mutually independent, so the row loop is now
  chunk-parallel (`for_each_chunk_mut`, value-identical by construction) and
  the prefix exponentials run through the proven `exp8` polynomial behind the
  usual `fma_enabled()` tier gate (new kernel `causal_softmax_prefix`).
- Isolated A/B (64 x [128, 128]): forward ~11.4 -> ~3.0 ms (3.7x). Win
  decomposition (honest): rerunning the scalar branch under the new parallel
  loop gives the same ~2.5-3.0 ms - the old cost was **single-threadedness**,
  not the scalar `exp` sweep.
- Measured NON-win (reverted, kept as a record): AVX2-izing and row-
  parallelizing the backward (dot + elementwise) did not improve anything -
  a scaling probe (8..64 batches, 128..512 seq) shows the backward cost is
  ~6 ns/element regardless of tier or parallelism, i.e. dominated by graph
  overhead (the `gx` allocation, the grad-accumulate copy, the Sum backward
  fill), not the softmax math. The scalar serial backward loop stays.
- Trainer A/B: p50 across runs 1.022 / 1.039 / 1.032 (median 1.032) vs
  1.032 entering the slice - the ~3% expected step saving is inside the
  +/-10% machine noise and does NOT show at trainer level. Final train loss
  4.0092, bit-identical.
- Numerical parity vs PyTorch (fresh workdir, 40 steps): **PASS** - max abs
  loss diff 1.341e-05 (gate 5e-03), max abs final weight diff 4.976e-05
  (gate 1e-03). New tier-aware tests pin causal-softmax forward/backward
  against the scalar reference on vector-boundary sizes (exact when the
  tier is off).
- Gate status (honest record): K6 (>= 2x PyTorch) still **FAIL** (~0.29x,
  PyTorch p50 0.296-0.311 s/step same session).
- Next candidates, re-ranked by the backward-overhead finding: (1) graph
  overhead - measure the allocation/acc/reshape-copy share directly (the
  unaccounted ~68 ms/layer between per-op sums and the 103 ms layer
  backward), then AVX2 the grad-accumulate + kill redundant copies;
  (2) packed-panel CE `nt` (~150 ms/step, largest single kernel);
  (3) AdamW update fusion.

## Trainer probe: backward bookkeeping (grad take + AVX2 accumulate) (D-0022 Rev 2, sixth slice)

Sixth acceleration slice, same TINY protocol (1024 tokens/step, 40 steps,
AdamW lr 1e-3 wd 1e-2, seed 1, log-every 1, step-1 warmup excluded, p50 over
runs). This is the slice the fifth one's backward-overhead finding pointed
at.

- Change 1: `propagate` cloned every node's gradient buffer before
  dispatching (`grad.clone()`); the reverse-order loop guarantees a node's
  grad is fully consumed by its own propagate step, so the buffer is now
  **moved out** (`take()`). Leaves put the buffer back (their gradient IS
  the requested output). One full gradient copy per node eliminated.
- Change 2: the grad-accumulate in `acc` (`slot += value` loops over
  multi-MB buffers) now runs an AVX2 8-lane add behind the usual
  `fma_enabled()` tier gate; elementwise, so value-identical to the scalar
  loop.
- Isolated A/B (one full transformer-layer backward, 1024x256): backward
  total **103 -> ~58.7 ms (-43%)**. The unaccounted ~68 ms/layer between the
  per-op kernel sums and the layer total was indeed bookkeeping, mostly the
  per-node grad clone plus scalar accumulate loops.
- Trainer A/B: AdamW p50 across runs 0.916 / 0.948 / 0.959 (median **0.948**)
  vs 1.032 entering the slice, i.e. **-8%** (single-slice record: -11% on
  the fastest run). Campaign total: 1.184 (slice 2) -> 0.948 = **-20%**.
- Numerical parity vs PyTorch (fresh workdir, 40 steps): **PASS** - max abs
  loss diff 1.341e-05 (gate 5e-03), max abs final weight diff 4.976e-05
  (gate 1e-03), identical to the fifth slice's numbers - both changes are
  value-identical by construction. Final train loss 4.0092, bit-identical.
- Gate status (honest record): K6 (>= 2x PyTorch) still **FAIL**, now at
  ~0.31x (PyTorch p50 0.294-0.311 s/step same session).
- Next candidates: packed-panel CE `nt` (~150 ms/step, largest single
  kernel), AdamW update fusion, remaining elementwise copies
  (reshape/slice backward).

## Trainer probe: packed-panel CE `nt` (column-partitioned) (D-0022 Rev 2, seventh slice)

Seventh acceleration slice, same TINY protocol. Target: the tied-CE logits
matmul (`out[rows, 32768] = a[rows, 256] x b[32768, 256]^T`, rows=1024 in the
CE forward) - the largest single kernel left (~150 ms/step).

- Bottleneck (measured): the row-chunked `nt_rows` kernel sweeps ALL 32k
  columns once per 6-row tile, so the 32 MB `b` table is re-read ~171 times
  per call (~5+ GB of L3/DRAM traffic). Isolated baseline (temp bench, 5 iters,
  shape rows=1024 / k=256 / n=32768): **124.06 ms/op = 138.5 GFLOPS**.
- Change: new `fma::nt_columns` kernel + dispatcher in `batched_nt`. When
  `b` is huge (`n*k*4 >= 16 MB`) and the per-batch row count is >= 256, the
  columns are partitioned into disjoint even slices (one per ~thread; the
  last slice absorbs an odd tail) and rows are processed in 252-row blocks
  (a multiple of the 6-row tile so tile membership - and therefore the FMA
  vs scalar path per row - is unchanged). Every `b` element is now read
  ~rows/252 times instead of ~rows/6. The 6x2 register tile, the TILE-step
  k sweep, and the accumulation order are byte-for-byte the ones in
  `nt_rows`, so results are bit-identical. Small MLP/attention shapes never
  reach the threshold and keep the exact legacy path.
- Isolated A/B: **124.06 -> ~91.5 ms/op median** (5-run pool 80.3-98.3,
  ~188 GFLOPS, best 80.3 = 214 GFLOPS) = **~1.35x on the kernel**. A quick
  ROW_BLOCK sweep (126/252/504) showed no winner outside machine noise
  (sandbox noise is +-15% run-to-run at this scale); 252 kept. Honest note:
  the win is real but smaller than hoped - after removing the L3 re-read
  storm the kernel is bounded by L1/L2 `a` re-reads per 2-column tile
  (a structural limit of the 6x2 tile at k=256), not by DRAM.
- Trainer A/B (AdamW p50, 3 fresh runs): 0.891 / 0.869 / 0.908, median
  **0.891** vs 0.948 entering the slice = **-6%**. Campaign total:
  1.184 (slice 2) -> 0.891 = **-25%**.
- Numerical parity vs PyTorch (fresh workdir, 40 steps): **PASS** - max abs
  loss diff 1.101e-05 (gate 5e-03), max abs final weight diff 4.554e-05
  (gate 1e-03). Final train loss 4.0092, bit-identical to all previous
  slices.
- New test: `nt_columns_matches_nt_rows_bitwise_all_partitions` (bitwise
  equality against `nt_rows` across 1/2/3/5/8 column slices, tile/block
  edges, odd n, odd rows).
- Gate status (honest record): K6 (>= 2x PyTorch) still **FAIL**, now at
  ~0.30x (PyTorch p50 0.282-0.298 s/step same session).
- Next candidates: gtable wgrad packed-panel (CE backward), AdamW update
  fusion, remaining elementwise copies (reshape/slice backward).

## Trainer probe: CE-backward profile, nn row-blocking, zero-copy grad accumulation, parallel AdamW (D-0022 Rev 2, eighth slice)

Eighth acceleration slice, same TINY protocol. Three candidates from the
seventh slice's "next" list, executed measure-first.

- Profiling (temp bench, shape n=1024 / d=256 / vocab=32768): tied-CE
  backward = **229.1 ms/op** total, of which ghidden
  (`batched_nn(probs, table)`) = 86.4 ms/op (199 GFLOPS) and gtable
  (`batched_wgrad(probs, hidden)`) = 151.3 ms/op (114 GFLOPS, tall-m path
  via transpose + `nn`). AdamW scalar update over the 11,670,016 TINY
  parameters: **29.38 ms/step**.
- E1 (gtable via `wgrad_rows` directly, skipping the tall-m transpose path):
  221.25 ms - **WORSE than the 151+86 split, non-win, reverted**.
- E2 (gtableT = `nn(hiddenT, probs)` then transpose the 32 MB output):
  553.71 ms - **far worse, non-win recorded**. The transpose of the huge
  output dominates; the tall-m path stays.
- `nn_rows` restructured to a cache-blocking nest
  `kb -> itb(48-row block) -> jt(16-col tile) -> it(6-row sub-tile)` with
  `ROW_BLOCK = 48`: the `b[jt]` slice (32 KB) stays L1-resident across the
  sub-tiles of a row block, the `a` block (96 KB) fits L2. Per-element op
  order is unchanged, so results are bit-identical (all kernel tests pass).
  Isolated A/B over ROW_BLOCK 48/96/192 was **machine-noise bound**
  (ghidden 71-102 ms, gtable 122-146 ms across all settings), so the honest
  claim is modest: gtable possibly ~151 -> ~130 ms/op median (~1.15x),
  ghidden neutral within noise. The nest is kept (structurally better, same
  bits); an end-to-end trainer A/B is the real verdict below.
- Zero-copy grad accumulation: new `Graph::acc_move(node, contrib)` - when a
  node's grad is still `None` the contribution Vec is **moved** into the slot
  (zero copies); when a second contribution arrives it falls back to the
  existing AVX2 `add_into`. All call sites that produce a fresh `Vec` per
  backward were converted (matmul/attention/softmax/layernorm/gelu/embed/
  CE backward, ~20 sites). Reshape backward is now a pure move
  (`acc_move(inputs[0], gy)`) with the old `Tensor::from_vec(..).to_vec()`
  clone deleted. Honest calibration: a 1 MB copy measured 0.042 ms, so this
  trims bookkeeping overhead rather than moving the needle alone; it also
  removes the clone from the largest grads (e.g. gtable, 32 MB).
- Parallel AdamW: `AdamW::step` now partitions the flat p/g/m/v vectors into
  one chunk per thread (`std::thread::scope`, threshold
  `threads > 1 && len >= 262_144`). Each element's update depends only on
  its own state, so chunking cannot change results; `decay` is hoisted out
  of the loop (loop-invariant f32, same value). Isolated A/B over the 11.67M
  TINY parameters: **29.38 -> 7.60 ms/op = 3.9x** (~22 ms/step saved).
- Trainer A/B (AdamW p50, 3 fresh runs): 0.780 / 0.831 / 0.803, median
  **0.803** vs 0.891 entering the slice = **-10%**. Campaign total:
  1.184 (slice 2) -> 0.803 = **-32%**.
- Numerical parity vs PyTorch (fresh workdir, 40 steps): **PASS** - max abs
  loss diff 1.101e-05 (gate 5e-03), max abs final weight diff 4.554e-05
  (gate 1e-03), identical to the seventh slice - every change in this slice
  is bit-identical by construction. Final train loss 4.0092.
- New tests: `adamw_parallel_step_matches_serial_reference_bitwise`
  (300k elements, 2 steps, params/m/v compared bit-for-bit against a serial
  replication of the formula in the test) and
  `adamw_update_slice_is_chunk_invariant` (odd 3-way chunk split of a
  100,003-element vector vs the whole-vector pass, bitwise).
- Gate status (honest record): K6 (>= 2x PyTorch) still **FAIL**, now at
  ~0.33x (Rust p50 0.803 vs PyTorch p50 0.289-0.296 s/step same session).
  The remaining time is dominated by the tied-CE pair (ghidden nn + gtable
  wgrad, ~85 + ~130 ms/step after this slice) - the gtable kernel is still
  ~3x above its FMA roofline estimate (~38 ms) and needs a BLAS-style packed
  panel; that is the next candidate, alongside a longer-horizon measure of
  whether the nn row-blocking shows up once trainer-level noise is averaged
  over more steps.

## Trainer probe: gtable wgrad packed-panel + NT-store transpose - both non-wins (D-0022 Rev 2, ninth slice)

Ninth acceleration slice, same TINY protocol. Target: the CE-backward gtable
wgrad (tall-m path = 128 MB transpose + `nn`, measured ~75-127 ms/op across
runs, median ~88), still ~3x above its FMA-roofline estimate (~38 ms).
Measure-first; both candidates LOST and were reverted - recorded per D-0008
so the candidate is closed with data.

- Baseline decomposition (temp bench, m=1024 / k=32768 / n=256): full
  tall-m `batched_wgrad` = 73.5-127.4 ms/op (median ~88 across 4 runs;
  sandbox noise +-30% at this scale), transpose alone = 26.0-33.2 ms/op,
  `nn` alone (rows=32768, k=1024, n=256) = 45.3-71.1 ms/op (median ~47 =
  ~366 GFLOPS). Analysis: the `nn` kernel's 6x2 tile issues 12 FMAs per
  6-cycle window = 2 FMA/cycle/core, i.e. it already saturates the FMA
  ports (~448 GFLOPS 4-thread ceiling); the measured 366 is ~82% of that.
  The kernel is compute-port bound, not memory bound - a wider register
  tile cannot exceed the same 2-FMA/cycle ceiling on AVX2 (16 ymm), so the
  remaining headroom on `nn` is ~18% at most.
- E3 (packed-panel wgrad: pack a [panel, m] slice of `a^T` straight from
  the strided source per 48/126/252/504/1008-row output panel, skipping
  the 128 MB `at` materialization): best panel sizes 48/252 measured
  76.8-102.3 ms/op (median ~87) vs full-path 73.5-127.4 (median ~88) in
  interleaved runs - a **wash within noise**; the strided ~192 B-per-row
  source reads cost as much as the transpose they avoid. Larger panels
  (504/1008) lose badly (116-170 ms). **Non-win, reverted.**
- E4 (non-temporal `_mm256_stream_ps` stores in `transpose_block` for
  huge outputs, saving the 128 MB store RFO): transpose 26-33 -> **118
  ms/op** - far WORSE. The two 32 B halves of each 64 B `at` line are
  written by different 8-row bands ~4 KB of intervening stores apart, so
  write-combining fails and partial-line NT evictions cost more than the
  RFO they save. **Non-win, reverted.**
- Determinism finding (pre-existing, now documented): the tall-m gtable
  result depends on where `for_each_chunk_mut` chunk boundaries fall -
  rows in a chunk's last `rows % 6` slots take the scalar edge sweep,
  whose sequential rounding differs from the FMA tile (max abs diff
  measured 9.9e-5, 1420/8.4M elements for a 8192-row chunk boundary with
  4 threads). Same machine + thread count -> same bits (all parity runs
  are reproducible), but bits can differ across thread counts. The
  packed-panel experiment (fixed 48-row panels) would actually remove
  this dependence, but since it is not a speed win the old path stays;
  fixing determinism across thread counts remains open future work (it
  changes bits).
- Gate status (honest record): K6 (>= 2x PyTorch) unchanged at ~0.33x;
  trainer p50 stays 0.803 s/step. The tied-CE pair is now measured to be
  near its structural floor with the current micro-kernel; the next
  meaningful lever would be a fundamentally different GEMM structure
  (e.g. larger register tiles needing AVX-512, or fusing the CE backward
  scale/shift into `nn`), or acceleration elsewhere in the step profile.

## Trainer GEMM tier: AVX-512 16-lane kernels + runtime-gated dispatch (D-0022 Rev 2, tenth slice)

- Date: 2026-12-04. Toolchain: rustc 1.100.0 release; same sandbox
  (Xeon 6985P-C, 5 cores; avx512f/bw/cd/dq/vl/fp16/bf16/vnni
  verified). MSRV bumped 1.85 -> 1.89 (see below).
- Research-first protocol (external references cross-checked against
  independent local verification before use): Colfax Research
  (AVX-512 FMA latency/throughput, 2 FMA ports, 32 zmm registers),
  a public SGEMM formulation write-up (outer-product register budget
  MR*(NR/VL)+NR/VL+1 <= 32, classic 6x16 AVX2 tile), Tommesani
  (opmask/masked-load tails), and a Rust-vs-C intrinsics survey
  (AVX-512 can lose to AVX2 via downclocking; feature detection must
  be cached and hoisted). Key license/feasibility check: AVX-512 is a
  public ISA (Intel SDM Vol. 2), royalty-free, stabilized in Rust
  1.89 (`core::arch::x86_64`, `_mm512_*` intrinsics) with
  `is_x86_feature_detected!("avx512f")` support - no binaries,
  no reverse engineering needed.
- Local empirical verification (standalone cargo project, edition
  2024) BEFORE any repo code: `avx512f` detected at runtime;
  `_mm512_fmadd_ps` exact per spec; `_mm512_reduce_add_ps` horizontal
  sum equals the AVX2-style balanced tree bit-for-bit on 100k random
  inputs (0 differing bits) - so the fixed reduction tree stays
  deterministic; masked-tail loads (`_mm512_maskz_loadu_ps`) correct;
  compute-bound FMA probe (12 independent register-resident chains,
  median of 5 stable runs): **AVX-512 363 GFLOP/s vs AVX2 257
  GFLOP/s = 1.41x ceiling**; bandwidth-bound probe only 1.05-1.08x.
  Cross-k dot-product grouping changes bits (verified a != b), so the
  512 tier is NOT bit-identical to the AVX2 tier -> tolerance tests.
- Tier design (`crates/autodiff/src/gemm.rs`): new
  `avx512_enabled()` gate, strictly below FMA in the hierarchy
  (avx512 ⊆ fma ⊆ blocked ⊆ scalar): requires `fma_enabled()`,
  `BYVA_TRAIN_AVX512 != "0"` (escape hatch), and runtime
  `is_x86_feature_detected!("avx512f")`; cached in a `OnceLock` per
  process. `mod avx512` holds four 16-lane twins of the AVX2
  kernels, same fixed partitions and register discipline, doubling
  lane width: `nn_rows` (6x32 tile, 12 zmm accumulators, KB=512
  unchanged, RMW per k-block), `nt_rows` (6x2), `nt_columns`
  (ROW_BLOCK=252), `wgrad_rows` (IB=128), with `hsum_ps` =
  `_mm512_reduce_add_ps`. Dispatchers (`batched_nn` / `batched_nt` /
  `batched_wgrad`) pick the tier once per call; tall-m wgrad routes
  through transpose + `batched_nn`, so it picks up 512 automatically.
- New tests (3): the `nt_columns`/`nt_rows` 512 pair stays bitwise
  equal across every partition; all four 512 kernels match a scalar
  reference within tolerance on full tiles, ragged edges, and
  `n`/`k` below lane width (shapes 12/16/40, 13/17/33, 48/256/64,
  7/600/9, 19/130/70); dispatch is deterministic across repeated
  calls. Workspace: 246 tests pass, 0 failures (512 tier active on
  this sandbox).
- Measured speedups (honest, medians of interleaved runs, shape
  tied-CE n=1024 / vocab=32768 / d=256, 15 samples per op):
  `ghidden` 74.0 -> 61.4 ms (**1.20x**), `gtable` 124.5 -> 110.4 ms
  (**1.13x**), `nt_fwd` 77.8 -> 75.0 ms (**1.04x**). All three are
  bandwidth-bound at these shapes, so the 1.41x FMA ceiling is not
  reachable; the gain matches the arithmetic-intensity headroom.
- Trainer-level A/B (d128/4L, tb1280, 12 steps, 3 runs x 2 tiers,
  CLI): AVX2 median total ~11.12 s vs AVX-512 ~10.88 s = **-2.2%**
  wall-clock, consistent with the isolated ~3-9% op-level gains
  diluted by init/IO/shuffle overhead. Parity gate end-to-end with
  the 512 tier active: **PASS** - max loss diff 8.900e-07 (gate
  5e-3), max weight diff 4.167e-05 (gate 1e-3), tighter than the
  AVX2 tier's 3.8e-06 / 6.5e-05.
- E5 (recorded non-win, fully reverted): 6x64 `nn_rows64` tile
  (24 zmm accumulators + 4 b + 1 av = 29 zmm, 128 KB b-tile) measured
  138-172 ms/op vs ~61 ms baseline on the ghidden shape - **2.3x
  WORSE**; the doubled b panel thrashes L1/L2. Removed; the 6x32
  tile stays.
- MSRV: workspace `rust-version` bumped 1.85 -> 1.89 because the
  AVX-512 intrinsics stabilized in 1.89; decision recorded as an
  amendment to D-0004 in `docs/DECISIONS.md`. Runtime dispatch is
  unaffected: binaries still run on pre-AVX-512 CPUs (tier falls
  back to FMA/AVX2/scalar by detection).
- Lint cleanup (rustc/clippy 1.100 emits new lints vs the CI
  toolchain that reviewed earlier slices): `chunks_exact_to_as_chunks`
  refactors across autodiff/data/model/trainer/runtime/convert
  (with `#[allow]` + comments in the two `runtime/quant` sites where
  the iterator remainder drives a scalar tail), let-chains
  `collapsible_if` collapses in data/tokenizer/trainer, and
  `manual_is_multiple_of` in model/trainer. No behavior change;
  full gate green after: fmt, clippy `-D warnings`, 246 release
  tests, cargo doc, python unittest (75 OK, 1 skipped).
- Gate status (honest record): K6 (>= 2x PyTorch) unchanged at
  ~0.34x (trainer p50 ~0.803 s/step vs PyTorch 0.314). The 512 tier
  is a free, runtime-gated win (~2-9% depending on level), but the
  tied-CE ops remain bandwidth-bound; the next structural lever is
  fusing the CE-backward scale/shift into `nn`, reducing the cached
  `probs` traffic, or moving the exp sweep off the critical path.

## v0.1.0 release verification (2026-12-04)

- Benchmarks re-run at the release commit (`b9f092e` + release-notes commit)
  with reduced criterion time (warm-up 1 s, measurement 3 s, 20 samples), on
  the reference sandbox. Values are consistent with the recorded slice
  numbers within machine noise (15-30%):
- `runtime_decode`: fp32 greedy **180.5 tok/s** median (recorded 175),
  int8 greedy **770 tok/s** (recorded 779).
- `tokenizer`: encode 576 B / 32k merges 62.7 us, decode 6.2 us, production
  artifact load 1.87 ms (recorded 1.86 ms).
- `byva-format` parser: ~54 Melem/s small inputs, ~41 Melem/s large inputs.
- Pending claims, honestly deferred: fresh-corpus eval and the next recorded
  pretraining run (#6, 16k steps) are postponed with the user's Colab
  budget; no quality claims are extended beyond the recorded parity and
  held-out results.

## Trainer probe: bf16 probs A/B (D-0022 Path P), NON-WIN, Path P closed (2026-12-04)

Experiment executed per `docs/BF16_PROBS_PROPOSAL.md` with the decision rule
agreed before running (D-0008). Harness: `training/bench_bf16_ab.py` (new),
same Rust trainer, same synthetic bilingual shards, same seed, arms interleaved
(A B A B ...), 5 pairs x 40 steps, TINY-parity bench protocol (d256/4L/8h,
ffn 1024, vocab 32768, seq 128, token-budget 1024, Xeon 6985P-C, 5 cores).
Arm B stores the tied-CE probability cache as bf16 (`BYVA_TRAIN_BF16_PROBS=1`,
default OFF) with f32 accumulation and inline widening inside the GEMM kernels;
the row statistics (loss) are re-derived from the rounded values so loss and
gradients share one probability definition.

| Arm | p50 s/step | p95 s/step | final losses (5 runs) |
|---|---|---|---|
| A f32 | 0.8266 | 0.9591 | 3.6071 (identical x5) |
| B bf16 | 0.8855 | 1.0260 | 3.6030 (identical x5) |

- **Speed: arm B is 7.1% SLOWER p50 (ratio 1.071) and loses in 5/5 interleaved
  pairs**, consistent direction, far outside pair-to-pair spread, so this is
  not machine noise.
- Parity (paired, full precision, 11,571,712 params): worst max-abs loss diff
  **4.03e-03** (within the 5e-03 loss gate), worst max-abs final weight diff
  **4.15e-03** (EXCEEDS the 1e-03 weight gate, recorded per protocol, never
  silently accepted). Both arms are internally deterministic (bit-identical
  across reruns).
- **Interpretation (consistent with the Slice-11 roofline finding)**: the
  blocked CE-backward kernels are compute-bound and absorb probs re-reads in
  cache, so halving the probs bytes saves almost nothing, while the extra
  full-sweep round-to-bf16 + re-derived sum over the 128 MB probs adds real,
  always-on cost. Shrinking the probs cache does not pay on this class of
  kernels.
- **Decision (rule branch 3)**: Path P (low-precision probs cache) is closed as
  a non-win; the flag stays in the code default-OFF so the measurement remains
  reproducible. **Path F (fused tied-CE, an architecture change) remains the
  only remaining route toward K6.**

## Trainer probe: fused tied-CE backward A/B (D-0022 Path F1), NON-WIN, F1 closed (2026-12-04)

Path F1 (column-partitioned, cache-resident fused backward,
`BYVA_TRAIN_FUSED_CE=1`, default OFF) was implemented and measured per the
decision rule agreed before the experiment in
`docs/PATH_F_FUSED_CE_PROPOSAL.md`. Harness: `training/bench_fused_ce_ab.py`:
5 interleaved A/B pairs x 40 steps, TINY-parity model flags, paired
full-precision checkpoint diff (11,571,712 params).

| Arm | p50 ms/step | p95 ms/step | final loss (x5) |
|---|---|---|---|
| A legacy blocked | 765.5 | 876.8 | 3.6067 (identical x5) |
| B fused columns | 798.0 | 932.4 | 3.6060 (identical x5) |

- p50 ratio fused/legacy **1.042** (+32.5 ms/step); per-pair mixed
  (legacy faster 4/5 pairs), inside the +-15-30% noise band: **no
  measurable win**.
- Paired parity: worst max-abs loss diff **7.040e-04** (gate 5e-3, PASS);
  worst max-abs weight diff **1.054e-03** vs gate 1e-3, **marginal FAIL**
  (f32 accumulation-order divergence, recorded per protocol, never silently
  accepted). Both arms internally deterministic (bit-identical across
  reruns and across thread counts {1,2,3,5,8,16} per the binding rule from
  the determinism audit above).
- **Decision (rule branch 3; branch 2 also fails on speed)**: Path F1 is
  closed as a non-win; the kernel ships default-OFF so the measurement
  remains reproducible. The motivating PyTorch-architecture research (MKL
  handles transposed GEMM operands via CBLAS flags without materializing a
  transpose; verified by runtime profiling, `libtorch_cpu.so` symbol
  inspection, and the ATen source) stands, but the blocked transpose+nn
  flow is not beaten by small-block fusion at the protocol shape. With P
  and F1 both measured non-wins, no tied-CE data-flow lever with evidence
  of >=10% remains on this hardware; trainer acceleration work should
  re-rank against the whole backlog before touching this pair again.

## Cross-thread-count determinism audit: tied-CE GEMM dispatchers FIXED (2026-12-04)

Backlog audit "determinisme lintas thread-count" found a real defect and
fixed it. The register-tile kernels (`nn_rows`, `nt_rows`, `wgrad_rows`, both
tiers) compute each output row either through FMA vector tiles or through the
scalar edge sweep (unfused adds - a different rounding than fused FMA chains),
and the edge assignment was CHUNK-RELATIVE: `for_each_chunk_mut` partitioned
outputs by `available_parallelism()`, so the same absolute row could be
vector-tile in one partition and edge-scalar in another. Measured on the
tied-CE shape (n=192, d=64, vocab=4096): gtable differed at up to 26,965 of
262,144 elements across thread counts (max abs ~2.3e-10), ghidden at up to
1,100 of 12,288 (max abs ~1.2e-9) - tiny, but a determinism violation
(D-0008: results must not depend on machine partitioning).

**Fix**: the five batched dispatchers (`batched_nn`, `batched_nn_bf16`,
`batched_nt` legacy path, `batched_wgrad`, `batched_wgrad_bf16`) now partition
rows through `for_each_row_range_aligned`, which aligns every task boundary to
the kernels' batch-local 6-row tile grid (batch tails stay in the final group
of their batch). Every row's vector/edge treatment is now a pure function of
its absolute position; the partition only decides which rows a task visits.

**Verification**:
- Unit tests (new): tied-CE forward/backward bit-identical across forced
  widths {1, 2, 3, 5, 8, 16}; AdamW step bit-identical across the same widths.
- End-to-end: 40-step d256 training run at `BYVA_TRAIN_THREADS=1` vs `=4`
  produces BYTE-IDENTICAL checkpoints (sha256
  `3199fadc...67ebb9b` both) - the new `BYVA_TRAIN_THREADS` env override
  (default: automatic detection) makes the partition width reproducible.
- Gate: fmt/clippy -D warnings clean, 262 Rust tests pass, cargo doc clean.
- Honest note: trainer results at threads > 1 can differ in the last bits
  from pre-fix builds (the pre-fix partition-dependent rounding is gone);
  all recorded parity gates (5e-3) are unaffected, and recorded runs were
  always self-consistent on their own machine.

## Trainer GEMM backend: opt-in faer (pure Rust) A/B, WIN, backend adopted opt-in (D-0022, 2026-12-04)

### Context

The REA step profile (2026-12-04) attributed PyTorch's CPU training speed to
MKL BLAS, not the framework. A standalone Stage-0 micro-bench of the three
tied-CE GEMM shapes (n=1024, d=256, v=32768, f32, 4-thread cgroup) measured:

| kernel   | MKL (ms) | byva handwritten (ms) | deficit |
|----------|---------:|----------------------:|--------:|
| fwd nt   | 44.5     | 75                    | +30     |
| ghidden  | 29.0     | 61                    | +32     |
| gtable   | 33.5     | 110                   | +76     |
| **total**| **107.0**| **246**               | **+139**|

`faer` 0.24 (pure Rust, MIT OR Apache-2.0, D-0022-safe, no C dependency)
matched the MKL aggregate in the same micro-bench (106-119 ms across two
verified runs), so it was integrated as an **optional, flag-gated backend**
(`byva-autodiff` feature `faer-gemm` + runtime env
`BYVA_TRAIN_GEMM_BACKEND=faer`; pass-through features on byva-trainer and
byva-cli). The default build contains none of the faer code.

### Design

- The three f32 dispatchers (`batched_nn`, `batched_nt`, `batched_wgrad`)
  check the backend flag before the FMA tier; bf16 twins and all degenerate
  contracts (fill-on-empty, REPLACE semantics) are preserved.
- Determinism follows the binding rule from `947bc83`: the parallel
  partition only decides WHICH fixed-width output blocks (`FAER_ROW_BLOCK`
  = 128, batch-local grid) a task visits; every block is one
  `Par::Seq` faer call on disjoint rows, so results are bit-identical for
  every thread count (unit tests at {1,2,3,5,8,16} + E2E graph test).
  faer's internal `Par::rayon` path is deliberately not used on the
  adoption path (its k-splitting is shape/partition dependent).
- The wgrad form consumes `a^T` as a zero-copy column-major stride view
  (element `(l, i) = a[o, i, l0 + l]`, column stride `k`), the exact
  operation where the legacy path materializes a 128 MB transpose and MKL
  pays only a CBLAS flag.

### faer 0.24.4 kernel hazard (engineering note)

A strided **destination** view fed to `faer::linalg::matmul::matmul` hits a
broken kernel path in faer 0.24.4: with `row_stride == ncols` (row-major
contiguous memory but a generic stride *type*) results are silently wrong,
and with `row_stride > ncols` the run aborts with heap corruption
(`malloc(): corrupted top size`). Read-back indexing on the same views is
correct, the defect is in the kernel dispatch for non-`ContiguousFwd`
dst stride types. The backend therefore builds every `dst` through the
contiguous `from_row_major_slice_mut` API (a row block of a row-major
buffer IS row-major contiguous, so this costs nothing); strided lhs/rhs
views verified correct. Documented here because the upstream contract does
not mention it; a minimal reproduction lives in the byva brain notes.

### A/B record (this box, 2026-12-04; 5 interleaved pairs x 40 steps, TINY protocol)

| arm    | p50 (ms/step) | p95 (ms/step) | final loss (x5) |
|--------|--------------:|--------------:|-----------------|
| legacy | 757.2         | 847.5         | 3.6067          |
| faer   | 616.8         | 726.8         | 3.6071          |

- p50 ratio faer/legacy **0.815** (delta **+140.4 ms/step**, matching the
  +139 ms Stage-0 GEMM deficit prediction); noise band on this box is
  +-15-30%, the win clears it and is consistent in every pair.
- Parity (paired full-precision checkpoints, 40 steps, 11,571,712 params):
  worst loss diff **3.374e-04** (gate 5e-3) PASS; worst weight diff
  **3.211e-04** (gate 1e-3) PASS. Deterministic per arm (all 5 pairs
  byte-identical diffs).
- Decision rule (preregistered): parity PASS and >= 10% faster -> **ADOPT
  as opt-in**. Default stays OFF; a default flip is a separate decision
  (it changes recorded-run numerics slightly and requires re-running the
  parity gates on the full protocol). `BYVA_TRAIN_GEMM_BACKEND=faer` is the
  supported way to train with the backend today.
- Honest caveats: sandbox cgroup (4 CPUs, throttled windows), absolute
  numbers are machine-specific, the ratio is the signal; faer compile time
  adds ~40-60 s to a cold `--features faer-gemm` build only.

Harness: `training/bench_gemm_backend_ab.py` (interleaved arms, paired
checkpoint diff, preregistered gates; result JSON recorded in the byva
brain and `/tmp/byva_gemm_backend_ab/gemm_backend_ab_result.json`).

## Trainer audit: corrected step decomposition + transformer block vs PyTorch (2026-12-04)

Measurement-only audit (slope method on the production graph at L=1/2/4,
paired component micro-benches, e2e anchor 751 ms/step legacy). Full
record and preregistered paths TB1-TB5:
`docs/TRANSFORMER_BLOCK_AUDIT.md`.

- **Correction (D-0008):** the earlier "~550 ms transformer block"
  residual was a subtraction artifact; it contained the tied-CE non-GEMM
  work, embedding, loader, and misc. Corrected buckets (TINY, legacy
  backend): embed+tied-CE intercept ~340-360 ms; 4x block ~70-100 ms
  (torch equivalent 56.5 ms); AdamW 7.6 ms (we win ~4x); loader/misc
  ~80 ms. Consistency: 751 - 140 (faer saving) ~ 611 ~ 616.8 measured
  by the faer A/B.
- **Robust anomaly found:** ffn_out backward (1024x256x1024) at
  14.4-16.2 ms vs 5.4-6.3 ms for its symmetric twin ffn_in backward
  (same FLOPs), ~8x torch (1.8-2.0 ms). Suspected root cause in source:
  `batched_wgrad` m>=128 materialize-transpose path (same shape family
  as the gtable deficit). Decomposition preregistered as step 1 of TB1.
- Even at full torch parity on the block, K6 (>=2x) requires closing the
  tied-CE non-GEMM bucket (~200-220 ms post-faer), that is the next
  front; the block alone is ~15-45 ms of gap after faer.

### TB3 decomposition addendum (same day, 2026-12-04)

Production `cross_entropy_tied` timed standalone with the GEMM backend
toggled: legacy 315.5 ms vs faer 225.9 ms per CE fwd+bwd. Post-faer
non-GEMM = forward softmax statistics sweep ~75-90 ms (largest item;
`softmax_row` already fully AVX2 - headroom is structural: two passes
over the 128 MB cache + f64 widening; torch does the same exp count
~3.5-4x faster) + backward glue ~12 ms. Revised TB3: fused single-pass
max+exp+sum, expected ~50-60 ms/step (~8-10% alone, borderline vs the
10% gate). Preregistered bundle option: TB1+TB2+TB3 as one A/B
(~100-130 ms/step, ~16-21%) to clear the gate honestly. Full record:
`docs/TRANSFORMER_BLOCK_AUDIT.md`.

## Trainer probe: softmax ILP4 sweep A/B (D-0022 TB3 bundle) - NON-WIN, TB3 opt-in (2026-12-04)

Transformer-block-audit bundle execution (full record in
`docs/TRANSFORMER_BLOCK_AUDIT.md`). REA methodology selected the sweep
variant (2-pass unroll x4, four independent f64 partial sums folded
pairwise; the preregistered single-pass online variant measured slower and
the f32-fold variant failed the accuracy gate) BEFORE the A/B: -12-13% on
the standalone sweep kernel (1024x32768 rows, 4 threads).

End-to-end A/B (5 interleaved pairs x 40 steps, TINY protocol, both arms on
the adopted faer backend): control p50 652.8 ms vs treatment 635.4 ms -
ratio 0.973, below the preregistered >=10% win gate. Parity is PERFECT
(0.000e+00 loss and weight diffs across 11,571,712 params): the f64
fold-order change sits far below one f32 ULP, so training is bit-identical.

**Decision: NON-WIN, TB3 stays opt-in** via `BYVA_TRAIN_SOFTMAX_ILP4=1`
(default OFF; flag off keeps the f32 path bit-identical). TB1/TB2 are
verified already covered by the adopted faer GEMM flag (component bench
evidence), so the audit's optimization paths are fully dispositioned:
TB1/TB2 adopted via faer, TB3 opt-in non-win, TB4/TB5 unpreregistered.
## Trainer audit: TB4 loader/bookkeeping bucket attributed (~35 ms/step, 2026-12-05)

Per-step trainer shell measured at production shapes (full record in
`docs/TRANSFORMER_BLOCK_AUDIT.md`): the corpus is NOT decoded per step
(preloaded); the concrete per-step bookkeeping is the whole-parameter leaf
copy (46 MB, ~14 ms), the graph drop/free cycle (~17.6 ms), and the flat
gradient copy (~3.5 ms) - ~35 ms/step total (~5.4% of the faer step). The
preregistered "~80 ms" bucket was a subtraction-residual estimate; the
attributed concrete work is ~35 ms. A persistent-arena fix is preregistered
as a candidate (~5% expected, below the 10% gate alone) and was NOT
executed - identification only, decision open.

## TB4+TB5 combined A/B: graph-arena + LayerNorm AVX2 - ADOPT opt-in (2026-12-06)

Preregistered in `docs/TRANSFORMER_BLOCK_AUDIT.md` (recorded before any
measurement) and executed as two interleaved 5-pair A/B windows at the TINY
protocol. Control = the adopted faer opt-in configuration; treatment adds
`BYVA_TRAIN_GRAPH_ARENA=1` (TB4: persistent per-spec leaf buffers via
`Graph::take_leaf_data` + persistent flat grads written in place) and
`BYVA_TRAIN_LN_AVX2=1` (TB5: 2-pass forward / 3-pass backward AVX2 LayerNorm
kernels, fixed 16-row-block grid, fixed-order f64 folds).

| Window | control p50 | treatment p50 | ratio | p95 control / treatment |
|---|---|---|---|---|
| run 1 | 618.8 ms | 587.5 ms | 0.949 (+5.1%) | 709.9 / 692.6 ms |
| run 2 | 616.7 ms | 582.0 ms | 0.944 (+5.6%) | 697.5 / 684.7 ms |

Parity gates PASS with headroom in both windows (worst loss diff 5.200e-06
vs 5e-3 gate; worst weight diff 4.809e-06 vs 1e-3 gate across 11,571,712
params; final loss 3.6071 in every run). The TB4 arena arm alone is
BIT-IDENTICAL at production scale (40-step checkpoint `cmp`), so the whole
numeric delta comes from the declared LN f64 fold noise.

Determinism: LN AVX2 bit-identical across forced thread counts {1,2,3,5,8,16};
scalar path untouched when the flag is OFF. Gate suite (fmt, clippy
-D warnings, workspace tests release 39 suites / 273 tests, cargo doc,
python unittest 84 OK) passed twice.

Decision (preregistered rule): ADOPT as OPT-IN, defaults stay OFF. The
+31-35 ms/step recovery confirms the TB4 attribution (~30 ms of the ~35 ms
bookkeeping bucket) by execution. The 10% default-flip bar remains unmet;
the params-to-leaf copy (46 MB) and the graph drop cycle (~17.6 ms) stay in
the backlog (ownership refactor / op-level pooling). See
`training/bench_tb45_ab.py` and `docs/TRANSFORMER_BLOCK_AUDIT.md`.

## Defaults flip + CE nn-form A/Bs - ADOPTED AS DEFAULTS (2026-12-07, D-0031/D-0032)

Both preregistered A/Bs (protocol identical to the TB45 window: interleaved
5 pairs x 40 steps, TINY config, seed 1, shared release binary with
`faer-gemm`, per-arm env pinned explicitly; host AVX-512, 5 cores,
`parallel_threads()`=4). Full protocol and per-pair numbers in
`docs/TRANSFORMER_BLOCK_AUDIT.md` ("TB6 chain A/B results and adoption
record") and in the committed result JSONs under
`training/research/tb6_ce_nnform/`.

| A/B | window | control p50 | treatment p50 | ratio | parity (loss / weight @ 11,571,712 params) | decision |
|---|---|---|---|---|---|---|
| defaults flip (`bench_defaults_flip_ab.py`; legacy `=0` x3 vs unset) | 1 | 750.7 ms | 598.9 ms | **0.798 (+20.2%)** | 3.322e-04 / 3.163e-04 PASS | ADOPTED (D-0031) |
| defaults flip (window 2, CE_NN_FORM pinned `=0` both arms) | 2 | 764.5 ms | 587.9 ms | **0.769 (+23.1%)** | 3.322e-04 / 3.163e-04 PASS | ADOPTED (D-0031) |
| CE nn-form (`bench_ce_nnform_ab.py`; D-0031 defaults vs +`BYVA_TRAIN_CE_NN_FORM=1`) | 1 | 598.5 ms | 528.5 ms | **0.883 (+11.7%)** | 0.000e+00 / 0.000e+00 (BIT-IDENTICAL) | ADOPTED (D-0032) |
| CE nn-form (window 2, control pinned `=0`) | 2 | 595.8 ms | 523.3 ms | **0.878 (+12.2%)** | 0.000e+00 / 0.000e+00 (BIT-IDENTICAL) | ADOPTED (D-0032) |

Both A/Bs were run as two independent windows (2x verification standard);
window 2 hardens the arm pinning (`BYVA_TRAIN_CE_NN_FORM` explicit on both
arms) after an intermediate discarded window showed that an unpinned
control arm silently inherits the new default (recorded honestly in
`docs/TRANSFORMER_BLOCK_AUDIT.md`).

Combined default state after both decisions: TINY full-step p50 **528.5
ms/step** vs 750.7 ms legacy same-window (~0.70x, about -30%). Against the
recorded same-window PyTorch baseline (282-298 ms/step) the trainer ratio
improves from ~0.48x to ~0.56x; **K6 (>=2x) remains FAIL** (D-0008).

Defaults as of D-0031/D-0032 (all with `=0` escape hatches restoring the
pre-flip path bit-for-bit):

- `BYVA_TRAIN_GEMM_BACKEND`: default ON (faer backend under the
  `faer-gemm` feature); `=0` restores the legacy handwritten kernels.
- `BYVA_TRAIN_GRAPH_ARENA`: default ON (TB4 persistent arena); `=0`
  restores per-step fresh allocation.
- `BYVA_TRAIN_LN_AVX2`: default ON (TB5 AVX2 LayerNorm); `=0` restores the
  scalar f64 path.
- `BYVA_TRAIN_CE_NN_FORM`: default ON (D-0032 nn-form tied-CE GEMMs);
  `=0` restores the blocked `batched_nt`/`batched_wgrad` path.

Harness note (D-0031 consequence): new A/B harnesses must pin BOTH arms
explicitly; `bench_gemm_backend_ab.py`'s control arm now pins
`BYVA_TRAIN_GEMM_BACKEND=0` (its historical no-env control would otherwise
measure the new default). Harnesses that pinned arms explicitly
(`bench_tb45_ab.py`, `bench_softmax_ilp4_ab.py`) are unaffected.

## TB7 re-attribution of the default state - identification only (2026-12-07)

REA micro-bench re-attribution of the post-D-0031/D-0032 defaults
(2 runs x 2 windows, instrument self-checked; full table, bandwidth
analysis, and preregistration in
`TRANSFORMER_BLOCK_AUDIT.md` section "TB7 chain re-attribution and
preregistration"):

- CE chain ~206-237 ms full-path (~40% of the ~528.5 ms step); largest
  sub-item gtable nn-form GEMM ~60-104 ms bimodal at ~2.3 GB/s effective.
- Per-layer x4 dense GEMMs ~107 ms total (fwd ~27 + bwd ~80); LN ~10;
  attn softmax ~2.5; gelu <=7; embed+AdamW ~9.
- Residual graph-glue bucket ~175-204 ms (~35%) - second-largest target,
  stable across every window.
- Dispositions (measured, D-0008): fusion softmax->wgrad NO-GO
  (<= 128 MB / 11.1-16.9 GB/s = 7.6-11.5 ms = 1.4-2.2% of step, order of
  magnitude below the 10% gate; explains the Path F1 NON-WIN precedent);
  TB7 cache-blocked softmax standalone NO-GO (ceiling 1.9-4.2%; sweep
  already at 8.5 GB/s vs 11.1-16.9 GB/s memcpy oracle).
- Preregistered for next session: P1 CE-chain bundle (probs arena reuse
  `BYVA_TRAIN_CE_PROBS_ARENA` + gtable kernel study) and P2 residual
  bundle; both under the standing 10% + parity gate.

## P1 CE-chain bundle - FAIL, flags opt-in (2026-12-07)

Preregistered P1 bundle (`BYVA_TRAIN_CE_PROBS_ARENA` +
`BYVA_TRAIN_GTABLE_ROW_MAJOR`, both default OFF; preregistration and
full table in `TRANSFORMER_BLOCK_AUDIT.md`): interleaved A/B, 5 pairs
x 40 steps TINY seed 1, shared release binary, all flags pinned on both
arms, two windows. Parity BIT-IDENTICAL (0.000e+00 loss / 0.000e+00
weight, 11,571,712 params, both windows) but p50 ratios 0.953 / 0.972
(-4.7% / -2.8%) - below the 10% gate and below the 5% PARTIAL band in
both windows. **Disposition FAIL per D-0008**: flags stay opt-in, no
default flip, nothing reverted. Result JSONs under
`training/research/p1_ce_bundle/`.

## P2 graph-glue bundle - FAIL/mixed, flag opt-in (2026-12-07)

REA level-1 + level-2 attribution (temporary env-gated instrument,
removed before commit; full tables in `TRANSFORMER_BLOCK_AUDIT.md`)
decomposed the TB7 residual bucket: trainer-loop glue is only ~45-50 ms
(~8-9%), propagate bookkeeping ~= 0, and the largest glue item is
`Graph::reshape` copying every input TWICE (64 reshape calls/step =
44.6-53.6 ms/step). Preregistered P2 mechanism: `BYVA_TRAIN_RESHAPE_SINGLE_COPY`
(opt-in, default OFF) moves the already-fresh buffer instead of copying
it again - bit-identical by construction. A/B (5 pairs x 40 steps TINY
seed 1, both arms fully pinned, 2 windows): ratios 0.903 (-9.7%) and
0.955 (-4.5%), parity BIT-IDENTICAL (0.000e+00 loss / 0.000e+00 weight,
11,571,712 params, both windows). **Disposition FAIL/mixed per D-0008**:
window 1 PARTIAL, window 2 NON-WIN, below the 10% both-windows gate at
this host's variance. Flag stays opt-in, no default flip, nothing
reverted. Result JSONs under `training/research/p2_glue/`.

## P4 head-to-head PyTorch re-run, TINY + SMALL (2026-12-07)

Preregistered head-to-head (protocol, preregistration, amendment 1, and
full results in `docs/TRANSFORMER_BLOCK_AUDIT.md` P4 section; harness
`training/bench_p4_headtohead_ab.py`, result JSONs under
`training/research/p4_headtohead/work_*/`). Interleaved 5 pairs x 2
windows per shape, same init checkpoint (`--save-init`), same cycling
batches, AdamW lr 1e-3 wd 1e-2 seed 1, fp32; Rust arm = release
`byva-cli` (`faer-gemm`) at the D-0031/D-0032 default state with all
discriminator flags pinned; PyTorch arm = `training/train.py` math,
torch 2.15.0+cpu, 5 threads. Parity gates (loss 5e-3 / weight 1e-3)
PASS in all 4 windows.

| shape | steps/pair | window median ratio p50(Rust)/p50(PyTorch) | parity |
|---|---|---|---|
| TINY (d256/4L, 11.7M params) | 40 | 1.891 / 1.871 | PASS both windows |
| SMALL (d512/8L, 42.5M params) | 20 | 2.353 / 2.383 | PASS both windows |

K6 disposition (preregistered rule): **FAIL**. At the new default state
the ne2410 Rust trainer is ~1.9x slower than PyTorch on TINY and ~2.4x
slower on SMALL; the gap WIDENS with scale, so the earlier "~0.56x"
single-shape figure (TB6 section above) is superseded and the TINY
undercredit hypothesis is rejected. SMALL was measured at a 20-step
horizon per preregistered amendment 1 (fp32 trajectory decoherence from
step 26 at 40 steps; short-horizon parity margin >= 100x). Implication
for D-0022: further compute-front optimization (P3) does not change the
head-to-head conclusion at this evidence level; the decision on
continuing P3 vs alternative directions is deferred to the project
owner.

# Proposal: Transformer Block Audit, corrected step decomposition and
# preregistered optimization paths (TB1–TB5)

Status: **AUDIT EXECUTED (2026-12-04), proposals open, nothing adopted.**
This document records a measurement-only audit of the ne2410 trainer's
transformer block versus PyTorch 2.15.0+cpu (MKL) on the TINY protocol
shapes (rows=1024, d=256, 4 layers, 8 heads, head_dim=32, ffn=1024,
seq=128, batch=8, vocab=32768). Decisions referenced: D-0008 (honest
negative results, no silent gate relaxation), D-0022 Rev 2 (trainer
acceleration campaign). Related: `docs/PATH_F_FUSED_CE_PROPOSAL.md`,
`docs/BF16_PROBS_PROPOSAL.md`, `docs/PERFORMANCE.md` (faer A/B WIN record).

## Methodology

Three independent measurement layers, no repo code modified:

1. **Slope method (Rust, production path).** `byva_trainer::model::forward`
   (the exact production graph build) timed for L=1,2,4 layers; timed
   region = the `forward()` / `backward()` calls only (graph + leaf
   allocation outside). Least-squares slope over L = per-block cost;
   intercept = embedding + tied-CE + loss. Fresh graph per rep, median
   of 15–25 reps, 3 warmup reps discarded.
2. **Component micro-bench (both sides, same discipline).** Each op family
   timed standalone through the public `Graph` API (Rust) / equivalent
   `nn` modules (torch): forward = op call only, backward = `backward()`
   / `.backward()` only, leaf allocation outside the timed region, median
   of 25 reps. Torch threads pinned to 4 (cgroup quota); deterministic
   inputs; identical shapes and algorithmic composition (no-bias Linear,
   exact-erf GELU, explicit q@k^T + causal mask + softmax + @v).
3. **End-to-end anchor.** `byva-cli train`, TINY protocol, 20 steps,
   backend legacy: **p50 ≈ 751 ms/step** (2026-12-04, clean throttle
   window, delta 3 ms). Consistency check: 751 − ~140 (measured faer
   saving on the three tied-CE GEMMs) ≈ 611 ≈ 616.8 ms/step measured by
   the faer A/B (`training/bench_gemm_backend_ab.py`), the decomposition
   below is arithmetically consistent with the adopted faer record.

Caveat recorded up front: this sandbox has a 4-CPU cgroup quota with
background throttling; cross-run variance on absolute numbers is
±10–30%. Conclusions below rest on quantities that were stable across
repeated runs (backward slope, component ratios, e2e anchors), not on
single noisy runs.

## Result 1: corrected decomposition (overturns the earlier "+400–450 ms
transformer block" estimate)

The prior decomposition (step ≈ 806 ms; tied-CE GEMMs ≈ 246 ms; AdamW
7.6 ms; residual ≈ 550 ms labelled "transformer block") mislabeled the
residual: it actually contains the tied-CE **non-GEMM** work (per-row
softmax/loss glue), the embedding gather, data loading, and graph/tape
overhead. The slope method separates these cleanly:

| Bucket (TINY, per step, legacy backend)          | Rust (median of runs) | PyTorch 2.15+cpu equivalent |
|---|---|---|
| Embedding + tied-CE + loss (fwd + bwd, intercept)| **~340–360 ms**       | ~120–150 ms (estimate from ce_fwd 35.4 ms + MKL micro 107 ms + scatter) |
| 4× transformer block (fwd + bwd, slope)          | **~70–100 ms**        | **56.5 ms** (measured 4-block stack: 24.6 fwd + 31.8 bwd) |
| AdamW                                            | 7.6 ms                | ~33 ms (we win ~4x) |
| Loader / bookkeeping / misc (by subtraction)     | ~80 ms                | n/a |
| **Total (anchor)**                               | **~751 ms**           | ~319 ms (recorded) |

Honest correction (D-0008): **the transformer block is NOT the largest
deficit.** On the legacy backend the largest single bucket is the
embedding + tied-CE intercept (~350 ms), and after the adopted faer
opt-in the block gap shrinks to roughly 15–45 ms/step while the CE
intercept retains ~200–220 ms. The earlier "~550 ms block" figure was a
subtraction artifact, recorded here as corrected.

## Result 2: component-level comparison (standalone, same methodology both sides)

Rust numbers are medians over two runs; torch from one clean run.

| Component (rows=1024)              | Rust fwd | torch fwd | Rust bwd | torch bwd |
|---|---:|---:|---:|---:|
| dense qkv (1024x768x256)           | 3.4–4.8  | 1.4–1.5   | 4.9–5.6  | 1.7–2.7   |
| dense out (1024x256x256)           | 1.2–1.3  | 0.20      | 2.2–2.4  | 0.55–0.58 |
| ffn in (1024x1024x256)             | 4.2–4.8  | 1.7       | 5.4–6.3  | 1.9–3.5   |
| **ffn out (1024x256x1024)**        | 3.5–5.2  | 0.84      | **14.4–16.2** | **1.8–2.0** |
| attn core manual (64x128x32)       | 3.7–4.3  | 1.9–2.0   | 5.2–6.4  | 3.5–4.0   |
| attn SDPA fused (torch only)       |;        | 0.55–0.90 |;        | 1.5–2.1   |
| layer_norm (1024x256)              | 0.66–0.69| 0.034     | 1.05–1.07| 0.083     |
| gelu exact (1024x1024)             | 2.3–4.9  | 0.87–0.98 | 1.1–1.5  | 1.2–1.5   |
| embed gather (32768x256, 1024 ids) | 2.9–11.2 | 0.02–0.04 | 1.6–2.6  | 3.0       |
| residual add (1024x256)            | 0.43–0.48| 0.018     | 0.12     | 0.034     |

Reading notes (recorded to prevent over-claiming):

- Standalone per-op numbers on BOTH sides carry per-call overhead and
  cache-warm effects, so sums exceed the measured composed stack on both
  sides (Rust components ≈ 60 ms/block vs slope ~20–25; torch ≈ 21 vs
  14.1). The table is valid for **relative** comparison; the slope method
  is authoritative for **absolute** share.
- **The ffn_out backward anomaly is the one robust outlier**: 14.4–16.2 ms
  vs 5.4–6.3 ms for its symmetric twin `ffn in` backward (same FLOPs,
  same standalone methodology), and ~8x torch. Confirmed in two
  independent runs. Root-cause hypothesis from source inspection:
  `batched_wgrad` (crates/autodiff/src/gemm.rs) takes the m>=128
  materialize-transpose-then-nn fast path (the same shape family as the
  tied-CE gtable deficit MKL avoids with a CBLAS transpose flag); the
  dgrad twin (n=1024 nn with a 4 MB output) is the other suspect.
  Decomposition is preregistered as step 1 of TB1 below, not assumed.
- Torch's fused SDPA roughly halves attention-core cost versus the
  explicit composition (0.9/2.1 vs 1.9/3.5), an algorithmic option, not
  just kernel speed.
- LayerNorm is ~12–20x slower than torch per call but small in absolute
  step share (~8–14 ms/step over 8 calls).

## Preregistered paths (decision rules fixed BEFORE any experiment)

Adopted convention (faer record): separate branch, interleaved A/B on the
full trainer, parity gates loss 5e-3 / weight 1e-3 over 11,571,712 params,
**WIN = >=10% full-step p50 improvement AND parity PASS**; non-win closes
the path honestly and the flag ships default-OFF or not at all.

- **TB1, ffn_out backward fix.** Step 1: decompose dgrad vs wgrad with a
  standalone bench (two isolated GEMM shapes). Step 2: fix the dominant
  half, candidates: extend the already-tested faer wgrad/dgrad dispatch
  (zero-copy strided lhs via `from_column_major_slice_with_stride`) to
  the dense-shape call sites, or a strided no-materialize wgrad kernel.
  Expected headroom: ~30–40 ms/step (~5–6%), **likely below the 10%
  gate alone**; preregistered as a candidate to combine with TB2/TB3.
- **TB2, faer for block dense GEMMs** (extend dispatch beyond the three
  tied-CE call sites to qkv/out/ffn shapes). Expected headroom ~20–30
  ms/step; same combination caveat.
- **TB3, tied-CE non-GEMM path.** Largest bucket after faer (~200–220
  ms intercept). Step 1: decomposition bench (per-row softmax loop,
  h_scaled construction, target scatter, embedding gather). Then propose
  specific kernels with the same A/B gate. Highest expected value.
- **TB4, loader/bookkeeping bucket (~80 ms).** Identification first
  (per-step shard decode? tape allocation? checkpoint bookkeeping?);
  no kernel work before the bucket is attributed.
- **TB5, LayerNorm kernel.** Small absolute win; only worth it after
  TB1–TB3 land or as a rider on another branch.

Combined honest expectation: even if TB1+TB2 reach torch parity on the
block (~25 ms) and TB3 halves the CE intercept, the full step moves
~751 → ~560–600 ms (legacy basis), meaningful, but **K6 (>=2x vs
PyTorch) remains FAIL** until the CE bucket is closed; that is the
correct next front, not the block alone.

## TB3 decomposition record (2026-12-04, same day follow-up)

Per the preregistered TB3 step 1, the production `cross_entropy_tied` path
was timed standalone (fresh graph per rep, median of 25 reps, leaf
allocation outside the timed region), with the GEMM backend toggled via
the adopted `BYVA_TRAIN_GEMM_BACKEND` flag (both runs in clean throttle
windows, delta 9 ms):

| Phase (n=1024, d=256, vocab=32768) | legacy GEMM | faer GEMM |
|---|---:|---:|
| CE forward (logits GEMM + softmax sweep + stats) | 132.3 ms | 117.9 ms |
| CE backward (ghidden GEMM + scale/shift + h_scaled + gtable GEMM + target scatter) | 183.2 ms | 108.0 ms |
| **Tied-CE total** | **315.5 ms** | **225.9 ms** |

Subtracting the in-graph GEMM times isolates the non-GEMM work post-faer:

- **Forward softmax statistics sweep: ~75–90 ms/step**, the largest
  non-GEMM item (max scan pass, then exp+sum pass over the 128 MB
  probability cache; 33.5M exp evaluations).
- Backward glue (scale/shift + h_scaled + scatter): ~12 ms, minor.
- Embedding gather + scatter: ~5–13 ms, minor.

Source inspection (`softmax_avx2::softmax_row`): the sweep is already
fully vectorized (AVX2 max scan, Cody-Waite degree-5 `exp8`, f64
lane-tree sum), so the headroom is structural, not missing SIMD: the
two-pass structure (max scan, then exp+sum) reads the 128 MB cache
twice, and the per-element f64 widening adds fixed cost. PyTorch's
softmax+loss on the same element count measures ~21 ms (recorded in a
heavily-throttled window, the clean-window number is likely faster
still; caveat recorded, direction favors torch), i.e. ~3.5–4x faster
than our sweep on identical exp count.

**Revised TB3 definition (preregistered before implementation):**
fuse max+exp+sum into a single pass over the cache (online max-rescale,
fixed-width lane partials, deterministic per-row order preserved), plus
a reviewed sum strategy. Expected recovery: ~50–60 ms/step (~8–10% of
the faer step), **borderline against the 10% gate alone**.

**Preregistered bundle option:** TB1 (ffn_out backward fix, ~30–40 ms)
+ TB2 (faer for block dense GEMMs, ~20–30 ms) + revised TB3 (~50–60 ms)
as ONE A/B on one branch, decision rule unchanged (>=10% full-step p50
+ parity 5e-3/1e-3). Combined expected recovery ~100–130 ms/step
(~16–21% of the faer step), the bundle is the honest way to clear the
gate; individual paths remain closable if the bundle wins but a member
measurably regresses parity or speed.

## Artifacts (sandbox /tmp, values recorded above survive)

- `/tmp/block_audit/`, bench crate (`src/main.rs`), results
  (`result_stage0a.txt`, `result_stage0a_run2.txt`, `result_run3.txt`,
  `result_run4.txt`, `result_components_run2.txt`, `result_ce_legacy.txt`,
  `result_ce_faer.txt`), `profile_torch_block.py`,
  `profile_torch_out.txt`, `profile_torch_ce.py`,
  `profile_torch_ce_out.txt`, `anchor.ckpt`, shards.

## TB3 bundle execution record (2026-12-04, REA methodology)

The preregistered bundle A/B (TB1+TB2+TB3) was executed on branch
`vibe/tb-bundle-15e4a3` using the three-layer REA methodology (source read,
component bench with the adopted backend on, standalone variant sweep)
BEFORE any production change:

**REA-1 (source):** `softmax_avx2::softmax_row` pass 2 iterates one 8-lane
vector at a time; each vector's six `exp8` FMAs form a ~24-cycle dependency
chain that is never interleaved, and the f64 sum accumulates one
`hsum_ps` result per vector. Hypothesis: low ILP; fix = unroll x4 with four
independent f64 partial sums.

**REA-2 (component bench, faer ON):** with
`BYVA_TRAIN_GEMM_BACKEND=faer`, the robust ffn_out backward anomaly
DISAPPEARS (bwd 5.4 ms, symmetric with ffn_in 6.0 ms; the 14-16 ms figure
was measured on the handwritten default path). The faer dispatch lives in
the generic batched_nn/nt/wgrad dispatchers, so every f32 call site -
including the transformer block - already routes through it.
**Conclusion (evidence: /tmp/block_audit/result_components_faer.txt):
TB1 and TB2 are already covered by the adopted faer flag; the bundle's
implementation content is TB3 only.** The A/B therefore compares faer
(control) vs faer+TB3 (treatment).

**REA-3 (standalone variant sweep, ROWS=1024 x VOCAB=32768 = the production
per-block CE shape, 4 threads, median of 15 reps x2 runs):**

| Variant | Verification | Run 1 | Run 2 |
|---|---|---:|---:|
| A 2-pass 1-wide (production) | ok, deterministic | 6.149 ms | 5.759 ms |
| **B 2-pass unroll x4, 4 f64 partials, pairwise fold** | ok, deterministic | **5.329 ms** | **5.065 ms** |
| C single-pass online (preregistered mechanism) | ok, deterministic | 8.451 ms | 7.938 ms |
| D 2-pass unroll x4, f32-fold sum | DISQUALIFIED (sum rel err 7.9e-4 > 2e-6 gate) | - | - |

Honest preregistration note: the revised-TB3 mechanism recorded above
(single-pass fusion) measured SLOWER than production (C vs A); the winning
mechanism is the unroll x4 ILP fix (B), whose max pass keeps the exact
pure-selection semantics and whose only rounding change is the f64 fold
order `(s0+s1)+(s2+s3)` - a fixed, thread-independent reduction. B was
selected BEFORE the production A/B on this evidence.

**Implementation:** flag `BYVA_TRAIN_SOFTMAX_ILP4` (default OFF, atomic +
OnceLock pattern), `softmax_avx2::softmax_row_ilp4`, routed in
`ce_softmax_task` on the fast tier only; scalar tier untouched. Tests:
scalar-reference match (max + stored exponentials bit-identical to the
1-wide sweep; sum within the REA-3 gate), E2E bit-identity across thread
counts {1,2,3,5,8,16}, and an A/B arm determinism/closeness test.

**Bundle A/B record** (`training/bench_softmax_ilp4_ab.py`, 5 interleaved
pairs x 40 steps, TINY protocol, both arms `BYVA_TRAIN_GEMM_BACKEND=faer`,
treatment adds `BYVA_TRAIN_SOFTMAX_ILP4=1`):

| Arm | p50 | p95 | final loss x5 |
|---|---:|---:|---|
| faer (control) | 652.8 ms | 760.9 ms | 3.6071 |
| faer + ILP4 (treatment) | 635.4 ms | 730.9 ms | 3.6071 |

- p50 ratio treatment/control **0.973** (+17.4 ms/step toward the control),
  ilp4 won 3/5 pairs with pair 2/4 losses inside the noise band.
- Parity: **perfect** - worst paired loss diff 0.000e+00 and worst weight
  diff 0.000e+00 over all 11,571,712 parameters. The f64 fold-order
  difference (~1e-16 relative) sits far below one f32 ULP, so every f32
  downstream value (loss, row scales, gradients, AdamW updates) rounds to
  identical bits: TB3 is numerically a no-op at training precision.
- Throttle caveat: the control p50 here (652.8 ms) vs the recorded faer
  616.8 ms - cross-window absolute numbers are not comparable on this box;
  the decision uses the same-window interleaved ratio only.

**Decision (preregistered rule): NON-WIN** - parity PASS but +2.7% is far
below the >=10% full-step gate. TB3 stays opt-in
(`BYVA_TRAIN_SOFTMAX_ILP4=1`), default OFF, exactly like Path P and F1.
The bundle closes honestly: TB1/TB2 are already realized inside the
adopted faer backend flag, and TB3's isolated kernel win (-12-13% of the
sweep, REA-3) shrinks to ~2.7% of the full step in the memory-bound
trainer. No further tied-CE sweep work is preregistered; the K6 gap
remains dominated by non-kernel buckets (loader/misc, embed+CE intercept)
per the corrected decomposition.

Artifacts: `/tmp/sweep_bench/` (`src/main.rs`, `result_run1.txt`,
`result_run2.txt`) and `/tmp/byva_softmax_ilp4_ab/`
(`softmax_ilp4_ab_result.json`, per-pair checkpoints) - values recorded
above survive /tmp resets.
## TB4 identification record (2026-12-05, REA methodology)

Per the preregistered TB4 step ("identification first; no kernel work before
the bucket is attributed"), the loader/bookkeeping bucket was attributed by
reading the production `Trainer::train_step` shell and micro-benching every
non-model item at the exact TINY production shapes (36 specs, 11,571,712
params = 46.3 MB f32; median of 25 reps, 2 runs; faer backend active).
Context: this follows the TB3 bundle execution (PR #24) which proved TB1/TB2
are covered by the adopted faer backend flag and closed TB3 as an opt-in
non-win.

**REA-1 (source):** the per-step shell outside forward/backward/optimizer
does: batch assembly (copy 1024 u32 x2 from the preloaded dataset - the
corpus is NOT decoded per step), `Graph::new()` (fresh single-use graph per
step), `leaves()` which copies the ENTIRE flat parameter vector into fresh
per-spec leaf allocations (`params[span].to_vec()`), a fresh zeroed 46 MB
`grads` vector, a per-spec gradient copy back out of the graph, and the
graph drop (tape + leaf storages + probability cache freed).

**REA-2 (measured, ms/step):**

| Item | Run 1 | Run 2 |
|---|---:|---:|
| `Graph::new()` | ~0.000 | ~0.000 |
| `leaves()` - params copy 46 MB + leaf build | 14.7 | 13.7 |
| `grads` alloc+zero 46 MB | ~0.002 | ~0.002 |
| `grads` per-spec copy 46 MB | 3.5 | 3.4 |
| graph drop (tape + leaves + probs freed) | 17.6 | 17.6 |
| batch assembly copy | ~0.000 | ~0.000 |
| AdamW step (cross-check) | 7.1 | 7.4 |

AdamW reproduces the recorded 7.6 ms figure (same-window sanity check).

**Attribution:** the concrete bookkeeping work sums to **~35 ms/step
(leaves copy ~14 + graph drop ~17.6 + grads copy ~3.5)** - about 5.4% of
the faer step. The preregistered "~80 ms" figure was a legacy-basis
subtraction residual with wide uncertainty; the directly attributable
concrete work is ~35 ms, and the remainder sits inside that subtraction
artifact plus allocator interleaving effects in the live loop (freeing
46 MB chunks while other buffers are resident). Honest boundary:
micro-bench items were timed in isolation; in-loop allocator behavior may
shift a few ms either way.

**Candidate fix (NOT executed, per preregistration):** a persistent
parameter arena / reusable leaf storage plus a preallocated flat grads
buffer written in place would remove the 46 MB copy, the 46 MB zero-alloc
free cycle, and most of the drop cost. Expected recovery ~30 ms/step
(~5%) - **below the 10% gate alone**; it would need to ride another branch
or combine with a future path under the same A/B rule. Decision left to
the user; no kernel work done.

Artifacts: `/tmp/block_audit/src/main.rs` mode `tb4`,
`result_tb4.txt`, `result_tb4_run2.txt` - values recorded above survive
/tmp resets.

## TB4+TB5 combined execution - preregistration (2026-12-06, recorded BEFORE any measurement)

User-directed combined execution of the two open audit candidates on one
branch (`vibe/tb4-tb5-arena-15e4a3`, base `byva/implementation` @ `7c1b1b4`):

- **TB4 (bookkeeping):** persistent leaf-buffer reuse + a persistent flat
  grads buffer written in place in `Trainer::train_step`, flag
  `BYVA_TRAIN_GRAPH_ARENA=1`, default OFF. Reuses the per-spec leaf
  allocations across steps and removes the per-step zero-alloc/free cycle of
  the 46 MB grads buffer. The params-to-leaf copy itself is NOT removable
  without an ownership refactor (Tensor owns its storage); the copy remains
  but lands in warm reused buffers.
- **TB5 (LayerNorm):** AVX2 kernel pair for LayerNorm forward (2 passes:
  fused moment pass + vectorized normalize) and backward (3 passes: fused
  moment pass + fused gradient-stats pass + vectorized apply), flag
  `BYVA_TRAIN_LN_AVX2=1`, default OFF. f64 accumulation with fixed 4-lane
  folds; the row partition for dgain/dbias partials is a fixed 16-row block
  grid (pure function of `n`), reduced in fixed block order, so results are
  independent of thread count. Numeric deltas vs the scalar path: the
  variance uses the one-pass identity `E[x^2] - mean^2` (clamped at 0)
  instead of the two-pass form, and the f64 sums use fixed lane folds - f64
  noise ~1e-16 relative, far below one f32 ULP; NOT claimed bit-identical.

Honest scope correction to the TB4 record above: the preregistered
"remove the 46 MB copy" is NOT achievable in this pass (ownership
constraint); the arena reuses allocations instead. Expected recovery is
therefore revised down: TB4 ~1.5-3% (alloc/free + page-fault churn of
~50 MB/step), TB5 ~1-2% (measured 14 ms/step on the 4-CPU record box).
Combined expectation ~3-5% - below the 10% single-path gate.

**A/B decision rule (preregistered):** arms are interleaved 5 pairs x 40
steps at the TINY protocol (`training/bench_tb45_ab.py`), control =
`BYVA_TRAIN_GEMM_BACKEND=faer` (adopted opt-in state), treatment = control
+ `BYVA_TRAIN_GRAPH_ARENA=1` + `BYVA_TRAIN_LN_AVX2=1`.

1. parity PASS (paired loss diff <= 5e-3, weight diff <= 1e-3 over the full
   param vector) AND p50 improvement >= 3% -> ADOPT as opt-in (defaults stay
   OFF; the 3% bar is the user-directed combined-work bar, declared before
   measurement; the 10% bar remains the gate for any default-flip
   discussion).
2. parity PASS but < 3% -> NON-WIN, flags remain available opt-in.
3. parity FAIL -> stop, flags stay OFF, record and do not adopt.

**Determinism gates (independent of the A/B):** (a) arena path must be
bit-identical to the legacy path (same seed, loss history and final params
exactly equal) because it changes no arithmetic; (b) the LN AVX2 arm must be
bit-identical to itself across forced thread counts {1,2,3,5,8,16}; (c) the
full gate suite (fmt, clippy -D warnings, workspace tests release, doc,
python unittest) must pass twice (run 1 and run 2) before delivery.

Every result below is recorded after both verification passes complete.

## TB4+TB5 combined execution record - ADOPT opt-in (2026-12-06)

Executed per the preregistration above (branch
`vibe/tb4-tb5-arena-15e4a3`, base `byva/implementation` @ `7c1b1b4`).

**Implementation:**
- TB4 (`BYVA_TRAIN_GRAPH_ARENA=1`, default OFF): `Trainer::train_step` keeps
  per-spec leaf buffers (returned from the graph via the new
  `Graph::take_leaf_data`, refilled from `params` with clear+extend into
  warm capacity) and a persistent flat grads buffer written in place; specs
  whose leaf produced no gradient are re-zeroed explicitly, matching the
  legacy zero-alloc semantics. The params-to-leaf copy remains (ownership
  constraint, declared in the preregistration).
- TB5 (`BYVA_TRAIN_LN_AVX2=1`, default OFF): new `byva_autodiff::ln_avx2`
  kernel pair - LayerNorm forward 2 passes (fused moments + vectorized
  normalize) and backward 3 passes (fused moments + fused gradient stats +
  vectorized apply), f64 accumulation with fixed 4-lane folds, fixed
  16-row-block partition reduced in fixed block order (thread-count
  independent), no FMA on the per-element paths.

**Determinism gates (all PASS):**
- Arena bit-identity, toy scale: unit test
  `graph_arena_path_is_bit_identical_to_legacy` - loss history and final
  params exactly equal over a full 6-step run.
- Arena bit-identity, production scale: 40-step TINY-protocol run
  (d256/L4, 11,571,712 params, faer ON) - `cmp` of the two checkpoints:
  BIT-IDENTICAL.
- LN AVX2 scalar-reference parity: max abs diff <= 2e-6 across 11 shapes
  (n from 1 to 35, d from 1 to 256), forward output, gx, and dgain.
- LN AVX2 thread determinism: bit-identical across forced thread counts
  {1,2,3,5,8,16} (forward output, gx, dgain).
- Full gate suite PASS twice (run 1 and run 2): fmt, clippy -D warnings,
  workspace tests release (39 suites, 273 tests, 0 failed - +4 new tests
  over the 269 baseline), cargo doc, python unittest 84 OK / 18 skip
  (torch absent in this sandbox, environment skip).

**A/B (interleaved 5 pairs x 40 steps, TINY protocol; control = faer,
treatment = faer + both TB flags; `training/bench_tb45_ab.py`):**

| Window | control p50 | treatment p50 | ratio | delta |
|---|---|---|---|---|
| run 1 | 618.8 ms | 587.5 ms | **0.949** | +31.3 ms/step |
| run 2 | 616.7 ms | 582.0 ms | **0.944** | +34.8 ms/step |

Parity (identical worst diffs in both windows, evidence of a deterministic
treatment arm): max abs loss diff **5.200e-06** (gate 5e-3), max abs weight
diff **4.809e-06** over 11,571,712 params (gate 1e-3); final loss 3.6071 in
every run of both arms.

**Decision (preregistered rule 1): ADOPT as OPT-IN.** Both windows clear
the 3% bar (5.1% and 5.6%); defaults stay OFF; the 10% bar for any
default-flip discussion remains unmet. The recovery magnitude (+31-35
ms/step) lands right on the TB4 attribution estimate (~30 ms of the ~35 ms
bookkeeping bucket) plus the TB5 LN share - the attribution measurement is
confirmed by execution.

Artifacts: `/tmp/byva_tb45_ab/run1/tb45_ab_result.json`,
`/tmp/byva_tb45_ab/run2/tb45_ab_result.json`,
`/tmp/byva_tb45_ab/arena_only/` (bit-identity checkpoints + logs). Values
recorded above survive /tmp resets.

Backlog: the 46 MB params-to-leaf copy needs a Tensor-ownership refactor to
remove; the graph drop cycle (~17.6 ms) needs op-level buffer pooling; both
remain open, below the single-path gate. K6 (>= 2x PyTorch) unchanged.

## TB6 + CE-NNFORM identification record and preregistration (2026-12-07)

Status: **IDENTIFICATION EXECUTED (REA), kernels NOT yet built, this section
is the preregistration, written BEFORE any A/B measurement of the
treatment.** Decisions referenced: D-0008 (preregistration before
measurement; honest non-wins), D-0022 Rev 2. Precedents honored: Path F1
(fused tied-CE backward) closed NON-WIN 2026-12-04, this record does NOT
re-open it; TB4 discipline "identification first; no kernel work before the
bucket is attributed" applied to TB6.

### REA-1: source map of the tied-CE pair (production faer path)

- Forward: `ce_forward_blocked` (`crates/autodiff/src/graph.rs`) = one
  `gemm::batched_nt` over the full `[n, vocab]` logits, then a per-row
  `ce_softmax_task` sweep (`softmax_row`, AVX2 exp8, f64 sum).
- Backward (FMA tier of `ce_backward_blocked`): `batched_nn` (ghidden raw)
  + per-row scale/shift, `h_scaled` materialization, `batched_wgrad`
  (gtable), per-row target scatter. With faer ON the wgrad lhs is a
  zero-copy strided view (no 128 MB transpose; the materializing transpose
  exists only on the faer-OFF legacy path).

### REA-2: component micro-bench at the production shape

Standalone `#[ignore]` test instrument (temporary, removed before commit),
shape n=1024, d=256, vocab=32768, faer ON, AVX-512 host, 4 threads, median
of 25 runs x 2 windows; two full runs on 2026-12-07 (2x verification).
Host variance is the documented +-15-30%; the table shows the observed
range across windows/runs.

| Component | observed p50 (ms) |
|---|---|
| F logits `batched_nt` | 56-59 |
| F softmax sweep (`softmax_row`) | 42-47 |
| F softmax sweep ilp4 (in-tree, TB3 opt-in) | 36-41 |
| F TB6 prototype: per-task nt-then-softmax interleave | 98-108 |
| B ghidden `batched_nn` (faer) | 30-36 |
| B gtable `batched_wgrad` (faer strided lhs) | 66-112 |
| B gtable legacy (transpose+nn, faer OFF) | 105-149 |
| B gtable packed-panel prototypes (cb 2048/4096/8192) | 260-500 |
| B Path F1 fused reference (closed NON-WIN) | 187-233 |
| E whole CE fwd+bwd replica | 272-305 |

Oracles (measured, same instrument): the two prototypes below are
**bit-identical (max abs diff 0.000e0)** to `batched_nt` / `batched_wgrad`
outputs at the production shape, same per-element contraction order,
output-partitioned parallelism only.

### Disposition 1: TB6 (cache-blocked 2-pass softmax), CLOSED at identification

The interleave prototype (nt block computed, then softmax swept while the
block is cache-hot) measured 98-108 ms vs 99 ms for the separate
nt + softmax sequence, no headroom. The sweep is exp-throughput bound
(~40 ms for 256 MB r/w traffic), not cache-bound; the pytorch#64726
cache-block lever targets non-inner-dim softmaxes, which ours is not. Per
the TB4 discipline, **no TB6 kernel work is justified by the evidence**;
TB3's in-tree ilp4 variant remains the only (opt-in, non-win) softmax
alternative. K6 impact: none.

### Disposition 2: CE-NNFORM (preregistered candidate, supersedes the
### packed-panel CEBWD idea)

Measured fact behind the design: at the production shape the nn form runs
17.2 GFLOP in ~30-36 ms (faer) while the wgrad form spends 66-112 ms on
the same FLOPs, the deficit is the strided lhs of the big `probs`
operand. Both CE GEMMs have an **exact layout-equivalent nn formulation**
whose dst IS the production row-major buffer:

- logits: dst = probs viewed col-major `[vocab, n]` (col_stride = vocab),
  lhs = table row-major `[vocab, d]`, rhs = hidden^T col-major `[d, n]`;
- gtable: dst = gtable viewed col-major `[d, vocab]` (row_stride = 1),
  lhs = h_scaled^T col-major `[d, n]`, rhs = probs row-major `[n, vocab]`.

Micro-bench: ntT 35.3-35.5 ms (vs 56-59), nnT 55.3-77 ms (vs 66-112);
both bit-identical to the current kernels (oracle 0.000e0). Expected
recovery ~40-60 ms/step (~7-10% of the 582 ms step), **borderline against
the 10% gate; the A/B decides, not the micro-bench.**

Preregistration (agreed before implementation and A/B):

- Implementation: `BYVA_TRAIN_CE_NN_FORM=1` (default OFF), faer tier only
  (feature `faer-gemm` + backend enabled); when the flag is off, the
  feature is off, or faer is off, the existing paths stay reachable and
  bit-identical. Parallelism = `Par::rayon(parallel_threads())` so the
  forced-width contract {1,2,3,5,8,16} is genuinely exercised.
- Determinism tests: CE forward/backward outputs bit-identical across
  forced widths {1,2,3,5,8,16} with the flag on (this catches any faer
  k-split at the exercised shapes), plus a reference/tolerance comparison
  against the legacy kernels.
- Harness: new `training/bench_ce_nnform_ab.py` (same protocol as
  `bench_tb45_ab.py`: TINY config, 5 interleaved pairs x 40 steps, seed 1,
  paired checkpoint diff). Arm A = defaults ON, flag OFF; Arm B = defaults
  ON, flag ON. Both arms share one release binary.
- Decision rule (identical to TB45/Path F1/P): (1) parity PASS (loss
  5e-3 / weights 1e-3 @ 11,571,712 params) AND p50 >= 10% faster -> adopt
  as opt-in (default flip is a separate decision); (2) parity PASS but
  < 10% -> honest non-win, flag stays opt-in-off; (3) parity FAIL -> stop,
  revert, record the rounding source.

### Disposition 3: default-flip (separate A/B, preregistered)

`BYVA_TRAIN_GEMM_BACKEND=faer`, `BYVA_TRAIN_GRAPH_ARENA=1`,
`BYVA_TRAIN_LN_AVX2=1` become defaults ON (env `=0` keeps the old default
as an escape hatch). Evidence base: the TB45 A/B measured the combined
arm at 5.1%/5.6% p50 wins with parity PASS (identical worst diffs), and
the faer A/B measured the GEMM-backend share at ~139 ms/step. A dedicated
default-flip A/B (arm A = all three OFF, arm B = all three ON, same
interleaved 5x40 protocol, new `training/bench_defaults_flip_ab.py`)
gates the flip at the full 10% bar with parity PASS; a <10% result keeps
the defaults OFF and records the non-win. Decision entry D-0031 records
the outcome either way.

## TB6 chain A/B results and adoption record (2026-12-07)

Both preregistered A/Bs were executed on the same session host (AVX-512,
5 cores, `parallel_threads()`=4), interleaved 5 pairs x 40 steps, TINY
protocol, seed 1, one shared release binary with the `faer-gemm` feature,
per-arm env pinned explicitly (D-0031 consequence). Committed result JSONs
under `training/research/tb6_ce_nnform/` carry the full per-pair protocol.

### Defaults flip (Disposisi 3 -> D-0031) - ADOPTED (2 windows)

- Harness `training/bench_defaults_flip_ab.py`; legacy arm pins
  `BYVA_TRAIN_GEMM_BACKEND=0 BYVA_TRAIN_GRAPH_ARENA=0 BYVA_TRAIN_LN_AVX2=0`,
  defaults arm leaves all three unset. Window 2 hardens both arms with
  `BYVA_TRAIN_CE_NN_FORM=0` (pinned explicitly so the three flip flags
  stay isolated from the D-0032 CE default; window 1 ran before that
  default existed).
- Window 1: p50 750.7 ms/step (legacy) vs 598.9 ms/step (defaults) =
  **ratio 0.798 (+20.2%, +151.8 ms/step)**, p95 910.4 vs 719.8 ms.
- Window 2: p50 764.5 vs 587.9 ms/step = **ratio 0.769 (+23.1%,
  +176.7 ms/step)**, p95 935.6 vs 775.9 ms. Both windows clear the 10%
  gate; window-2 p50 is FASTER than window 1's, consistent with the
  window-1 result rather than a noise artifact.
- Paired parity over all 5 pairs in BOTH windows: max-abs loss diff
  **3.322e-04** (gate 5e-3), max-abs weight diff **3.163e-04** @
  11,571,712 params (gate 1e-3) - PASS, identical to the fourth decimal
  across windows (deterministic paired runs). Final losses: 3.6067
  (legacy) vs 3.6071 (defaults), gap 4e-4 - the small f64-fold/LN
  rounding delta predicted by the TB5 record, well inside the gates.
- Decision: ADOPTED, recorded as D-0031.

### CE-NNFORM (Disposisi 2 -> D-0032) - ADOPTED (default flip, 2 windows)

- Harness `training/bench_ce_nnform_ab.py`; both arms pinned to the
  D-0031 defaults; window 1 control leaves `BYVA_TRAIN_CE_NN_FORM` unset
  (OFF at the time), window 2 pins it to `=0` explicitly (identical
  comparison after the D-0032 flip).
- Window 1: p50 598.5 ms/step (control) vs 528.5 ms/step (treatment) =
  **ratio 0.883 (+11.7%, +70.0 ms/step)**, p95 726.7 vs 692.9 ms.
- Window 2: p50 595.8 vs 523.3 ms/step = **ratio 0.878 (+12.2%,
  +72.5 ms/step)**, p95 693.2 vs 603.9 ms. Both windows clear the 10%
  gate with nearly identical ratios.
- Paired parity over all 5 pairs in BOTH windows: max-abs loss diff
  **0.000e+00** and max-abs weight diff **0.000e+00** @ 11,571,712
  params - BIT-IDENTICAL, matching the REA oracle (0.000e0 vs
  `batched_nt`/`batched_wgrad`).
- Execution note (honest, D-0008): an intermediate rerun was DISCARDED -
  it was started after the D-0032 default flip with the control arm
  leaving `BYVA_TRAIN_CE_NN_FORM` unset, so both arms measured the same
  nn-form path (ratio 1.017 = pure noise) and the window carried no
  information about the candidate. The harnesses were hardened to pin
  every differing flag explicitly on both arms, and window 2 above is
  the valid rerun.
- Decision: ADOPTED per the preregistered rule; `BYVA_TRAIN_CE_NN_FORM`
  default flips ON with `=0` escape hatch, recorded as D-0032.

### Combined state and honest standing

- Combined default state (D-0031 + D-0032): TINY full-step p50 528.5
  ms/step vs the 750.7 ms legacy arm measured in the same window
  (**~0.70x, about -30%**). Against the recorded same-window PyTorch
  baseline (282-298 ms/step TINY) the trainer ratio improves from ~0.48x
  to ~0.56x; **K6 (>=2x) remains FAIL** and is recorded honestly
  (D-0008). Host-variance caveat unchanged (+-15-30%); ratios are only
  meaningful same-window.
- Disposisi summary for this branch: TB6 CLOSED at identification (no
  kernel work; headroom 98-108 vs 99 ms measured); packed-panel wgrad
  REJECTED (2-4x worse in the REA micro-bench); CE-NNFORM adopted as the
  default CE path.

## TB7 chain re-attribution and preregistration (2026-12-07)

REA re-attribution of the post-D-0031/D-0032 default state (base
`byva/implementation` @ `6e36db7`, work branch `vibe/tb7-rea-012319`),
executed with the `rea-analysis-optimization` workflow (pinned question,
independent oracle, per-phase measurement, smallest structural
correction). Identification/micro-bench ONLY - no production kernel work,
no parity risk. This section is the preregistration record for the NEXT
session's kernel decisions; it was written BEFORE any kernel work.

### Method and instrument honesty (D-0008)

Instrument: temporary `#[cfg(test)] mod rea_bench2` with an `#[ignore]`
test in `crates/autodiff/src/graph.rs` (REMOVED before committing this
doc, per the repo's instrument convention). Each item = median over 15
(light) / 7 (heavy) reps, two windows per run, two full runs on the same
host (2x verification). Defaults measured: faer GEMM + graph-arena +
LN AVX2 + CE nn-form all ON (the D-0031/D-0032 production state),
`--release --features faer-gemm`, `parallel_threads()=4`.

Three earlier instrument drafts were DISCARDED and are recorded here
honestly: (1) memcpy floor measured its own 2x128 MB allocations
(709-733 ms nonsense); (2) the standalone softmax sweep cloned the
128 MB probs buffer inside the timed region (+~60 ms inflation); (3) the
subtotal aggregation double-counted CE (full path AND components).
The final instrument self-checks: memcpy floor 11.1-16.9 GB/s (plausible
for this host), and the corrected component subtotal closes against the
full step with a residual that is stable across runs (below).

### Attribution table (medians across 2 runs x 2 windows)

TINY protocol shapes (n=1024, d=256, vocab=32768, 4 layers); full-step
reference p50 ~528.5 ms/step from the D-0031/D-0032 windows (same host
class; +-15-30% variance caveat applies to every absolute number below).

| Bucket | Component (medians) | ms/step |
|---|---|---|
| CE forward (production, incl. 128 MB probs alloc) | 108.8-123.7 | ~115 |
| CE backward (production) | 94.8-113.5 | ~105 |
| - CE logits GEMM (nn-form) | 35.8-39.9 | ~38 |
| - CE softmax sweep (parallel, production task) | 43.7-46.2 | ~45 |
| - CE ghidden GEMM (nn) | 28.9-36.1 | ~31 |
| - CE gtable GEMM (nn-form) | 59.9-104.5 (bimodal) | ~70 |
| - CE elementwise scale/shift/scatter | 2.96-3.63 | ~3.2 |
| Per-layer x4: fwd GEMMs (qkv, oproj, ffn up/down, attn) | 24.3-39.3 | ~27 |
| Per-layer x4: bwd GEMMs (dgrad+wgrad) | 72.1-88.6 | ~80 |
| Per-layer x4: LayerNorm fwd+bwd (AVX2, net of build) | 6.8-13.7 | ~10 |
| Per-layer x4: causal_softmax fwd+bwd [8,128,128] | 1.2-3.8 | ~2.5 |
| Per-layer x4: gelu fwd+bwd [1024,1024] (net, noisy) | 0-30.1 | <=7 |
| Embed fwd+bwd (1024 ids) + AdamW @ 11,571,712 params | 7.5-13.4 | ~9 |
| **Subtotal (components)** | 324.5-353.5 | **~344 (~65%)** |
| **Residual (graph glue, arena ops, elementwise, grad bookkeeping)** | 175.0-204.0 | **~185 (~35%)** |
| memcpy 128 MB floor (oracle) | 14.8-22.5 ms | 11.1-16.9 GB/s |

Cross-checks that hold across all four windows: CE components
(~181.9-217.6) vs CE full fwd+bwd (~206.5-237.1) agree within allocation
and cache-interleaving effects; the subtotal-to-full-step residual is
175-204 ms in every window. The residual is a REAL bucket, not noise:
it lives in graph bookkeeping (node ops, arena traffic, slice/reshape
copies, residual adds, grad zero/accumulation) and is the second-largest
target after the CE chain. The gtable nn-form measurement is bimodal
(~60 vs ~104 ms across windows) - recorded honestly; even its favorable
mode leaves it the worst CE GEMM at ~2.3 GB/s effective traffic.

### Go/no-go: fusion softmax->wgrad (REA-2 item #3) = NO-GO (data)

Precedent honored: Path F1 (fused tied-CE backward, column-partitioned
cache-resident kernels) already measured NON-WIN (765.5 vs 798.0 ms,
parity marginal FAIL 1.054e-03, `docs/PATH_F_FUSED_CE_PROPOSAL.md`,
flag `BYVA_TRAIN_FUSED_CE` default OFF). This re-attribution explains
F1's result with data instead of re-running it:

- probs-touched traffic per step: logits write 128 MB + softmax r/w
  256 MB + ghidden read 128 MB + gtable read 128 MB = 640 MB.
- Fusing softmax with the gtable wgrad eliminates at most ONE 128 MB
  probs read: 128 MB / 11.1-16.9 GB/s = 7.6-11.5 ms ideal = **1.4-2.2%
  of the 528.5 ms step - an order of magnitude below the 10% WIN gate
  (52.8 ms)**.
- The softmax sweep already runs at 8.5 GB/s effective (384 MB in ~45 ms)
  against an 11.1-16.9 GB/s memcpy oracle: it is 50-77% of pure-streaming
  efficiency. There is no large hidden bandwidth win to fuse into.

Disposition: fusion softmax->wgrad CLOSED at identification, NO-GO,
consistent with the F1 precedent. Do not spend kernel work on it.

### Go/no-go: TB7 cache-blocked softmax standalone = NO-GO (data)

The design target (pytorch PR #64726-style row-blocked softmax) cannot
create traffic savings by itself: the sweep's own traffic is 384 MB and
its ideal streaming floor at the measured oracle is ~23-35 ms, i.e. the
ceiling for ANY blocking-only improvement is ~10-22 ms = **1.9-4.2% of
the step, below the 10% gate** even before parity risk. The sweep is
already within 1.3-2.0x of pure-streaming bandwidth, and the remaining
gap is exp-throughput, not cache placement. Disposition: TB7 standalone
CLOSED at identification. The softmax stage stays as-is unless it is
bundled into a CE-chain re-architecture (below).

### Preregistration for the next session (recorded BEFORE kernel work)

Ranked by measured potential (same gate as always: >=10% p50 full-step +
parity PASS (loss 5e-3 / weight 1e-3 @ 11,571,712 params), interleaved
5x40 TINY protocol, seed 1, shared release binary, 2 windows, BOTH arms
env-pinned per D-0031 consequence):

1. **P1 - CE-chain bundle** (highest measured leverage; CE chain is
   ~206-237 ms full-path, ~40% of the step):
   a. Persistent/reused probs buffer - the CE forward allocates a fresh
      128 MB probs matrix every step (`vec![0.0f32; n*vocab]` inside
      `ce_forward_blocked`); route it through the existing graph-arena
      mechanism (flag `BYVA_TRAIN_CE_PROBS_ARENA`, opt-in, escape hatch
      `=0`). Target: eliminate the alloc/zero + page-fault component
      visible as the fwd-full minus (logits+softmax) gap.
   b. gtable kernel investigation - the nn-form gtable GEMM runs at
      ~2.3 GB/s effective (worst CE GEMM, ~60-104 ms bimodal); layout /
      packing study against `ce_gtable_nn_form` (faer tier only, no new
      dependency, D-0022 intact). Must beat ~70 ms by enough to matter
      inside the bundle gate.
   c. Softmax: intentionally untouched (measured near streaming floor;
      see TB7 NO-GO above).
2. **P2 - residual/graph-glue bundle** (~175-204 ms, ~35%): REA pass on
   the trainer loop allocation/bookkeeping profile first, then the TB4
   sub-items (copy params->leaf, graph drop pooling) and grad
   zero/accumulation pooling under a single combined gate.
3. Unchanged backlog: P3 (CE fusion/CCE) and P4 (head-to-head PyTorch on
   the new default state + non-TINY evidence) remain as recorded.

Non-win dispositions in this section are recorded per D-0008; a measured
decision to leave an implementation alone is a valid REA outcome.

## P1 CE-chain bundle execution - preregistration (2026-12-07, recorded BEFORE implementation and A/B)

Continues the TB7 re-attribution preregistration. Identification evidence
gathered first (allowed), implementation and the A/B follow this record.

### Identification evidence

1. **Probs allocation** - the blocked CE forward allocates a fresh
   `vec![0.0f32; n*vocab]` (128 MB at the TINY shape) in BOTH tiers of
   `ce_forward_blocked` every step; the buffer lives in the op node
   (`CachedProbs::F32(Arc<Vec<f32>>)`) and is freed when the step's graph
   drops. The rea2b attribution showed CE-forward-full minus
   (logits GEMM + softmax sweep) leaves a ~25-35 ms allocation/zeroing
   component.
2. **gtable orientation study** (temporary `#[ignore]` instrument in
   gemm.rs, 2 full runs, all variants bit-identical to the production
   nn-form at the production shape `m=1024, n=32768, k=256`):

   | Variant | Run 1 | Run 2 |
   |---|---|---|
   | v0 current nn-form (col-major dst view) | 53.46 ms | 90.01 ms |
   | v1 legacy wgrad form | 62.54 ms | 113.09 ms |
   | v2 row-major-dst nn + transpose | **50.02 ms** | **61.54 ms** |
   | v3 n-blocked (4096 cols) nn-form | (panic in draft, fixed) | 64.61 ms |

   v0's 53->90 ms spread across runs explains the bimodality recorded in
   the TB7 attribution table. v2 is the only variant consistently faster
   than v0 in both runs and it is bit-identical to v0 (faer's
   output-partitioned contraction order does not change with the dst
   orientation at this shape). Headroom estimate: ~10-40 ms (2-8% of the
   step) - below the 10% gate alone, viable only inside this bundle.

### Proposed changes (both opt-in, default OFF, env-enabled)

1. `BYVA_TRAIN_CE_PROBS_ARENA=1` - the blocked CE forward takes its
   probs buffer from a bounded global pool (exact-length take, cap 2
   buffers of >= 16 M cells, Drop-recycle when the graph's probability
   cache is released) instead of allocating 128 MB per step. The pool is
   only populated when the flag is on; with the flag off the behavior is
   byte-for-byte the current allocation path.
2. `BYVA_TRAIN_GTABLE_ROW_MAJOR=1` - `ce_gtable_nn_form` (faer tier)
   computes the nn product into a plain row-major `[k, n]` scratch and
   transposes into the production row-major `gtable` (the v2 variant,
   bit-identical oracle). Legacy `batched_wgrad` path unchanged.

### A/B plan

`training/bench_ce_bundle_ab.py` (adapted from `bench_ce_nnform_ab.py`):
interleaved 5 pairs x 40 steps, TINY protocol, seed 1, shared release
binary, 2 independent windows. Control arm pins
`BYVA_TRAIN_CE_PROBS_ARENA=0 BYVA_TRAIN_GTABLE_ROW_MAJOR=0`; treatment
arm pins both `=1`; BOTH arms pin
`BYVA_TRAIN_GEMM_BACKEND=faer BYVA_TRAIN_GRAPH_ARENA=1
BYVA_TRAIN_LN_AVX2=1 BYVA_TRAIN_CE_NN_FORM=1` (D-0031 consequence:
every differing and every default flag pinned explicitly on both arms).
Gate: >= 10% p50 full-step improvement + parity PASS (loss 5e-3 /
weight 1e-3 @ 11,571,712 params; both mechanisms are expected to be
bit-identical, so parity should read 0.000e+00).

### Disposition rules (fixed before the measurement)

- WIN (>= 10% p50, both windows, parity PASS): adopt both flags as
  opt-ins and preregister/default-flip via a new D-00xx entry.
- PARTIAL (5-10%): record honestly, keep both flags default OFF, close
  the bundle at identification.
- FAIL (< 5% or parity FAIL): record honestly per D-0008, revert nothing
  (flags default OFF), close.

### P1 CE-chain bundle - result and disposition (2026-12-07, FAIL recorded per D-0008)

Both mechanisms were implemented exactly as preregistered above (opt-in,
default OFF, env-enabled: `BYVA_TRAIN_CE_PROBS_ARENA`,
`BYVA_TRAIN_GTABLE_ROW_MAJOR`), covered by new unit tests (pool
take/recycle/cap, garbage-buffer bit-identity, flag on/off bit-identity
across forced thread widths {1,2,3,5,8,16}), and measured with the
preregistered interleaved A/B (`training/bench_ce_bundle_ab.py`: 5 pairs
x 40 steps, TINY, seed 1, shared release binary, every differing AND
default flag pinned on both arms, two independent windows; committed
result JSONs under `training/research/p1_ce_bundle/`):

| Window | control p50 | treatment p50 | ratio | parity (loss / weight) |
|---|---|---|---|---|
| 1 | 544.1 ms/step | 518.7 ms/step | 0.953 (-4.7%) | 0.000e+00 / 0.000e+00 |
| 2 | 530.8 ms/step | 516.2 ms/step | 0.972 (-2.8%) | 0.000e+00 / 0.000e+00 |

Parity is BIT-IDENTICAL in both windows across all 5 pairs and all
11,571,712 parameters - both mechanisms are correctness-neutral exactly
as the oracles predicted. The performance effect is real but small and
below the preregistered gate in BOTH windows (4.7% / 2.8%, threshold
10%, PARTIAL band 5-10% also missed).

**Disposition: FAIL** (per the fixed rules above) - recorded honestly
per D-0008. Both flags remain opt-in (default OFF); no default flip and
no D-00xx adoption entry. Nothing is reverted: the implementations are
correct (bit-identical) and stay reachable for future re-evaluation -
e.g. if the P2 residual/graph-glue bundle changes the allocation
profile, or the allocation cost of the 128 MB per-step buffer changes
under a different host.

Observations for future candidates (no action taken):

- The probs-arena effect is bounded by the allocator's own reuse: the
  system allocator already caches the freed 128 MB block, so the pool
  removes allocator bookkeeping, not the page-touch cost.
- The gtable row-major variant was consistently faster than v0 in the
  micro-study (50-62 ms vs 53-90 ms bimodal), but the v0 bimodality
  largely vanished inside the full-step A/B (the step's other ~490 ms
  dilutes it), leaving ~2-5 ms - consistent with the study's own
  2-8% headroom estimate.

## P2 residual/graph-glue bundle - identification and preregistration (2026-12-07, recorded BEFORE implementation and A/B)

Continues the TB7 P2 preregistration line. REA level-1 (trainer-loop
phases) and level-2 (per-op-kind, both forward and backward) instruments
were built first (temporary, env-gated `BYVA_TRAIN_REA3=1|2`, REMOVED
before commit); implementation and the A/B follow this record.

### Identification evidence (level-1: trainer-loop phases)

Two runs x 40 steps, TINY protocol, seed 1, all defaults ON (faer GEMM +
graph-arena + LN AVX2 + CE nn-form), shared release binary:

| Phase | Run 1 (wall 584.4) | Run 2 (wall 546.6 / 576.9) |
|---|---|---|
| batch | ~0.0 | ~0.0 |
| leaves+arena (copy params->leaf) | 8.6 | 8.2 |
| forward | 268.3 | 250.5 |
| value | 0.0 | 0.0 |
| backward | 269.1 | 254.9 |
| gradout (copy grads out) | 8.1 | 7.2-7.6 |
| drop-graph | 16.6 | 12.8-13.7 |
| optim | 13.7 | 13.0-13.8 |

Conclusion: trainer-loop glue is ~45-50 ms/step (~8-9%), NOT the
~175-204 ms the TB7 residual bucket suggested. The residual lives INSIDE
forward/backward, so a level-2 per-op-kind instrument was built.

### Identification evidence (level-2: per-op-kind, 2 windows, ms/step)

| Kind | fwd w1 (wall 546.6) | fwd w2 (wall 576.9) | bwd w1 | bwd w2 |
|---|---|---|---|---|
| CrossEntropyTied | 124.1 | 126.7 | 107.5 | 115.4 |
| BatchedMatMulNT | 35.0 | 36.5 | 79.0 | 84.1 |
| **Reshape (64 calls/st)** | **44.6** | **53.6** | 0.02 | 0.01 |
| CausalSoftMax | 11.5 | 12.0 | 13.5 | 13.2 |
| SliceCols (12/st) | 6.1 | 6.3 | 10.9 | 10.7 |
| Embed | 6.7 | 6.0 | 10.2 | 11.4 |
| Add (8/st) | 5.3 | 6.4 | 2.3 | 2.1 |
| LayerNorm | 4.3 | 4.5 | 0.0 | 0.0 |
| HeadsToRows (12/st) | 4.2 | 4.3 | 2.4 | 2.4 |
| Gelu | 3.9 | 3.9 | 7.2 | 6.9 |
| BatchedMatMulNN | 2.6 | 2.4 | 6.9 | 6.9 |
| RowsToHeads (4/st) | 1.4 | 1.4 | 0.8 | 0.8 |
| propagate-TOTAL (175 nodes/st) | - | - | 241.9 | 255.4 |

Findings (each verified in both windows):

1. **propagate bookkeeping ~= 0**: propagate-TOTAL (241.9/255.4) equals
   the per-kind backward sum within noise. The TB4/TB7 hypothesis that
   per-node bookkeeping (op clone, grad take, inputs clone, accumulator
   merge) is a material cost is CLEARED - the cost is inside the op
   kernels themselves.
2. **Reshape is a double copy** (the single largest glue item):
   `Graph::reshape_inner` calls `Tensor::reshape` (which CLONES the full
   buffer) and then `value.data().to_vec()` (a SECOND full-buffer copy)
   before `push_output`. 64 reshape calls/step (16 per layer: 3 per
   linear x 4 linears + 3 attention head-reshapes + 1 context reshape)
   cost 44.6-53.6 ms/step (~8-10% of the step) for what is a pure
   row-major metadata reinterpretation.
3. CE chain (231.7/242.1 fwd+bwd) and BatchedMatMulNT bwd (79.0/84.1)
   are compute-bound and already carry the adopted TB6/D-0032
   optimizations; the P1 arena/gtable mechanisms measured FAIL.
4. SliceCols/Embed/HeadsToRows/RowsToHeads copies are each within
   ~2x of their streaming floor (verified against the TB7 memcpy oracle
   of 11.1-16.9 GB/s); no single one exceeds ~1% of the step of
   headroom.

### Headroom analysis (honest, against the 10% WIN gate)

- Reshape single-copy fix (remove the redundant `to_vec`, keep
  `Tensor::reshape`'s single clone): halves the measured cost ->
  ~22-27 ms (~4-5% of the step).
- Full reshape elimination via a dedicated 2D `matmul` op (removes the
  48 linear-helper reshape nodes/step): ~35-42 ms (~7%). Rejected as the
  primary mechanism: changes graph topology and optimizer leaf
  accounting for a ceiling still below the 10% gate.
- Add/mul clone fusion, fused slice+head-reshape, drop-graph pooling:
  each 1-3 ms; deep arena-owned node storage (touches every op and the
  optimizer): ceiling ~7.5% at high risk.

Best-case bundle ceiling ~48-50 ms (~8.8-9.4%) - BELOW the 10% WIN gate
in every decomposition. Consistent with the P1 lesson: sub-10% effects
are not resolvable against this host's +/-15-30% run-to-run variance.

### Preregistered scope

1. IMPLEMENT (single mechanism, opt-in, default OFF):
   `BYVA_TRAIN_RESHAPE_SINGLE_COPY=1` - `reshape_inner` moves the buffer
   out of the `Tensor::reshape` result (`into_inner`) instead of copying
   it a second time. Trivially bit-identical (same bytes, one memcpy
   instead of two). Legacy double-copy path stays reachable with the
   flag off (default).
2. NO-GO (recorded, no implementation): 2D-matmul reshape elimination,
   add/mul clone fusion, fused slice+head-reshape, drop-graph pooling,
   arena-owned node storage - individually and bundled below the gate
   at this host's variance.
3. The A/B still RUNS (2 windows) to convert the analytic estimate into
   a measured number, per the 2x verification standard.

### A/B plan

`training/bench_p2_glue_ab.py` (adapted from `bench_ce_bundle_ab.py`):
interleaved 5 pairs x 40 steps, TINY protocol, seed 1, shared release
binary, 2 independent windows. Control arm pins
`BYVA_TRAIN_RESHAPE_SINGLE_COPY=0`; treatment arm pins `=1`; BOTH arms
pin `BYVA_TRAIN_GEMM_BACKEND=faer BYVA_TRAIN_GRAPH_ARENA=1
BYVA_TRAIN_LN_AVX2=1 BYVA_TRAIN_CE_NN_FORM=1` (D-0031 consequence: every
default flag pinned explicitly on both arms). Parity: bit-identical
expected (0.000e+00 loss / weight) since the mechanism is a pure memcpy
removal.

### Disposition rules (fixed before the measurement)

- WIN (>= 10% p50, both windows, parity PASS): default-flip via a new
  D-00xx entry (unexpected; the identification data predicts 4-5%).
- PARTIAL (5-10%): record honestly, flag stays opt-in default OFF,
  close the bundle at identification.
- FAIL (< 5%): record honestly per D-0008, flag stays opt-in default
  OFF, close. In both non-WIN cases the simplification remains a
  strictly-redundant-copy removal with a measured number attached;
  adoption as a plain cleanup (no perf claim) is recorded as a
  follow-up option for the maintainer.

### P2 graph-glue bundle - result and disposition (2026-12-07, recorded per D-0008)

Implemented exactly as preregistered: `BYVA_TRAIN_RESHAPE_SINGLE_COPY`
(opt-in, default OFF, env-enabled) in `Graph::reshape_inner` - the
`Tensor::reshape` result's buffer is moved into the new node instead of
being copied a second time. Covered by new unit tests
(`reshape_single_copy_tests`): flag on/off bit-identity of loss and both
leaf gradients across forced thread widths {1, 2, 3, 5, 8, 16} in a
`linear`-like graph (reshape -> batched matmul -> reshape -> sum ->
backward), plus data/shape preservation under both flag states. Both
tests pass in the default build AND with the `faer-gemm` feature.

A/B (`training/bench_p2_glue_ab.py`, interleaved 5 pairs x 40 steps,
TINY protocol, seed 1, shared release binary, both arms pin
`GEMM_BACKEND=faer GRAPH_ARENA=1 LN_AVX2=1 CE_NN_FORM=1` explicitly,
2 independent windows):

| Window | control p50 | treatment p50 | ratio | parity (loss/weight) |
|---|---|---|---|---|
| 1 | 547.3 ms/step | 494.5 ms/step | 0.903 (-9.7%) | BIT-IDENTICAL 0.000e+00 / 0.000e+00 |
| 2 | 530.3 ms/step | 506.7 ms/step | 0.955 (-4.5%) | BIT-IDENTICAL 0.000e+00 / 0.000e+00 |

Parity is bit-identical in both windows (11,571,712 params compared per
paired run; final losses equal to the last bit), confirming the
mechanism is correctness-neutral by construction.

**Disposition: FAIL/mixed** (per the fixed rules above) - window 1 lands
in the PARTIAL band (0.903, just above the 0.90 WIN threshold), window 2
is NON-WIN (0.955). The 10% WIN gate requires >= 10% in BOTH windows.
Recorded honestly per D-0008: the flag remains opt-in (default OFF), no
default flip and no D-00xx adoption entry. Nothing is reverted.

Observations (no action taken):

- The measured effect (4.5-9.7%) is LARGER than the pre-registered
  analytic estimate (~4-5%): removing the second copy also removes its
  allocator traffic and the extra page-touch of a fresh ~1-4 MB buffer,
  not just the memcpy. But the effect is not stable across windows on
  this host (+/-15-30% variance), so it cannot clear a 10% both-windows
  gate - the same resolution limit that disposed P1.
- The preregistered follow-up option stands: the single-copy path is a
  strictly-redundant-copy removal with bit-identical output; adopting it
  as a plain cleanup (no perf claim) remains available to the
  maintainer. The legacy double-copy path stays the default until such
  a decision.
- The NO-GO items from the preregistration are unchanged: 2D-matmul
  reshape elimination, add/mul clone fusion, fused slice+head-reshape,
  drop-graph pooling, arena-owned node storage - all below the gate at
  this host's variance, individually and bundled.

## P4 head-to-head PyTorch re-run + non-TINY evidence - preregistration (2026-12-07, recorded BEFORE the runs)

Scope: external-validity measurement only. NO trainer or runtime code
changes; this PR adds one bench harness and docs. Motivation: the
recorded K6 disposition compares Rust TINY vs PyTorch TINY (0.56x,
~528.5 vs ~282-298 ms/step) on one shape and one session family, which
is too narrow for external claims. P4 measures (a) a fresh PyTorch
baseline against the CURRENT default state (D-0031/D-0032 defaults,
P1/P2 flags off) and (b) a second shape, SMALL (D-0013), so the ratio
is not a TINY artifact.

Protocol (fixed before any run):

- Shapes: TINY (d=256, 4 layers, 8 heads, ffn 1024) and SMALL (d=512,
  8 layers, 8 heads, ffn 2048), both at seq-len 128 and token-budget
  1024 (identical workload per step; only model size changes).
- Corpus: the same deterministic synthetic bilingual corpus for both
  shapes (600 docs, real `build_shards.py` pipeline, docs-per-shard
  100), built once per workdir and reused.
- Rust arm: `byva-cli train` (single release binary built with the
  `faer-gemm` feature), AdamW, seed 1, lr 1e-3, weight-decay 0.01,
  `--save-init` for the shared init checkpoint. Flags pinned
  explicitly: `GEMM_BACKEND=faer GRAPH_ARENA=1 LN_AVX2=1 CE_NN_FORM=1`
  (the D-0031/D-0032 default state) and the experiment flags explicit
  off: `RESHAPE_SINGLE_COPY=0 CE_PROBS_ARENA=0 GTABLE_ROW_MAJOR=0
  SOFTMAX_ILP4=0 FUSED_CE=0 BF16_PROBS=0`. SIMD/FMA/AVX512/THREADS stay
  unset (runtime auto-detect; identical for the single Rust arm and
  recorded).
- PyTorch arm: `training/train.py` math (`DecoderOnlyTransformer` +
  AdamW), loaded from the SAME init checkpoint the Rust run used, fed
  the SAME deterministic cycling batches (parity_rust_ne2410.py
  batching), per-step wall time = forward + backward + optimizer.step
  (batch prep excluded, first 2 steps dropped as warmup), torch
  defaults (threads not pinned; version recorded).
- Windows: 2 independent windows per shape; each window = 5 interleaved
  pairs, pair = (PyTorch 40 steps, Rust 40 steps), pairs alternate
  P,R,P,R... to spread machine-noise drift.
- Metric: per-pair ratio = p50(Rust step times)/p50(PyTorch step
  times); window statistic = median of the 5 pair ratios; the aggregate
  window p50s are reported alongside. Parity per pair: max abs per-step
  loss diff <= 5e-3 AND final weight max abs diff <= 1e-3 (same init,
  same batches, same AdamW, fp32 both sides; the same gates as
  parity_rust_ne2410.py).
- Disposition (fixed before the runs): the K6 bar is >= 2x PyTorch
  throughput. PASS only if the window median ratio <= 0.50 in BOTH
  windows for BOTH shapes. Otherwise FAIL, recorded honestly with the
  per-shape numbers; this measurement then supersedes the 0.56x
  single-shape figure as the external-validity record and informs
  whether further compute-front work (P3) is justified. Parity FAIL
  stops the measurement (no ratios reported) until explained.
- Honesty: torch version, CPU model, core count, and both arm
  configurations are recorded in the result JSON; nothing else runs on
  the box during the windows; results are committed as-is, including
  non-winning windows.

Usage: `python3 training/bench_p4_headtohead_ab.py --shape tiny --window 1`

### P4 amendment 1 (2026-12-07, recorded BEFORE the SMALL re-measurement)

- Event: the preregistered SMALL run aborted on window 1, pair 1, parity
  FAIL: max abs loss diff 3.412e-02 > 5e-3 at the 40-step horizon. Per
  the preregistered rule the measurement stopped and no ratios were
  reported for SMALL.
- Diagnosis (evidence: `training/research/p4_headtohead/small_parity_divergence_diagnostic.md`):
  per-step loss diff stays <= 4.8e-05 through step 25, then grows
  exponentially from step 26 (1.6e-04) to 3.4e-02 at step 38; final
  weight diff 1.174e-02. This is fp32 trajectory decoherence (chaotic
  amplification of rounding differences), not a semantic mismatch: the
  6-step weight diff is 1.023e-04 and TINY stays at 6.59e-05 over 40
  steps with the identical code path.
- Amendment: the SMALL measurement horizon is reduced from 40 to 20
  steps per pair, where the measured parity margin is >= 100x below the
  loss gate (max diff 2.973e-05 through step 20). Everything else is
  unchanged (5 pairs, 2 windows, gates 5e-3/1e-3, same flags, same
  corpus). TINY keeps the preregistered 40-step horizon. The SMALL
  ratios are therefore measured at a 20-step horizon and are labeled as
  such wherever they are quoted.
- The aborted 40-step SMALL timing is NOT used for the K6 disposition.

### P4 results and K6 disposition (2026-12-07)

All four windows completed with parity PASS (gates 5e-3 loss / 1e-3
weight). Machine: Intel Xeon 6985P-C, 5 cores, torch 2.15.0+cpu with 5
threads, Rust release build of commit `20f8a52` with the `faer-gemm`
feature, D-0031/D-0032 default state pinned explicitly. Result JSONs:
`training/research/p4_headtohead/work_{shape}_w{window}/p4_{shape}_w{window}.json`.

| shape | window | steps/pair | Rust p50 (pair medians) | PyTorch p50 median | window median ratio | parity (loss / weight) |
|---|---|---|---|---|---|---|
| TINY | 1 | 40 | 567.3 / 541.5 / 573.4 / 524.0 / 569.5 ms | 289.9 ms | **1.891** | 6.59e-05 / 1.73e-04 PASS |
| TINY | 2 | 40 | 555.7 / 537.4 / 577.1 / 553.2 / 537.2 ms | 300.0 ms | **1.871** | 6.59e-05 / 1.73e-04 PASS |
| SMALL | 1 | 20 | 1841.0 / 1805.0 / 1799.0 / 1796.0 / 1866.0 ms | 765.8 ms | **2.353** | 4.80e-05 / 1.02e-04 PASS |
| SMALL | 2 | 20 | 1812.0 / 1854.0 / 1805.0 / 1816.0 / 1785.0 ms | 759.1 ms | **2.383** | 4.80e-05 / 1.02e-04 PASS |

- K6 disposition (preregistered rule): **FAIL**, unanimously and
  consistently across both shapes and all 4 windows. The Rust trainer is
  1.87x to 1.89x SLOWER than PyTorch on TINY and 2.35x to 2.38x slower
  on SMALL at the D-0031/D-0032 default state. The >= 2x throughput bar
  is not approached; the direction is the opposite.
- The earlier "~0.56x of PyTorch" single-shape figure is superseded by
  this record. Scaling to SMALL makes the gap WIDER (ratio grows from
  ~1.88 to ~2.37), which rejects the hypothesis that TINY undercredits
  the Rust trainer.
- SMALL horizon note: SMALL was measured at 20 steps per pair per
  amendment 1 above (fp32 trajectory decoherence from step 26 at the
  40-step horizon); parity inside the measured horizon passed with
  >= 100x margin on both windows.
- Honest caveats: PyTorch on this host dispatches to its tuned CPU GEMM
  (5 threads), while the Rust trainer runs its own faer-based GEMM at
  the same thread budget; no claim is made here about which specific
  kernel dominates the gap. This measurement records the head-to-head
  fact at equal protocol, not a kernel-level attribution.

## P5 hybrid optimizer mode A/B - EXPERIMENTAL preregistration (2026-12-07, recorded BEFORE the runs)

Status: EXPERIMENT ONLY, by owner instruction. NOT an adoption, NOT a
replacement for D-0022, NO decision record, and the default optimizer
stays torch AdamW. The purpose is to validate, under the same conditions
as P4, the earlier hybrid research result (training/research/hybrid_adamw,
2026-12-04: hybrid beat plain PyTorch +10.5%/+15.0% at a 4-CPU cgroup) so
the owner can decide later whether to use it for real training runs.

Implementation under test (opt-in only):

- `training/train.py --optimizer adamw-rust`: torch keeps GEMMs, autograd,
  and cross-entropy; a standalone Rust cdylib
  (`training/rust_ops/adamw_rust.rs`, built on demand) performs the AdamW
  update in place on CPU tensor memory via ctypes (zero copy). Update math
  matches torch.optim.AdamW. CPU fp32 only; fp16/cuda rejected.
- Default `--optimizer adamw` (torch AdamW) is unchanged in behavior.
- Checkpoint format unchanged (v2); the Rust optimizer stores/loads a
  torch AdamW-compatible state_dict, so save/resume keeps working.

Protocol (same measurement discipline as P4):

- Arms: `pytorch` (torch.optim.AdamW) vs `hybrid` (RustAdamW), same
  `DecoderOnlyTransformer`, identical init (single seeded state_dict copied
  into each arm), identical deterministic cycling batches (1024 token
  budget, seq 128, batch 8), fp32 both arms, torch 2.15.0+cpu 5 threads.
- Shapes: TINY (d256/4L/8H/ffn1024) at 40 steps/pair; SMALL (d512/8L/8H/
  ffn2048) at 20 steps/pair (cross-implementation fp32 horizon limit,
  same rationale as P4 amendment 1).
- 5 interleaved pairs x 2 windows per shape; per-step wall = zero_grad +
  forward + backward + optimizer.step (batch prep excluded, first 2 steps
  dropped as warmup), the P4 metric.
- Parity per pair: max abs per-step loss diff <= 5e-3 AND final max abs
  weight diff <= 4e-3. The 4e-3 weight gate is justified by the recorded
  hybrid parity plateau (3.64e-03 abs at 300 steps, saturated; horizons
  here are 20-40 steps). Parity FAIL aborts the measurement.
- Metric: per-pair ratio p50(hybrid)/p50(torch); window statistic = median
  of the 5 pair ratios.
- Harness: `training/bench_hybrid_ab.py`; result JSONs under
  `training/research/hybrid_mode/work_*/`.

Disposition rule (fixed before the runs): the experiment is reported
as-is. If the window median ratio < 1.0 in BOTH windows for a shape, the
record says the mode is faster than pure PyTorch under these conditions;
otherwise the record says it is not. No adoption, no default change, and
no K6/D-0022 implication is derived from this experiment either way.

### P5 amendment 1 (2026-12-07, recorded BEFORE the amended runs): TINY horizon 40 to 20 steps

The first preregistered run (tiny, window 1) aborted on the parity rule as
written: max abs per-step loss diff 2.437e-01 > 5e-03. Diagnostics (same
protocol, step-by-step) show this is fp32 trajectory decoherence, not an
implementation bug: loss diff stays 1.8e-03 at step 20, 7.5e-03 by step
29, and 2.44e-01 by step 39, while the weight diff crosses the 4e-03
gate at step 22 (4.07e-03) and reaches 1.30e-02 by step 40. The run is
in a steep chaotic descent (loss 10.47 to 3.24 in 40 steps), so tiny
f32 rounding differences between torch AdamW and the Rust kernel amplify
exponentially. This is the same phenomenon that forced P4 amendment 1
(fp32 trajectory decoherence on SMALL at step 26+), and the same remedy
applies: shorten the horizon to stay inside the coherent regime.

Amendment: TINY horizon 40 to 20 steps per pair. SMALL stays at 20 steps.
Gates unchanged (loss 5e-03, weight 4e-03). At 20 steps the measured TINY
margins are loss 1.83e-03 and weight 3.24e-03 (within gate, weight margin
small and recorded honestly). Harness updated
(training/bench_hybrid_ab.py STEPS_PER_SHAPE). The aborted 40-step window
is kept as evidence in the log; nothing from it is used as a timing
result.

### P5 results (2026-12-07, EXPERIMENT ONLY, after amendment 1)

All 4 windows completed after amendment 1; every pair passed both parity
gates. Result JSONs: training/research/hybrid_mode/work_*/hybrid_*.json.
Per-step wall (zero_grad + forward + backward + optimizer.step, first 2
of 20 steps dropped), 5 interleaved pairs per window, median of pair
ratios p50(hybrid)/p50(torch):

- TINY (d256/4L/8H/ffn1024), 20 steps/pair: window 1 median ratio 0.927,
  window 2 median ratio 0.863. Pair-level parity maxima across windows:
  loss diff 3.97e-03 (gate 5e-03), weight diff 2.85e-03 (gate 4e-03).
- SMALL (d512/8L/8H/ffn2048), 20 steps/pair: window 1 median ratio 0.901,
  window 2 median ratio 0.924. Pair-level parity maxima across windows:
  loss diff 1.91e-05, weight diff 7.17e-05 (both far inside gates).

Environment: torch 2.15.0+cpu, 5 torch threads, 5-core cgroup, fp32,
identical init and deterministic cycling batches in both arms
(token budget 1024, seq 128, batch 8, lr 1e-3, wd 0.01, betas 0.9/0.999).

Disposition (per the rule fixed before the runs): the window median
ratio is < 1.0 in BOTH windows for BOTH shapes, so the record says the
opt-in hybrid mode (Rust AdamW update on CPU tensor memory, torch GEMMs
and autograd) is faster than pure PyTorch under these conditions, by
roughly 8 to 14 percent at the window median. Honest caveats: 20-step
horizon after the decoherence abort, TINY weight-diff margin is 71
percent of the gate, pair-level ratios on TINY range 0.828 to 1.048
(one pair above 1.0), and the absolute step times here are faster than
the P4 pure-Rust trainer baseline (TINY ~255 to 291 ms vs 567 ms; SMALL
~649 to 726 ms vs 1.8 s) while matching the P4 PyTorch arm scale
(~290 ms TINY, ~760 ms SMALL).

Status and limits (unchanged from the preregistration): this is an
EXPERIMENT ONLY result by owner instruction. No adoption, no default
change, no decision record, no K6/D-0022 implication. The default
optimizer remains torch AdamW; the hybrid path exists only as
--optimizer adamw-rust (CPU fp32 only).

## P6 batched Rust AdamW update - EXPERIMENTAL preregistration (2026-12-07, recorded BEFORE the runs)

Status: EXPERIMENT ONLY, by owner instruction, same frame as P5. NOT an
adoption, NO decision record, and both existing defaults are unchanged:
`--optimizer adamw` (torch AdamW) stays the default and the P5 opt-in
`--optimizer adamw-rust` path stays exactly as merged.

Motivation (measured diagnostics, BEFORE this preregistration, /tmp
scratch, not part of the formal experiment): the P5 wrapper issues one
cdlib call per tensor (58 calls on the TINY config). At the TINY config
(58 tensors, 11,545,856 elements total) the 58-call sequence costs
median 10.71 ms (p10 9.62, p90 11.86, 100 iterations) while a single
batched call doing the identical per-element math over the same 58
tensors costs median 2.61 ms (p10 2.53, p90 2.77) and was verified
bit-identical (param/exp_avg/exp_avg_sq diff exactly 0.0). The per-call
spawn tax dominates; batching removes it. Honest expectation recorded
before the runs: kernel-level component gain ~4x on the update path,
end-to-end step gain roughly 2 to 3 percent at TINY hybrid step times
(~250 to 291 ms) and roughly 1 percent at SMALL (~649 to 726 ms); this
is a cleanup-class improvement, not a jump.

Implementation under test (opt-in only, additive):

- New kernel entry `adamw_f32_batch` in `training/rust_ops/adamw_rust.rs`:
  one call receives pointer arrays (p, g, m, v) plus a sizes array and
  walks a virtual flat index across all tensors (prefix-sum jump into the
  tensor containing each global range). Per-element math is unchanged
  from `adamw_f32`, so results are required to be bit-identical.
- Wrapper: `RustAdamW(..., batched=True)` in `training/rust_adamw.py`;
  one ctypes call per optimizer step instead of one per tensor. Tensors
  with grad None are skipped, matching the per-tensor path.
- CLI: third opt-in choice `--optimizer adamw-rust-batch` in
  `training/train.py`; CPU fp32 only, fp16/cuda rejected, same as P5.
- Checkpoint format unchanged (v2); state_dict/load_state_dict semantics
  unchanged.
- The per-tensor entry `adamw_f32` and the P5 mode are untouched.

Protocol (same measurement discipline as P5):

- Arms: `hybrid` (P5 RustAdamW per-tensor, baseline) vs `hybrid-batch`
  (batched RustAdamW), same `DecoderOnlyTransformer`, identical init
  (single seeded state_dict copied into each arm), identical
  deterministic cycling batches (1024 token budget, seq 128, batch 8),
  fp32 both arms, torch 2.15.0+cpu, 5 threads, 5-core cgroup.
- Shapes: TINY (d256/4L/8H/ffn1024) and SMALL (d512/8L/8H/ffn2048), 20
  steps/pair (horizon carried over from P5 amendment 1; both arms share
  the same Rust math, so fp32 trajectory decoherence is not expected here).
- 5 interleaved pairs x 2 windows per shape; per-step wall = zero_grad +
  forward + backward + optimizer.step (batch prep excluded, first 2 steps
  dropped as warmup), the P4/P5 metric.
- Parity, two levels: (a) kernel level, a unit test requires exact
  bit equality (torch.equal on param, exp_avg, exp_avg_sq) between the
  per-tensor and batched entries on random tensors; (b) pair level, max
  abs per-step loss diff <= 5e-3 AND final max abs weight diff <= 4e-3
  (P5 gates, kept as a safety net; much tighter diffs are expected since
  both arms run the same math). Parity FAIL aborts the measurement.
- Metric: per-pair ratio p50(hybrid-batch)/p50(hybrid); window statistic
  = median of the 5 pair ratios.
- Harness: `training/bench_hybrid_batch_ab.py`; result JSONs under
  `training/research/hybrid_batch/work_*/`.

Disposition rule (fixed before the runs): the experiment is reported
as-is. If the window median ratio < 1.0 in BOTH windows for a shape, the
record says the batched update path is faster than the P5 hybrid mode
under these conditions; otherwise the record says it is not. No
adoption, no default change, no K6/D-0022 implication, and no P5 result
is revised by this experiment either way.

### P6 results (2026-12-07, EXPERIMENT ONLY)

All 4 windows completed; every pair passed both parity gates, and at a
strength not seen in P5: max abs per-step loss diff and final max abs
weight diff are exactly 0.0 in ALL 20 pairs (both arms share the same
Rust math, so the trajectories are bit-identical end-to-end, not just
gate-close). Result JSONs:
training/research/hybrid_batch/work_*/hybrid_batch_*.json; console log:
training/research/hybrid_batch/run_console_4windows.log.

Per-step wall (zero_grad + forward + backward + optimizer.step, first 2
of 20 steps dropped), 5 interleaved pairs per window, median of pair
ratios p50(hybrid-batch)/p50(hybrid):

- TINY (d256/4L/8H/ffn1024), 20 steps/pair: window 1 median ratio 1.003
  (batched NOT faster), window 2 median ratio 0.974. Pair-level ratios
  range 0.902 to 1.056.
- SMALL (d512/8L/8H/ffn2048), 20 steps/pair: window 1 median ratio 0.983,
  window 2 median ratio 0.965. Pair-level ratios range 0.911 to 1.040.

Disposition (per the rule fixed before the runs): for TINY the window
median ratio is NOT < 1.0 in both windows (window 1 is 1.003), so the
record says the batched path is not faster than the P5 per-tensor mode
at TINY under these conditions. For SMALL the window median ratio is <
1.0 in BOTH windows (0.983, 0.965), so the record says the batched path
is faster than the P5 per-tensor mode at SMALL, by roughly 2 to 4
percent at the window median.

Honest reconciliation with the kernel-level diagnostic (10.71 ms per-
tensor vs 2.61 ms batched at the TINY config): the ~8 ms component-level
saving did NOT translate end-to-end at TINY. In the real training loop
the optimizer step is only one part of the per-step wall, the Python
side of the batched path must build four pointer arrays per step, and
per-call ctypes overhead at this scale is small relative to forward and
backward noise; the measured TINY medians sit inside that noise band
(pair ratios spread 0.90 to 1.06 on windows of 5 pairs). At SMALL the
same fixed saving is a larger relative share and the effect is visible
but modest. The diagnostic remains valid for what it measured (the
kernel call sequence in isolation); the end-to-end outcome is what this
preregistered experiment measured, and it is mixed.

Status and limits (unchanged from the preregistration): EXPERIMENT ONLY
by owner instruction. No adoption, no default change, no decision
record, no K6/D-0022 implication, and the P5 results are unchanged. The
default optimizer remains torch AdamW; opt-in paths are --optimizer
adamw-rust (P5, per-tensor) and --optimizer adamw-rust-batch (P6,
batched), both CPU fp32 only. Practical note recorded as-is: for the
planned CPU training runs the P5 per-tensor mode remains the reference
hybrid mode; the batched mode is a SMALL-shape variant with a measured
2 to 4 percent edge there and no measurable edge at TINY.

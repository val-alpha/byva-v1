# Proposal: A/B Experiment — bf16 Probs in the Tied-CE Path

Status: **EXECUTED — NON-WIN, Path P closed** (2026-12-04). The experiment was
implemented behind `BYVA_TRAIN_BF16_PROBS=1` (default OFF) and run per the
design below with the decision rule agreed before running. Result: arm B
(bf16 probs) is **7.1% slower p50 and loses in 5/5 interleaved pairs**; parity
observations are recorded in `docs/PERFORMANCE.md` ("Trainer probe: bf16 probs
A/B"). Per decision-rule branch 3 the non-win is recorded and Path P is
stopped; Path F (fused tied-CE) remains the only remaining route toward K6
(see `docs/PATH_F_FUSED_CE_PROPOSAL.md` for the design and experiment plan).
Original proposal text follows, unchanged, for the record.
Decisions required: D-0008 (failing-gate discipline / documented exception),
D-0022 Rev 2 (CPU trainer acceleration campaign, K6 gate).
Related: `docs/PERFORMANCE.md` (slices 1-11, K6 honest FAIL record),
`docs/DECISIONS.md` D-0022.

## Problem statement

The K6 throughput gate (**trainer >= 2x PyTorch on the same CPU protocol**)
has failed honestly in every recorded slice; the campaign's best state is
AdamW p50 ~0.803 s/step on the d192 protocol (~0.34x PyTorch) and ~0.948
s/step on TINY (~0.31x). Eleven acceleration slices established:

1. The largest remaining kernel is the tied-CE path (~150 ms/step at TINY):
   `logits = a[rows,256] x b[32768,256]^T` then `causal_softmax` then
   `cross_entropy_tied`, with the 32 MB embedding table re-read ~171x per
   call in the row-chunked kernel.
2. Value-identical optimizations (SIMD tiers, bookkeeping removal) are
   exhausted; the campaign total is -20% and the plafon without changing
   arithmetic is ~0.5-0.6 s/step (~0.5x PyTorch), i.e. K6 cannot PASS on
   value-identical changes alone.
3. Two formal ways forward exist (both change arithmetic, so both require a
   D-0008 decision BEFORE implementation is used as a gate number):
   - **Path F: fused CE** — a new graph node fusing matmul + online softmax +
     CE so probs are never materialized. Architectural addition to the
     autodiff graph; parity-gate semantics must be redefined.
   - **Path P: reduced-precision probs** — compute/store softmax probs (and
     optionally CE intermediates) in bf16. Smaller change, targets the same
     kernel's memory traffic and enables `avx512bf16` dot products on the
     Xeon 6985P-C (avx512bf16 verified present in the sandbox CPU report).

This document proposes the **Path P A/B experiment** as the cheaper first
step: it is measurable in isolation, reversible, and produces the data the
fused-CE decision needs anyway.

## Why bf16 probs is plausible

- The 5-core Xeon 6985P-C exposes avx512bf16 (verified: cpuinfo flags in the
  sandbox report). PyTorch/MKL already exploits bf16 paths in places, which
  is part of why the 2x bar is hard.
- Softmax probs are bounded in [0,1]; the CE loss consumes them through a
  log/lookup — bf16's ~8 bits of mantissa introduce relative error ~2^-8
  (~0.4%), which the existing parity gates (max abs loss diff 5e-03, max abs
  weight diff 1e-03) may or may not absorb. That is exactly what the A/B
  must measure, not assume.
- Conversion cost is two shuffles + one rounding instruction per 32 lanes;
  the win is halving the probs buffer traffic and enabling bf16 VNNI-style
  dot accumulation.

## Experiment design (A/B, honest gates)

**Protocol**: existing TINY bench protocol (`training/bench_ne2410.py`
parity harness; fresh workdir, 40 steps; Xeon 6985P-C, 5 cores).

| Arm | Probs precision | Notes |
|---|---|---|
| A (control) | f32 | current behavior, bit-identical baseline |
| B (treatment) | bf16 probs, f32 accumulate | flag-gated, default OFF |

**Measured for each arm:**

1. Throughput: AdamW p50/p95 s/step, >= 5 runs, report machine-noise band
   (measured historically at +-15-30% on this box — single-run claims are
   not acceptable).
2. Numeric parity vs the f32 arm: max abs loss diff over 40 steps, max abs
   final weight diff, final train loss delta. Compare against the CURRENT
   gates (5e-03 / 1e-03) AND record the observed values even where they
   exceed the gates.
3. Downstream sanity: TINY held-out loss at the end of the 40-step parity
   run, and (if numbers look close) one longer smoke run to confirm no
   divergence trend.

**Decision rule (agreed BEFORE running, D-0008):**

- If B passes the existing parity gates and is >= 10% faster p50 (outside
  the noise band): propose bf16 probs as an opt-in flag with a new D-0022
  revision; K6 remains honestly FAIL but the ceiling moves.
- If B fails the parity gates but the deviation is stable and small
  (e.g. loss diff <= 1e-02): bring a formal gate-revision proposal
  (justification: reduced-precision intermediates are standard practice;
  cite the measured deviation) — the revision itself is a separate decision,
  never a silent gate change.
- If B is not faster outside noise: record the non-win honestly in
  PERFORMANCE.md and stop Path P; Path F (fused CE) is the only remaining
  route to K6.

## Non-goals and honesty notes

- No claim is made yet that bf16 helps; PyTorch's advantage may be
  structural (MKL packed GEMM) rather than precision-related.
- Rust `avx512bf16` intrinsics availability in stable toolchain must be
  verified at implementation time (the campaign's tier-gate pattern from
  slices 1-10 applies: runtime `is_x86_feature_detected!` + scalar fallback;
  value-difference vs arm A recorded, never hidden).
- This experiment does NOT touch the GPU/T4 path, the SFT datasets, or any
  training campaign in flight; it is sandbox-bench-only work.
- K6 stays FAIL in every report until a decision record says otherwise.

## Effort estimate

- Implementation behind a flag: CE forward/backward probs conversion +
  bench arm wiring — roughly one focused session in the sandbox.
- Measurement: the bench itself is minutes; the noise-band discipline (>= 5
  runs, interleaved A/B) is the slow part, budget a few hours of wall time
  with no training campaign running (bench load must not share the box).

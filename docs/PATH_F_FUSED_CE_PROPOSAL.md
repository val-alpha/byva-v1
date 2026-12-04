# Proposal: Path F — Fused Tied-CE Backward (Column-Partitioned, Cache-Resident)

Status: **EXECUTED — F1 NON-WIN, Path F1 closed (2026-12-04)**. The F1 kernel
ships behind `BYVA_TRAIN_FUSED_CE=1` (default OFF, same disposition as the
Path P bf16 cache) and the A/B record below was produced with the
decision rule agreed BEFORE the experiment. Decisions referenced:
D-0008 (arithmetic changes rounding; failing-gate discipline), D-0022 Rev 2
(CPU trainer acceleration campaign; K6 honest FAIL record). Related:
`docs/BF16_PROBS_PROPOSAL.md` (Path P executed, NON-WIN),
`docs/PERFORMANCE.md` (slices 1–11 + the bf16 and fused-CE non-win records),
fresh 2026-12-04 verification run recorded in memory "Progress byva-v1".

## F1 A/B record (2026-12-04, `training/bench_fused_ce_ab.py`)

Protocol per the design section below: 5 interleaved A/B pairs x 40 steps,
TINY-parity model flags, seed 1, paired full-precision checkpoint diff over
11,571,712 params.

| Arm | p50 ms/step | p95 ms/step | final loss (x5) |
|---|---|---|---|
| A legacy blocked | 765.5 | 876.8 | 3.6067 (identical x5) |
| B fused columns | 798.0 | 932.4 | 3.6060 (identical x5) |

- p50 ratio fused/legacy: **1.042** (+32.5 ms/step) — per-pair mixed
  (legacy faster in 4/5 pairs), entirely inside the box noise band
  (+-15-30%): **no measurable win**.
- Paired parity: worst max-abs loss diff **7.040e-04** (gate 5e-3, PASS);
  worst max-abs weight diff **1.054e-03** vs gate 1e-3 — **marginal FAIL**
  (f32 accumulation-order divergence over 40 un-warmed steps at lr 1e-3;
  recorded as-is, no gate relaxation).
- Decision (rule branch 3, with branch 2 also failing on speed):
  **F1 is closed as NON-WIN. Default stays OFF.** The PyTorch-architecture
  research that motivated F1 (MKL serves transposed GEMM operands via CBLAS
  flags with no materialized transpose; confirmed via runtime profiling,
  binary symbols, and source) stands, but on this codebase the blocked
  transpose+nn flow is not beaten by small-block fusion at the protocol
  shape.

Post-experiment interpretation (not a result): the fused ghidden pass packs
`probs[rb, j0:j1]` into contiguous panels before the nn kernel — that copy
(~128 MB per full sweep) likely cancels the transpose savings the design
projected for gtable. A strided-input nn kernel could remove the copy, but
that is a new kernel family (F2 territory) and the marginal parity miss plus
the mixed per-pair timing give no evidence it would clear the >=10% adopt
bar. Per the agreed rule, the next acceleration lever is NOT more tied-CE
data-flow surgery; see `docs/PERFORMANCE.md` for the re-ranked backlog.

## Problem statement

Fresh verification (2026-12-04, same sandbox, TINY-parity protocol
d256/4L/8h, ffn 1024, vocab 32768, seq 128, tb 1024, AdamW, fp32, 40 steps,
interleaved 3x per side, R4 parity gate PASS 3/3 at loss diff 1.381e-05 /
weight diff 3.909e-05):

| Trainer | p50 s/step |
|---|---|
| PyTorch 2.15.0+cpu (MKL/oneDNN) | ~0.319 |
| ne2410 Rust | ~0.806 (0.40x) |

The tied-CE pair dominates the remaining gap (~245 ms/step measured in slice
8: `nt` fwd ~75 ms, `ghidden` nn ~61 ms, `gtable` wgrad ~110 ms). Slice 9
proved the pair is near its structural floor **for the current data flow**:
the flow materializes a 128 MB probs cache (n x vocab = 1024 x 32768 x 4 B at
the protocol shape), then re-reads it twice (backward `ghidden` and
`gtable`), and the `gtable` tall-m path additionally materializes a 128 MB
transposed buffer before the register-tile kernel. Every attempt to shrink or
re-layout the *cache* failed (bf16 probs 7.1% SLOWER; packed-panel and
NT-store non-wins). The untried lever is the **data flow itself**.

## The enabling hardware fact

The reference sandbox CPU (Xeon 6985P-C) exposes **504 MiB of shared L3**
(verified via lscpu, 2026-12-04). The entire probs matrix at the protocol
shape (128 MB) fits in L3 several times over. The DRAM round-trips that the
roofline analysis blamed are therefore avoidable by construction, not by
kernel micro-tuning: the fix is to restructure the backward so each column
block of probs is produced (or re-derived), consumed, and dropped while
resident in cache.

## Design space (three variants, ordered by cost)

### F1 — Column-partitioned fused backward (proposed first step)

Keep the forward exactly as is (logits `nt` + softmax sweep + f32 probs
cache). Restructure ONLY the backward into one column-partitioned sweep over
disjoint vocab blocks (column block width CB, e.g. 4096):

```
for each vocab column block [j0, j1):          # disjoint, fixed-size blocks
    P_block  = probs[:, j0:j1]                  # n x CB, stays cache-resident
    T_block  = table[j0:j1, :]                  # CB x d read once
    gtable[j0:j1, :] = P_block^T x h_scaled     # outer product, disjoint output, NO transpose
    ghidden += P_block x T_block                # RMW n x d (1 MB), accumulates in cache
# after all blocks: one target-scatter axpy per row (unchanged math)
```

Wins, each measured separately in earlier slices:
1. Eliminates the 128 MB tall-m transpose materialization (~26–33 ms, slice 9
   decomposition) — gtable blocks are computed directly as outer products.
2. Merges two full probs passes into one (saves one 128 MB read).
3. Disjoint gtable output per block removes the RMW write-allocate storm over
   the full 32 MB gtable per partition.
4. `h_scaled` (4 MB) can be folded into the block loop instead of a separate
   full materialization.

Same family as the proven `nt_columns` kernel (slice 7, 1.35x on the nt
kernel): column partitioning with fixed block widths.

### F2 — Recompute-softmax backward (no probs cache at all)

Same loop as F1, but P_block is not read from a cache: logits for the column
block are recomputed as `hidden x T_block^T` (hidden is n x d = 1 MB, re-read
once per block — 8 MB total, cheap), then `exp(logit - max)` using the
cached per-row stats. P_block exists only in L2/L3 for the duration of the
block. Saves the entire 128 MB probs materialization (one write + one read)
in addition to F1's wins.

Key determinism observation: logits recomputed with the same k-accumulation
order as the forward `nt` kernel are **bit-identical per element** (column
partitioning changes the n/n-task mapping, not the k order), so probs values
match the current path exactly; only the gtable/ghidden accumulation order
over rows changes. Parity gate 5e-3/1e-3 applies (same as the AVX-512 tier).

### F3 — Full online-softmax (Flash-style) forward+backward (deferred)

Single fused pass: running max/sum rescale over column blocks in the forward,
probs never stored, backward recomputes. Largest change; the forward rounding
changes (loss statistics rescale order), so the parity semantics must be
redefined per D-0008. Deferred: only worth it if F2 leaves the forward sweep
(~75 ms nt + softmax pass) as the new bottleneck.

## Recommendation

Implement **F1 behind `BYVA_TRAIN_FUSED_CE=1` (default OFF)**, measure with
the agreed decision rule; escalate to F2 only if F1 wins but the probs-cache
read is then the measurable remainder. Rationale: F1 reuses the existing
forward (zero risk to loss values), touches only the backward, is reversible
by flag, and eliminates the two costs slice 9 already measured as dominant
(transpose materialization + second probs pass).

## Determinism requirements (binding, from commit 947bc83)

Any new dispatcher MUST keep per-element treatment a pure function of absolute
position, independent of thread count:
- Column blocks are fixed-width (CB), so each gtable column slice and each
  ghidden RMW accumulation order is fixed regardless of how blocks are
  distributed to threads. The partition may only decide which blocks a task
  visits, never block width or accumulation order.
- Regression tests must mirror `thread_determinism_tests`: fused CE
  fwd/bwd bit-identical across forced widths {1, 2, 3, 5, 8, 16}
  (`BYVA_TRAIN_THREADS` / `set_forced_parallel_threads`).
- E2E check: 40-step run byte-identical checkpoints across thread counts.

## Experiment design (A/B, honest gates, decision rule agreed BEFORE running)

Harness: new `training/bench_fused_ce_ab.py`, same shape as
`bench_bf16_ab.py` (proven protocol): TINY-parity config, synthetic
deterministic bilingual shards, 5 interleaved pairs x 40 steps, arm A =
current path (flag unset), arm B = fused path (flag set), paired checkpoint
diff. 3 repetitions of the full harness; medians compared.

Decision rule (agreed before running, per D-0008 discipline):

1. Parity gates PASS (max abs loss diff <= 5e-3, final weight diff <= 1e-3)
   AND p50 speedup >= 10% → adopt: flag stays in-tree (default OFF), propose
   default flip + D-0022 revision in a separate decision record.
2. Parity PASS but speedup < 10% → non-win for F1 as-is; record, then decide
   F2 vs stop based on where the remaining time moved (this data is the
   point of the experiment).
3. Parity FAIL → stop, revert flag default (never OFF-path silent), record
   the diff and the suspected rounding source.

Honest ceiling note: the CE pair is ~245 ms of ~806 ms; even a perfect fusion
(removing the transpose ~30 ms + one probs pass + RMW savings) plausibly
lands ~0.65–0.70 s/step (~0.45–0.55x PyTorch) — better, but **K6 (>= 2x
PyTorch) is NOT expected to PASS from Path F alone**. The realistic success
criterion is removing the structural-floor blocker and re-ranking what is
next (attention/FFN path, or F3). This proposal does not promise K6.

## Non-goals

- No GPU work, no batching policy change, no bf16 (Path P closed with data).
- No change to the loss definition, targets, or optimizer semantics.
- No new dependency; stdlib + `core::arch` intrinsics only.

## Effort estimate

- F1: gemm.rs new column-block backward kernels + graph.rs dispatcher wiring
  + flag + determinism tests + harness — roughly one working session
  (comparable to the bf16 A/B slice, which was one commit `920f931`).
- F2: adds a logits-recompute kernel per block (a `nt` variant writing only
  a P_block-sized tile) — one further increment on top of F1.
- F3: new forward node + graph semantics — separate proposal if ever needed.

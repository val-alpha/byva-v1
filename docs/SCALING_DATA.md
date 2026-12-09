# Scaling data: byva-v1 pretraining & SFT campaign

Date: 2026-12-01. Curated material for the scaling-law section of the
future paper (paper writing itself is deferred by decision; this file
only collects already-measured data points so they are not lost across
sandbox resets). All numbers come from executed runs recorded in
`PHASE6_REPORT.md` (Addendum 6–7) and in the session memory; nothing
here is projected or claimed without a run behind it.

Caveats that apply to every table below: single seed per point, one
corpus (see Addendum 7 composition), no error bars, and heterogeneous
trainers across the capacity axis (pure-Rust `byva-cli` vs the early
PyTorch trainer). Treat as descriptive trends, not fitted laws.

## Axis 1: tokens & schedule at fixed capacity (d128/4L/4H/ffn256)

Fixed: 4,741,376 params, vocab 32,768, seq-len 160, AdamW, clip 1.0,
eps 1e-5, weight-decay 0.01, seed 1, pure-Rust trainer (D-0021/D-0022).
Corpus: 99–104 MB raw, 10 shards (~20 M tokens per epoch at the
tokenizer's 5.01 bytes/token).

| Run | token_budget | lr | steps | tokens seen | final train | final held-out | outcome |
|---|---|---|---|---|---|---|---|
| #1 | 640 | 3e-4 | 5000 | 3.2 M | n/a | n/a | diverged @~2250 (9.13 → 9.88), stopped |
| #2 | 640 | 2e-4 | 5000 | 3.2 M | 9.67 | 9.55 | drift up after 8.92 @2000; generate degenerate |
| #3 | 640 | 1.5e-4 | 5000 | 3.2 M | 9.76 | 9.72 | same drift shape (peak 9.95 @3750) |
| (test) | 2560 | 2e-4 | 8 | n/a | n/a | n/a | cgroup OOM at 4.1 GB anon-rss |
| #4b | 1280 | 2e-4 | 1500 | 1.92 M | 9.04 | 9.08 | first healthy run; curve ends down |
| #5 | 1280 | 2e-4 | 8000 | 10.24 M (~51% corpus) | 8.6776 | 8.6344 | best d128 base; oscillates 8.36–8.78, no sustained drift |
| #6 | 1280 | 2e-4 | 16000 | 20.48 M (~103% corpus) | 8.5177 | 8.6270 | completed; held-out ≈ run #5 (Δ −0.007) |

Provenance of the #6 point: the 16k run completed in a local sandbox
lineage (log + checkpoint both verified at step 16000 via
`--resume --steps 0` probe: "new step target 0 is below completed step
16000"). A fresh 16k rerun was later launched on the agent-1 compute
node; when it finishes it supersedes or confirms this point.

### Observations (axis 1)

1. **Effective batch (token budget) is the lever, not lr.** All three
   tb640 runs fail with the same drift across lr 3e-4/2e-4/1.5e-4; the
   single change to tb1280 flips the curve shape at identical lr/seed.
2. **Held-out saturates at this capacity.** Doubling tokens
   10.24 M → 20.48 M moves held-out 8.6344 → 8.6270 (−0.007). More
   tokens alone are exhausted at d128/4L on this corpus; the next
   lever is capacity (see axis 2).
3. **Memory is superlinear in token budget** (~690 MB at tb1280 vs
   4.1 GB OOM at tb2560): activations dominate at this model size.
4. **Long schedules at small effective batch drift mid-run**; short
   clean schedules chained via `--base` stay stable.

## Axis 2: capacity (held-out loss vs parameters)

| Point | params | tokens seen | trainer | held-out / loss | status |
|---|---|---|---|---|---|
| TINY CPU | 11,670,016 | 2.05 M (2000 × 1024) | PyTorch (Phase 3) | 8.05 (val) | completed; older trainer, seq-len 128 |
| d128/4L (#5) | 4,741,376 | 10.24 M | pure-Rust | 8.6344 | completed |
| d128/4L (#6) | 4,741,376 | 20.48 M | pure-Rust | 8.6270 | completed |
| d192/6L/8H/ffn768 (Colab C) | 9,147,264 | 10,000 steps (grad-accum not recorded; 82–327 M depending on accum 1 vs 4) | PyTorch, GPU fp16 | 5.6006 (train) / 5.9153 (val) | completed 2026-12-01; ckpt `ckpt-d192-6l-final-10k.pt` (sha256 96a31cda0d59ad9f…) in the user's shared Drive folder |
| SMALL T4 (#7) | 42,484,736 | ~327 M (10,000 × 32,768; ≈16.7 epochs of the 19.5 M-token corpus) | PyTorch, GPU fp16 | 3.652 (train) / 5.8427 (val) | completed 2026-12-01 (was paused at 7600 by quota; resumed); ckpt `ckpt-small-t4-final-10k.pt` (sha256 8e9171450c8625c4…) in the user's shared Drive folder |

The d128 → d512 (SMALL) jump with ~25× more tokens drops loss from
~8.6 to 3.65 while still incomplete, the capacity axis dominates once
the token axis saturates (observation 2 above). Cross-trainer caveat
applies to the SMALL point (fp16 + grad-accum 4 on T4 vs fp32 CPU).

Completed Colab capacity points (2026-12-01, both on the same 19.5 M-token
corpus, 10,000 steps, batch 8, fp16, lr 1e-3):

- d192/6L: val 5.9153 (train 5.6006).
- SMALL d512/8L: val 5.8427 (train 3.652), with grad-accum 4, so ~4× the
  tokens per step and ≈16.7 epochs vs d192's ≈4.2 (if accum 1).
- Reading: quadrupling width/depth at ~equal steps buys only ~0.07 nats of
  val on this corpus size, while train loss collapses (overfit regime;
  fresh-docs eval puts SMALL's true generalization at ~5.66–5.84). The
  binding constraint at this scale is DATA BREADTH, not capacity, the
  phase-4 lever is a larger corpus (fewer epochs), not a bigger model.
  Caveat: tokens/step differ between the two points (grad-accum not
  recorded in the surviving d192 log), so treat as descriptive.

Pending capacity points, listed in Addendum 7 and still unrun:
d192/6L at tb1280/16k steps (pure-Rust, closes the cross-trainer gap).

## Axis 3: downstream SFT loss vs base quality (same corpus lineage)

SFT setup: BYVA-owned generated dataset (548 examples, PR #10), tool
protocol + identity + no-tool, masked loss on response tokens,
1000 steps, lr 3e-4, seed 7 (real-base rows); smoke rows used the
40-doc synthetic corpus harness.

| Base | base held-out | SFT held-out | gate (8 behavioral checks) |
|---|---|---|---|
| tb640-era real corpus | ~9.0 | 6.21 | fail |
| run #5 real corpus | 8.6344 | 3.5522 | 2/8 PASS, both vacuous (effective 0/8) |
| synthetic 40-doc, d128/4L | 4.34 | 0.4410 | FAIL 0/8 (malformed/wrong calls) |
| synthetic 40-doc, d64/2L | 0.55 | n/a | FAIL 0/8 |
| synthetic 40-doc, d32 | 0.83–0.85 | n/a | FAIL 0/8 (precision floor ~0.07 never reached) |

Observations: SFT loss is monotone in base quality ("dataset
determines loss" finding, session memory), but behavioral gate success
requires a base far below the ~8.6 plateau of axis 1, motivating the
capacity lever rather than more SFT tricks.

## Points still worth collecting

1. ~~d192/6L capacity point~~ : DONE 2026-12-01 (Colab, PyTorch fp16,
   val 5.9153; see axis 2). The pure-Rust 16k-step variant remains open to
   close the cross-trainer gap.
2. ~~Completion of SMALL run #7 to 10k steps + held-out eval~~ : DONE
   2026-12-01 (val 5.8427); SFT on top also done (gate 8/8 with the
   tools-v3 operand-variation set, non-vacuous). Driver preserved in
   `training/session/` (branch `byva/implementation`).
3. Second seed for run #5/#6 to turn single-seed points into ranges.
4. tb1280 with gradient checkpointing (not implemented) to probe
   larger effective batches beyond the 4.2 GB cgroup cap.
5. Phase-4 corpus scale-up (~10× tokens, epochs → ~1) on d192 or SMALL,
   the confirmed next lever per axis 2 (overfit diagnosis, fresh-docs eval).

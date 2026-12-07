# Research: hybrid training step — PyTorch (MKL) + Rust AdamW

Exploratory reference material (2026-12-04). **Not wired into the BYVA
trainer**; kept because the approach may become useful later.

## Question

A training step is composed of parts with very different performance
profiles. Benchmarks recorded the same day (GEMM microbenchmarks at the R4
parity shape, plus component timings) showed each stack winning somewhere
different:

- PyTorch + MKL clearly wins the GEMM-heavy parts (fwd logits, grad-hidden,
  grad-table at shape N=1024 / D=256 / V=32768, f32).
- A plain Rust implementation wins the AdamW optimizer update
  (~2x faster than `torch.optim.AdamW` at this scale in the native trainer;
  the same-day benchmark measured torch AdamW alone at ~32 ms vs ~25 ms when
  driven per-tensor through ctypes).

This experiment asks: **can we keep each stack's winning part and combine
them into one step that beats plain PyTorch?**

## Design

- PyTorch + MKL does: all GEMMs, attention, autograd, cross-entropy.
- A small Rust shared library (`adamw_rust.rs`, cdylib, no dependencies)
  performs the AdamW update **in-place directly on torch tensor memory**
  (zero-copy, via `data_ptr`, called through `ctypes`).
- Model/protocol follows the R4 parity config (D-0022): d256/4L/8h,
  ffn 1024, vocab 32768, seq 128, batch 8 (= 1024 token budget), tied
  embeddings, AdamW lr 1e-3 / wd 0.01.

## Files

| File | Purpose |
|---|---|
| `adamw_rust.rs` | Rust AdamW f32 kernel compiled as a cdylib (standalone, not part of the workspace) |
| `bench_hybrid.py` | 3-step parity check + interleaved timing harness (pure-torch vs hybrid) |
| `parity300.py` | 300-step long-horizon parity harness |
| `parity300.log` | recorded output of the 300-step run |

## Build & run

```bash
cd training/research/hybrid_adamw
rustc --crate-type=cdylib -C opt-level=3 -C target-cpu=native \
    -o libadamw_rust.so adamw_rust.rs
python3 bench_hybrid.py
python3 parity300.py   # ~17 min at 4 CPU cgroup quota
```

## Results (2026-12-04, Xeon 6985P-C sandbox, 4 CPU cgroup quota,
torch 2.15.0+cpu = BLAS MKL, AVX-512, 4 threads both arms)

### Speed — hybrid beats plain PyTorch 4/4 interleaved rounds

| Run (2 rounds each) | pure torch p50 | hybrid p50 | gap |
|---|---|---|---|
| run 1 | 483.9 ms/step | 433.3 ms/step | **+10.5%** |
| run 2 | 530.3 ms/step | 450.8 ms/step | **+15.0%** |

### Correctness — parity holds

- 3-step parity from identical init: max param diff **1.46e-04**
  (f32 rounding level; different accumulation order: torch `lerp_` vs fused
  mul-add in Rust).
- 300-step parity (same deterministic batch every step, `parity300.log`):
  losses stay aligned; from step 125 onward identical to 6-8 significant
  digits (final loss 2.7e-5 on both arms). Max param diff grows to
  **3.64e-03 (rel 6.6e-04) and saturates/plateaus from step 150** — no
  exponential divergence; both arms settle in the same basin.

### Component timings (measured separately)

- `torch.optim.AdamW` (foreach) alone: ~32.4 ms/step.
- Rust AdamW via ctypes: ~25 ms/step (dominant tensor 16.5 ms + 52 small
  tensors dominated by ~50 us/tensor ctypes call overhead).
- For reference: the BYVA native trainer (flat parameter buffer, in-process)
  runs AdamW at ~7.6 ms/step — the flat layout avoids the per-tensor call
  overhead entirely.

## Honest caveats

1. **The 300-step parity uses a single repeated batch** (memorization
   regime, loss -> ~0). Behavior under a real streaming data schedule was
   not tested; the claim is "consistent and aligned within the tested
   300-step horizon".
2. **Gain is bounded by the Rust share of the step.** AdamW is ~6% of step
   time; GEMMs (~80-90%) stay with MKL. A 2x faster optimizer therefore
   yields only ~10-15% at step level.
3. **ctypes per-tensor overhead is real** (~50 us x 53 tensors). A
   flat-buffer parameter layout (as in the BYVA trainer) avoids it.
4. The sandbox was CPU-throttled during measurement; absolute numbers vary
   across windows, which is why arms were benchmarked interleaved in the
   same window and conclusions rely on relative gaps only.
5. This is **reference material**: the approach is not integrated into the
   BYVA pure-Rust trainer (D-0022) and is not a parity-gated training path.

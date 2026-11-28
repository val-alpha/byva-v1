# Phase 7 Report — int8 Quantization and SIMD Decode (D-0019)

Date: 2026-11-28. Branch: `vibe/phase7-opt-15e4a3` (stacked on the merged
Fase 6 work, `byva/implementation` @ `cbe3127`).

## Scope implemented

- `byva_runtime::quant`: weight-only int8 quantization, symmetric per output
  row (`scale = max|w| / 127`), with `QuantizedMatrix::from_fp32` (validated:
  length and finiteness; zero rows get scale 0), `dequantize_row`, and
  `matvec` with f32 accumulation and the row scale applied once at the end.
- `byva_runtime::model`: `Precision { Fp32, Int8 }` and
  `from_weights_with_precision`. The quantized matrices are the large matmul
  weights: token embedding (also the tied lm_head), per-layer qkv `[3d, d]`,
  attn out `[d, d]`, mlp in `[ffn, d]`, mlp out `[d, ffn]`, and the untied
  lm_head `[vocab, d]`. Norms, position embedding, and the KV cache stay
  fp32. `from_weights` is unchanged fp32, so the D-0023 golden fixture and
  the convert→runtime parity test are untouched.
- Widening SIMD backends for the int8 row product, dispatched once per
  process via `is_x86_feature_detected!`: AVX2+FMA (8 lanes,
  `_mm256_cvtepi8_epi32` → `cvtepi32_ps` → `fmadd`), SSE4.1 (4 lanes), and a
  scalar fallback (also the non-x86 path). Unsafe code is confined to two
  `#[target_feature]` row-product functions plus two stack stores, guarded
  by the runtime probe; a single run never mixes accumulation orders, so
  results stay bit-identical across runs and thread counts on one machine.
- `byva-cli generate --precision fp32|int8` (default remains fp32).
- `crates/runtime/benches/decode_bench.rs`: Criterion benches for
  `tiny_fp32_greedy` and `tiny_int8_greedy` on the same fixture weights.
- `crates/runtime/tests/quant_quality.rs`: the CE quality gate (below),
  env-gated on `BYVA_CE_GATE_WEIGHTS` so CI stays hermetic.

## Measurement history (honest record)

Intermediate result before the SIMD work, recorded because it falsified the
first assumption: scalar int8 was **not** faster than fp32. The scalar
`f32::from(i8) * activation` loop costs the same as the fp32 `dot` (which
LLVM already auto-vectorizes), and the bandwidth win cannot be realized
without widening loads:

| Backend | Median per token (64-token decode) | Throughput |
|---|---|---|
| scalar fp32 | 357.80 ms | ~179 tok/s |
| scalar int8 | 362.87 ms | ~176 tok/s (+1.4% slower) |

After the widening SIMD backends (Criterion, `--sample-size 20`, release
build, same Xeon 6985P-C environment):

| Backend | Median per token | Throughput (criterion) |
|---|---|---|
| fp32 (scalar `dot`) | 353.51 ms | 179.85–182.18 tok/s |
| int8 + AVX2/FMA widening | 82.11 ms | 769.64–787.74 tok/s |

The int8+SIMD path is ~4.3x faster than fp32 decode: streaming 1-byte
weights instead of 4-byte floats is realized once the widening conversion
runs in vector registers (the tied 32,768 x 256 lm_head alone drops from
33.5 MB to 8.4 MB streamed per token).

## Gate status

| Gate | Result |
|---|---|
| D-0019 throughput: TINY ≥ 200 tok/s | **PASS** — 779.4 tok/s median (int8+SIMD), ~3.9x above the bar; fp32 alone (181 tok/s) does not meet it |
| int8 CE delta vs fp32 (threshold 0.05) | **PASS** — CE fp32 0.049713, int8 0.049761, delta 0.000047 on the real Phase 6 SFT weights (`bench_sft.py` d32 smoke-scale checkpoint) |
| fp32 fixture parity (D-0023) | **PASS** — `from_weights` path unchanged; 28 lib tests + convert→runtime parity green |
| int8 determinism | **PASS** — bit-identical across sessions/steps (fixed accumulation order per backend) |
| e2e identity recall via CLI (`--precision int8 --chat`) | **PASS** — both identity prompts decode to the exact byva/BYV sentences, identical to fp32 |

## What remains open

- The CLI default stays fp32: the CE delta is recorded at the smoke-scale
  d32 gate model, not yet on a fully trained TINY checkpoint. Flipping the
  default (per D-0019/D-0026) should wait for that delta to be recorded.
- Bench "elem/s" labels are tokens/s (64 tokens per iteration).
- D-0022 (trainer throughput gate direction) and SignTrust re-evaluation are
  still awaiting their recorded-evidence decision points.

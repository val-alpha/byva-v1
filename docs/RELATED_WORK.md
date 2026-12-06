# Related Work — external performance research notes

Status: external research notes from Exa-aided searches (2026-12-06), added
2026-12-07. Verification level is mixed and recorded per entry: two primary
sources (arXiv abstracts, PyTorch PR metadata) were independently re-verified
on 2026-12-07 via direct fetches; the remaining entries are second-hand
results from search and are marked accordingly. Per D-0008, these notes
contain no byva measurements — they only collect external evidence used to
justify preregistration candidates.

## 1. Why PyTorch CPU is fast where byva is slow (K6 gap)

The K-series records (docs/PERFORMANCE.md) show the remaining K6 deficit is
concentrated in the tied-CE softmax sweep, embedding gather, per-call
LayerNorm, and SDPA attention. The following upstream work documents the
techniques behind PyTorch's advantage in exactly those kernels.

**Important correction found during verification (2026-12-07):** the PyTorch
PRs below are all state=closed, merged=false at check time (verified via the
GitHub API). They document the techniques and measured wins but were closed
without merge (typically superseded by later implementations). Citing them
for the technique is valid; citing them as merged upstream behavior is not.

| Technique | Source | Claimed effect | Verification |
|---|---|---|---|
| Cache-blocked log_softmax (dim != last, f32/bf16) | pytorch/pytorch#64726 | 5.4x (f32) / 20x (bf16) for non-inner-dim softmax; supports the cache-blocked 2-pass design (TB6 candidate) | PR metadata re-verified 2026-12-07: closed, **not merged** |
| SIMD horizontal reduce for softmax/log_softmax | pytorch/pytorch#73953 | vectorized `vec_reduce_all` reducing the two-pass sweep cost | PR metadata re-verified 2026-12-07: closed, **not merged** |
| Online softmax (fewer memory passes) | Milakov & Gimelshein, arXiv:1805.02867 (NVIDIA) | softmax up to 1.3x, fused softmax+top-k up to 5x | arXiv abstract re-verified 2026-12-07 |
| Online-softmax in Inductor | pytorch/pytorch#127011 | torch.compile emits online-softmax lowering | PR metadata re-verified 2026-12-07: closed, **not merged** |
| Gather/scatter contiguous write path | pytorch/pytorch#64478 | embedding-gather-style bandwidth 0.67 -> 25.5 GB/s claimed in discussion | PR metadata re-verified 2026-12-07: closed, **not merged** |
| LayerNorm fwd+bwd optimization | pytorch/pytorch#35750 | 6.27x backward claimed in discussion | PR metadata re-verified 2026-12-07: closed, **not merged** |
| SDPA CPU flash attention | PyTorch CPU RFC-0025 | 2.4-3.3x attention on CPU claimed in the RFC | second-hand (search), not independently re-verified |

Consistency with byva's own record: our TB3 single-pass online softmax
variant measured *slower* than the 2-pass unroll-x4 kernel and the f32-fold
variant failed the accuracy gate (PERFORMANCE.md, 2026-12-04); the published
1.3x online-softmax ceiling is consistent with that outcome — the remaining
headroom is structural (f64 widening + two passes over the 128 MB cache),
which motivates the preregistered TB6 candidate (cache-blocked 2-pass
softmax, per #64726's technique).

## 2. Cut Cross-Entropy and the tied-CE design

- Wijmans, Huval, Hertzberg, Koltun, Krähenbühl, "Cut Your Losses in
  Large-Vocabulary Language Models", arXiv:2411.09009, ICLR 2025 (Oral).
  CCE computes the cross-entropy without materializing the full logit matrix
  (Gemma 2 2B: loss memory 24 GB -> 1 MB), computing only the correct-token
  logit and the log-sum-exp on the fly, with sparse-gradient skipping.
  arXiv abstract re-verified 2026-12-07.
- Relevance to byva: this is the external validation of the direction our K2
  fused-CE work explored, and it also shows the ceiling of our current
  design: our fast tied-CE still materializes a `rows x 32768` cache
  (128 MB at the TINY protocol). A CCE-style never-materialize path is a
  future architecture candidate (memory and bandwidth), distinct from the
  TB6 throughput candidate.

## 3. Who claims to beat PyTorch (CPU), and at what

Second-hand results from Exa searches (2026-12-06), not independently
re-verified; recorded as leads, not claims.

- **faer** (pure-Rust BLAS): the tensor4all `faer-benchmark` project reports
  faer 1.17-1.28x vs MKL on f64 GEMM in some shapes; f32 is reported as a
  blind spot. The faer author has publicly noted faer can be "slower than
  MKL" on some desktops. Consistent with byva's own A/B: the faer opt-in
  GEMM backend reached only parity with MKL, not a win (PERFORMANCE.md).
- **blas-array2**: Rust BLAS wrapper benchmarked ahead of MKL in a subset of
  tensor4all shapes (f64 focus).
- **torch.compile / Inductor CPU**: upstream blog claims 1.39-1.73x inference
  speedups vs eager on CPU (inference only, not training).
- **Intel Extension for PyTorch (IPEX)**: BF16 CPU inference gains
  1.55-2.42x claimed in Intel material (inference, BF16 hardware paths).
- **Liger-Kernel**: upstream kernel wins are GPU (CUDA/Triton) only; no CPU
  training claims.
- **CACPU**: community kernel claiming 1.65-2.01x vs PyTorch SDPA on CPU for
  attention.
- **Candle** (Rust, HuggingFace): community issue reports of ~3-4x wins at
  batch=1 decode-style workloads vs PyTorch, but 3.8-8.5x *losses* on
  larger-batch/training-style workloads.
- **Burn** (Rust): community reports of autodiff performance behind PyTorch
  at training-style workloads.

## 4. Conclusion for byva's roadmap

No surveyed library or claim demonstrates beating PyTorch 2.x CPU on
full-model *training* with a large tied vocabulary — the closest external
wins are single-kernel (attention SDPA, softmax+top-k fusion), f64 GEMM, or
inference-only. byva's remaining K6 deficit (~0.48x, i.e. ~2x slower) is
therefore best attacked where the primary evidence points: the tied-CE
softmax sweep (TB6 candidate) and CCE-style loss-memory elimination as a
later architecture item. Any byva comparison against Candle/Burn remains
unmeasured (D-0008) and requires the preregistered head-to-head protocol
before any claim is made.

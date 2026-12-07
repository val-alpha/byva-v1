//! Reverse-mode tape: graph construction, forward ops, and backward pass.
//!
//! Ops mirror the frozen D-0013 architecture (pre-norm decoder-only
//! transformer, causal MHA, exact-erf GELU, tied output head). The
//! cross-entropy op is tied-logit-free (K2): logits are computed against the
//! embedding table without ever materializing the full `[n, vocab]` logit
//! matrix; the blocked fast path additionally caches the per-row softmax
//! exponentials in an `[n, vocab]` buffer capped at 512 MiB and falls back to
//! the streaming path beyond that. All reduction orders are fixed, and work
//! that is independent per output element is split across a fixed partition
//! of the output, so a given graph evaluates bit-identically for any thread
//! count.

use std::sync::Arc;

use byva_tensor::Tensor;

use crate::error::AutodiffError;
use crate::gemm;
use crate::parallel_threads;

/// Handle to a node in the tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeId {
    index: usize,
}

impl NodeId {
    /// Position of this node in the tape.
    pub fn index(self) -> usize {
        self.index
    }
}

#[derive(Debug, Clone)]
enum Op {
    Leaf,
    MatMul,
    Add,
    Mul,
    Sum,
    AddBroadcastRows,
    MulScalar {
        c: f32,
    },
    Reshape,
    Embed {
        ids: Vec<u32>,
    },
    SliceCols {
        start: usize,
        ncols: usize,
    },
    HeadsToRows,
    RowsToHeads {
        heads: usize,
    },
    BatchedMatMulNT,
    BatchedMatMulNN,
    CausalSoftMax,
    LayerNorm {
        eps: f32,
    },
    Gelu,
    CrossEntropyTied {
        targets: Vec<u32>,
        stats: Vec<CeRowStat>,
        probs: Option<CachedProbs>,
    },
    CrossEntropyTiedMasked {
        targets: Vec<u32>,
        stats: Vec<CeRowStat>,
        probs: Option<CachedProbs>,
        weights: Vec<f32>,
        weight_sum: f64,
    },
}

/// Per-row softmax statistics cached by the forward cross-entropy pass so
/// the backward pass can rebuild probabilities without a separate sweep
/// over the vocabulary.
#[derive(Debug, Clone)]
struct CeRowStat {
    max: f32,
    sum: f64,
    loss: f64,
}

/// Shared cross-entropy input validation: both inputs rank 2, widths agree,
/// rows positive, targets in range. Returns `(n, d, vocab)`.
fn validate_ce_inputs(
    graph: &Graph,
    hidden: NodeId,
    table: NodeId,
    targets: &[u32],
    op: &'static str,
) -> Result<(usize, usize, usize), AutodiffError> {
    let (hidden_shape, table_shape) = graph.two_shapes(hidden, table)?;
    if hidden_shape.len() != 2 || table_shape.len() != 2 {
        return Err(AutodiffError::OpValidation {
            op,
            reason: format!(
                "both inputs must be rank 2, found {:?} and {:?}",
                hidden_shape, table_shape
            ),
        });
    }
    let (n, d) = (hidden_shape[0], hidden_shape[1]);
    let (vocab, table_d) = (table_shape[0], table_shape[1]);
    if d != table_d {
        return Err(AutodiffError::OpValidation {
            op,
            reason: format!("hidden width {} differs from table width {}", d, table_d),
        });
    }
    if n == 0 {
        return Err(AutodiffError::OpValidation {
            op,
            reason: "row count must be positive".to_string(),
        });
    }
    if targets.len() != n {
        return Err(AutodiffError::OpValidation {
            op,
            reason: format!("{} targets for {} rows", targets.len(), n),
        });
    }
    for &target in targets {
        if target as usize >= vocab {
            return Err(AutodiffError::OpValidation {
                op,
                reason: format!("target {} is out of range for vocab {}", target, vocab),
            });
        }
    }
    Ok((n, d, vocab))
}

/// Shared forward sweep: per-row logits, softmax statistics, and loss,
/// computed one `[vocab]` row at a time in deterministic order.
fn ce_forward_stats(
    hidden_data: &[f32],
    table_data: &[f32],
    targets: &[u32],
    n: usize,
    d: usize,
    vocab: usize,
) -> Vec<CeRowStat> {
    let mut table_t = vec![0.0f32; vocab * d];
    transpose_dt(&mut table_t, table_data, vocab, d);
    let mut rows = vec![
        CeRowStat {
            max: 0.0,
            sum: 0.0,
            loss: 0.0,
        };
        n
    ];
    for_each_chunk_mut(&mut rows, 1, |start, chunk| {
        let mut logits_row = vec![0.0f32; vocab];
        for (offset, row) in chunk.iter_mut().enumerate() {
            let i = start + offset;
            let hidden_row = &hidden_data[i * d..(i + 1) * d];
            logits_row.fill(0.0);
            for (l, &h) in hidden_row.iter().enumerate() {
                let t_row = &table_t[l * vocab..(l + 1) * vocab];
                for (slot, &t) in logits_row.iter_mut().zip(t_row) {
                    *slot += h * t;
                }
            }
            let mut max = f32::NEG_INFINITY;
            for &l in logits_row.iter() {
                if l > max {
                    max = l;
                }
            }
            let target_logit = logits_row[targets[i] as usize];
            let mut sum = 0.0f64;
            for slot in logits_row.iter_mut() {
                let e = f32::exp(*slot - max);
                *slot = e;
                sum += f64::from(e);
            }
            row.max = max;
            row.sum = sum;
            row.loss = f64::from(max) + sum.ln() - f64::from(target_logit);
        }
    });
    rows
}

/// Upper bound on the cached probability matrix of the blocked fast path
/// (`n * vocab * 4` bytes); larger shapes fall back to the streaming path.
const FAST_CE_MAX_PROB_BYTES: usize = 512 * 1024 * 1024;

/// Rows per block in the blocked cross-entropy path: one block's cache
/// footprint is its probability slice plus one `[vocab]` table row held hot
/// for the whole inner sweep.
const CE_BLOCK_ROWS: usize = 128;

/// Shared shape triple of the cross-entropy ops: `n` rows, hidden width `d`,
/// vocabulary `vocab`.
#[derive(Clone, Copy)]
struct CeDims {
    n: usize,
    d: usize,
    vocab: usize,
}

/// The blocked fast cross-entropy path needs the AVX2 axpy kernel and a
/// bounded cache matrix; `BYVA_TRAIN_SIMD=0` disables it entirely so the
/// legacy streaming path remains reachable for A/B verification.
fn fast_ce_active(n: usize, vocab: usize) -> bool {
    if !simd_enabled() {
        return false;
    }
    n.checked_mul(vocab)
        .and_then(|cells| cells.checked_mul(4))
        .is_some_and(|bytes| bytes <= FAST_CE_MAX_PROB_BYTES)
}

/// bf16-probs experiment gate (D-0022 Path P A/B): `BYVA_TRAIN_BF16_PROBS=1`
/// stores the tied-CE probability cache as bf16 (`u16` bit patterns) and
/// widens at load inside the GEMM kernels. Default OFF, which keeps the f32
/// path bit-identical. Test-only override hook: the flag is a plain atomic so
/// unit tests can toggle it without process-env races.
static BF16_PROBS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static BF16_PROBS_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();

fn bf16_probs_enabled() -> bool {
    BF16_PROBS_INIT.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_BF16_PROBS").ok().as_deref() == Some("1") {
            BF16_PROBS.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    BF16_PROBS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Probs-arena experiment gate (P1 CE-chain bundle, preregistered in
/// `docs/TRANSFORMER_BLOCK_AUDIT.md`): `BYVA_TRAIN_CE_PROBS_ARENA=1` takes
/// the blocked-CE probability cache from a bounded global pool instead of
/// allocating ~128 MB per step (the step's graph drops the cache, so the
/// drop-recycle amortizes the allocation across steps). Default OFF; plain
/// atomic + OnceLock (same pattern as `BF16_PROBS`) so tests can toggle
/// without process-env races.
static PROBS_ARENA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PROBS_ARENA_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();

fn probs_arena_enabled() -> bool {
    PROBS_ARENA_INIT.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_CE_PROBS_ARENA").ok().as_deref() == Some("1") {
            PROBS_ARENA.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    PROBS_ARENA.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
fn set_probs_arena_for_test(on: bool) {
    PROBS_ARENA.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// P2 (preregistered in `docs/TRANSFORMER_BLOCK_AUDIT.md`): when enabled,
/// `Graph::reshape` moves the reshaped buffer into the new node instead of
/// copying it a second time (`Tensor::reshape` already produces a fresh
/// buffer, so the legacy path copied every reshape input twice). Pure memcpy
/// removal: bit-identical output by construction. Opt-in, default OFF.
static RESHAPE_SINGLE_COPY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static RESHAPE_SINGLE_COPY_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();

fn reshape_single_copy_enabled() -> bool {
    RESHAPE_SINGLE_COPY_INIT.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_RESHAPE_SINGLE_COPY")
            .ok()
            .as_deref()
            == Some("1")
        {
            RESHAPE_SINGLE_COPY.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    RESHAPE_SINGLE_COPY.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
fn set_reshape_single_copy_for_test(on: bool) {
    RESHAPE_SINGLE_COPY.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Bounded pool capacity and recycle threshold (f32 cells). Only buffers of
/// at least `PROBS_POOL_MIN_CELLS` (~64 MB) are recycled, so small CE
/// fixtures and non-production shapes never pin pool memory; at most
/// `PROBS_POOL_MAX` buffers live in the pool (2 x ~134 MB at the TINY shape,
/// well inside the host budget).
const PROBS_POOL_MAX: usize = 2;
const PROBS_POOL_MIN_CELLS: usize = 16_000_000;

static PROBS_POOL: std::sync::OnceLock<std::sync::Mutex<Vec<Vec<f32>>>> =
    std::sync::OnceLock::new();

fn probs_pool() -> &'static std::sync::Mutex<Vec<Vec<f32>>> {
    PROBS_POOL.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// An f32 probability buffer that recycles itself into [`PROBS_POOL`] on
/// drop when it was created under the arena flag and is large enough to be
/// worth pooling. Contents are never read before being fully overwritten
/// (the logits GEMM runs `Accum::Replace` and the softmax sweep writes every
/// row), so a recycled buffer is bit-identical to a fresh zeroed one.
#[derive(Clone, Debug)]
struct PooledBuf {
    buf: Vec<f32>,
    pooled: bool,
}

impl Drop for PooledBuf {
    fn drop(&mut self) {
        if !self.pooled || self.buf.len() < PROBS_POOL_MIN_CELLS {
            return;
        }
        let mut pool = probs_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if pool.len() < PROBS_POOL_MAX {
            pool.push(std::mem::take(&mut self.buf));
        }
    }
}

fn probs_pool_take(len: usize) -> Vec<f32> {
    let mut pool = probs_pool()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(index) = pool.iter().position(|buf| buf.len() == len) {
        return pool.swap_remove(index);
    }
    drop(pool);
    vec![0.0f32; len]
}

/// Fused tied-CE backward experiment gate (D-0022 Path F1 A/B,
/// `docs/PATH_F_FUSED_CE_PROPOSAL.md`): `BYVA_TRAIN_FUSED_CE=1` routes the
/// blocked f32 backward through the column-partitioned cache-resident
/// kernels in [`crate::gemm`] (one streaming pass over the probability
/// cache, no full `[vocab, n]` transpose materialization). Default OFF,
/// which keeps the f32 path bit-identical. The flag is a plain atomic so
/// unit tests can toggle it without process-env races (same pattern as
/// [`BF16_PROBS`]).
static FUSED_CE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FUSED_CE_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();

fn fused_ce_enabled() -> bool {
    FUSED_CE_INIT.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_FUSED_CE").ok().as_deref() == Some("1") {
            FUSED_CE.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    FUSED_CE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Softmax ILP unroll experiment gate (D-0022 TB3, transformer-block audit
/// bundle A/B, `docs/TRANSFORMER_BLOCK_AUDIT.md`): `BYVA_TRAIN_SOFTMAX_ILP4=1`
/// routes the fast tied-CE forward sweep through `softmax_row_ilp4`, which
/// unrolls the exponential/sum pass x4 with four independent f64 partial sums
/// folded pairwise `(s0+s1)+(s2+s3)`. The max pass keeps the exact same
/// pure-selection semantics (max is order-independent), so only the f64
/// summation order changes. Default OFF, which keeps the f32 path
/// bit-identical. The flag is a plain atomic so unit tests can toggle it
/// without process-env races (same pattern as [`BF16_PROBS`]).
static SOFTMAX_ILP4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SOFTMAX_ILP4_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();

fn softmax_ilp4_enabled() -> bool {
    SOFTMAX_ILP4_INIT.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_SOFTMAX_ILP4").ok().as_deref() == Some("1") {
            SOFTMAX_ILP4.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    SOFTMAX_ILP4.load(std::sync::atomic::Ordering::Relaxed)
}

/// Routes the LayerNorm forward and backward through the AVX2 kernel pair in
/// [`crate::ln_avx2`] (TB5): forward 2 passes, backward 3 passes, fixed
/// 16-row-block partition with fixed-order f64 folds. Default ON since
/// D-0031 (preregistered defaults-flip, 2026-12-07); the scalar f64
/// reference path stays bit-for-bit reachable as an escape hatch via
/// `BYVA_TRAIN_LN_AVX2=0`. The flag is a plain
/// atomic so unit tests can toggle it without process-env races (same
/// pattern as [`SOFTMAX_ILP4`]).
static LN_AVX2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static LN_AVX2_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();

fn ln_avx2_fast() -> bool {
    LN_AVX2_INIT.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_LN_AVX2").ok().as_deref() == Some("0") {
            LN_AVX2.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    });
    LN_AVX2.load(std::sync::atomic::Ordering::Relaxed)
}

/// CE nn-form experiment gate (preregistered in
/// `docs/TRANSFORMER_BLOCK_AUDIT.md`, 2026-12-07):
/// `BYVA_TRAIN_CE_NN_FORM=1` routes the tied-CE forward logits and the f32
/// blocked-backward gtable through the layout-equivalent nn-form faer
/// kernels (`ce_logits_nn_form` / `ce_gtable_nn_form`), whose dst IS the
/// production row-major buffer and whose big `probs` operand is streamed
/// contiguously (the wgrad form's strided-lhs gather is the measured
/// deficit). Default ON since D-0032 (preregistered CE-NNFORM A/B WIN,
/// 2026-12-07: bit-identical parity, p50 0.883x); the blocked default
/// paths stay reachable as an escape hatch via `BYVA_TRAIN_CE_NN_FORM=0`.
/// The flag needs the faer backend (feature `faer-gemm`, default ON since
/// D-0031) to have any effect - without it the
/// dispatch falls through to the legacy kernels. The flag is a plain
/// atomic so unit tests can toggle it without process-env races (same
/// pattern as [`FUSED_CE`]).
static CE_NN_FORM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static CE_NN_FORM_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();

fn ce_nn_form_enabled() -> bool {
    CE_NN_FORM_INIT.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_CE_NN_FORM").ok().as_deref() == Some("0") {
            CE_NN_FORM.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    });
    CE_NN_FORM.load(std::sync::atomic::Ordering::Relaxed)
}

/// Round one f32 to the nearest f32 value that is exactly representable in
/// bf16 (round-to-nearest-even on the dropped 16 bits). NaN/Inf propagate
/// through the bit truncation unchanged in practice (probs are finite, but
/// the conversion stays total).
#[inline]
fn round_to_bf16(value: f32) -> f32 {
    f32::from_bits(quantize_bf16_bits(value.to_bits()))
}

/// f32 bits -> bf16-rounded f32 bits (round-to-nearest-even).
#[inline]
fn quantize_bf16_bits(bits: u32) -> u32 {
    let rounding_bias = 0x7fff_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias)) & 0xffff_0000
}

/// f32 -> bf16 bit pattern (`u16`), round-to-nearest-even.
#[inline]
fn quantize_bf16(value: f32) -> u16 {
    (quantize_bf16_bits(value.to_bits()) >> 16) as u16
}

/// Cached probability matrix of the blocked cross-entropy fast path: f32 by
/// default, bf16 (`u16` bit patterns) under the bf16-probs experiment flag.
#[derive(Clone, Debug)]
enum CachedProbs {
    F32(Arc<PooledBuf>),
    Bf16(Arc<Vec<u16>>),
}

/// Forward cross-entropy sweep: per-row statistics plus, on the blocked fast
/// path, the cached per-row exponentials `exp(logit - max)` that the blocked
/// backward reuses instead of recomputing logits. Under the bf16-probs flag
/// the cache stores bf16 bit patterns; the row statistics are computed from
/// the bf16-rounded values so loss and gradients share one probability
/// definition.
fn ce_forward(
    hidden_data: &[f32],
    table_data: &[f32],
    targets: &[u32],
    dims: CeDims,
) -> (Vec<CeRowStat>, Option<CachedProbs>) {
    if fast_ce_active(dims.n, dims.vocab) {
        let (rows, probs) = ce_forward_blocked(hidden_data, table_data, targets, dims);
        if bf16_probs_enabled() {
            // The rows were already rounded to bf16-representable values inside
            // the softmax sweep (loss and gradients share one probability
            // definition), so this storage pass is an exact bit truncation.
            let quantized: Vec<u16> = probs.iter().map(|&value| quantize_bf16(value)).collect();
            (rows, Some(CachedProbs::Bf16(Arc::new(quantized))))
        } else {
            (
                rows,
                Some(CachedProbs::F32(Arc::new(PooledBuf {
                    buf: probs,
                    pooled: probs_arena_enabled(),
                }))),
            )
        }
    } else {
        (
            ce_forward_stats(hidden_data, table_data, targets, dims.n, dims.d, dims.vocab),
            None,
        )
    }
}

/// Blocked forward sweep: logits for a block of rows are accumulated
/// l-outer / row-inner, so the transposed table streams once per block
/// instead of once per row. Per element the accumulation order over `l` is
/// unchanged from the streaming path, so the statistics are bit-identical;
/// the exponentials are cached in `probs` for the blocked backward.
fn ce_forward_blocked(
    hidden_data: &[f32],
    table_data: &[f32],
    targets: &[u32],
    dims: CeDims,
) -> (Vec<CeRowStat>, Vec<f32>) {
    let (n, d, vocab) = (dims.n, dims.d, dims.vocab);
    if gemm::fma_enabled() {
        // FMA tier: the logits come straight out of the register-tiled nt
        // kernel over the native table layout (no transpose), then the row
        // statistics run on the same fixed row partition. Rounding differs
        // from the axpy tier; determinism is preserved (fixed partition,
        // register-private accumulators).
        let mut probs = if probs_arena_enabled() {
            probs_pool_take(n * vocab)
        } else {
            vec![0.0f32; n * vocab]
        };
        if !(ce_nn_form_enabled()
            && gemm::ce_logits_nn_form(&mut probs, hidden_data, table_data, n, vocab, d))
        {
            gemm::batched_nt(&mut probs, hidden_data, table_data, 1, n, vocab, d);
        }
        let mut rows = vec![
            CeRowStat {
                max: 0.0,
                sum: 0.0,
                loss: 0.0,
            };
            n
        ];
        if n == 0 {
            return (rows, probs);
        }
        let rows_per_task = n.div_ceil(parallel_threads()).max(1);
        std::thread::scope(|scope| {
            for (index, (prob_chunk, row_chunk)) in probs
                .chunks_mut(rows_per_task * vocab)
                .zip(rows.chunks_mut(rows_per_task))
                .enumerate()
            {
                let row_offset = index * rows_per_task;
                scope.spawn(move || {
                    ce_softmax_task(prob_chunk, row_chunk, row_offset, targets, dims, true);
                });
            }
        });
        return (rows, probs);
    }
    let mut table_t = vec![0.0f32; vocab * d];
    transpose_dt(&mut table_t, table_data, vocab, d);
    let mut probs = if probs_arena_enabled() {
        probs_pool_take(n * vocab)
    } else {
        vec![0.0f32; n * vocab]
    };
    let mut rows = vec![
        CeRowStat {
            max: 0.0,
            sum: 0.0,
            loss: 0.0,
        };
        n
    ];
    let threads = parallel_threads();
    if threads <= 1 || n <= CE_BLOCK_ROWS {
        ce_forward_task(
            &mut probs,
            &mut rows,
            0,
            hidden_data,
            &table_t,
            targets,
            dims,
        );
        return (rows, probs);
    }
    let blocks = n.div_ceil(CE_BLOCK_ROWS);
    let rows_per_task = blocks.div_ceil(threads) * CE_BLOCK_ROWS;
    let table_ref: &[f32] = &table_t;
    let hidden_ref: &[f32] = hidden_data;
    let targets_ref: &[u32] = targets;
    std::thread::scope(|scope| {
        for (index, (prob_chunk, row_chunk)) in probs
            .chunks_mut(rows_per_task * vocab)
            .zip(rows.chunks_mut(rows_per_task))
            .enumerate()
        {
            let row_offset = index * rows_per_task;
            scope.spawn(move || {
                ce_forward_task(
                    prob_chunk,
                    row_chunk,
                    row_offset,
                    hidden_ref,
                    table_ref,
                    targets_ref,
                    dims,
                );
            });
        }
    });
    (rows, probs)
}

/// One partition task of `ce_forward_blocked`: whole rows `[row_offset,
/// row_offset + probs_chunk.len() / vocab)`.
fn ce_forward_task(
    probs_chunk: &mut [f32],
    rows_chunk: &mut [CeRowStat],
    row_offset: usize,
    hidden_data: &[f32],
    table_t: &[f32],
    targets: &[u32],
    dims: CeDims,
) {
    let (d, vocab) = (dims.d, dims.vocab);
    let row_count = probs_chunk.len() / vocab;
    for block_start in (0..row_count).step_by(CE_BLOCK_ROWS) {
        let span = CE_BLOCK_ROWS.min(row_count - block_start);
        for l in 0..d {
            let t_row = &table_t[l * vocab..(l + 1) * vocab];
            for r in 0..span {
                let row = row_offset + block_start + r;
                let h = hidden_data[row * d + l];
                let slot =
                    &mut probs_chunk[(block_start + r) * vocab..(block_start + r + 1) * vocab];
                axpy_row(slot, h, t_row);
            }
        }
        ce_softmax_task(
            &mut probs_chunk[block_start * vocab..],
            &mut rows_chunk[block_start..block_start + span],
            row_offset + block_start,
            targets,
            dims,
            false,
        );
    }
}

/// Softmax statistics for one row partition: `probs` starts at row
/// `row_offset` and holds whole rows, `rows_chunk` mirrors those rows. Reads
/// the target logit, then rewrites the row with its exponentials. `fast`
/// selects the AVX2 exp/scan sweep (FMA tier only; the axpy tier keeps the
/// scalar sweep for bit-identity).
fn ce_softmax_task(
    probs: &mut [f32],
    rows_chunk: &mut [CeRowStat],
    row_offset: usize,
    targets: &[u32],
    dims: CeDims,
    fast: bool,
) {
    let vocab = dims.vocab;
    let bf16 = bf16_probs_enabled();
    for (r, stat) in rows_chunk.iter_mut().enumerate() {
        let row = row_offset + r;
        let slot = &mut probs[r * vocab..(r + 1) * vocab];
        let target_logit = slot[targets[row] as usize];
        let (max, mut sum) = if fast {
            // Safety: `fast` is only set when `fma_enabled()` probed
            // `avx2` and `fma`.
            if softmax_ilp4_enabled() {
                unsafe { softmax_avx2::softmax_row_ilp4(slot) }
            } else {
                unsafe { softmax_avx2::softmax_row(slot) }
            }
        } else {
            let mut max = f32::NEG_INFINITY;
            for &l in slot.iter() {
                if l > max {
                    max = l;
                }
            }
            let mut sum = 0.0f64;
            for value in slot.iter_mut() {
                let e = f32::exp(*value - max);
                *value = e;
                sum += f64::from(e);
            }
            (max, sum)
        };
        if bf16 {
            // bf16-probs arm: round the exponentials to bf16 FIRST, then
            // re-derive the sum from the rounded values, so the loss and the
            // cached probabilities the backward consumes share one
            // probability definition (one extra deterministic sweep per row;
            // its cost is part of arm B's measurement). `max` stays the
            // logit maximum - the rounding happens after the max shift, so
            // the largest rounded exponential is exactly 1.0 and the loss
            // formula `max + ln(sum) - target_logit` keeps its reference
            // point.
            for value in slot.iter_mut() {
                *value = round_to_bf16(*value);
            }
            sum = 0.0f64;
            for &value in slot.iter() {
                sum += f64::from(value);
            }
        }
        *stat = CeRowStat {
            max,
            sum,
            loss: f64::from(max) + sum.ln() - f64::from(target_logit),
        };
    }
}

/// Blocked backward for the fast path: probabilities come from the cached
/// forward exponentials instead of being recomputed. `ghidden` accumulates
/// j-outer / row-inner over row blocks (per-element accumulation order over
/// `j` unchanged from the streaming path, so it stays bit-identical);
/// `gtable` keeps the streaming path's vocab-row partition. The only
/// rounding difference to the streaming path is in `gtable`, whose
/// probabilities now come from the forward sweep (the streaming path
/// recomputes them from separately-reduced dot products).
fn ce_backward_blocked(
    hidden_data: &[f32],
    table_data: &[f32],
    targets: &[u32],
    stats: &[CeRowStat],
    row_scale: &[f64],
    probs: &[f32],
    dims: CeDims,
) -> (Vec<f32>, Vec<f32>) {
    let (n, d, vocab) = (dims.n, dims.d, dims.vocab);
    let mut ghidden = vec![0.0f32; n * d];
    const GHIDDEN_BLOCK_ROWS: usize = 128;
    if gemm::fma_enabled() {
        // FMA tier: ghidden = probs x table as one register-tiled nn product
        // (k over the full vocab), then the same per-row scale/shift. The
        // inverse is applied once per element instead of per accumulation
        // term, so rounding differs from the axpy tier.
        let mut raw = vec![0.0f32; n * d];
        gemm::batched_nn(&mut raw, probs, table_data, 1, n, vocab, d);
        for (i, row) in ghidden.chunks_mut(d).enumerate() {
            let scale = row_scale[i];
            let inverse = (1.0 / stats[i].sum) as f32;
            let target = targets[i] as usize;
            for (l, slot) in row.iter_mut().enumerate() {
                let w = raw[i * d + l] * inverse;
                *slot = (scale * f64::from(w - table_data[target * d + l])) as f32;
            }
        }
    } else {
        for_each_chunk_mut(&mut ghidden, GHIDDEN_BLOCK_ROWS * d, |start, chunk| {
            let row_start = start / d;
            let row_count = chunk.len() / d;
            let mut acc = vec![0.0f32; row_count * d];
            let mut j = 0;
            while j < vocab {
                let j_end = (j + 32).min(vocab);
                for r in 0..row_count {
                    let i = row_start + r;
                    let inverse = (1.0 / stats[i].sum) as f32;
                    let acc_row = &mut acc[r * d..(r + 1) * d];
                    for (offset, &e) in probs[i * vocab + j..i * vocab + j_end].iter().enumerate() {
                        let t_row = &table_data[(j + offset) * d..(j + offset + 1) * d];
                        axpy_row(acc_row, e * inverse, t_row);
                    }
                }
                j = j_end;
            }
            for r in 0..row_count {
                let i = row_start + r;
                let scale = row_scale[i];
                let target = targets[i] as usize;
                let target_row = &table_data[target * d..(target + 1) * d];
                let out = &mut chunk[r * d..(r + 1) * d];
                for (slot, (w, t)) in out
                    .iter_mut()
                    .zip(acc[r * d..(r + 1) * d].iter().zip(target_row))
                {
                    *slot = (scale * f64::from(w - t)) as f32;
                }
            }
        });
    }
    let mut gtable = vec![0.0f32; vocab * d];
    if gemm::fma_enabled() {
        // FMA tier: split the coefficient so the outer-product wgrad kernel
        // can consume `probs` directly: gtable[j, l] = sum_i p_ij * s_i *
        // h_i[l] (via a scaled hidden copy) minus the target scatter
        // sum_i s_i * h_i[l]. The coefficient rounding differs slightly
        // from the axpy tier (which folds (scale*p - delta) into one f32
        // before the multiply).
        let mut h_scaled = vec![0.0f32; n * d];
        for (i, row) in h_scaled.chunks_mut(d).enumerate() {
            let coef = (row_scale[i] / stats[i].sum) as f32;
            for (l, slot) in row.iter_mut().enumerate() {
                *slot = coef * hidden_data[i * d + l];
            }
        }
        if !(ce_nn_form_enabled()
            && gemm::ce_gtable_nn_form(&mut gtable, probs, &h_scaled, n, vocab, d))
        {
            gemm::batched_wgrad(&mut gtable, probs, &h_scaled, 1, n, vocab, d);
        }
        for i in 0..n {
            let target = targets[i] as usize;
            let g_row = &mut gtable[target * d..(target + 1) * d];
            let hidden_row = &hidden_data[i * d..(i + 1) * d];
            axpy_row(g_row, -(row_scale[i] as f32), hidden_row);
        }
    } else {
        for_each_chunk_mut(&mut gtable, 8 * d, |start, chunk| {
            let first_row = start / d;
            let row_count = chunk.len() / d;
            for r in 0..row_count {
                let g_row = &mut chunk[r * d..(r + 1) * d];
                for slot in g_row.iter_mut() {
                    *slot = 0.0;
                }
            }
            for i in 0..n {
                let hidden_row = &hidden_data[i * d..(i + 1) * d];
                let scale = row_scale[i];
                let target = targets[i] as usize;
                let inverse = (1.0 / stats[i].sum) as f32;
                let p_slice = &probs[i * vocab + first_row..i * vocab + first_row + row_count];
                for (r, &e) in p_slice.iter().enumerate() {
                    let j = first_row + r;
                    let p = e * inverse;
                    let delta = if j == target { scale } else { 0.0 };
                    let coefficient = (scale * f64::from(p) - delta) as f32;
                    let g_row = &mut chunk[r * d..(r + 1) * d];
                    axpy_row(g_row, coefficient, hidden_row);
                }
            }
        });
    }
    (ghidden, gtable)
}

/// Path F1 fused backward (flag `BYVA_TRAIN_FUSED_CE=1`, see
/// `docs/PATH_F_FUSED_CE_PROPOSAL.md`): one streaming pass over the f32
/// probability cache produces both gradients without materializing the full
/// `[vocab, n]` transpose. Rounding differs from [`ce_backward_blocked`]
/// only in the accumulation order of the two gradient GEMMs (fixed-width
/// column-block partials, added in ascending block order); parity against
/// the reference is governed by the harness gates (loss 5e-3 / weights
/// 1e-3). The per-row scale/shift and target scatter reuse the exact
/// arithmetic of the FMA tier above. Falls back to the legacy blocked path
/// when the FMA tier is off so `BYVA_TRAIN_SIMD=0` stays reachable.
#[allow(clippy::too_many_arguments)]
fn ce_backward_fused_columns(
    hidden_data: &[f32],
    table_data: &[f32],
    targets: &[u32],
    stats: &[CeRowStat],
    row_scale: &[f64],
    probs: &[f32],
    dims: CeDims,
) -> (Vec<f32>, Vec<f32>) {
    let (n, d, vocab) = (dims.n, dims.d, dims.vocab);
    let mut h_scaled = vec![0.0f32; n * d];
    for (i, row) in h_scaled.chunks_mut(d).enumerate() {
        let coef = (row_scale[i] / stats[i].sum) as f32;
        for (l, slot) in row.iter_mut().enumerate() {
            *slot = coef * hidden_data[i * d + l];
        }
    }
    let mut gtable = vec![0.0f32; vocab * d];
    let mut ghidden = vec![0.0f32; n * d];
    if !gemm::fused_ce_backward(
        &mut gtable,
        &mut ghidden,
        probs,
        table_data,
        &h_scaled,
        n,
        vocab,
        d,
    ) {
        return ce_backward_blocked(
            hidden_data,
            table_data,
            targets,
            stats,
            row_scale,
            probs,
            dims,
        );
    }
    // Same per-row scale/shift + target correction as the FMA tier of
    // [`ce_backward_blocked`]: the fused kernel writes the raw
    // `probs x table` product into `ghidden`.
    for (i, row) in ghidden.chunks_mut(d).enumerate() {
        let scale = row_scale[i];
        let inverse = (1.0 / stats[i].sum) as f32;
        let target = targets[i] as usize;
        for (l, slot) in row.iter_mut().enumerate() {
            let w = *slot * inverse;
            *slot = (scale * f64::from(w - table_data[target * d + l])) as f32;
        }
    }
    for i in 0..n {
        let target = targets[i] as usize;
        let g_row = &mut gtable[target * d..(target + 1) * d];
        let hidden_row = &hidden_data[i * d..(i + 1) * d];
        axpy_row(g_row, -(row_scale[i] as f32), hidden_row);
    }
    (ghidden, gtable)
}

fn ce_backward_blocked_bf16(
    hidden_data: &[f32],
    table_data: &[f32],
    targets: &[u32],
    stats: &[CeRowStat],
    row_scale: &[f64],
    probs: &[u16],
    dims: CeDims,
) -> (Vec<f32>, Vec<f32>) {
    let (n, d, vocab) = (dims.n, dims.d, dims.vocab);
    let mut ghidden = vec![0.0f32; n * d];
    const GHIDDEN_BLOCK_ROWS: usize = 128;
    if gemm::fma_enabled() {
        // FMA tier: ghidden = probs x table as one register-tiled nn product
        // (k over the full vocab), then the same per-row scale/shift. The
        // inverse is applied once per element instead of per accumulation
        // term, so rounding differs from the axpy tier.
        let mut raw = vec![0.0f32; n * d];
        gemm::batched_nn_bf16(&mut raw, probs, table_data, 1, n, vocab, d);
        for (i, row) in ghidden.chunks_mut(d).enumerate() {
            let scale = row_scale[i];
            let inverse = (1.0 / stats[i].sum) as f32;
            let target = targets[i] as usize;
            for (l, slot) in row.iter_mut().enumerate() {
                let w = raw[i * d + l] * inverse;
                *slot = (scale * f64::from(w - table_data[target * d + l])) as f32;
            }
        }
    } else {
        for_each_chunk_mut(&mut ghidden, GHIDDEN_BLOCK_ROWS * d, |start, chunk| {
            let row_start = start / d;
            let row_count = chunk.len() / d;
            let mut acc = vec![0.0f32; row_count * d];
            let mut j = 0;
            while j < vocab {
                let j_end = (j + 32).min(vocab);
                for r in 0..row_count {
                    let i = row_start + r;
                    let inverse = (1.0 / stats[i].sum) as f32;
                    let acc_row = &mut acc[r * d..(r + 1) * d];
                    for (offset, &bits) in
                        probs[i * vocab + j..i * vocab + j_end].iter().enumerate()
                    {
                        let e = gemm::widen_bf16(bits);
                        let t_row = &table_data[(j + offset) * d..(j + offset + 1) * d];
                        axpy_row(acc_row, e * inverse, t_row);
                    }
                }
                j = j_end;
            }
            for r in 0..row_count {
                let i = row_start + r;
                let scale = row_scale[i];
                let target = targets[i] as usize;
                let target_row = &table_data[target * d..(target + 1) * d];
                let out = &mut chunk[r * d..(r + 1) * d];
                for (slot, (w, t)) in out
                    .iter_mut()
                    .zip(acc[r * d..(r + 1) * d].iter().zip(target_row))
                {
                    *slot = (scale * f64::from(w - t)) as f32;
                }
            }
        });
    }
    let mut gtable = vec![0.0f32; vocab * d];
    if gemm::fma_enabled() {
        // FMA tier: split the coefficient so the outer-product wgrad kernel
        // can consume `probs` directly: gtable[j, l] = sum_i p_ij * s_i *
        // h_i[l] (via a scaled hidden copy) minus the target scatter
        // sum_i s_i * h_i[l]. The coefficient rounding differs slightly
        // from the axpy tier (which folds (scale*p - delta) into one f32
        // before the multiply).
        let mut h_scaled = vec![0.0f32; n * d];
        for (i, row) in h_scaled.chunks_mut(d).enumerate() {
            let coef = (row_scale[i] / stats[i].sum) as f32;
            for (l, slot) in row.iter_mut().enumerate() {
                *slot = coef * hidden_data[i * d + l];
            }
        }
        gemm::batched_wgrad_bf16(&mut gtable, probs, &h_scaled, 1, n, vocab, d);
        for i in 0..n {
            let target = targets[i] as usize;
            let g_row = &mut gtable[target * d..(target + 1) * d];
            let hidden_row = &hidden_data[i * d..(i + 1) * d];
            axpy_row(g_row, -(row_scale[i] as f32), hidden_row);
        }
    } else {
        for_each_chunk_mut(&mut gtable, 8 * d, |start, chunk| {
            let first_row = start / d;
            let row_count = chunk.len() / d;
            for r in 0..row_count {
                let g_row = &mut chunk[r * d..(r + 1) * d];
                for slot in g_row.iter_mut() {
                    *slot = 0.0;
                }
            }
            for i in 0..n {
                let hidden_row = &hidden_data[i * d..(i + 1) * d];
                let scale = row_scale[i];
                let target = targets[i] as usize;
                let inverse = (1.0 / stats[i].sum) as f32;
                let p_slice = &probs[i * vocab + first_row..i * vocab + first_row + row_count];
                let p_wide: Vec<f32> = p_slice.iter().map(|&bits| gemm::widen_bf16(bits)).collect();
                let p_slice: &[f32] = &p_wide;
                for (r, &e) in p_slice.iter().enumerate() {
                    let j = first_row + r;
                    let p = e * inverse;
                    let delta = if j == target { scale } else { 0.0 };
                    let coefficient = (scale * f64::from(p) - delta) as f32;
                    let g_row = &mut chunk[r * d..(r + 1) * d];
                    axpy_row(g_row, coefficient, hidden_row);
                }
            }
        });
    }
    (ghidden, gtable)
}

struct Node {
    value: Tensor,
    grad: Option<Vec<f32>>,
    op: Op,
    inputs: Vec<NodeId>,
}

/// A single-use computation tape. Nodes are appended in forward order, which
/// is a topological order, so the backward pass is a reverse scan.
#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
}

impl Graph {
    /// Creates an empty tape.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a leaf node (input or parameter) with the given shape and data.
    pub fn leaf(&mut self, shape: &[usize], data: Vec<f32>) -> Result<NodeId, AutodiffError> {
        let value = Tensor::from_vec(shape, data)?;
        Ok(self.push(Node {
            value,
            grad: None,
            op: Op::Leaf,
            inputs: Vec::new(),
        }))
    }

    /// Adds a leaf node from an existing tensor.
    pub fn leaf_tensor(&mut self, value: Tensor) -> Result<NodeId, AutodiffError> {
        Ok(self.push(Node {
            value,
            grad: None,
            op: Op::Leaf,
            inputs: Vec::new(),
        }))
    }

    /// Moves a leaf node's value buffer back out (arena reuse, TB4): the
    /// node is left with an empty `[0]` tensor and must not be read or
    /// differentiated afterwards. Returns `None` for non-leaf nodes.
    pub fn take_leaf_data(&mut self, id: NodeId) -> Result<Option<Vec<f32>>, AutodiffError> {
        let node = self
            .nodes
            .get_mut(id.index())
            .ok_or(AutodiffError::UnknownNode { index: id.index() })?;
        if !matches!(node.op, Op::Leaf) {
            return Ok(None);
        }
        let empty = Tensor::zeros(&[0])
            .unwrap_or_else(|_| Tensor::from_vec(&[], Vec::new()).expect("empty tensor is valid"));
        let value = std::mem::replace(&mut node.value, empty);
        Ok(Some(value.into_inner()))
    }

    /// 2-D matrix product `a [m, k] x b [k, n] -> [m, n]`, f64 accumulation.
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, AutodiffError> {
        let (a_shape, b_shape) = self.two_shapes(a, b)?;
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return Err(AutodiffError::OpValidation {
                op: "matmul",
                reason: format!(
                    "both inputs must be rank 2, found {:?} and {:?}",
                    a_shape, b_shape
                ),
            });
        }
        if a_shape[1] != b_shape[0] {
            return Err(AutodiffError::OpValidation {
                op: "matmul",
                reason: format!("inner dimensions differ: {} vs {}", a_shape[1], b_shape[0]),
            });
        }
        let (m, k) = (a_shape[0], a_shape[1]);
        let n = b_shape[1];
        let a_data = self.data_ref(a)?;
        let b_data = self.data_ref(b)?;
        let mut out = vec![0.0f32; m * n];
        batched_nn_rows(&mut out, a_data, b_data, 1, m, k, n);
        self.push_output(Op::MatMul, vec![a, b], &[m, n], out)
    }

    /// Elementwise sum of two same-shape tensors.
    pub fn add(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, AutodiffError> {
        let (a_shape, b_shape) = self.two_shapes(a, b)?;
        if a_shape != b_shape {
            return Err(AutodiffError::ShapeMismatch {
                op: "add",
                expected: a_shape.clone(),
                found: b_shape,
            });
        }
        let a_data = self.data(a)?;
        let b_data = self.data(b)?;
        let out: Vec<f32> = a_data.iter().zip(b_data).map(|(x, y)| x + y).collect();
        self.push_output(Op::Add, vec![a, b], &a_shape, out)
    }

    /// Elementwise product of two same-shape tensors.
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, AutodiffError> {
        let (a_shape, b_shape) = self.two_shapes(a, b)?;
        if a_shape != b_shape {
            return Err(AutodiffError::ShapeMismatch {
                op: "mul",
                expected: a_shape.clone(),
                found: b_shape,
            });
        }
        let a_data = self.data(a)?;
        let b_data = self.data(b)?;
        let out: Vec<f32> = a_data.iter().zip(b_data).map(|(x, y)| x * y).collect();
        self.push_output(Op::Mul, vec![a, b], &a_shape, out)
    }

    /// Sums all elements into a scalar.
    pub fn sum(&mut self, x: NodeId) -> Result<NodeId, AutodiffError> {
        let total: f64 = self.data(x)?.iter().map(|&v| f64::from(v)).sum();
        self.push_output(Op::Sum, vec![x], &[], vec![total as f32])
    }

    /// Adds `rows [s, d]` to every block of `x [b * s, d]` treated as
    /// row-major `[b, s, d]`: `y[(b, s_i)] = x[(b, s_i)] + rows[s_i]`.
    /// Used for learned position embeddings.
    pub fn add_broadcast_rows(&mut self, x: NodeId, rows: NodeId) -> Result<NodeId, AutodiffError> {
        let (x_shape, rows_shape) = self.two_shapes(x, rows)?;
        if x_shape.len() != 2 || rows_shape.len() != 2 {
            return Err(AutodiffError::OpValidation {
                op: "add_broadcast_rows",
                reason: format!(
                    "both inputs must be rank 2, found {:?} and {:?}",
                    x_shape, rows_shape
                ),
            });
        }
        if x_shape[1] != rows_shape[1] {
            return Err(AutodiffError::OpValidation {
                op: "add_broadcast_rows",
                reason: format!("column counts differ: {} vs {}", x_shape[1], rows_shape[1]),
            });
        }
        if rows_shape[0] == 0 || x_shape[0] % rows_shape[0] != 0 {
            return Err(AutodiffError::OpValidation {
                op: "add_broadcast_rows",
                reason: format!(
                    "row count {} is not a positive multiple of {}",
                    x_shape[0], rows_shape[0]
                ),
            });
        }
        let s = rows_shape[0];
        let cols = rows_shape[1];
        let mut out = self.data(x)?;
        let rows_data = self.data(rows)?;
        for (index, chunk) in out.chunks_mut(cols).enumerate() {
            let row_index = index % s;
            for (slot, &value) in chunk.iter_mut().zip(&rows_data[row_index * cols..]) {
                *slot += value;
            }
        }
        self.push_output(Op::AddBroadcastRows, vec![x, rows], &x_shape, out)
    }

    /// Multiplies every element by a constant.
    pub fn mul_scalar(&mut self, x: NodeId, c: f32) -> Result<NodeId, AutodiffError> {
        let shape = self.shape(x)?;
        let out: Vec<f32> = self.data(x)?.iter().map(|&v| v * c).collect();
        self.push_output(Op::MulScalar { c }, vec![x], &shape, out)
    }

    /// Reinterprets the same elements under a new shape (row-major).
    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> Result<NodeId, AutodiffError> {
        let value = self.node(x.index())?.value.reshape(shape)?;
        let out_shape = value.shape().to_vec();
        if reshape_single_copy_enabled() {
            self.push_output(Op::Reshape, vec![x], &out_shape, value.into_inner())
        } else {
            let out = value.data().to_vec();
            self.push_output(Op::Reshape, vec![x], &out_shape, out)
        }
    }

    /// Embedding lookup: `table [v, d]` with `ids [n]` -> `[n, d]`.
    /// Gradients scatter-add back into the table.
    pub fn embed(&mut self, table: NodeId, ids: &[u32]) -> Result<NodeId, AutodiffError> {
        let table_shape = self.shape(table)?;
        if table_shape.len() != 2 {
            return Err(AutodiffError::OpValidation {
                op: "embed",
                reason: format!("table must be rank 2, found {:?}", table_shape),
            });
        }
        let vocab = table_shape[0];
        for &id in ids {
            if id as usize >= vocab {
                return Err(AutodiffError::OpValidation {
                    op: "embed",
                    reason: format!("token id {} is out of range for vocab {}", id, vocab),
                });
            }
        }
        let d = table_shape[1];
        let table_data = self.data(table)?;
        let mut out = vec![0.0f32; ids.len() * d];
        for (row, &id) in ids.iter().enumerate() {
            let source = id as usize * d;
            out[row * d..(row + 1) * d].copy_from_slice(&table_data[source..source + d]);
        }
        let out_shape = vec![ids.len(), d];
        self.push_output(
            Op::Embed { ids: ids.to_vec() },
            vec![table],
            &out_shape,
            out,
        )
    }

    /// Selects a contiguous block of columns: `x [n, cols]` -> `[n, ncols]`.
    /// Used to split the fused QKV projection.
    pub fn slice_cols(
        &mut self,
        x: NodeId,
        start: usize,
        ncols: usize,
    ) -> Result<NodeId, AutodiffError> {
        let shape = self.shape(x)?;
        if shape.len() != 2 {
            return Err(AutodiffError::OpValidation {
                op: "slice_cols",
                reason: format!("input must be rank 2, found {:?}", shape),
            });
        }
        if start + ncols > shape[1] {
            return Err(AutodiffError::OpValidation {
                op: "slice_cols",
                reason: format!(
                    "column range {}..{} exceeds width {}",
                    start,
                    start + ncols,
                    shape[1]
                ),
            });
        }
        let (rows, cols) = (shape[0], shape[1]);
        let x_data = self.data(x)?;
        let mut out = vec![0.0f32; rows * ncols];
        for (out_row, in_row) in out.chunks_mut(ncols).zip(x_data.chunks(cols)) {
            out_row.copy_from_slice(&in_row[start..start + ncols]);
        }
        let out_shape = vec![rows, ncols];
        self.push_output(Op::SliceCols { start, ncols }, vec![x], &out_shape, out)
    }

    /// Reorders `x [b, s, h, hd]` into per-head matrices `[b * h, s, hd]`.
    pub fn heads_to_rows(&mut self, x: NodeId, heads: usize) -> Result<NodeId, AutodiffError> {
        let shape = self.shape(x)?;
        if shape.len() != 4 {
            return Err(AutodiffError::OpValidation {
                op: "heads_to_rows",
                reason: format!("input must be rank 4, found {:?}", shape),
            });
        }
        if shape[2] != heads {
            return Err(AutodiffError::ShapeMismatch {
                op: "heads_to_rows",
                expected: vec![shape[0], shape[1], heads, shape[3]],
                found: shape.clone(),
            });
        }
        let (b, s, h, hd) = (shape[0], shape[1], shape[2], shape[3]);
        let x_data = self.data(x)?;
        let mut out = vec![0.0f32; b * s * h * hd];
        for bi in 0..b {
            for hi in 0..h {
                for si in 0..s {
                    let source = ((bi * s + si) * h + hi) * hd;
                    let target = ((bi * h + hi) * s + si) * hd;
                    out[target..target + hd].copy_from_slice(&x_data[source..source + hd]);
                }
            }
        }
        let out_shape = vec![b * h, s, hd];
        self.push_output(Op::HeadsToRows, vec![x], &out_shape, out)
    }

    /// Inverse of `heads_to_rows`: `[b * h, s, hd]` -> `[b, s, h, hd]`.
    pub fn rows_to_heads(&mut self, x: NodeId, heads: usize) -> Result<NodeId, AutodiffError> {
        let shape = self.shape(x)?;
        if shape.len() != 3 {
            return Err(AutodiffError::OpValidation {
                op: "rows_to_heads",
                reason: format!("input must be rank 3, found {:?}", shape),
            });
        }
        if heads == 0 || shape[0] % heads != 0 {
            return Err(AutodiffError::OpValidation {
                op: "rows_to_heads",
                reason: format!(
                    "batch {} is not a positive multiple of heads {}",
                    shape[0], heads
                ),
            });
        }
        let b = shape[0] / heads;
        let (s, hd) = (shape[1], shape[2]);
        let x_data = self.data(x)?;
        let mut out = vec![0.0f32; b * s * heads * hd];
        for bi in 0..b {
            for hi in 0..heads {
                for si in 0..s {
                    let source = ((bi * heads + hi) * s + si) * hd;
                    let target = ((bi * s + si) * heads + hi) * hd;
                    out[target..target + hd].copy_from_slice(&x_data[source..source + hd]);
                }
            }
        }
        let out_shape = vec![b, s, heads, hd];
        self.push_output(Op::RowsToHeads { heads }, vec![x], &out_shape, out)
    }

    /// Per-batch `a [b, m, k] x b [b, n, k]^T -> [b, m, n]` (Q x K^T).
    pub fn batched_matmul_nt(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, AutodiffError> {
        let (a_shape, b_shape) = self.two_shapes(a, b)?;
        if a_shape.len() != 3 || b_shape.len() != 3 || a_shape[0] != b_shape[0] {
            return Err(AutodiffError::OpValidation {
                op: "batched_matmul_nt",
                reason: format!(
                    "both inputs must be rank 3 with equal batch, found {:?} and {:?}",
                    a_shape, b_shape
                ),
            });
        }
        if a_shape[2] != b_shape[2] {
            return Err(AutodiffError::OpValidation {
                op: "batched_matmul_nt",
                reason: format!("inner dimensions differ: {} vs {}", a_shape[2], b_shape[2]),
            });
        }
        let (batches, m, k) = (a_shape[0], a_shape[1], a_shape[2]);
        let n = b_shape[1];
        let a_data = self.data_ref(a)?;
        let b_data = self.data_ref(b)?;
        let mut out = vec![0.0f32; batches * m * n];
        batched_nt_rows(&mut out, a_data, b_data, batches, m, n, k);
        let out_shape = vec![batches, m, n];
        self.push_output(Op::BatchedMatMulNT, vec![a, b], &out_shape, out)
    }

    /// Per-batch `a [b, m, k] x b [b, k, n] -> [b, m, n]` (probs x V).
    pub fn batched_matmul_nn(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, AutodiffError> {
        let (a_shape, b_shape) = self.two_shapes(a, b)?;
        if a_shape.len() != 3 || b_shape.len() != 3 || a_shape[0] != b_shape[0] {
            return Err(AutodiffError::OpValidation {
                op: "batched_matmul_nn",
                reason: format!(
                    "both inputs must be rank 3 with equal batch, found {:?} and {:?}",
                    a_shape, b_shape
                ),
            });
        }
        if a_shape[2] != b_shape[1] {
            return Err(AutodiffError::OpValidation {
                op: "batched_matmul_nn",
                reason: format!("inner dimensions differ: {} vs {}", a_shape[2], b_shape[1]),
            });
        }
        let (batches, m, k) = (a_shape[0], a_shape[1], a_shape[2]);
        let n = b_shape[2];
        let a_data = self.data_ref(a)?;
        let b_data = self.data_ref(b)?;
        let mut out = vec![0.0f32; batches * m * n];
        batched_nn_rows(&mut out, a_data, b_data, batches, m, k, n);
        let out_shape = vec![batches, m, n];
        self.push_output(Op::BatchedMatMulNN, vec![a, b], &out_shape, out)
    }

    /// Numerically stable softmax over the causal prefix of each row of
    /// `x [b, s, s]`: row `i` normalizes only positions `j <= i`; masked
    /// positions get exactly zero on both forward and backward, regardless
    /// of their input values.
    pub fn causal_softmax(&mut self, x: NodeId) -> Result<NodeId, AutodiffError> {
        let shape = self.shape(x)?;
        if shape.len() != 3 || shape[1] != shape[2] {
            return Err(AutodiffError::OpValidation {
                op: "causal_softmax",
                reason: format!("input must be rank 3 with square rows, found {:?}", shape),
            });
        }
        if shape[1] == 0 {
            return Err(AutodiffError::OpValidation {
                op: "causal_softmax",
                reason: "sequence length must be positive".to_string(),
            });
        }
        let (batches, seq) = (shape[0], shape[1]);
        let x_data = self.data(x)?;
        let mut out = vec![0.0f32; batches * seq * seq];
        // Rows are mutually independent (each row reads only its own prefix),
        // so the row loop can be chunk-parallel without changing any value;
        // the AVX2 tier swaps `f32::exp` for the degree-5 polynomial inside
        // the usual tolerance gates.
        let fast = cfg!(target_arch = "x86_64") && gemm::fma_enabled();
        for_each_chunk_mut(&mut out, seq, |start, chunk| {
            let first_row = start / seq;
            for (r, out_row) in chunk.chunks_mut(seq).enumerate() {
                let row = first_row + r;
                let i = row % seq;
                let prefix = i + 1;
                let src = &x_data[row * seq..row * seq + seq];
                if fast {
                    // Safety: `fast` is only set when `fma_enabled()` probed
                    // `avx2` and `fma`; `src`/`out_row` are disjoint rows.
                    unsafe { softmax_avx2::causal_softmax_prefix(out_row, src, prefix) };
                } else {
                    let mut max = f32::NEG_INFINITY;
                    for &value in &src[..prefix] {
                        if value > max {
                            max = value;
                        }
                    }
                    let mut total = 0.0f64;
                    for (j, slot) in out_row[..prefix].iter_mut().enumerate() {
                        let e = f32::exp(src[j] - max);
                        *slot = e;
                        total += f64::from(e);
                    }
                    let inverse = 1.0 / total as f32;
                    for slot in out_row[..prefix].iter_mut() {
                        *slot *= inverse;
                    }
                }
            }
        });
        self.push_output(Op::CausalSoftMax, vec![x], &shape, out)
    }

    /// Pre-norm layer normalization over the last dimension of `x [n, d]`
    /// with learnable `gain [d]` and `bias [d]`. Statistics are accumulated
    /// in f64, matching the Phase 5 runtime.
    pub fn layer_norm(
        &mut self,
        x: NodeId,
        gain: NodeId,
        bias: NodeId,
        eps: f32,
    ) -> Result<NodeId, AutodiffError> {
        let (x_shape, gain_shape) = self.two_shapes(x, gain)?;
        let bias_shape = self.shape(bias)?;
        if x_shape.len() != 2 {
            return Err(AutodiffError::OpValidation {
                op: "layer_norm",
                reason: format!("input must be rank 2, found {:?}", x_shape),
            });
        }
        if gain_shape != bias_shape {
            return Err(AutodiffError::ShapeMismatch {
                op: "layer_norm",
                expected: gain_shape.clone(),
                found: bias_shape,
            });
        }
        let d = x_shape[1];
        if gain_shape.len() != 1 || gain_shape[0] != d {
            return Err(AutodiffError::OpValidation {
                op: "layer_norm",
                reason: format!("gain/bias must have length {}, found {:?}", d, gain_shape),
            });
        }
        let n = x_shape[0];
        let x_data = self.data(x)?;
        let gain_data = self.data(gain)?;
        let bias_data = self.data(bias)?;
        let mut out = vec![0.0f32; n * d];
        #[cfg(target_arch = "x86_64")]
        if ln_avx2_fast() && simd_enabled() {
            crate::ln_avx2::layer_norm_forward(
                &x_data, &gain_data, &bias_data, n, d, eps, &mut out,
            );
            return self.push_output(Op::LayerNorm { eps }, vec![x, gain, bias], &x_shape, out);
        }
        for i in 0..n {
            let row = &x_data[i * d..(i + 1) * d];
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
            let variance = row
                .iter()
                .map(|&v| {
                    let centered = f64::from(v) - mean;
                    centered * centered
                })
                .sum::<f64>()
                / d as f64;
            let inverse_std = 1.0 / f64::sqrt(variance + f64::from(eps));
            for (j, slot) in out[i * d..(i + 1) * d].iter_mut().enumerate() {
                let normalized = (f64::from(row[j]) - mean) * inverse_std;
                *slot = (normalized * f64::from(gain_data[j]) + f64::from(bias_data[j])) as f32;
            }
        }
        self.push_output(Op::LayerNorm { eps }, vec![x, gain, bias], &x_shape, out)
    }

    /// Exact-erf GELU matching `torch.nn.GELU()` (elementwise). In the FMA
    /// tier the sweep runs through the AVX2 kernels (`gelu_avx2`, A&S erf
    /// ~1.5e-7); the scalar reference path stays reachable via the tier
    /// gates for bit-compatibility.
    pub fn gelu(&mut self, x: NodeId) -> Result<NodeId, AutodiffError> {
        let shape = self.shape(x)?;
        let mut out = self.data(x)?;
        if gelu_fast() {
            for_each_chunk_mut(&mut out, 8192, |_start, chunk| {
                // Safety: `gelu_fast` guarantees the avx2+fma probe passed.
                unsafe { gelu_avx2::gelu_slice(chunk) };
            });
        } else {
            for_each_chunk_mut(&mut out, 8192, |_start, chunk| {
                for slot in chunk.iter_mut() {
                    *slot = gelu(*slot);
                }
            });
        }
        self.push_output(Op::Gelu, vec![x], &shape, out)
    }

    /// Tied-logit-free softmax cross-entropy (K2): computes
    /// `logits = hidden @ table^T` and the mean cross-entropy against
    /// `targets`. The streaming path materializes one `[vocab]` row of
    /// logits at a time; on AVX2 hardware with a bounded cache budget the
    /// blocked fast path caches the per-row exponentials instead (see
    /// `fast_ce_active`). Gradients flow to both `hidden` and `table`;
    /// `targets` is a constant.
    pub fn cross_entropy_tied(
        &mut self,
        hidden: NodeId,
        table: NodeId,
        targets: &[u32],
    ) -> Result<NodeId, AutodiffError> {
        let (n, d, vocab) = validate_ce_inputs(self, hidden, table, targets, "cross_entropy_tied")?;
        let hidden_data = self.data_ref(hidden)?;
        let table_data = self.data_ref(table)?;
        let dims = CeDims { n, d, vocab };
        let (rows, probs) = ce_forward(hidden_data, table_data, targets, dims);
        let total: f64 = rows.iter().map(|row| row.loss).sum();
        let loss = (total / n as f64) as f32;
        self.push_output(
            Op::CrossEntropyTied {
                targets: targets.to_vec(),
                stats: rows,
                probs,
            },
            vec![hidden, table],
            &[],
            vec![loss],
        )
    }

    /// Tied-logit-free softmax cross-entropy with per-row weights: the loss
    /// is `sum(loss_i * w_i) / sum(w_i)`, so positions weighted `0.0` are
    /// fully excluded from the loss and from the gradients (Phase 6 SFT:
    /// loss on response tokens only). Weights must be finite and
    /// non-negative; an all-zero batch yields loss `0.0` and zero gradients.
    pub fn cross_entropy_tied_masked(
        &mut self,
        hidden: NodeId,
        table: NodeId,
        targets: &[u32],
        weights: &[f32],
    ) -> Result<NodeId, AutodiffError> {
        let (n, d, vocab) =
            validate_ce_inputs(self, hidden, table, targets, "cross_entropy_tied_masked")?;
        if weights.len() != n {
            return Err(AutodiffError::OpValidation {
                op: "cross_entropy_tied_masked",
                reason: format!("{} weights for {} rows", weights.len(), n),
            });
        }
        for (index, &weight) in weights.iter().enumerate() {
            if !weight.is_finite() || weight < 0.0 {
                return Err(AutodiffError::OpValidation {
                    op: "cross_entropy_tied_masked",
                    reason: format!(
                        "weight {index} must be finite and non-negative, found {weight}"
                    ),
                });
            }
        }
        let weight_sum: f64 = weights.iter().map(|&weight| f64::from(weight)).sum();
        let hidden_data = self.data_ref(hidden)?;
        let table_data = self.data_ref(table)?;
        let dims = CeDims { n, d, vocab };
        let (rows, probs) = ce_forward(hidden_data, table_data, targets, dims);
        let total: f64 = rows
            .iter()
            .zip(weights)
            .map(|(row, &weight)| row.loss * f64::from(weight))
            .sum();
        let loss = if weight_sum > 0.0 {
            (total / weight_sum) as f32
        } else {
            0.0
        };
        self.push_output(
            Op::CrossEntropyTiedMasked {
                targets: targets.to_vec(),
                stats: rows,
                probs,
                weights: weights.to_vec(),
                weight_sum,
            },
            vec![hidden, table],
            &[],
            vec![loss],
        )
    }

    /// The forward value of a node.
    pub fn value(&self, id: NodeId) -> Result<&Tensor, AutodiffError> {
        Ok(&self.node(id.index())?.value)
    }

    /// The accumulated gradient of a node after `backward`, if it
    /// contributes to the loss.
    pub fn grad(&self, id: NodeId) -> Result<Option<&[f32]>, AutodiffError> {
        Ok(self.node(id.index())?.grad.as_deref())
    }

    /// Runs the reverse pass from a scalar loss node, accumulating
    /// gradients into every contributing node.
    pub fn backward(&mut self, root: NodeId) -> Result<(), AutodiffError> {
        let root_index = root.index();
        {
            let node = self.node(root_index)?;
            if !node.value.shape().is_empty() {
                return Err(AutodiffError::NotScalar {
                    found: node.value.shape().to_vec(),
                });
            }
        }
        self.nodes[root_index].grad = Some(vec![1.0]);
        for index in (0..self.nodes.len()).rev() {
            if self.nodes[index].grad.is_none() {
                continue;
            }
            self.propagate(index)?;
        }
        Ok(())
    }

    fn propagate(&mut self, index: usize) -> Result<(), AutodiffError> {
        let op = self.nodes[index].op.clone();
        // Take (not clone): a node's grad is fully consumed by its own
        // propagate step - its consumers (higher indices) already ran in the
        // reverse loop and never write it again - so moving the buffer out
        // avoids a full gradient copy per node. Backward runs exactly once
        // per graph (the trainer builds one graph per step).
        let gy: Vec<f32> = self.nodes[index].grad.take().unwrap_or_default();
        let inputs = self.nodes[index].inputs.clone();
        match op {
            Op::Leaf => {
                // A leaf's gradient IS the requested output - nothing to
                // propagate, so put the taken buffer back for `grad()`.
                self.nodes[index].grad = Some(gy);
            }
            Op::MatMul => {
                let a = self.data_ref(inputs[0])?;
                let b = self.data_ref(inputs[1])?;
                let a_shape = self.shape(inputs[0])?;
                let n = self.shape(inputs[1])?[1];
                let (m, k) = (a_shape[0], a_shape[1]);
                let mut ga = vec![0.0f32; m * k];
                let mut gb = vec![0.0f32; k * n];
                batched_nn_backward_rows(&mut ga, &mut gb, &gy, a, b, m, k, n);
                self.acc_move(inputs[0], ga)?;
                self.acc_move(inputs[1], gb)?;
            }
            Op::Add => {
                self.acc(inputs[0], &gy)?;
                self.acc(inputs[1], &gy)?;
            }
            Op::Mul => {
                let a = self.data(inputs[0])?;
                let b = self.data(inputs[1])?;
                let mut gx = vec![0.0f32; a.len()];
                let mut gw = vec![0.0f32; a.len()];
                for i in 0..a.len() {
                    gx[i] = gy[i] * b[i];
                    gw[i] = gy[i] * a[i];
                }
                self.acc_move(inputs[0], gx)?;
                self.acc_move(inputs[1], gw)?;
            }
            Op::Sum => {
                let count = self.node(inputs[0].index())?.value.len();
                let gx = vec![gy[0]; count];
                self.acc_move(inputs[0], gx)?;
            }
            Op::AddBroadcastRows => {
                let rows_shape = self.shape(inputs[1])?;
                let (s, cols) = (rows_shape[0], rows_shape[1]);
                let mut grows = vec![0.0f32; s * cols];
                for (index_in, &value) in gy.iter().enumerate() {
                    grows[(index_in / cols) % s * cols + index_in % cols] += value;
                }
                self.acc(inputs[0], &gy)?;
                self.acc_move(inputs[1], grows)?;
            }
            Op::MulScalar { c } => {
                let gx: Vec<f32> = gy.iter().map(|&g| g * c).collect();
                self.acc_move(inputs[0], gx)?;
            }
            Op::Reshape => {
                // Reshape is a no-op on flat data, so the taken gradient
                // buffer IS the input gradient: store it directly (zero
                // copies) instead of cloning through a temporary Tensor.
                self.acc_move(inputs[0], gy)?;
            }
            Op::Embed { ids } => {
                let table_shape = self.shape(inputs[0])?;
                let (vocab, d) = (table_shape[0], table_shape[1]);
                let mut gtable = vec![0.0f32; vocab * d];
                for (row, &id) in ids.iter().enumerate() {
                    let target = id as usize * d;
                    for (offset, &value) in gy[row * d..(row + 1) * d].iter().enumerate() {
                        gtable[target + offset] += value;
                    }
                }
                self.acc_move(inputs[0], gtable)?;
            }
            Op::SliceCols { start, ncols } => {
                let in_shape = self.shape(inputs[0])?;
                let cols = in_shape[1];
                let mut gx = vec![0.0f32; in_shape[0] * cols];
                for (row, out_row) in gy.chunks(ncols).enumerate() {
                    gx[row * cols + start..row * cols + start + ncols].copy_from_slice(out_row);
                }
                self.acc_move(inputs[0], gx)?;
            }
            Op::HeadsToRows => {
                let in_shape = self.shape(inputs[0])?;
                let (b, s, h, hd) = (in_shape[0], in_shape[1], in_shape[2], in_shape[3]);
                let mut gx = vec![0.0f32; b * s * h * hd];
                for bi in 0..b {
                    for hi in 0..h {
                        for si in 0..s {
                            let source = ((bi * h + hi) * s + si) * hd;
                            let target = ((bi * s + si) * h + hi) * hd;
                            gx[target..target + hd].copy_from_slice(&gy[source..source + hd]);
                        }
                    }
                }
                self.acc_move(inputs[0], gx)?;
            }
            Op::RowsToHeads { heads } => {
                let in_shape = self.shape(inputs[0])?;
                let b = in_shape[0] / heads;
                let (s, hd) = (in_shape[1], in_shape[2]);
                let mut gx = vec![0.0f32; b * s * heads * hd];
                for bi in 0..b {
                    for si in 0..s {
                        for hi in 0..heads {
                            let source = ((bi * s + si) * heads + hi) * hd;
                            let target = ((bi * heads + hi) * s + si) * hd;
                            gx[target..target + hd].copy_from_slice(&gy[source..source + hd]);
                        }
                    }
                }
                self.acc_move(inputs[0], gx)?;
            }
            Op::BatchedMatMulNT => {
                let a = self.data_ref(inputs[0])?;
                let b = self.data_ref(inputs[1])?;
                let a_shape = self.shape(inputs[0])?;
                let b_shape = self.shape(inputs[1])?;
                let (batches, m, k) = (a_shape[0], a_shape[1], a_shape[2]);
                let n = b_shape[1];
                let mut ga = vec![0.0f32; batches * m * k];
                let mut gb = vec![0.0f32; batches * n * k];
                batched_nt_backward_rows(&mut ga, &mut gb, &gy, a, b, m, n, k);
                self.acc_move(inputs[0], ga)?;
                self.acc_move(inputs[1], gb)?;
            }
            Op::BatchedMatMulNN => {
                let a = self.data_ref(inputs[0])?;
                let b = self.data_ref(inputs[1])?;
                let a_shape = self.shape(inputs[0])?;
                let b_shape = self.shape(inputs[1])?;
                let (batches, m, k) = (a_shape[0], a_shape[1], a_shape[2]);
                let n = b_shape[2];
                let mut ga = vec![0.0f32; batches * m * k];
                let mut gb = vec![0.0f32; batches * k * n];
                batched_nn_backward_rows(&mut ga, &mut gb, &gy, a, b, m, k, n);
                self.acc_move(inputs[0], ga)?;
                self.acc_move(inputs[1], gb)?;
            }
            Op::CausalSoftMax => {
                let shape = self.shape(inputs[0])?;
                let (batches, seq) = (shape[0], shape[1]);
                let y = self.data(NodeId { index })?;
                let mut gx = vec![0.0f32; batches * seq * seq];
                // Measured non-win (kept as a record): AVX2-izing and row-
                // parallelizing this backward did not improve the trainer -
                // the op's cost is dominated by graph overhead (the gx
                // allocation, the grad-accumulate copy, the Sum backward
                // fill), ~6 ns/element regardless of tier or parallelism.
                // The scalar loop stays.
                for o in 0..batches {
                    for i in 0..seq {
                        let base = (o * seq + i) * seq;
                        let gy_row = &gy[base..base + seq];
                        let y_row = &y[base..base + seq];
                        let gx_row = &mut gx[base..base + seq];
                        let mut dot = 0.0f64;
                        for j in 0..=i {
                            dot += f64::from(gy_row[j]) * f64::from(y_row[j]);
                        }
                        let dot = dot as f32;
                        for j in 0..=i {
                            gx_row[j] = y_row[j] * (gy_row[j] - dot);
                        }
                    }
                }
                self.acc_move(inputs[0], gx)?;
            }
            Op::LayerNorm { eps } => {
                let x = self.data(inputs[0])?;
                let gain = self.data(inputs[1])?;
                let x_shape = self.shape(inputs[0])?;
                let (n, d) = (x_shape[0], x_shape[1]);
                let mut gx = vec![0.0f32; n * d];
                #[cfg(target_arch = "x86_64")]
                if ln_avx2_fast() && simd_enabled() {
                    let (dgain, dbias) =
                        crate::ln_avx2::layer_norm_backward(&x, &gy, &gain, n, d, eps, &mut gx);
                    self.acc_move(inputs[0], gx)?;
                    self.acc_move(inputs[1], dgain)?;
                    self.acc_move(inputs[2], dbias)?;
                    return Ok(());
                }
                let mut dgain = vec![0.0f64; d];
                let mut dbias = vec![0.0f64; d];
                for i in 0..n {
                    let row = &x[i * d..(i + 1) * d];
                    let gy_row = &gy[i * d..(i + 1) * d];
                    let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
                    let variance = row
                        .iter()
                        .map(|&v| {
                            let centered = f64::from(v) - mean;
                            centered * centered
                        })
                        .sum::<f64>()
                        / d as f64;
                    let inverse_std = 1.0 / f64::sqrt(variance + f64::from(eps));
                    let mut dvar = 0.0f64;
                    let mut sum_dxhat = 0.0f64;
                    let mut sum_centered = 0.0f64;
                    for j in 0..d {
                        let dxhat = f64::from(gy_row[j]) * f64::from(gain[j]);
                        let centered = f64::from(row[j]) - mean;
                        dvar += dxhat * centered * -0.5 * inverse_std * inverse_std * inverse_std;
                        sum_dxhat += dxhat;
                        sum_centered += centered;
                    }
                    let dmu = -sum_dxhat * inverse_std - 2.0 / d as f64 * dvar * sum_centered;
                    for j in 0..d {
                        let dxhat = f64::from(gy_row[j]) * f64::from(gain[j]);
                        let centered = f64::from(row[j]) - mean;
                        gx[i * d + j] = (dxhat * inverse_std
                            + 2.0 * dvar * centered / d as f64
                            + dmu / d as f64) as f32;
                        dgain[j] += f64::from(gy_row[j]) * centered * inverse_std;
                        dbias[j] += f64::from(gy_row[j]);
                    }
                }
                let dgain: Vec<f32> = dgain.iter().map(|&v| v as f32).collect();
                let dbias: Vec<f32> = dbias.iter().map(|&v| v as f32).collect();
                self.acc_move(inputs[0], gx)?;
                self.acc_move(inputs[1], dgain)?;
                self.acc_move(inputs[2], dbias)?;
            }
            Op::Gelu => {
                let x = self.data_ref(inputs[0])?;
                let mut gx = vec![0.0f32; x.len()];
                if gelu_fast() {
                    for_each_chunk_mut(&mut gx, 8192, |start, chunk| {
                        // Safety: `gelu_fast` guarantees the avx2+fma probe
                        // passed.
                        unsafe {
                            gelu_avx2::gelu_grad_slice(
                                chunk,
                                &gy[start..start + chunk.len()],
                                &x[start..start + chunk.len()],
                            )
                        };
                    });
                } else {
                    for_each_chunk_mut(&mut gx, 8192, |start, chunk| {
                        for (offset, slot) in chunk.iter_mut().enumerate() {
                            *slot = gy[start + offset] * gelu_derivative(x[start + offset]);
                        }
                    });
                }
                self.acc_move(inputs[0], gx)?;
            }
            Op::CrossEntropyTied {
                targets,
                stats,
                probs,
            } => {
                let n = self.shape(inputs[0])?[0];
                let scale = f64::from(gy[0]) / n as f64;
                let row_scale = vec![scale; n];
                let (ghidden, gtable) = self.ce_backward_with_probs(
                    &inputs,
                    &targets,
                    &stats,
                    &row_scale,
                    probs.as_ref(),
                )?;
                self.acc_move(inputs[0], ghidden)?;
                self.acc_move(inputs[1], gtable)?;
            }
            Op::CrossEntropyTiedMasked {
                targets,
                stats,
                probs,
                weights,
                weight_sum,
            } => {
                if weight_sum > 0.0 {
                    let row_scale: Vec<f64> = weights
                        .iter()
                        .map(|&weight| f64::from(gy[0]) * f64::from(weight) / weight_sum)
                        .collect();
                    let (ghidden, gtable) = self.ce_backward_with_probs(
                        &inputs,
                        &targets,
                        &stats,
                        &row_scale,
                        probs.as_ref(),
                    )?;
                    self.acc_move(inputs[0], ghidden)?;
                    self.acc_move(inputs[1], gtable)?;
                }
            }
        }
        Ok(())
    }

    /// Shared cross-entropy backward dispatch: the blocked fast path when the
    /// forward cached probabilities (f32 or bf16 arm), the streaming path
    /// otherwise.
    fn ce_backward_with_probs(
        &self,
        inputs: &[NodeId],
        targets: &[u32],
        stats: &[CeRowStat],
        row_scale: &[f64],
        probs: Option<&CachedProbs>,
    ) -> Result<(Vec<f32>, Vec<f32>), AutodiffError> {
        let Some(probs) = probs else {
            return self.ce_backward_shared(inputs, targets, stats, row_scale);
        };
        let hidden = self.data_ref(inputs[0])?;
        let table = self.data_ref(inputs[1])?;
        let hidden_shape = self.shape(inputs[0])?;
        let table_shape = self.shape(inputs[1])?;
        let dims = CeDims {
            n: hidden_shape[0],
            d: hidden_shape[1],
            vocab: table_shape[0],
        };
        Ok(match probs {
            CachedProbs::F32(data) => {
                if fused_ce_enabled() {
                    ce_backward_fused_columns(
                        hidden, table, targets, stats, row_scale, &data.buf, dims,
                    )
                } else {
                    ce_backward_blocked(hidden, table, targets, stats, row_scale, &data.buf, dims)
                }
            }
            CachedProbs::Bf16(data) => {
                ce_backward_blocked_bf16(hidden, table, targets, stats, row_scale, data, dims)
            }
        })
    }

    /// Shared cross-entropy backward: per-row gradient scales are given by
    /// `row_scale` (uniform `gy / n` for the plain mean, `gy * w_i / sum(w)`
    /// for the masked variant). Gradients accumulate into `hidden` and
    /// `table` exactly as before the refactor (bit-identical for the
    /// unmasked path).
    fn ce_backward_shared(
        &self,
        inputs: &[NodeId],
        targets: &[u32],
        stats: &[CeRowStat],
        row_scale: &[f64],
    ) -> Result<(Vec<f32>, Vec<f32>), AutodiffError> {
        let hidden = self.data_ref(inputs[0])?;
        let table = self.data_ref(inputs[1])?;
        let hidden_shape = self.shape(inputs[0])?;
        let table_shape = self.shape(inputs[1])?;
        let (n, d) = (hidden_shape[0], hidden_shape[1]);
        let vocab = table_shape[0];
        let mut table_t = vec![0.0f32; vocab * d];
        transpose_dt(&mut table_t, table, vocab, d);
        let mut ghidden = vec![0.0f32; n * d];
        for_each_chunk_mut(&mut ghidden, d, |start, chunk| {
            let mut logits_row = vec![0.0f32; vocab];
            let mut weighted = vec![0.0f32; d];
            for (offset, row) in chunk.chunks_mut(d).enumerate() {
                let i = start / d + offset;
                let scale = row_scale[i];
                let hidden_row = &hidden[i * d..(i + 1) * d];
                logits_row.fill(0.0);
                for (l, &h) in hidden_row.iter().enumerate() {
                    let t_row = &table_t[l * vocab..(l + 1) * vocab];
                    axpy_row(&mut logits_row, h, t_row);
                }
                let max = stats[i].max;
                let inverse = (1.0 / stats[i].sum) as f32;
                for slot in weighted.iter_mut() {
                    *slot = 0.0;
                }
                let target = targets[i] as usize;
                for (j, &l) in logits_row.iter().enumerate() {
                    let p = f32::exp(l - max) * inverse;
                    let t_row = &table[j * d..(j + 1) * d];
                    axpy_row(&mut weighted, p, t_row);
                }
                let target_row = &table[target * d..(target + 1) * d];
                for (slot, (w, t)) in row.iter_mut().zip(weighted.iter().zip(target_row)) {
                    *slot = (scale * f64::from(w - t)) as f32;
                }
            }
        });
        let mut gtable = vec![0.0f32; vocab * d];
        for_each_chunk_mut(&mut gtable, 8 * d, |start, chunk| {
            let first_row = start / d;
            let row_count = chunk.len() / d;
            for r in 0..row_count {
                let j = first_row + r;
                let t_row = &table[j * d..(j + 1) * d];
                let g_row = &mut chunk[r * d..(r + 1) * d];
                for g_slot in g_row.iter_mut() {
                    *g_slot = 0.0;
                }
                for i in 0..n {
                    let hidden_row = &hidden[i * d..(i + 1) * d];
                    let l = dot_f32(hidden_row, t_row);
                    let p = f32::exp(l - stats[i].max) * ((1.0 / stats[i].sum) as f32);
                    let scale = row_scale[i];
                    let delta = if j == targets[i] as usize { scale } else { 0.0 };
                    let coefficient = (scale * f64::from(p) - delta) as f32;
                    axpy_row(g_row, coefficient, hidden_row);
                }
            }
        });
        Ok((ghidden, gtable))
    }

    fn push(&mut self, node: Node) -> NodeId {
        let index = self.nodes.len();
        self.nodes.push(node);
        NodeId { index }
    }

    fn push_output(
        &mut self,
        op: Op,
        inputs: Vec<NodeId>,
        shape: &[usize],
        data: Vec<f32>,
    ) -> Result<NodeId, AutodiffError> {
        let value = Tensor::from_vec(shape, data)?;
        Ok(self.push(Node {
            value,
            grad: None,
            op,
            inputs,
        }))
    }

    fn node(&self, index: usize) -> Result<&Node, AutodiffError> {
        self.nodes
            .get(index)
            .ok_or(AutodiffError::UnknownNode { index })
    }

    fn data(&self, id: NodeId) -> Result<Vec<f32>, AutodiffError> {
        Ok(self.node(id.index())?.value.data().to_vec())
    }

    fn data_ref(&self, id: NodeId) -> Result<&[f32], AutodiffError> {
        Ok(self.node(id.index())?.value.data())
    }

    fn shape(&self, id: NodeId) -> Result<Vec<usize>, AutodiffError> {
        Ok(self.node(id.index())?.value.shape().to_vec())
    }

    fn two_shapes(&self, a: NodeId, b: NodeId) -> Result<(Vec<usize>, Vec<usize>), AutodiffError> {
        Ok((self.shape(a)?, self.shape(b)?))
    }

    fn acc(&mut self, id: NodeId, contrib: &[f32]) -> Result<(), AutodiffError> {
        if contrib.is_empty() {
            return Ok(());
        }
        let node = self
            .nodes
            .get_mut(id.index())
            .ok_or(AutodiffError::UnknownNode { index: id.index() })?;
        match &mut node.grad {
            Some(grad) => Self::add_into(grad, contrib),
            None => node.grad = Some(contrib.to_vec()),
        }
        Ok(())
    }

    /// Same accumulation as `acc`, but takes ownership of `contrib`: when
    /// the target has no gradient yet, the buffer is stored as-is (zero
    /// copies) instead of being cloned. Backward ops that build a fresh
    /// contribution vector use this to avoid one full-gradient copy per op
    /// per step.
    fn acc_move(&mut self, id: NodeId, contrib: Vec<f32>) -> Result<(), AutodiffError> {
        if contrib.is_empty() {
            return Ok(());
        }
        let node = self
            .nodes
            .get_mut(id.index())
            .ok_or(AutodiffError::UnknownNode { index: id.index() })?;
        match &mut node.grad {
            Some(grad) => Self::add_into(grad, &contrib),
            None => node.grad = Some(contrib),
        }
        Ok(())
    }

    /// Elementwise `grad += contrib`. Every lane depends only on its own
    /// input, so the AVX2 tier is value-identical to the scalar loop.
    fn add_into(grad: &mut [f32], contrib: &[f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            if gemm::fma_enabled() && grad.len() == contrib.len() && grad.len() >= 8 {
                // Safety: `fma_enabled()` probed `avx2` and `fma`;
                // `grad` and `contrib` are equal-length `f32` slices and
                // provably disjoint (separate node buffers).
                unsafe {
                    softmax_avx2::add_slices(grad, contrib);
                }
                return;
            }
        }
        for (slot, &value) in grad.iter_mut().zip(contrib) {
            *slot += value;
        }
    }
}

/// Splits `buf` into contiguous chunks and runs `f(start, chunk)` on each,
/// spawning threads only when the buffer is large enough to amortize the
/// spawn. Chunks form a fixed partition of the buffer: every element belongs
/// to exactly one chunk, so callers must keep each output element's value
/// dependent only on its own chunk for thread-count-independent results.
fn for_each_chunk_mut<T: Send>(
    buf: &mut [T],
    min_chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    if buf.is_empty() {
        return;
    }
    let min_chunk = min_chunk.max(1);
    let threads = parallel_threads();
    let chunk = if threads <= 1 || buf.len() <= min_chunk {
        buf.len()
    } else {
        let per_thread = buf.len().div_ceil(threads);
        per_thread.div_ceil(min_chunk) * min_chunk
    };
    if chunk >= buf.len() {
        f(0, buf);
        return;
    }
    let f_ref = &f;
    std::thread::scope(|scope| {
        for (index, piece) in buf.chunks_mut(chunk).enumerate() {
            let start = index * chunk;
            scope.spawn(move || f_ref(start, piece));
        }
    });
}

/// Runtime AVX2 probe, resolved once per process. `BYVA_TRAIN_SIMD=0` forces
/// the scalar path (used for A/B benchmarks and bit-identity tests).
fn simd_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_SIMD").ok().as_deref() == Some("0") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Elementwise `slot_row[j] += s * row[j]` over the axpy dimension.
///
/// The AVX2 path keeps multiply and add as separate instructions (no FMA)
/// and maps lanes 1:1 onto scalar elements, so every output element still
/// accumulates in exactly the same order with exactly the same per-op
/// rounding as the scalar loop: results are bit-identical to the scalar
/// path on every machine, AVX2 or not (D-0012 determinism discipline).
#[inline]
fn axpy_row(slot_row: &mut [f32], s: f32, row: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() {
            // Safety: `simd_enabled` probed `avx2` before this call.
            unsafe { axpy_avx2::axpy(slot_row, s, row) };
            return;
        }
    }
    for (slot, &value) in slot_row.iter_mut().zip(row) {
        *slot += s * value;
    }
}

/// AVX2 helpers for the blocked-CE softmax sweep: vectorized `exp` (degree-5
/// Cody-Waite polynomial after range reduction, domain-clamped), vectorized
/// max scan, and 8-lane tree sums folded into the caller's f64 accumulator.
/// The max is a selection (bit-exact vs any scan order); the sum reorders
/// rounding vs the scalar sweep, which is acceptable in the FMA tier where
/// every check is tolerance-based. Constants follow the proven XNNPACK
/// `rr2`-style reduction (see docs/PERFORMANCE.md).
#[cfg(target_arch = "x86_64")]
mod softmax_avx2 {
    // The constants must match the published polynomial exactly (some are
    // deliberately not the nearest f32 to a shorter decimal).
    #![allow(clippy::approx_constant, clippy::excessive_precision)]

    use std::arch::x86_64::*;

    /// Fixed horizontal sum of one 8-lane vector (deterministic lane pairing).
    #[inline]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        // Safety: caller guarantees `avx2`.
        unsafe {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let s = _mm_add_ps(lo, hi);
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
            _mm_cvtss_f32(s)
        }
    }

    /// Fixed horizontal max of one 8-lane vector (pure selection).
    #[inline]
    unsafe fn hmax_ps(v: __m256) -> f32 {
        // Safety: caller guarantees `avx2`.
        unsafe {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let s = _mm_max_ps(lo, hi);
            let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 0x55));
            _mm_cvtss_f32(s)
        }
    }

    /// `exp(x)` per lane, ~1.7e-7 max relative error (degree-5 polynomial on
    /// `[-ln2/2, ln2/2]` after Cody-Waite reduction). Inputs are clamped to
    /// the proven domain; below the clamp the true result is negligible for
    /// an f64 sum (absolute error < 4e-38).
    ///
    /// Also reused by the GELU kernels (`gelu_avx2`) for `exp(-x^2)` and
    /// `exp(-x^2/2)`; both domains stay inside the clamp (`-87.0`).
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn exp8(x: __m256) -> __m256 {
        let x = _mm256_max_ps(x, _mm256_set1_ps(-87.0_f32));
        let log2e = _mm256_set1_ps(1.442_695_f32);
        let ln2_hi = _mm256_set1_ps(-0.693_145_75_f32);
        let ln2_lo = _mm256_set1_ps(-1.428_606_8e-6_f32);
        let t = _mm256_mul_ps(x, log2e);
        let r = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let mut f = _mm256_fmadd_ps(r, ln2_hi, x);
        f = _mm256_fmadd_ps(r, ln2_lo, f);
        let mut p = _mm256_set1_ps(0.008_301_110_f32);
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.041_906_696_f32));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.166_674_897_f32));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.499_990_642_f32));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.999_999_762_f32));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0_f32));
        let j = _mm256_slli_epi32(_mm256_cvtps_epi32(t), 23);
        _mm256_castsi256_ps(_mm256_add_epi32(j, _mm256_castps_si256(p)))
    }

    /// Softmax statistics for one probability row: returns `(max, sum)` and
    /// rewrites `slot` with its exponentials. The max is a pure selection; the
    /// sum accumulates 8-lane tree partials into f64. Tail elements (len % 8)
    /// run scalar.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    pub(super) unsafe fn softmax_row(slot: &mut [f32]) -> (f32, f64) {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let len = slot.len();
            let vec_end = len - len % 8;
            let mut maxv = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0;
            while i < vec_end {
                maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(slot.as_ptr().add(i)));
                i += 8;
            }
            let mut max = hmax_ps(maxv);
            for &v in &slot[vec_end..] {
                if v > max {
                    max = v;
                }
            }
            let vmax = _mm256_set1_ps(max);
            let ptr = slot.as_mut_ptr();
            let mut sum = 0.0f64;
            i = 0;
            while i < vec_end {
                let ve = exp8(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmax));
                _mm256_storeu_ps(ptr.add(i), ve);
                sum += f64::from(hsum_ps(ve));
                i += 8;
            }
            for v in &mut slot[vec_end..] {
                let e = f32::exp(*v - max);
                *v = e;
                sum += f64::from(e);
            }
            (max, sum)
        }
    }

    /// TB3 variant (flag `BYVA_TRAIN_SOFTMAX_ILP4`, default OFF): same
    /// contract as [`softmax_row`], but the exponential/sum pass is unrolled
    /// x4 so the four exp8 FMA chains overlap (the 1-wide form serializes on
    /// one ~24-cycle FMA dependency chain per vector). The four f64 partial
    /// sums fold pairwise `(s0+s1)+(s2+s3)` - a fixed, thread-independent
    /// reduction order, so results stay bit-identical across thread counts.
    /// The max pass is the same pure selection (max is order-independent and
    /// exact), so `max` is bit-identical to [`softmax_row`]; only the f64
    /// summation order differs (parity-gated via the flag's A/B).
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    pub(super) unsafe fn softmax_row_ilp4(slot: &mut [f32]) -> (f32, f64) {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let len = slot.len();
            let vec_end = len - len % 8;
            let mut maxv = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 32 <= vec_end {
                maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(slot.as_ptr().add(i)));
                maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(slot.as_ptr().add(i + 8)));
                maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(slot.as_ptr().add(i + 16)));
                maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(slot.as_ptr().add(i + 24)));
                i += 32;
            }
            while i < vec_end {
                maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(slot.as_ptr().add(i)));
                i += 8;
            }
            let mut max = hmax_ps(maxv);
            for &v in &slot[vec_end..] {
                if v > max {
                    max = v;
                }
            }
            let vmax = _mm256_set1_ps(max);
            let ptr = slot.as_mut_ptr();
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut s3 = 0.0f64;
            i = 0;
            while i + 32 <= vec_end {
                let v0 = exp8(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmax));
                let v1 = exp8(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 8)), vmax));
                let v2 = exp8(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 16)), vmax));
                let v3 = exp8(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 24)), vmax));
                _mm256_storeu_ps(ptr.add(i), v0);
                _mm256_storeu_ps(ptr.add(i + 8), v1);
                _mm256_storeu_ps(ptr.add(i + 16), v2);
                _mm256_storeu_ps(ptr.add(i + 24), v3);
                s0 += f64::from(hsum_ps(v0));
                s1 += f64::from(hsum_ps(v1));
                s2 += f64::from(hsum_ps(v2));
                s3 += f64::from(hsum_ps(v3));
                i += 32;
            }
            while i < vec_end {
                let ve = exp8(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmax));
                _mm256_storeu_ps(ptr.add(i), ve);
                s0 += f64::from(hsum_ps(ve));
                i += 8;
            }
            for v in &mut slot[vec_end..] {
                let e = f32::exp(*v - max);
                *v = e;
                s0 += f64::from(e);
            }
            // Fixed pairwise fold: deterministic and thread-independent.
            let sum = (s0 + s1) + (s2 + s3);
            (max, sum)
        }
    }

    /// `dst[j] += src[j]` for equal-length slices (used by the backward
    /// grad-accumulate). Lane-independent, so the vectorized form is
    /// value-identical to the scalar loop; the 8-float tail runs scalar.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`;
    /// `dst` and `src` must be disjoint slices of the same length.
    pub(super) unsafe fn add_slices(dst: &mut [f32], src: &[f32]) {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let len = dst.len();
            let vec_end = len - len % 8;
            let dst_ptr = dst.as_mut_ptr();
            let src_ptr = src.as_ptr();
            let mut i = 0;
            while i < vec_end {
                let acc = _mm256_loadu_ps(dst_ptr.add(i));
                let v = _mm256_loadu_ps(src_ptr.add(i));
                _mm256_storeu_ps(dst_ptr.add(i), _mm256_add_ps(acc, v));
                i += 8;
            }
            for j in vec_end..len {
                *dst_ptr.add(j) += *src_ptr.add(j);
            }
        }
    }

    /// Causal-softmax forward for one row: `dst[..prefix]` becomes the
    /// softmax of `src[..prefix]`; elements at or beyond `prefix` are left
    /// untouched (the caller zero-fills them). Same numeric shape as
    /// `softmax_row`: pure-selection max, `exp8` exponentials, 8-lane tree
    /// partials folded into an f64 sum.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`;
    /// `prefix >= 1`; `src` and `dst` are disjoint `seq`-long rows.
    pub(super) unsafe fn causal_softmax_prefix(dst: &mut [f32], src: &[f32], prefix: usize) {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let vec_end = prefix - prefix % 8;
            let mut maxv = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0;
            while i < vec_end {
                maxv = _mm256_max_ps(maxv, _mm256_loadu_ps(src.as_ptr().add(i)));
                i += 8;
            }
            let mut max = hmax_ps(maxv);
            for &v in &src[vec_end..prefix] {
                if v > max {
                    max = v;
                }
            }
            let vmax = _mm256_set1_ps(max);
            let src_ptr = src.as_ptr();
            let dst_ptr = dst.as_mut_ptr();
            let mut sum = 0.0f64;
            i = 0;
            while i < vec_end {
                let ve = exp8(_mm256_sub_ps(_mm256_loadu_ps(src_ptr.add(i)), vmax));
                _mm256_storeu_ps(dst_ptr.add(i), ve);
                sum += f64::from(hsum_ps(ve));
                i += 8;
            }
            for (slot, &v) in dst[vec_end..prefix].iter_mut().zip(&src[vec_end..prefix]) {
                let e = f32::exp(v - max);
                *slot = e;
                sum += f64::from(e);
            }
            let inverse = 1.0 / sum as f32;
            let vinverse = _mm256_set1_ps(inverse);
            i = 0;
            while i < vec_end {
                let scaled = _mm256_mul_ps(_mm256_loadu_ps(dst_ptr.add(i)), vinverse);
                _mm256_storeu_ps(dst_ptr.add(i), scaled);
                i += 8;
            }
            for slot in &mut dst[vec_end..prefix] {
                *slot *= inverse;
            }
        }
    }
}

/// AVX2 exact-erf GELU forward/backward: elementwise kernels replacing the
/// ~30 ns/libm-call `f64::erf` sweeps that dominate the per-layer cost (the
/// FFN calls GELU once forward and once per backward step on 1M+ elements
/// per layer). The erf polynomial is Abramowitz & Stegun 7.1.26 (max abs
/// error 1.5e-7), evaluated per lane in f32; `exp(-x^2)` reuses the proven
/// degree-5 `exp8` (clamped at -87.0, which doubles as the natural `|x| > 9
/// => erf = ±1` limit). Reduction order is irrelevant: every output lane
/// depends on exactly one input lane, so results are deterministic and the
/// only difference vs the scalar path is polynomial rounding (~1e-7), well
/// inside every tolerance-based check in the suite.
#[cfg(target_arch = "x86_64")]
mod gelu_avx2 {
    #![allow(clippy::approx_constant, clippy::excessive_precision)]

    use super::softmax_avx2::exp8;
    use std::arch::x86_64::*;

    /// `erf(x)` per lane, Abramowitz & Stegun 7.1.26 (abs err <= 1.5e-7).
    /// Sign symmetry via abs + sign-bit restore; `|x| > ~9.3` underflows
    /// `exp(-x^2)` through the `exp8` clamp and yields exactly ±1.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn erf8(x: __m256) -> __m256 {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let sign_mask = _mm256_set1_ps(-0.0_f32);
            let ax = _mm256_andnot_ps(sign_mask, x);
            let sign = _mm256_and_ps(x, sign_mask);
            // t = 1 / (1 + p*|x|)
            let t = _mm256_div_ps(
                _mm256_set1_ps(1.0_f32),
                _mm256_fmadd_ps(_mm256_set1_ps(0.327_591_1_f32), ax, _mm256_set1_ps(1.0_f32)),
            );
            // Horner over (a5 t + a4) t + ... + a1, then * t
            let mut poly = _mm256_set1_ps(1.061_405_429_f32);
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453_152_027_f32));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421_413_741_f32));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284_496_736_f32));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254_829_592_f32));
            poly = _mm256_mul_ps(poly, t);
            let e = exp8(_mm256_mul_ps(
                ax,
                _mm256_mul_ps(ax, _mm256_set1_ps(-1.0_f32)),
            ));
            let y = _mm256_fnmadd_ps(poly, e, _mm256_set1_ps(1.0_f32));
            _mm256_or_ps(y, sign)
        }
    }

    /// GELU forward per lane: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn gelu8(x: __m256) -> __m256 {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let e = erf8(_mm256_mul_ps(x, _mm256_set1_ps(0.707_106_78_f32)));
            let half = _mm256_mul_ps(_mm256_set1_ps(0.5_f32), x);
            _mm256_mul_ps(half, _mm256_add_ps(_mm256_set1_ps(1.0_f32), e))
        }
    }

    /// GELU backward per lane: `phi + x * density` with
    /// `phi = 0.5 (1 + erf(x / sqrt(2)))` and
    /// `density = exp(-x^2 / 2) / sqrt(2 pi)`.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn gelu_grad8(x: __m256) -> __m256 {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let e = erf8(_mm256_mul_ps(x, _mm256_set1_ps(0.707_106_78_f32)));
            let phi = _mm256_mul_ps(
                _mm256_set1_ps(0.5_f32),
                _mm256_add_ps(_mm256_set1_ps(1.0_f32), e),
            );
            let density = _mm256_mul_ps(
                exp8(_mm256_mul_ps(_mm256_mul_ps(x, x), _mm256_set1_ps(-0.5_f32))),
                _mm256_set1_ps(0.398_942_28_f32),
            );
            _mm256_fmadd_ps(x, density, phi)
        }
    }

    /// Applies the AVX2 GELU forward over a slice (8-lane vectors + scalar
    /// tail via the reference `gelu`).
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    pub(super) unsafe fn gelu_slice(slot: &mut [f32]) {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let len = slot.len();
            let vec_end = len - len % 8;
            let ptr = slot.as_mut_ptr();
            let mut i = 0;
            while i < vec_end {
                let v = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), gelu8(v));
                i += 8;
            }
            for v in &mut slot[vec_end..] {
                *v = super::gelu(*v);
            }
        }
    }

    /// Writes `gy[i] * gelu_derivative(x[i])` into `gx` for a slice (8-lane
    /// vectors + scalar tail via the reference `gelu_derivative`).
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    pub(super) unsafe fn gelu_grad_slice(gx: &mut [f32], gy: &[f32], x: &[f32]) {
        // Safety: guaranteed by the caller contract.
        unsafe {
            let len = gx.len().min(gy.len()).min(x.len());
            let vec_end = len - len % 8;
            let gx_ptr = gx.as_mut_ptr();
            let gy_ptr = gy.as_ptr();
            let x_ptr = x.as_ptr();
            let mut i = 0;
            while i < vec_end {
                let g = gelu_grad8(_mm256_loadu_ps(x_ptr.add(i)));
                let out = _mm256_mul_ps(_mm256_loadu_ps(gy_ptr.add(i)), g);
                _mm256_storeu_ps(gx_ptr.add(i), out);
                i += 8;
            }
            for j in vec_end..len {
                gx[j] = gy[j] * super::gelu_derivative(x[j]);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn erf8_matches_scalar_reference() {
            if !crate::gemm::fma_enabled() {
                return;
            }
            // Safety: probe confirmed avx2+fma.
            unsafe {
                let cases: Vec<f32> = (-40..=40)
                    .map(|k| k as f32 * 0.35)
                    .chain([-9.5, -9.4, 9.4, 9.5, 0.0, 1e-6, -1e-6])
                    .collect();
                for case in cases {
                    let x = _mm256_set1_ps(case);
                    let mut lanes = [0.0f32; 8];
                    _mm256_storeu_ps(lanes.as_mut_ptr(), erf8(x));
                    let reference = crate::graph::erf(f64::from(case)) as f32;
                    for lane in lanes {
                        assert!(
                            (lane - reference).abs() < 2e-6,
                            "erf8({case}) = {lane} vs {reference}"
                        );
                    }
                }
            }
        }
    }
}

/// AVX2 widening for the axpy-form kernels: 8 lanes per vector, 32 lanes
/// per unrolled iteration, scalar tail. Reduction (accumulation) happens in
/// the caller's outer loop, so vector width never changes rounding order.
#[cfg(target_arch = "x86_64")]
mod axpy_avx2 {
    use std::arch::x86_64::*;

    /// Safety: the process probe must have confirmed `avx2` before calling.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn axpy(slot_row: &mut [f32], s: f32, row: &[f32]) {
        // Safety: guaranteed by the caller contract (see function docs).
        unsafe {
            let broadcast = _mm256_set1_ps(s);
            let len = slot_row.len().min(row.len());
            let slot_ptr = slot_row.as_mut_ptr();
            let row_ptr = row.as_ptr();
            let mut j = 0;
            while j + 32 <= len {
                for v in 0..4 {
                    let offset = j + v * 8;
                    let product = _mm256_mul_ps(broadcast, _mm256_loadu_ps(row_ptr.add(offset)));
                    let updated = _mm256_add_ps(_mm256_loadu_ps(slot_ptr.add(offset)), product);
                    _mm256_storeu_ps(slot_ptr.add(offset), updated);
                }
                j += 32;
            }
            while j + 8 <= len {
                let product = _mm256_mul_ps(broadcast, _mm256_loadu_ps(row_ptr.add(j)));
                let updated = _mm256_add_ps(_mm256_loadu_ps(slot_ptr.add(j)), product);
                _mm256_storeu_ps(slot_ptr.add(j), updated);
                j += 8;
            }
            while j < len {
                slot_row[j] += s * row[j];
                j += 1;
            }
        }
    }
}

/// Contiguous dot product with four independent f32 accumulators (fixed
/// order, vectorizer-friendly).
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    for (a_chunk, b_chunk) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for lane in 0..4 {
            acc[lane] += a_chunk[lane] * b_chunk[lane];
        }
    }
    let mut total = acc[0] + acc[1] + acc[2] + acc[3];
    let head = a.len() / 4 * 4;
    for index in head..a.len() {
        total += a[index] * b[index];
    }
    total
}

/// Rows per parallel task for a kernel whose per-row cost is `row_macs`
/// multiply-accumulates: targets roughly 256k MACs per task.
fn min_rows_for(row_macs: usize) -> usize {
    ((262_144 / row_macs.max(1)) + 1).clamp(1, 256)
}

/// `out[batches, m, n] = a[batches, m, k] x b[batches, k, n]` per batch,
/// f32 accumulation in fixed l order, rows split across a fixed partition.
fn batched_nn_rows(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
) {
    let rows = batches * m;
    if rows == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if gemm::batched_nn(out, a, b, batches, m, k, n) {
        return;
    }
    let min_rows = min_rows_for(k * n);
    for_each_chunk_mut(out, min_rows * n, |start, chunk| {
        let first_row = start / n;
        let row_count = chunk.len() / n;
        for r in 0..row_count {
            let row = first_row + r;
            let o = row / m;
            let i = row % m;
            let slot_row = &mut chunk[r * n..(r + 1) * n];
            slot_row.fill(0.0);
            let a_row = &a[(o * m + i) * k..(o * m + i + 1) * k];
            for (l, &av) in a_row.iter().enumerate() {
                let b_row = &b[(o * k + l) * n..(o * k + l + 1) * n];
                axpy_row(slot_row, av, b_row);
            }
        }
    });
}

/// `out[batches, m, n] = a[batches, m, k] x b[batches, n, k]^T` per batch.
/// The FMA tier consumes the native `[n, k]` layout directly; the axpy tier
/// re-lays the operand out into `[k, n]` once per call so the product runs in
/// the fast axpy form; rows are split across a fixed partition.
fn batched_nt_rows(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    let rows = batches * m;
    if rows == 0 || n == 0 || k == 0 {
        out.fill(0.0);
        return;
    }
    if gemm::batched_nt(out, a, b, batches, m, n, k) {
        return;
    }
    let mut b_t = vec![0.0f32; batches * k * n];
    transpose_nt(&mut b_t, b, n, k);
    batched_nn_rows(out, a, &b_t, batches, m, k, n);
}

/// `dst[d, rows] = src[rows, d]^T` for one 2-D table; every output element
/// is written exactly once, so the result is thread-count independent.
fn transpose_dt(dst: &mut [f32], src: &[f32], rows: usize, d: usize) {
    if rows == 0 || d == 0 {
        return;
    }
    for_each_chunk_mut(dst, 8192, |start, chunk| {
        let first_l = start / rows;
        let count = chunk.len() / rows;
        for r in 0..count {
            let l = first_l + r;
            let slot_row = &mut chunk[r * rows..(r + 1) * rows];
            for (j, slot) in slot_row.iter_mut().enumerate() {
                *slot = src[j * d + l];
            }
        }
    });
}

/// `dst[batches, k, n] = b[batches, n, k]^T` per batch; every output element
/// is written exactly once, so the result is thread-count independent.
fn transpose_nt(dst: &mut [f32], b: &[f32], n: usize, k: usize) {
    if n == 0 || k == 0 {
        return;
    }
    for_each_chunk_mut(dst, 8192, |start, chunk| {
        let first_row = start / n;
        let row_count = chunk.len() / n;
        for r in 0..row_count {
            let row = first_row + r;
            let o = row / k;
            let l = row % k;
            let slot_row = &mut chunk[r * n..(r + 1) * n];
            for (j, slot) in slot_row.iter_mut().enumerate() {
                *slot = b[(o * n + j) * k + l];
            }
        }
    });
}

/// Gradients of `out[batches, m, n] = a[batches, m, k] x b[batches, k, n]`.
#[allow(clippy::too_many_arguments)]
fn batched_nn_backward_rows(
    ga: &mut [f32],
    gb: &mut [f32],
    gy: &[f32],
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let row_macs = k.max(1) * n.max(1);
    let min_rows = min_rows_for(row_macs);
    let batches = if m == 0 { 0 } else { ga.len() / (m * k) };
    // ga[(o, i), l] = sum_j gy[(o, i), j] * b[(o, l), j] (dot form).
    if !gemm::batched_nt(ga, gy, b, batches, m, k, n) {
        for_each_chunk_mut(ga, min_rows * k, |start, chunk| {
            let first_row = start / k;
            let row_count = chunk.len() / k;
            for r in 0..row_count {
                let row = first_row + r;
                let o = row / m;
                let i = row % m;
                let gy_row = &gy[(o * m + i) * n..(o * m + i + 1) * n];
                for l in 0..k {
                    chunk[r * k + l] = dot_f32(gy_row, &b[(o * k + l) * n..(o * k + l + 1) * n]);
                }
            }
        });
    }
    // gb[(o, l), j] = sum_i a[(o, i), l] * gy[(o, i), j] (axpy over i).
    if !gemm::batched_wgrad(gb, a, gy, batches, m, k, n) {
        for_each_chunk_mut(gb, min_rows * n, |start, chunk| {
            let first_row = start / n;
            let row_count = chunk.len() / n;
            for r in 0..row_count {
                let row = first_row + r;
                let o = row / k;
                let l = row % k;
                let slot_row = &mut chunk[r * n..(r + 1) * n];
                slot_row.fill(0.0);
                for i in 0..m {
                    let s = a[(o * m + i) * k + l];
                    let gy_row = &gy[(o * m + i) * n..(o * m + i + 1) * n];
                    axpy_row(slot_row, s, gy_row);
                }
            }
        });
    }
}

/// Gradients of `out[batches, m, n] = a[batches, m, k] x b[batches, n, k]^T`.
#[allow(clippy::too_many_arguments)]
fn batched_nt_backward_rows(
    ga: &mut [f32],
    gb: &mut [f32],
    gy: &[f32],
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let row_macs = k.max(1) * n.max(1);
    let min_rows = min_rows_for(row_macs);
    let batches = if n == 0 || k == 0 {
        0
    } else {
        gb.len() / (n * k)
    };
    // ga[(o, i), l] = sum_j gy[(o, i), j] * b[(o, j), l] (axpy over j).
    if !gemm::batched_nn(ga, gy, b, batches, m, n, k) {
        for_each_chunk_mut(ga, min_rows * k, |start, chunk| {
            let first_row = start / k;
            let row_count = chunk.len() / k;
            for r in 0..row_count {
                let row = first_row + r;
                let o = row / m;
                let i = row % m;
                let slot_row = &mut chunk[r * k..(r + 1) * k];
                slot_row.fill(0.0);
                for j in 0..n {
                    let s = gy[(o * m + i) * n + j];
                    let b_row = &b[(o * n + j) * k..(o * n + j + 1) * k];
                    axpy_row(slot_row, s, b_row);
                }
            }
        });
    }
    // gb[(o, j), l] = sum_i gy[(o, i), j] * a[(o, i), l] (axpy over i).
    if !gemm::batched_wgrad(gb, gy, a, batches, m, n, k) {
        for_each_chunk_mut(gb, min_rows * k, |start, chunk| {
            let first_row = start / k;
            let row_count = chunk.len() / k;
            for r in 0..row_count {
                let row = first_row + r;
                let o = row / n;
                let j = row % n;
                let slot_row = &mut chunk[r * k..(r + 1) * k];
                slot_row.fill(0.0);
                for i in 0..m {
                    let s = gy[(o * m + i) * n + j];
                    let a_row = &a[(o * m + i) * k..(o * m + i + 1) * k];
                    axpy_row(slot_row, s, a_row);
                }
            }
        });
    }
}

/// Exact-erf GELU matching `torch.nn.GELU()` (no tanh approximation).
fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    let scaled = x * std::f64::consts::FRAC_1_SQRT_2;
    (0.5 * x * (1.0 + erf(scaled))) as f32
}

/// Derivative of the exact-erf GELU.
fn gelu_derivative(x: f32) -> f32 {
    let x = f64::from(x);
    let scaled = x * std::f64::consts::FRAC_1_SQRT_2;
    let phi = 0.5 * (1.0 + erf(scaled));
    let density = f64::exp(-0.5 * x * x) * (std::f64::consts::TAU).sqrt().recip();
    (phi + x * density) as f32
}

/// GELU AVX2 tier gate: same gate as the GEMM tier (`fma_enabled`) so the
/// trainer switches forward/backward elementwise kernels together with the
/// GEMM kernels under `BYVA_TRAIN_FMA=0` / `BYVA_TRAIN_SIMD=0`.
fn gelu_fast() -> bool {
    cfg!(target_arch = "x86_64") && gemm::fma_enabled()
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max abs error 1.5e-7).
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * f64::exp(-x * x);
    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(g: &mut Graph, shapes: &[&[usize]], values: &[Vec<f32>]) -> Vec<NodeId> {
        shapes
            .iter()
            .zip(values)
            .map(|(shape, value)| {
                g.leaf(shape, value.clone())
                    .unwrap_or_else(|e| panic!("{e}"))
            })
            .collect()
    }

    #[test]
    fn matmul_matches_hand_computed_product() {
        let mut g = Graph::new();
        let nodes = ids(
            &mut g,
            &[&[2, 2], &[2, 2]],
            &[vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]],
        );
        let y = g
            .matmul(nodes[0], nodes[1])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            g.value(y).unwrap_or_else(|e| panic!("{e}")).data(),
            &[19.0, 22.0, 43.0, 50.0]
        );
    }

    /// Scalar reference for one causal-softmax row (the SIMD-off code path).
    fn causal_softmax_row_reference(src: &[f32], prefix: usize) -> Vec<f32> {
        let mut max = f32::NEG_INFINITY;
        for &value in &src[..prefix] {
            if value > max {
                max = value;
            }
        }
        let mut total = 0.0f64;
        let mut row = vec![0.0f32; src.len()];
        for (j, slot) in row[..prefix].iter_mut().enumerate() {
            let e = f32::exp(src[j] - max);
            *slot = e;
            total += f64::from(e);
        }
        let inverse = 1.0 / total as f32;
        for slot in row[..prefix].iter_mut() {
            *slot *= inverse;
        }
        row
    }

    #[test]
    fn causal_softmax_matches_scalar_reference_all_tiers() {
        // Sequence lengths around every vector boundary; deterministic data.
        for seq in [3usize, 7, 8, 9, 16, 17, 64, 127, 128] {
            let batches = 2;
            let src: Vec<f32> = (0..batches * seq * seq)
                .map(|i| ((i * 7919) % 1013) as f32 / 506.5 - 1.0)
                .collect();
            let mut g = Graph::new();
            let x = ids(&mut g, &[&[batches, seq, seq]], std::slice::from_ref(&src));
            let y = g.causal_softmax(x[0]).unwrap_or_else(|e| panic!("{e}"));
            let out = g.value(y).unwrap_or_else(|e| panic!("{e}")).data().to_vec();
            for b in 0..batches {
                for i in 0..seq {
                    let base = (b * seq + i) * seq;
                    let want = causal_softmax_row_reference(&src[base..base + seq], i + 1);
                    for (j, (got, expected)) in out[base..base + seq].iter().zip(&want).enumerate()
                    {
                        if gemm::fma_enabled() {
                            assert!(
                                (got - expected).abs() < 1e-4,
                                "seq={seq} row={i} j={j}: {got} vs {expected}"
                            );
                        } else {
                            assert_eq!(got, expected, "seq={seq} row={i} j={j}");
                        }
                        // Masked positions are exactly zero on every tier.
                        if j > i {
                            assert_eq!(*got, 0.0, "seq={seq} row={i} j={j} mask");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn causal_softmax_backward_matches_scalar_reference_all_tiers() {
        for seq in [3usize, 8, 9, 17, 128] {
            let batches = 2;
            let src: Vec<f32> = (0..batches * seq * seq)
                .map(|i| ((i * 7919) % 1013) as f32 / 506.5 - 1.0)
                .collect();
            let mut g = Graph::new();
            let x = ids(&mut g, &[&[batches, seq, seq]], std::slice::from_ref(&src));
            let y = g.causal_softmax(x[0]).unwrap_or_else(|e| panic!("{e}"));
            let loss = g.sum(y).unwrap_or_else(|e| panic!("{e}"));
            g.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let gx = g
                .grad(x[0])
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_default();
            // Reference: gy = 1 everywhere, y = forward value.
            let y_ref = g.value(y).unwrap_or_else(|e| panic!("{e}")).data().to_vec();
            for b in 0..batches {
                for i in 0..seq {
                    let base = (b * seq + i) * seq;
                    let prefix = i + 1;
                    let mut dot = 0.0f64;
                    for j in 0..prefix {
                        dot += f64::from(y_ref[base + j]);
                    }
                    let dot = dot as f32;
                    for j in 0..prefix {
                        let expected = y_ref[base + j] * (1.0 - dot);
                        let got = gx[base + j];
                        if gemm::fma_enabled() {
                            assert!(
                                (got - expected).abs() < 1e-4,
                                "seq={seq} row={i} j={j}: {got} vs {expected}"
                            );
                        } else {
                            assert_eq!(got, expected, "seq={seq} row={i} j={j}");
                        }
                    }
                    for j in prefix..seq {
                        assert_eq!(gx[base + j], 0.0, "seq={seq} row={i} j={j} mask");
                    }
                }
            }
        }
    }

    #[test]
    fn causal_softmax_normalizes_over_causal_prefix_only() {
        let mut g = Graph::new();
        let x = ids(
            &mut g,
            &[&[1, 3, 3]],
            &[vec![3.0, 1.0, 2.0, 0.0, 5.0, 1.0, -1.0, 4.0, 0.5]],
        );
        let y = g.causal_softmax(x[0]).unwrap_or_else(|e| panic!("{e}"));
        let out = g.value(y).unwrap_or_else(|e| panic!("{e}")).data().to_vec();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 0.0);
        let e0 = (-5.0f32).exp();
        let e1 = 1.0f32;
        assert!((out[3] - e0 / (e0 + e1)).abs() < 1e-6);
        assert!((out[4] - e1 / (e0 + e1)).abs() < 1e-6);
        assert_eq!(out[5], 0.0);
        let row_sum: f32 = out[6..9].iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn embed_scatter_adds_duplicate_ids() {
        let mut g = Graph::new();
        let nodes = ids(&mut g, &[&[3, 2]], &[vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]);
        let y = g
            .embed(nodes[0], &[1, 1, 2])
            .unwrap_or_else(|e| panic!("{e}"));
        let loss = g.sum(y).unwrap_or_else(|e| panic!("{e}"));
        g.backward(loss).unwrap_or_else(|e| panic!("{e}"));
        let grad = g
            .grad(nodes[0])
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_default();
        assert_eq!(grad, &[0.0, 0.0, 2.0, 2.0, 1.0, 1.0]);
    }

    #[test]
    fn add_broadcast_rows_cycles_position_rows() {
        let mut g = Graph::new();
        let nodes = ids(
            &mut g,
            &[&[4, 2], &[2, 2]],
            &[
                vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                vec![10.0, 20.0, 30.0, 40.0],
            ],
        );
        let y = g
            .add_broadcast_rows(nodes[0], nodes[1])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            g.value(y).unwrap_or_else(|e| panic!("{e}")).data(),
            &[11.0, 21.0, 31.0, 41.0, 11.0, 21.0, 31.0, 41.0]
        );
    }

    #[test]
    fn cross_entropy_tied_masked_hand_case() {
        let mut g = Graph::new();
        let nodes = ids(
            &mut g,
            &[&[3, 2], &[2, 2]],
            &[vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]],
        );
        let loss = g
            .cross_entropy_tied_masked(nodes[0], nodes[1], &[0, 0, 0], &[0.0, 1.0, 0.0])
            .unwrap_or_else(|e| panic!("{e}"));
        let value = g.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
        assert!((value - (2.0f32).ln()).abs() < 1e-6, "got {value}");
        g.backward(loss).unwrap_or_else(|e| panic!("{e}"));
        let ghidden = g
            .grad(nodes[0])
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_default();
        assert!(ghidden[0].abs() < 1e-6 && ghidden[1].abs() < 1e-6);
        assert!((ghidden[2] + 0.5).abs() < 1e-6);
        assert!((ghidden[3] - 0.5).abs() < 1e-6);
        assert!(ghidden[4].abs() < 1e-6 && ghidden[5].abs() < 1e-6);
    }

    #[test]
    fn cross_entropy_tied_masked_mean_of_two_rows() {
        let mut g = Graph::new();
        let nodes = ids(
            &mut g,
            &[&[2, 2], &[2, 2]],
            &[vec![0.0, 0.0, 0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]],
        );
        let plain = g
            .cross_entropy_tied(nodes[0], nodes[1], &[0, 1])
            .unwrap_or_else(|e| panic!("{e}"));
        let masked = g
            .cross_entropy_tied_masked(nodes[0], nodes[1], &[0, 1], &[1.0, 1.0])
            .unwrap_or_else(|e| panic!("{e}"));
        let a = g.value(plain).unwrap_or_else(|e| panic!("{e}")).data()[0];
        let b = g.value(masked).unwrap_or_else(|e| panic!("{e}")).data()[0];
        assert_eq!(a, b);
    }

    #[test]
    fn cross_entropy_tied_masked_rejects_bad_weights() {
        let mut g = Graph::new();
        let nodes = ids(
            &mut g,
            &[&[1, 2], &[2, 2]],
            &[vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]],
        );
        let zero = g
            .cross_entropy_tied_masked(nodes[0], nodes[1], &[0], &[0.0])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            g.value(zero).unwrap_or_else(|e| panic!("{e}")).data()[0],
            0.0
        );
        let negative = g.cross_entropy_tied_masked(nodes[0], nodes[1], &[0], &[-1.0]);
        assert!(negative.is_err());
        let wrong_len = g.cross_entropy_tied_masked(nodes[0], nodes[1], &[0], &[1.0, 1.0]);
        assert!(wrong_len.is_err());
    }

    #[test]
    fn cross_entropy_tied_hand_case() {
        let mut g = Graph::new();
        let nodes = ids(
            &mut g,
            &[&[1, 2], &[2, 2]],
            &[vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]],
        );
        let loss = g
            .cross_entropy_tied(nodes[0], nodes[1], &[0])
            .unwrap_or_else(|e| panic!("{e}"));
        let value = g.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
        assert!((value - (2.0f32).ln()).abs() < 1e-6, "got {value}");
        g.backward(loss).unwrap_or_else(|e| panic!("{e}"));
        let ghidden = g
            .grad(nodes[0])
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_default();
        let gtable = g
            .grad(nodes[1])
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_default();
        assert!((ghidden[0] + 0.5).abs() < 1e-6);
        assert!((ghidden[1] - 0.5).abs() < 1e-6);
        assert!(gtable.iter().all(|&v| v.abs() < 1e-6));
    }

    #[test]
    fn ce_blocked_forward_matches_streaming_bitwise() {
        let (n, d, vocab) = (37usize, 8usize, 53usize);
        let hidden: Vec<f32> = (0..n * d)
            .map(|i| ((i * 7919) % 1009) as f32 / 1009.0 - 0.5)
            .collect();
        let table: Vec<f32> = (0..vocab * d)
            .map(|i| ((i * 104_729) % 1013) as f32 / 1013.0 - 0.5)
            .collect();
        let targets: Vec<u32> = (0..n).map(|i| ((i * 7) % vocab) as u32).collect();
        let legacy = ce_forward_stats(&hidden, &table, &targets, n, d, vocab);
        let dims = CeDims { n, d, vocab };
        let (blocked, probs) = ce_forward_blocked(&hidden, &table, &targets, dims);
        assert_eq!(legacy.len(), blocked.len());
        for (a, b) in legacy.iter().zip(&blocked) {
            if gemm::fma_enabled() {
                // The FMA tier rounds the logits differently, so even the
                // selected max can move by an ulp; everything is tolerance-
                // checked while staying deterministic.
                assert!(
                    (a.max - b.max).abs() < 1e-4,
                    "max drift {} vs {}",
                    a.max,
                    b.max
                );
                assert!(
                    (a.sum - b.sum).abs() < 1e-4,
                    "sum drift {} vs {}",
                    a.sum,
                    b.sum
                );
                assert!(
                    (a.loss - b.loss).abs() < 1e-4,
                    "loss drift {} vs {}",
                    a.loss,
                    b.loss
                );
            } else {
                assert_eq!(a.max.to_bits(), b.max.to_bits());
                assert_eq!(a.sum.to_bits(), b.sum.to_bits());
                assert_eq!(a.loss.to_bits(), b.loss.to_bits());
            }
        }
        // Determinism: a second blocked run is bit-identical.
        let (again, probs_again) = ce_forward_blocked(&hidden, &table, &targets, dims);
        for (a, b) in blocked.iter().zip(&again) {
            assert_eq!(a.loss.to_bits(), b.loss.to_bits());
        }
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&probs), bits(&probs_again));
        // Cached exponentials must renormalize to the cached row sums. The
        // FMA tier's sum accumulates f32 8-lane tree partials, so the f64
        // re-sum may differ by a few f32 ulps of the row total.
        let renorm_tol = if gemm::fma_enabled() { 1e-4 } else { 1e-9 };
        for i in 0..n {
            let total: f64 = probs[i * vocab..(i + 1) * vocab]
                .iter()
                .map(|&e| f64::from(e))
                .sum();
            assert!((total - blocked[i].sum).abs() < renorm_tol);
        }
    }

    #[test]
    fn ce_blocked_backward_ghidden_bitwise_and_gtable_close() {
        let (n, d, vocab) = (23usize, 6usize, 41usize);
        let hidden: Vec<f32> = (0..n * d)
            .map(|i| ((i * 6271) % 1013) as f32 / 1013.0 - 0.5)
            .collect();
        let table: Vec<f32> = (0..vocab * d)
            .map(|i| ((i * 3313) % 997) as f32 / 997.0 - 0.5)
            .collect();
        let targets: Vec<u32> = (0..n).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        let row_scale: Vec<f64> = (0..n).map(|i| 0.5 + i as f64 * 0.01).collect();
        let dims = CeDims { n, d, vocab };
        let (stats, probs) = ce_forward_blocked(&hidden, &table, &targets, dims);
        let mut g = Graph::new();
        let h = g
            .leaf(&[n, d], hidden.clone())
            .unwrap_or_else(|e| panic!("{e}"));
        let t = g
            .leaf(&[vocab, d], table.clone())
            .unwrap_or_else(|e| panic!("{e}"));
        let (gh_stream, gt_stream) = g
            .ce_backward_shared(&[h, t], &targets, &stats, &row_scale)
            .unwrap_or_else(|e| panic!("{e}"));
        let (gh_fast, gt_fast) =
            ce_backward_blocked(&hidden, &table, &targets, &stats, &row_scale, &probs, dims);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        if gemm::fma_enabled() {
            let gh_worst = gh_stream
                .iter()
                .zip(&gh_fast)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(gh_worst < 1e-3, "ghidden drift {gh_worst}");
        } else {
            assert_eq!(bits(&gh_stream), bits(&gh_fast));
        }
        let worst = gt_stream
            .iter()
            .zip(&gt_fast)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let gt_tol = if gemm::fma_enabled() { 1e-3 } else { 1e-4 };
        assert!(worst < gt_tol, "gtable drift {worst}");
    }

    #[test]
    fn layer_norm_constant_row_collapses_to_bias() {
        let mut g = Graph::new();
        let nodes = ids(
            &mut g,
            &[&[1, 3], &[3], &[3]],
            &[
                vec![7.0, 7.0, 7.0],
                vec![2.0, 3.0, 4.0],
                vec![0.5, 0.5, 0.5],
            ],
        );
        let y = g
            .layer_norm(nodes[0], nodes[1], nodes[2], 1e-5)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            g.value(y).unwrap_or_else(|e| panic!("{e}")).data(),
            &[0.5, 0.5, 0.5]
        );
    }

    #[test]
    fn gelu_matches_known_values() {
        let mut g = Graph::new();
        let x = ids(&mut g, &[&[3]], &[vec![0.0, 1.0, -1.0]]);
        let y = g.gelu(x[0]).unwrap_or_else(|e| panic!("{e}"));
        let out = g.value(y).unwrap_or_else(|e| panic!("{e}")).data().to_vec();
        assert!(out[0].abs() < 1e-7);
        assert!((out[1] - 0.841_344_7).abs() < 1e-5, "got {}", out[1]);
        assert!((out[2] + 0.158_655_25).abs() < 1e-5, "got {}", out[2]);
    }

    #[test]
    fn gelu_avx2_slices_match_scalar_reference() {
        if !gelu_fast() {
            return;
        }
        // Length 41 forces a non-empty scalar tail; values span the erf
        // polynomial domain including the |x| > 9 clamp region.
        let values: Vec<f32> = (-100..100)
            .map(|k| k as f32 * 0.17)
            .chain([-9.7, -9.3, 9.3, 9.7, 0.0])
            .collect();
        // Safety: `gelu_fast` guarantees the avx2+fma probe passed.
        unsafe {
            let mut fwd = values.clone();
            gelu_avx2::gelu_slice(&mut fwd);
            for (got, &v) in fwd.iter().zip(&values) {
                let want = gelu(v);
                assert!((got - want).abs() < 2e-6, "gelu({v}) = {got} vs {want}");
            }
            let gy: Vec<f32> = values.iter().map(|v| 1.0 + v * 0.01).collect();
            let mut gx = vec![0.0f32; values.len()];
            gelu_avx2::gelu_grad_slice(&mut gx, &gy, &values);
            for (i, &v) in values.iter().enumerate() {
                let want = gy[i] * gelu_derivative(v);
                assert!(
                    (gx[i] - want).abs() < 2e-6,
                    "gelu_grad({v}) = {} vs {want}",
                    gx[i]
                );
            }
        }
    }

    #[test]
    fn shape_violations_return_typed_errors() {
        let mut g = Graph::new();
        let nodes = ids(&mut g, &[&[2, 3], &[4, 5]], &[vec![0.0; 6], vec![0.0; 20]]);
        assert!(matches!(
            g.matmul(nodes[0], nodes[1]),
            Err(AutodiffError::OpValidation { op: "matmul", .. })
        ));
        assert!(matches!(
            g.add(nodes[0], nodes[1]),
            Err(AutodiffError::ShapeMismatch { op: "add", .. })
        ));
        assert!(matches!(
            g.embed(nodes[0], &[99]),
            Err(AutodiffError::OpValidation { op: "embed", .. })
        ));
        assert!(matches!(
            g.slice_cols(nodes[0], 2, 5),
            Err(AutodiffError::OpValidation {
                op: "slice_cols",
                ..
            })
        ));
        assert!(matches!(
            g.value(NodeId { index: 99 }),
            Err(AutodiffError::UnknownNode { index: 99 })
        ));
    }

    #[test]
    fn backward_requires_a_scalar_root() {
        let mut g = Graph::new();
        let nodes = ids(&mut g, &[&[2, 2]], &[vec![0.0; 4]]);
        let sum = g.sum(nodes[0]).unwrap_or_else(|e| panic!("{e}"));
        let non_scalar = g
            .mul_scalar(nodes[0], 2.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(
            g.backward(non_scalar),
            Err(AutodiffError::NotScalar { .. })
        ));
        g.backward(sum).unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn fan_out_accumulates_gradients() {
        let mut g = Graph::new();
        let nodes = ids(&mut g, &[&[2]], &[vec![1.0, 2.0]]);
        let doubled = g
            .mul_scalar(nodes[0], 3.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let combined = g.add(nodes[0], doubled).unwrap_or_else(|e| panic!("{e}"));
        let loss = g.sum(combined).unwrap_or_else(|e| panic!("{e}"));
        g.backward(loss).unwrap_or_else(|e| panic!("{e}"));
        let grad = g
            .grad(nodes[0])
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_default();
        assert_eq!(grad, &[4.0, 4.0]);
    }

    /// Deterministic pseudo-random f32 pattern (no external deps).
    fn axpy_input(seed: u64, len: usize) -> (f32, Vec<f32>, Vec<f32>) {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 4096) as i32 as f32 / 512.0 - 4.0
        };
        let s = next();
        let slot: Vec<f32> = (0..len).map(|_| next()).collect();
        let row: Vec<f32> = (0..len).map(|_| next()).collect();
        (s, slot, row)
    }

    /// The AVX2 path must reproduce the scalar loop bit-for-bit: mul and
    /// add stay separate and lanes map 1:1 onto elements (D-0012).
    #[test]
    fn axpy_avx2_is_bit_identical_to_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return; // nothing to compare against on this machine
            }
            for (index, len) in [1usize, 7, 8, 9, 15, 16, 31, 32, 33, 255, 768, 1000]
                .into_iter()
                .enumerate()
            {
                let (s, slot, row) = axpy_input(0x9E37_79B9_7F4A_7C15 ^ index as u64, len);
                let mut scalar = slot.clone();
                for (slot, &value) in scalar.iter_mut().zip(&row) {
                    *slot += s * value;
                }
                let mut widened = slot.clone();
                // Safety: avx2 probed above.
                unsafe { axpy_avx2::axpy(&mut widened, s, &row) };
                for position in 0..len {
                    assert_eq!(
                        widened[position].to_bits(),
                        scalar[position].to_bits(),
                        "bit mismatch at len {len}, index {position}"
                    );
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let (s, slot, row) = axpy_input(1, 33);
            let mut expected = slot.clone();
            for (slot, &value) in expected.iter_mut().zip(&row) {
                *slot += s * value;
            }
            let mut actual = slot.clone();
            axpy_row(&mut actual, s, &row);
            assert_eq!(actual, expected);
        }
    }

    /// The batched matmul kernels route through `axpy_row`, so whatever
    /// path is enabled on this machine must still match the naive
    /// sequential-accumulation reference bit-for-bit.
    #[test]
    fn batched_nn_rows_matches_naive_reference() {
        let (batches, m, k, n) = (2usize, 5usize, 37usize, 65usize);
        let (_, a, _) = axpy_input(42, batches * m * k);
        let (_, b, _) = axpy_input(1337, batches * k * n);
        let mut out = vec![0.0f32; batches * m * n];
        batched_nn_rows(&mut out, &a, &b, batches, m, k, n);
        let mut reference = vec![0.0f32; batches * m * n];
        for o in 0..batches {
            for i in 0..m {
                for j in 0..n {
                    let mut total = 0.0f32;
                    for l in 0..k {
                        total += a[(o * m + i) * k + l] * b[(o * k + l) * n + j];
                    }
                    reference[(o * m + i) * n + j] = total;
                }
            }
        }
        for position in 0..out.len() {
            if gemm::fma_enabled() {
                // FMA tier reorders the reduction; deterministic but not
                // bit-identical to the sequential reference.
                assert!(
                    (out[position] - reference[position]).abs() < 1e-3,
                    "drift at {position}: {} vs {}",
                    out[position],
                    reference[position]
                );
            } else {
                assert_eq!(
                    out[position].to_bits(),
                    reference[position].to_bits(),
                    "bit mismatch at {position}"
                );
            }
        }
        // Determinism: a second run is bit-identical in either tier.
        let mut again = vec![0.0f32; out.len()];
        batched_nn_rows(&mut again, &a, &b, batches, m, k, n);
        assert_eq!(out, again);
    }

    /// FMA GEMM kernels (nn / nt / wgrad) against a scalar reference.

    #[test]
    fn gemm_kernels_match_scalar_reference() {
        if !gemm::fma_enabled() {
            return;
        }
        // m = 13 keeps at least one full 8-row tile per batch segment so the
        // AVX2 paths (not just the scalar edges) are exercised.
        let (batches, m, k, n) = (3usize, 13usize, 41usize, 33usize);
        let (_, a, _) = axpy_input(7, batches * m * k);
        let (_, b, _) = axpy_input(11, batches * k * n);
        let (_, bt, _) = axpy_input(13, batches * n * k);
        // nn: out[i, j] = sum_l a[i, l] * b[l, j]
        let mut out = vec![0.0f32; batches * m * n];
        assert!(gemm::batched_nn(&mut out, &a, &b, batches, m, k, n));
        for o in 0..batches {
            for i in 0..m {
                for j in 0..n {
                    let total: f32 = (0..k)
                        .map(|l| a[(o * m + i) * k + l] * b[(o * k + l) * n + j])
                        .sum();
                    assert!(
                        (out[(o * m + i) * n + j] - total).abs() < 1e-2,
                        "nn drift at ({o}, {i}, {j})"
                    );
                }
            }
        }
        // nt: out[i, j] = sum_l a[i, l] * bt[j, l]
        let mut out_t = vec![0.0f32; batches * m * n];
        assert!(gemm::batched_nt(&mut out_t, &a, &bt, batches, m, n, k));
        for o in 0..batches {
            for i in 0..m {
                for j in 0..n {
                    let total: f32 = (0..k)
                        .map(|l| a[(o * m + i) * k + l] * bt[(o * n + j) * k + l])
                        .sum();
                    assert!(
                        (out_t[(o * m + i) * n + j] - total).abs() < 1e-2,
                        "nt drift at ({o}, {i}, {j})"
                    );
                }
            }
        }
        // wgrad: out[l, j] = sum_i a[i, l] * g[i, j]
        let (_, g, _) = axpy_input(17, batches * m * n);
        let mut out_w = vec![0.0f32; batches * k * n];
        assert!(gemm::batched_wgrad(&mut out_w, &a, &g, batches, m, k, n));
        for o in 0..batches {
            for l in 0..k {
                for j in 0..n {
                    let total: f32 = (0..m)
                        .map(|i| a[(o * m + i) * k + l] * g[(o * m + i) * n + j])
                        .sum();
                    assert!(
                        (out_w[(o * k + l) * n + j] - total).abs() < 1e-2,
                        "wgrad drift at ({o}, {l}, {j})"
                    );
                }
            }
        }
        // Second scenario: k above the 512 k-block width exercises the
        // read-modify-write k-blocking of the nn kernel, and k % 8 == 0
        // exercises the no-tail path of the nt kernel.
        let (batches, m, k, n) = (2usize, 9usize, 600usize, 17usize);
        let (_, a, _) = axpy_input(19, batches * m * k);
        let (_, b, _) = axpy_input(23, batches * k * n);
        let (_, bt, _) = axpy_input(29, batches * n * k);
        let mut out = vec![0.0f32; batches * m * n];
        assert!(gemm::batched_nn(&mut out, &a, &b, batches, m, k, n));
        let mut out_t = vec![0.0f32; batches * m * n];
        assert!(gemm::batched_nt(&mut out_t, &a, &bt, batches, m, n, k));
        for o in 0..batches {
            for i in 0..m {
                for j in 0..n {
                    let nn_total: f32 = (0..k)
                        .map(|l| a[(o * m + i) * k + l] * b[(o * k + l) * n + j])
                        .sum();
                    assert!(
                        (out[(o * m + i) * n + j] - nn_total).abs() < 5e-2,
                        "nn k-blocked drift at ({o}, {i}, {j})"
                    );
                    let nt_total: f32 = (0..k)
                        .map(|l| a[(o * m + i) * k + l] * bt[(o * n + j) * k + l])
                        .sum();
                    assert!(
                        (out_t[(o * m + i) * n + j] - nt_total).abs() < 5e-2,
                        "nt no-tail drift at ({o}, {i}, {j})"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod bf16_probs_tests {
    use super::*;

    /// Round-trip: widening a quantized value is exact, and re-quantizing an
    /// already-bf16-representable value is the identity.
    #[test]
    fn quantize_widen_round_trip() {
        let mut state = 0x5eed_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32
        };
        for _ in 0..10_000 {
            let value = next();
            let bits = quantize_bf16(value);
            let widened = gemm::widen_bf16(bits);
            // Widening is exact, so re-quantizing recovers the same pattern.
            assert_eq!(quantize_bf16(widened), bits);
            // The widened value differs from the original by at most one bf16
            // ulp: relative error bounded by 2^-8 for normal values.
            let diff = (widened - value).abs();
            let scale = value.abs().max(f32::MIN_POSITIVE);
            assert!(diff / scale <= 0.004, "value={value} widened={widened}");
        }
        // Exact for bf16-representable inputs.
        for &value in &[0.0f32, 1.0, 0.5, 0.25, 1.0 / 128.0, 2.0 / 3.0 * 0.0 + 0.75] {
            let bits = quantize_bf16(value);
            assert_eq!(gemm::widen_bf16(bits), value);
        }
    }

    /// Monotonic: quantization never reverses order (RNE is monotonic).
    #[test]
    fn quantize_is_monotonic() {
        let mut previous = quantize_bf16(0.0);
        for step in 0..100_000 {
            let value = (step as f32) * 1e-5;
            let bits = quantize_bf16(value);
            assert!(bits >= previous, "order reversed at {value}");
            previous = bits;
        }
    }

    /// End-to-end A/B on one cross-entropy node: the f32 arm (flag off) must
    /// stay bit-identical to itself across toggles, and the bf16 arm must be
    /// deterministic, finite, and within a loose deviation bound. The exact
    /// deviation is RECORDED (printed), not asserted tightly - the bound here
    /// only catches gross breakage.
    #[test]
    fn ce_bf16_arm_deterministic_and_close() {
        let (n, d, vocab) = (24usize, 8usize, 64usize);
        let mut state = 0x20261204_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();

        let run = |bf16: bool| -> (f32, Vec<f32>, Vec<f32>) {
            BF16_PROBS.store(bf16, std::sync::atomic::Ordering::Relaxed);
            let mut graph = Graph::new();
            let h = graph
                .leaf(&[n, d], hidden.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let t = graph
                .leaf(&[vocab, d], table.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let loss = graph
                .cross_entropy_tied(h, t, &targets)
                .unwrap_or_else(|e| panic!("{e}"));
            let loss_value = graph.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
            graph.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let ghidden = graph
                .grad(h)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("hidden must have a gradient"))
                .to_vec();
            let gtable = graph
                .grad(t)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("table must have a gradient"))
                .to_vec();
            (loss_value, ghidden, gtable)
        };

        // Flag off twice: bit-identical.
        let (loss_a1, gh_a1, gt_a1) = run(false);
        let (loss_a2, gh_a2, gt_a2) = run(false);
        assert_eq!(loss_a1.to_bits(), loss_a2.to_bits());
        assert_eq!(gh_a1, gh_a2);
        assert_eq!(gt_a1, gt_a2);

        // bf16 arm twice: bit-identical within the arm (deterministic).
        let (loss_b1, gh_b1, gt_b1) = run(true);
        let (loss_b2, gh_b2, gt_b2) = run(true);
        assert_eq!(loss_b1.to_bits(), loss_b2.to_bits());
        assert_eq!(gh_b1, gh_b2);
        assert_eq!(gt_b1, gt_b2);

        // Restore the default (flag off) for the rest of the process.
        BF16_PROBS.store(false, std::sync::atomic::Ordering::Relaxed);

        // Arm B deviation from arm A: finite and small (bf16 ~2^-8 relative
        // on probs; gradients are differences of bounded quantities).
        assert!(loss_b1.is_finite() && loss_b1 >= 0.0);
        let loss_diff = (loss_b1 - loss_a1).abs();
        eprintln!("bf16 A/B: loss f32={loss_a1:.6} bf16={loss_b1:.6} diff={loss_diff:.3e}");
        assert!(loss_diff < 1e-2, "loss deviation too large: {loss_diff}");
        for (index, (a, b)) in gh_b1.iter().zip(&gh_a1).enumerate() {
            assert!(b.is_finite());
            let diff = (a - b).abs();
            assert!(
                diff <= 1e-2 + 4.0 * a.abs(),
                "ghidden[{index}] deviates: f32={a} bf16={b}"
            );
        }
        for (index, (a, b)) in gt_b1.iter().zip(&gt_a1).enumerate() {
            assert!(b.is_finite());
            let diff = (a - b).abs();
            assert!(
                diff <= 1e-2 + 4.0 * a.abs(),
                "gtable[{index}] deviates: f32={a} bf16={b}"
            );
        }
    }
}

#[cfg(test)]
mod thread_determinism_tests {
    use super::*;
    use crate::set_forced_parallel_threads;

    /// Serializing hook: `set_forced_parallel_threads` is process-global, so
    /// every test that forces a width takes this lock while it runs. Shared
    /// with `fused_ce_tests` below, which also toggles the process-global
    /// `FUSED_CE` flag while running.
    pub(super) static THREAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Regression test for the cross-thread-count fork audit: the tied-CE
    /// forward/backward must be bit-identical for every parallel partition
    /// width. `for_each_chunk_mut` partitions outputs differently per width;
    /// determinism holds because every output element's accumulation stays
    /// inside its own chunk (register-private accumulators, fixed per-element
    /// op order), never across chunk boundaries. Sizes are chosen so the
    /// gtable/ghidden buffers cross several partition boundaries between
    /// widths (the single-thread width is the whole buffer).
    #[test]
    fn ce_forward_backward_bit_identical_across_thread_counts() {
        let _guard = THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let mut state = 0x2026_1204_5EED_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();

        let run = || -> (u32, Vec<f32>, Vec<f32>) {
            let mut graph = Graph::new();
            let h = graph
                .leaf(&[n, d], hidden.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let t = graph
                .leaf(&[vocab, d], table.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let loss = graph
                .cross_entropy_tied(h, t, &targets)
                .unwrap_or_else(|e| panic!("{e}"));
            let loss_value = graph.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
            graph.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let ghidden = graph
                .grad(h)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("hidden must have a gradient"))
                .to_vec();
            let gtable = graph
                .grad(t)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("table must have a gradient"))
                .to_vec();
            (loss_value.to_bits(), ghidden, gtable)
        };

        // Reference run at automatic width (hook inactive).
        let baseline = run();
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            set_forced_parallel_threads(threads);
            let candidate = run();
            assert_eq!(
                candidate.0, baseline.0,
                "loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "ghidden differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "gtable differs at threads={threads}"
            );
        }
        set_forced_parallel_threads(0);
        let restored = run();
        assert_eq!(restored.0, baseline.0, "hook restore must return to auto");
        assert_eq!(restored.1, baseline.1);
        assert_eq!(restored.2, baseline.2);
    }

    /// Path F1 (flag `BYVA_TRAIN_FUSED_CE=1`): with the flag on, the whole
    /// tied-CE forward/backward must stay bit-identical for every parallel
    /// partition width. The fused kernel's block grid is a pure function of
    /// `vocab` and the ghidden reduction walks blocks in ascending order, so
    /// the thread partition only decides which blocks a task visits.
    #[test]
    fn ce_fused_flag_bit_identical_across_thread_counts() {
        let _guard = THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        FUSED_CE.store(true, std::sync::atomic::Ordering::Relaxed);
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let mut state = 0x2026_1204_5EED_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();

        let run = || -> (u32, Vec<f32>, Vec<f32>) {
            let mut graph = Graph::new();
            let h = graph
                .leaf(&[n, d], hidden.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let t = graph
                .leaf(&[vocab, d], table.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let loss = graph
                .cross_entropy_tied(h, t, &targets)
                .unwrap_or_else(|e| panic!("{e}"));
            let loss_value = graph.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
            graph.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let ghidden = graph
                .grad(h)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("hidden must have a gradient"))
                .to_vec();
            let gtable = graph
                .grad(t)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("table must have a gradient"))
                .to_vec();
            (loss_value.to_bits(), ghidden, gtable)
        };

        let baseline = run();
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            set_forced_parallel_threads(threads);
            let candidate = run();
            assert_eq!(
                candidate.0, baseline.0,
                "fused loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "fused ghidden differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "fused gtable differs at threads={threads}"
            );
        }
        set_forced_parallel_threads(0);
        let restored = run();
        assert_eq!(restored.0, baseline.0, "hook restore must return to auto");
        assert_eq!(restored.1, baseline.1);
        assert_eq!(restored.2, baseline.2);
        // Restore the default (flag off) for the rest of the process.
        FUSED_CE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod fused_ce_tests {
    use super::*;

    /// Path F1 A/B on one cross-entropy node: the fused arm (flag on) must
    /// be deterministic within the arm and stay close to the legacy blocked
    /// arm. The exact deviation is RECORDED (printed), not asserted tightly
    ///     - the bound only catches gross breakage; parity against the trainer
    ///     reference is governed by the harness gates (loss 5e-3 / weights
    ///     1e-3, see docs/PATH_F_FUSED_CE_PROPOSAL.md).
    #[test]
    fn ce_fused_arm_deterministic_and_close_to_legacy() {
        // Same process-global lock: this test toggles `FUSED_CE` (and the
        // thread-determinism tests force partition widths) - both are
        // process-global state.
        let _guard = super::thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let mut state = 0x2026_1204_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();

        let run = |fused: bool| -> (f32, Vec<f32>, Vec<f32>) {
            FUSED_CE.store(fused, std::sync::atomic::Ordering::Relaxed);
            let mut graph = Graph::new();
            let h = graph
                .leaf(&[n, d], hidden.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let t = graph
                .leaf(&[vocab, d], table.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let loss = graph
                .cross_entropy_tied(h, t, &targets)
                .unwrap_or_else(|e| panic!("{e}"));
            let loss_value = graph.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
            graph.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let ghidden = graph
                .grad(h)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("hidden must have a gradient"))
                .to_vec();
            let gtable = graph
                .grad(t)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("table must have a gradient"))
                .to_vec();
            (loss_value, ghidden, gtable)
        };

        // Legacy arm twice: bit-identical (flag off must stay untouched).
        let (loss_a1, gh_a1, gt_a1) = run(false);
        let (loss_a2, gh_a2, gt_a2) = run(false);
        assert_eq!(loss_a1.to_bits(), loss_a2.to_bits());
        assert_eq!(gh_a1, gh_a2);
        assert_eq!(gt_a1, gt_a2);

        // Fused arm twice: bit-identical within the arm (deterministic).
        let (loss_b1, gh_b1, gt_b1) = run(true);
        let (loss_b2, gh_b2, gt_b2) = run(true);
        assert_eq!(loss_b1.to_bits(), loss_b2.to_bits());
        assert_eq!(gh_b1, gh_b2);
        assert_eq!(gt_b1, gt_b2);

        // Restore the default (flag off) for the rest of the process.
        FUSED_CE.store(false, std::sync::atomic::Ordering::Relaxed);

        // Forward must be untouched by a backward-only path change.
        assert_eq!(loss_a1.to_bits(), loss_b1.to_bits());

        // Arm B deviation from arm A: finite and small (f32 accumulation
        // order only). Record the maxima for the A/B record.
        let mut max_gh = 0.0f32;
        for (index, (a, b)) in gh_b1.iter().zip(&gh_a1).enumerate() {
            assert!(b.is_finite());
            let diff = (a - b).abs();
            max_gh = max_gh.max(diff);
            assert!(
                diff <= 1e-4 + 1e-2 * a.abs(),
                "ghidden[{index}] deviates: legacy={a} fused={b}"
            );
        }
        let mut max_gt = 0.0f32;
        for (index, (a, b)) in gt_b1.iter().zip(&gt_a1).enumerate() {
            assert!(b.is_finite());
            let diff = (a - b).abs();
            max_gt = max_gt.max(diff);
            assert!(
                diff <= 1e-4 + 1e-2 * a.abs(),
                "gtable[{index}] deviates: legacy={a} fused={b}"
            );
        }
        eprintln!("fused A/B: max|dghidden|={max_gh:.3e} max|dgtable|={max_gt:.3e}");
    }
}

#[cfg(test)]
mod softmax_ilp4_tests {
    use super::*;
    use crate::set_forced_parallel_threads;

    /// TB3 kernel test (flag `BYVA_TRAIN_SOFTMAX_ILP4`, default OFF):
    /// `softmax_row_ilp4` must keep `max` and every stored exponential
    /// bit-identical to `softmax_row` - the max pass is a pure selection
    /// (order-independent) and the per-vector exp/store sequence is
    /// unchanged - while the f64 sum (4 partials folded pairwise) must stay
    /// within f64-rounding distance of an exact scalar reference computed
    /// from the original logits. Shapes cover a sub-vector tail, a single
    /// vector, and full unrolled strides. Gate matches the REA-3 standalone
    /// sweep bench (max abs < 1e-5, sum rel < 2e-6).
    #[test]
    fn softmax_row_ilp4_matches_reference_and_legacy_exponentials() {
        let mut state = 0x2026_1204_1DB4_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        for &len in &[7usize, 8, 24, 1000, 4096, 32771] {
            let data: Vec<f32> = (0..len).map(|_| next() * 12.0).collect();
            let mut a = data.clone();
            let mut b = data.clone();
            // Safety: test process probed avx2/fma via `fma_enabled()`.
            let (max_a, sum_a) = unsafe { softmax_avx2::softmax_row(&mut a) };
            let (max_b, sum_b) = unsafe { softmax_avx2::softmax_row_ilp4(&mut b) };
            assert_eq!(
                max_a.to_bits(),
                max_b.to_bits(),
                "max must be bit-identical (pure selection), len={len}"
            );
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "stored exponentials must be bit-identical, len={len}"
            );
            // Exact scalar reference from the ORIGINAL logits.
            let mut ref_max = f32::NEG_INFINITY;
            for &v in &data {
                if v > ref_max {
                    ref_max = v;
                }
            }
            let mut ref_sum = 0.0f64;
            for &v in &data {
                ref_sum += f64::from(f32::exp(v - ref_max));
            }
            assert!(
                (max_b - ref_max).abs() < 1e-5,
                "max deviates from reference, len={len}"
            );
            let rel = ((sum_b - ref_sum) / ref_sum).abs();
            let rel_a = ((sum_a - ref_sum) / ref_sum).abs();
            assert!(
                rel < 2e-6 && rel_a < 2e-6,
                "sum rel err ilp4={rel:.2e} legacy={rel_a:.2e} exceeds gate, len={len}"
            );
        }
    }

    /// TB3 (flag `BYVA_TRAIN_SOFTMAX_ILP4=1`): with the flag on, the whole
    /// tied-CE forward/backward must stay bit-identical for every parallel
    /// partition width. The ILP4 sweep computes each row sequentially with a
    /// thread-independent pairwise fold, so the partition only decides which
    /// rows a task visits. Same process-global lock as the other flag tests
    /// (this test toggles `SOFTMAX_ILP4` while they force thread widths).
    #[test]
    fn ce_ilp4_flag_bit_identical_across_thread_counts() {
        let _guard = super::thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        SOFTMAX_ILP4.store(true, std::sync::atomic::Ordering::Relaxed);
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let mut state = 0x2026_1204_1DB4_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();

        let run = || -> (u32, Vec<f32>, Vec<f32>) {
            let mut graph = Graph::new();
            let h = graph
                .leaf(&[n, d], hidden.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let t = graph
                .leaf(&[vocab, d], table.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let loss = graph
                .cross_entropy_tied(h, t, &targets)
                .unwrap_or_else(|e| panic!("{e}"));
            let loss_value = graph.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
            graph.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let ghidden = graph
                .grad(h)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("hidden must have a gradient"))
                .to_vec();
            let gtable = graph
                .grad(t)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("table must have a gradient"))
                .to_vec();
            (loss_value.to_bits(), ghidden, gtable)
        };

        let baseline = run();
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            set_forced_parallel_threads(threads);
            let candidate = run();
            assert_eq!(
                candidate.0, baseline.0,
                "ilp4 loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "ilp4 ghidden differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "ilp4 gtable differs at threads={threads}"
            );
        }
        set_forced_parallel_threads(0);
        let restored = run();
        assert_eq!(restored.0, baseline.0, "hook restore must return to auto");
        assert_eq!(restored.1, baseline.1);
        assert_eq!(restored.2, baseline.2);
        // Restore the default (flag off) for the rest of the process.
        SOFTMAX_ILP4.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// TB3 A/B on one cross-entropy node: the ILP4 arm (flag on) must be
    /// deterministic within the arm, keep the forward statistics effectively
    /// untouched (max is bit-identical; only the f64 sum fold order
    /// changes), and stay close to the legacy 1-wide arm. The exact
    /// deviation is RECORDED (printed); the loose bound only catches gross
    /// breakage - parity against the trainer reference is governed by the
    /// harness gates (loss 5e-3 / weights 1e-3, see
    /// docs/TRANSFORMER_BLOCK_AUDIT.md).
    #[test]
    fn ce_ilp4_arm_deterministic_and_close_to_legacy() {
        let _guard = super::thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let mut state = 0x2026_1204_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();

        let run = |ilp4: bool| -> (f32, Vec<f32>, Vec<f32>) {
            SOFTMAX_ILP4.store(ilp4, std::sync::atomic::Ordering::Relaxed);
            let mut graph = Graph::new();
            let h = graph
                .leaf(&[n, d], hidden.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let t = graph
                .leaf(&[vocab, d], table.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let loss = graph
                .cross_entropy_tied(h, t, &targets)
                .unwrap_or_else(|e| panic!("{e}"));
            let loss_value = graph.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
            graph.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let ghidden = graph
                .grad(h)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("hidden must have a gradient"))
                .to_vec();
            let gtable = graph
                .grad(t)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("table must have a gradient"))
                .to_vec();
            (loss_value, ghidden, gtable)
        };

        // Legacy arm twice: bit-identical (flag off must stay untouched).
        let (loss_a1, gh_a1, gt_a1) = run(false);
        let (loss_a2, gh_a2, gt_a2) = run(false);
        assert_eq!(loss_a1.to_bits(), loss_a2.to_bits());
        assert_eq!(gh_a1, gh_a2);
        assert_eq!(gt_a1, gt_a2);

        // ILP4 arm twice: bit-identical within the arm (deterministic).
        let (loss_b1, gh_b1, gt_b1) = run(true);
        let (loss_b2, gh_b2, gt_b2) = run(true);
        assert_eq!(loss_b1.to_bits(), loss_b2.to_bits());
        assert_eq!(gh_b1, gh_b2);
        assert_eq!(gt_b1, gt_b2);

        // Restore the default (flag off) for the rest of the process.
        SOFTMAX_ILP4.store(false, std::sync::atomic::Ordering::Relaxed);

        // Forward statistics are near-identical: max is bit-identical and
        // only the f64 sum fold order differs, so the loss moves by f64
        // rounding of one ln() only.
        let dloss = (loss_a1 - loss_b1).abs();
        assert!(
            dloss < 1e-9,
            "loss deviates more than one ln rounding: {dloss:.3e}"
        );

        // Arm B deviation from arm A: finite and small (f64 fold order only,
        // propagated through one scalar row-scale per row).
        let mut max_gh = 0.0f32;
        for (index, (a, b)) in gh_b1.iter().zip(&gh_a1).enumerate() {
            assert!(b.is_finite());
            let diff = (a - b).abs();
            max_gh = max_gh.max(diff);
            assert!(
                diff <= 1e-4 + 1e-2 * a.abs(),
                "ghidden[{index}] deviates: legacy={a} ilp4={b}"
            );
        }
        let mut max_gt = 0.0f32;
        for (index, (a, b)) in gt_b1.iter().zip(&gt_a1).enumerate() {
            assert!(b.is_finite());
            let diff = (a - b).abs();
            max_gt = max_gt.max(diff);
            assert!(
                diff <= 1e-4 + 1e-2 * a.abs(),
                "gtable[{index}] deviates: legacy={a} ilp4={b}"
            );
        }
        eprintln!(
            "ilp4 A/B: |dloss|={dloss:.3e} max|dghidden|={max_gh:.3e} max|dgtable|={max_gt:.3e}"
        );
    }
}

// ---------------------------------------------------------------------------
// faer GEMM backend E2E test (feature `faer-gemm`; absent from the default
// build). Serializes on `TEST_HOOK_LOCK` (backend flag) and `THREAD_LOCK`
// (forced thread width) - lock order THREAD_LOCK then TEST_HOOK_LOCK.
// ---------------------------------------------------------------------------
#[cfg(all(test, feature = "faer-gemm"))]
mod faer_gemm_tests {
    use super::*;
    use crate::gemm::set_faer_gemm_backend_for_test;
    use crate::set_forced_parallel_threads;

    /// faer backend (`BYVA_TRAIN_GEMM_BACKEND=faer` under the `faer-gemm`
    /// feature): with the backend active, the whole tied-CE forward/backward
    /// must stay bit-identical for every parallel partition width. The faer
    /// block grid is a pure function of the shape and each disjoint block is
    /// one `Par::Seq` call, so the thread partition only decides which
    /// blocks a task visits.
    #[test]
    fn faer_backend_flag_bit_identical_across_thread_counts() {
        let _thread_guard = super::thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _flag_guard = crate::TEST_HOOK_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        set_faer_gemm_backend_for_test(true);
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let mut state = 0x2026_1204_FAE5_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();

        let run = || -> (u32, Vec<f32>, Vec<f32>) {
            let mut graph = Graph::new();
            let h = graph
                .leaf(&[n, d], hidden.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let t = graph
                .leaf(&[vocab, d], table.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            let loss = graph
                .cross_entropy_tied(h, t, &targets)
                .unwrap_or_else(|e| panic!("{e}"));
            let loss_value = graph.value(loss).unwrap_or_else(|e| panic!("{e}")).data()[0];
            graph.backward(loss).unwrap_or_else(|e| panic!("{e}"));
            let ghidden = graph
                .grad(h)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("hidden must have a gradient"))
                .to_vec();
            let gtable = graph
                .grad(t)
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("table must have a gradient"))
                .to_vec();
            (loss_value.to_bits(), ghidden, gtable)
        };

        let baseline = run();
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            set_forced_parallel_threads(threads);
            let candidate = run();
            assert_eq!(
                candidate.0, baseline.0,
                "faer loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "faer ghidden differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "faer gtable differs at threads={threads}"
            );
        }
        set_forced_parallel_threads(0);
        let restored = run();
        assert_eq!(restored.0, baseline.0, "hook restore must return to auto");
        assert_eq!(restored.1, baseline.1);
        assert_eq!(restored.2, baseline.2);
        // Restore the default (backend off) for the rest of the process.
        set_faer_gemm_backend_for_test(false);
    }
}

#[cfg(test)]
mod ln_avx2_tests {
    //! TB5 gates: scalar-reference parity (tolerance-based, the fold order
    //! and one-pass variance differ by design) and bit-identity across
    //! forced thread counts (the block grid is thread-independent).

    use super::*;
    use crate::set_forced_parallel_threads;

    /// Serializes the flag-toggling tests: `LN_AVX2` is process-global and
    /// the default test runner runs tests in parallel.
    static LN_FLAG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct LnCase {
        n: usize,
        d: usize,
        x: Vec<f32>,
        gain: Vec<f32>,
        bias: Vec<f32>,
        eps: f32,
    }

    fn ln_case(n: usize, d: usize) -> LnCase {
        let x: Vec<f32> = (0..n * d)
            .map(|i| ((i * 7919) % 1013) as f32 / 506.5 - 1.0 + (i % 17) as f32 * 0.05)
            .collect();
        let gain: Vec<f32> = (0..d).map(|j| 0.5 + (j % 7) as f32 * 0.1).collect();
        let bias: Vec<f32> = (0..d).map(|j| -0.2 + (j % 5) as f32 * 0.05).collect();
        LnCase {
            n,
            d,
            x,
            gain,
            bias,
            eps: 1e-5,
        }
    }

    fn run_ln(case: &LnCase, avx2: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        LN_AVX2.store(avx2, std::sync::atomic::Ordering::Relaxed);
        let mut g = Graph::new();
        let x = g
            .leaf(&[case.n, case.d], case.x.clone())
            .unwrap_or_else(|e| panic!("{e}"));
        let gain = g
            .leaf(&[case.d], case.gain.clone())
            .unwrap_or_else(|e| panic!("{e}"));
        let bias = g
            .leaf(&[case.d], case.bias.clone())
            .unwrap_or_else(|e| panic!("{e}"));
        let y = g
            .layer_norm(x, gain, bias, case.eps)
            .unwrap_or_else(|e| panic!("{e}"));
        let seed: Vec<f32> = (0..case.n * case.d)
            .map(|i| ((i * 104729) % 997) as f32 / 498.5 - 1.0)
            .collect();
        let seed_leaf = g
            .leaf(&[case.n, case.d], seed)
            .unwrap_or_else(|e| panic!("{e}"));
        let product = g.mul(y, seed_leaf).unwrap_or_else(|e| panic!("{e}"));
        let root = g.sum(product).unwrap_or_else(|e| panic!("{e}"));
        g.backward(root).unwrap_or_else(|e| panic!("{e}"));
        let out = g.value(y).unwrap_or_else(|e| panic!("{e}")).data().to_vec();
        let gx = g
            .grad(x)
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("x must have a gradient"))
            .to_vec();
        let dgain = g
            .grad(gain)
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("gain must have a gradient"))
            .to_vec();
        LN_AVX2.store(false, std::sync::atomic::Ordering::Relaxed);
        (out, gx, dgain)
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn layer_norm_avx2_matches_scalar_reference_across_shapes() {
        let _guard = LN_FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for &(n, d) in &[
            (1usize, 1usize),
            (3, 1),
            (2, 3),
            (2, 4),
            (5, 5),
            (17, 8),
            (16, 16),
            (33, 17),
            (16, 64),
            (35, 128),
            (16, 256),
        ] {
            let case = ln_case(n, d);
            let (out_scalar, gx_scalar, dgain_scalar) = run_ln(&case, false);
            let (out_avx2, gx_avx2, dgain_avx2) = run_ln(&case, true);
            let gate = 2e-6f32;
            assert!(
                max_abs(&out_avx2, &out_scalar) <= gate,
                "n={n} d={d}: fwd out diff {}",
                max_abs(&out_avx2, &out_scalar)
            );
            assert!(
                max_abs(&gx_avx2, &gx_scalar) <= gate,
                "n={n} d={d}: gx diff {}",
                max_abs(&gx_avx2, &gx_scalar)
            );
            assert!(
                max_abs(&dgain_avx2, &dgain_scalar) <= gate,
                "n={n} d={d}: dgain diff {}",
                max_abs(&dgain_avx2, &dgain_scalar)
            );
        }
    }

    #[test]
    fn layer_norm_avx2_bit_identical_across_thread_counts() {
        let _guard = LN_FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let case = ln_case(64, 128);
        let mut reference: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = None;
        for threads in [1usize, 2, 3, 5, 8, 16] {
            set_forced_parallel_threads(threads);
            let run = run_ln(&case, true);
            match &reference {
                None => reference = Some(run),
                Some((out, gx, dgain)) => {
                    assert_eq!(&run.0, out, "fwd out differs at threads={threads}");
                    assert_eq!(&run.1, gx, "gx differs at threads={threads}");
                    assert_eq!(&run.2, dgain, "dgain differs at threads={threads}");
                }
            }
        }
        set_forced_parallel_threads(0);
    }

    #[test]
    fn layer_norm_scalar_flag_off_stays_bit_identical() {
        let _guard = LN_FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let case = ln_case(32, 64);
        let a = run_ln(&case, false);
        let b = run_ln(&case, false);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2, b.2);
    }
}

#[cfg(all(test, feature = "faer-gemm"))]
mod ce_nnform_tests {
    use super::*;
    use crate::gemm::set_faer_gemm_backend_for_test;
    use crate::set_forced_parallel_threads;

    fn lock_all() -> (
        std::sync::MutexGuard<'static, ()>,
        std::sync::MutexGuard<'static, ()>,
    ) {
        let threads = super::thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let backend = crate::TEST_HOOK_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (threads, backend)
    }

    pub(super) fn fixture(n: usize, d: usize, vocab: usize) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        let mut state = 0x2026_1207_5EED_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();
        (hidden, table, targets)
    }

    pub(super) fn run_ce(
        n: usize,
        d: usize,
        vocab: usize,
        hidden: &[f32],
        table: &[f32],
        targets: &[u32],
    ) -> (u32, Vec<f32>, Vec<f32>) {
        let dims = CeDims { n, d, vocab };
        let (rows, probs) = ce_forward_blocked(hidden, table, targets, dims);
        let row_scale: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64 * 0.05).collect();
        let (ghidden, gtable) =
            ce_backward_blocked(hidden, table, targets, &rows, &row_scale, &probs, dims);
        (rows[0].loss.to_bits() as u32, ghidden, gtable)
    }

    /// Preregistered determinism contract for `BYVA_TRAIN_CE_NN_FORM=1`: the
    /// whole tied-CE forward/backward must stay bit-identical for every
    /// forced parallel width. The nn-form kernels parallelize through
    /// `Par::rayon(parallel_threads())`, so this genuinely exercises
    /// different faer partition widths - a faer-side k-split would break the
    /// per-element contraction order and fail here.
    #[test]
    fn ce_nnform_flag_bit_identical_across_thread_counts() {
        let (_t, _b) = lock_all();
        set_faer_gemm_backend_for_test(true);
        CE_NN_FORM.store(true, std::sync::atomic::Ordering::Relaxed);
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let (hidden, table, targets) = fixture(n, d, vocab);
        let baseline = run_ce(n, d, vocab, &hidden, &table, &targets);
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            set_forced_parallel_threads(threads);
            let candidate = run_ce(n, d, vocab, &hidden, &table, &targets);
            assert_eq!(
                candidate.0, baseline.0,
                "nn-form loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "nn-form ghidden differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "nn-form gtable differs at threads={threads}"
            );
        }
        set_forced_parallel_threads(0);
        CE_NN_FORM.store(false, std::sync::atomic::Ordering::Relaxed);
        set_faer_gemm_backend_for_test(false);
    }

    /// The nn-form arm must track the legacy kernels closely (loose bound
    /// only; the micro-bench oracle measured bit-identity at the production
    /// shape, and the A/B parity gates govern adoption).
    #[test]
    fn ce_nnform_close_to_legacy() {
        let (_t, _b) = lock_all();
        set_faer_gemm_backend_for_test(true);
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let (hidden, table, targets) = fixture(n, d, vocab);
        let legacy = run_ce(n, d, vocab, &hidden, &table, &targets);
        CE_NN_FORM.store(true, std::sync::atomic::Ordering::Relaxed);
        let nnform = run_ce(n, d, vocab, &hidden, &table, &targets);
        CE_NN_FORM.store(false, std::sync::atomic::Ordering::Relaxed);
        set_faer_gemm_backend_for_test(false);
        let loss_a = f32::from_bits(legacy.0);
        let loss_b = f32::from_bits(nnform.0);
        assert!(
            (loss_a - loss_b).abs() <= 1e-4 + loss_a.abs() * 1e-4,
            "loss deviates: legacy={loss_a} nn-form={loss_b}"
        );
        let mut worst_g = 0.0f32;
        for (a, b) in legacy.1.iter().zip(&nnform.1) {
            worst_g = worst_g.max((a - b).abs());
        }
        let mut worst_t = 0.0f32;
        for (a, b) in legacy.2.iter().zip(&nnform.2) {
            worst_t = worst_t.max((a - b).abs());
        }
        println!("ce_nnform worst ghidden diff {worst_g:.3e}, worst gtable diff {worst_t:.3e}");
        assert!(worst_g <= 1e-3, "ghidden deviates: {worst_g}");
        assert!(worst_t <= 1e-2, "gtable deviates: {worst_t}");
    }
}

// ---------------------------------------------------------------------------
// P1 CE-chain bundle tests: the probs arena (PooledBuf + bounded pool) and
// the gtable row-major-dst faer variant. Serializes on `THREAD_LOCK` (forced
// thread width) and `TEST_HOOK_LOCK` (backend/nn-form flags) - lock order
// THREAD_LOCK then TEST_HOOK_LOCK.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod probs_arena_tests {
    use super::*;

    fn lock_all() -> std::sync::MutexGuard<'static, ()> {
        super::thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The hook lock only exists with the `faer-gemm` feature; the arena
    /// itself is feature-independent, so the call sites (and this guard)
    /// are feature-gated too.
    #[cfg(feature = "faer-gemm")]
    fn lock_hooks() -> std::sync::MutexGuard<'static, ()> {
        crate::TEST_HOOK_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Local copies of the CE fixture/driver: `ce_nnform_tests` (the shared
    /// helpers' home) is gated behind the `faer-gemm` feature, while the
    /// arena path is feature-independent and must be exercised in the
    /// default build too.
    fn fixture(n: usize, d: usize, vocab: usize) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        let mut state = 0x2026_1207_5EED_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let hidden: Vec<f32> = (0..n * d).map(|_| next()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let targets: Vec<u32> = (0..n).map(|i| (i * 7 % vocab) as u32).collect();
        (hidden, table, targets)
    }

    fn run_ce(
        n: usize,
        d: usize,
        vocab: usize,
        hidden: &[f32],
        table: &[f32],
        targets: &[u32],
    ) -> (u32, Vec<f32>, Vec<f32>) {
        let dims = CeDims { n, d, vocab };
        let (rows, probs) = ce_forward_blocked(hidden, table, targets, dims);
        let row_scale: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64 * 0.05).collect();
        let (ghidden, gtable) =
            ce_backward_blocked(hidden, table, targets, &rows, &row_scale, &probs, dims);
        (rows[0].loss.to_bits() as u32, ghidden, gtable)
    }

    fn pool_len() -> usize {
        probs_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    fn drain_pool() {
        probs_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    #[test]
    fn probs_pool_take_recycle_and_cap() {
        let _t = lock_all();
        #[cfg(feature = "faer-gemm")]
        let _h = lock_hooks();
        drain_pool();
        let len = PROBS_POOL_MIN_CELLS;

        let mut first = PooledBuf {
            buf: probs_pool_take(len),
            pooled: true,
        };
        assert_eq!(first.buf.len(), len);
        assert!(
            first.buf.iter().all(|&v| v == 0.0),
            "fresh pool buffer must be zeroed"
        );
        first.buf.iter_mut().for_each(|v| *v = 1.0);

        let second = PooledBuf {
            buf: probs_pool_take(len),
            pooled: true,
        };
        assert_ne!(
            first.buf.as_ptr(),
            second.buf.as_ptr(),
            "empty pool must hand out a fresh buffer"
        );
        assert!(
            second.buf.iter().all(|&v| v == 0.0),
            "fresh pool buffer must be zeroed"
        );

        drop(first);
        drop(second);
        assert_eq!(pool_len(), 2, "both pooled drops must recycle");

        let third = PooledBuf {
            buf: probs_pool_take(len),
            pooled: true,
        };
        let fourth = PooledBuf {
            buf: probs_pool_take(len),
            pooled: true,
        };
        assert_eq!(pool_len(), 0, "take must drain the pool");
        drop(third);
        drop(fourth);
        assert_eq!(pool_len(), 2);

        let unpooled = PooledBuf {
            buf: vec![1.0; len],
            pooled: false,
        };
        drop(unpooled);
        assert_eq!(pool_len(), 2, "unpooled buffers must never recycle");

        let small = PooledBuf {
            buf: vec![1.0; PROBS_POOL_MIN_CELLS - 1],
            pooled: true,
        };
        drop(small);
        assert_eq!(pool_len(), 2, "sub-threshold buffers must not recycle");

        let overflow = PooledBuf {
            buf: vec![1.0; len],
            pooled: true,
        };
        drop(overflow);
        assert_eq!(pool_len(), 2, "pool cap must be enforced");

        drain_pool();
        assert_eq!(pool_len(), 0);
    }

    /// With the arena flag on, the whole tied-CE forward/backward must stay
    /// bit-identical to the flag-off path for every forced parallel width:
    /// the logits GEMM runs `Accum::Replace` and the softmax sweep writes
    /// every row, so a recycled buffer is indistinguishable from a fresh
    /// zeroed allocation.
    #[test]
    fn probs_arena_flag_bit_identical_across_thread_counts() {
        let _t = lock_all();
        #[cfg(feature = "faer-gemm")]
        let _h = lock_hooks();
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let (hidden, table, targets) = fixture(n, d, vocab);
        set_probs_arena_for_test(false);
        let baseline = run_ce(n, d, vocab, &hidden, &table, &targets);
        set_probs_arena_for_test(true);
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            crate::set_forced_parallel_threads(threads);
            let candidate = run_ce(n, d, vocab, &hidden, &table, &targets);
            assert_eq!(
                candidate.0, baseline.0,
                "arena loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "arena ghidden differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "arena gtable differs at threads={threads}"
            );
        }
        crate::set_forced_parallel_threads(0);
        set_probs_arena_for_test(false);
    }

    /// A pool buffer carrying garbage must still produce bit-identical
    /// results: prime the pool with a non-zero buffer at the fixture's exact
    /// length, then run the CE path with the flag on so the take hands out
    /// the poisoned buffer.
    #[test]
    fn probs_arena_recycled_garbage_buffer_bit_identical() {
        let _t = lock_all();
        #[cfg(feature = "faer-gemm")]
        let _h = lock_hooks();
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let (hidden, table, targets) = fixture(n, d, vocab);
        set_probs_arena_for_test(false);
        let baseline = run_ce(n, d, vocab, &hidden, &table, &targets);

        drain_pool();
        let garbage: Vec<f32> = (0..n * vocab)
            .map(|i| (i as f32 * 0.611_3) % 7.0 - 3.5)
            .collect();
        probs_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(garbage);

        set_probs_arena_for_test(true);
        let candidate = run_ce(n, d, vocab, &hidden, &table, &targets);
        assert_eq!(
            candidate.0, baseline.0,
            "garbage pool buffer changed the loss"
        );
        assert_eq!(
            candidate.1, baseline.1,
            "garbage pool buffer changed ghidden"
        );
        assert_eq!(
            candidate.2, baseline.2,
            "garbage pool buffer changed gtable"
        );

        set_probs_arena_for_test(false);
        drain_pool();
    }
}

#[cfg(all(test, feature = "faer-gemm"))]
mod gtable_rm_tests {
    use super::*;
    use crate::gemm::set_faer_gemm_backend_for_test;
    use crate::gemm::set_gtable_row_major_for_test;

    fn lock_all() -> (
        std::sync::MutexGuard<'static, ()>,
        std::sync::MutexGuard<'static, ()>,
    ) {
        let threads = super::thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let hooks = crate::TEST_HOOK_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (threads, hooks)
    }

    /// Preregistered determinism contract for the row-major-dst gtable
    /// variant (the study's v2 oracle): bit-identical to the production
    /// col-major-dst view for every forced parallel width, including the
    /// naive transpose back into the row-major `gtable`.
    #[test]
    fn gtable_rm_flag_bit_identical_across_thread_counts() {
        let (_t, _b) = lock_all();
        set_faer_gemm_backend_for_test(true);
        CE_NN_FORM.store(true, std::sync::atomic::Ordering::Relaxed);
        let (n, d, vocab) = (192usize, 64usize, 4096usize);
        let (hidden, table, targets) = super::ce_nnform_tests::fixture(n, d, vocab);
        set_gtable_row_major_for_test(false);
        let baseline = super::ce_nnform_tests::run_ce(n, d, vocab, &hidden, &table, &targets);
        set_gtable_row_major_for_test(true);
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            crate::set_forced_parallel_threads(threads);
            let candidate = super::ce_nnform_tests::run_ce(n, d, vocab, &hidden, &table, &targets);
            assert_eq!(
                candidate.0, baseline.0,
                "row-major gtable loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "row-major gtable ghidden differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "row-major gtable gtable differs at threads={threads}"
            );
        }
        crate::set_forced_parallel_threads(0);
        set_gtable_row_major_for_test(false);
        CE_NN_FORM.store(false, std::sync::atomic::Ordering::Relaxed);
        set_faer_gemm_backend_for_test(false);
    }
}

#[cfg(test)]
mod reshape_single_copy_tests {
    use super::*;

    fn lock_all() -> std::sync::MutexGuard<'static, ()> {
        thread_determinism_tests::THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn fixture(rows: usize, in_features: usize, out_features: usize) -> (Vec<f32>, Vec<f32>) {
        let mut state = 0x2026_1207_BEEF_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let x: Vec<f32> = (0..rows * in_features).map(|_| next()).collect();
        let w: Vec<f32> = (0..out_features * in_features)
            .map(|_| next() * 0.25)
            .collect();
        (x, w)
    }

    /// Mirrors the trainer's `linear` helper: two reshapes into the batched
    /// matmul, one reshape out, scalar loss, full backward. Returns the loss
    /// bit pattern plus both leaf gradients so every reshape on the tape is
    /// covered by the comparison.
    fn run_linear_like(
        rows: usize,
        in_features: usize,
        out_features: usize,
        x: &[f32],
        w: &[f32],
    ) -> (u32, Vec<f32>, Vec<f32>) {
        let mut graph = Graph::new();
        let x_id = graph.leaf(&[rows, in_features], x.to_vec()).unwrap();
        let w_id = graph
            .leaf(&[out_features, in_features], w.to_vec())
            .unwrap();
        let batched_x = graph.reshape(x_id, &[1, rows, in_features]).unwrap();
        let batched_w = graph
            .reshape(w_id, &[1, out_features, in_features])
            .unwrap();
        let product = graph.batched_matmul_nt(batched_x, batched_w).unwrap();
        let out = graph.reshape(product, &[rows, out_features]).unwrap();
        let loss = graph.sum(out).unwrap();
        graph.backward(loss).unwrap();
        let loss_bits = graph.value(loss).unwrap().data()[0].to_bits();
        let gx = graph.grad(x_id).unwrap().unwrap().to_vec();
        let gw = graph.grad(w_id).unwrap().unwrap().to_vec();
        (loss_bits, gx, gw)
    }

    /// The single-copy path must stay bit-identical to the legacy double-copy
    /// path for every forced parallel width: the removed copy produced the
    /// exact same bytes, so both flag states must agree on loss and grads.
    #[test]
    fn reshape_single_copy_flag_bit_identical_across_thread_counts() {
        let _t = lock_all();
        let (rows, in_features, out_features) = (48usize, 32usize, 64usize);
        let (x, w) = fixture(rows, in_features, out_features);
        set_reshape_single_copy_for_test(false);
        let baseline = run_linear_like(rows, in_features, out_features, &x, &w);
        set_reshape_single_copy_for_test(true);
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            crate::set_forced_parallel_threads(threads);
            let candidate = run_linear_like(rows, in_features, out_features, &x, &w);
            assert_eq!(
                candidate.0, baseline.0,
                "single-copy loss differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "single-copy gx differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "single-copy gw differs at forced threads={threads}"
            );
        }
        crate::set_forced_parallel_threads(0);
        set_reshape_single_copy_for_test(false);
    }

    /// The reshape node must reinterpret (not transform) its input: the
    /// output buffer equals the input buffer element-for-element under both
    /// flag states, and the recorded shape matches the requested shape.
    #[test]
    fn reshape_preserves_data_and_shape_under_both_flags() {
        let _t = lock_all();
        let (x, _w) = fixture(6usize, 8usize, 4usize);
        for &flag in &[false, true] {
            set_reshape_single_copy_for_test(flag);
            let mut graph = Graph::new();
            let x_id = graph.leaf(&[6, 8], x.clone()).unwrap();
            let reshaped = graph.reshape(x_id, &[2, 3, 8]).unwrap();
            assert_eq!(graph.value(reshaped).unwrap().shape(), &[2, 3, 8]);
            assert_eq!(graph.value(reshaped).unwrap().data(), &x[..]);
        }
        set_reshape_single_copy_for_test(false);
    }
}

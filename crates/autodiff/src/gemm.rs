//! Register-blocked AVX2+FMA GEMM kernels for the training hot paths.
//!
//! Index loops are the natural spelling here: every iteration does raw
//! pointer arithmetic tied to the loop variable, so iterator forms would
//! obscure the kernel body.
#![allow(clippy::needless_range_loop)]
//!
//! Three shapes cover every dense op in the tape:
//!
//! - `nn`:    `C[m, n]  = A[m, k] x B[k, n]`
//! - `nt`:    `C[m, n]  = A[m, k] x B[n, k]^T`
//! - `wgrad`: `C[k, n]  = sum_i A[i, k] (x) gy[i, n]` (outer-product form)
//!
//! The kernels accumulate in ymm registers through FMA, so their reduction
//! order differs from the scalar/axpy paths: results are deterministic and
//! thread-count independent (fixed output partition, register-private
//! accumulators) but NOT bit-identical to the legacy axpy paths. Every call
//! site keeps the legacy path reachable: `BYVA_TRAIN_SIMD=0` disables the
//! whole fast tier, `BYVA_TRAIN_FMA=0` keeps the bit-identical axpy tier
//! while still allowing the blocked (non-FMA) cross-entropy path.

use crate::parallel_threads;

/// AVX-512 GEMM tier gate, resolved once per process. The 512-bit tier is a
/// strict superset of the FMA tier's preconditions: it requires the FMA tier
/// to be on (so `BYVA_TRAIN_FMA=0`/`BYVA_TRAIN_SIMD=0` also disable it), then
/// additionally honours its own escape hatch `BYVA_TRAIN_AVX512=0` and the
/// runtime `avx512f` probe. The tier is deterministic per process but NOT
/// bit-identical to the AVX2 tier (the 16-lane accumulators change the
/// horizontal-sum lane grouping); every consumer compares tiers with
/// tolerances, never bitwise across tiers.
pub(super) fn avx512_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        if !fma_enabled() || std::env::var("BYVA_TRAIN_AVX512").ok().as_deref() == Some("0") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx512f")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// FMA GEMM tier gate, resolved once per process. `BYVA_TRAIN_FMA=0` forces
/// the bit-identical axpy tier; `BYVA_TRAIN_SIMD=0` disables the whole fast
/// tier (scalar everywhere). Otherwise the tier requires both `avx2` and
/// `fma`.
pub(super) fn fma_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var("BYVA_TRAIN_FMA").ok().as_deref() == Some("0")
            || std::env::var("BYVA_TRAIN_SIMD").ok().as_deref() == Some("0")
        {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Widen one bf16 value (bit pattern in the low 16 bits) to f32. bf16 is a
/// truncated f32, so the widening is exact: converting back yields precisely
/// the value that was rounded into it.
#[inline]
pub(super) fn widen_bf16(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

/// k-block width of the `nn` kernel: one `B` block stays L2-resident while
/// every row tile sweeps it, and the output tiles are read-modify-written
/// once per block.
const KB: usize = 512;

/// Register-tile width: 8 f32 lanes per ymm register.
const TILE: usize = 8;

/// `*mut T` wrapper implementing `Send`/`Sync` for scope-thread tasks that
/// write provably disjoint elements (see `transpose_f32_batched` and
/// `for_each_row_range_aligned`). `Sync` only enables sharing the pointer
/// value itself; every dereference stays the call site's responsibility and
/// must keep the disjointness contract.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Method accessor (instead of field access) so closure capture keeps
    /// the `Send` wrapper intact under edition-2024 disjoint capture.
    fn get(self) -> *mut T {
        self.0
    }
}

/// Batched variant of `transpose_f32`: transposes `batches` independent
/// `[m, k]` matrices (contiguous in both buffers) inside ONE parallel
/// region, so the spawn count stays at ~`threads` regardless of the batch
/// count. Calling the single-matrix version per batch would spawn
/// `batches x (m/8 / threads)` scope threads, which for the attention
/// backward shape (64 batches of [128, 32]) measured ~7.8 ms of pure spawn
/// overhead against ~0.1 ms of actual transposing work.
fn transpose_f32_batched(out: &mut [f32], src: &[f32], batches: usize, m: usize, k: usize) {
    if batches == 0 || m == 0 || k == 0 {
        return;
    }
    let src_ptr = SendPtr(src.as_ptr().cast_mut());
    let out_ptr = SendPtr(out.as_mut_ptr());
    let i_blocks = m.div_ceil(8);
    let total_blocks = batches * i_blocks;
    let threads = parallel_threads().max(1);
    let per_task = total_blocks.div_ceil(threads);
    std::thread::scope(|scope| {
        for task_start in (0..total_blocks).step_by(per_task) {
            let task_end = (task_start + per_task).min(total_blocks);
            let (out_ptr, src_ptr) = (out_ptr, src_ptr);
            scope.spawn(move || {
                // Safety: task writes exactly the out columns
                // `[8*ib, 8*ib+8)` of every row of its own batches -
                // element-wise disjoint from every other task; `src` is
                // read-only.
                unsafe {
                    for block in task_start..task_end {
                        let o = block / i_blocks;
                        let ib = block % i_blocks;
                        let i0 = ib * 8;
                        let i1 = (i0 + 8).min(m);
                        #[cfg(target_arch = "x86_64")]
                        transpose_block(
                            out_ptr.get().add(o * k * m),
                            src_ptr.get().add(o * m * k),
                            m,
                            k,
                            i0,
                            i1,
                        );
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let out_b = out_ptr.get().add(o * k * m);
                            let src_b = src_ptr.get().add(o * m * k);
                            for i in i0..i1 {
                                for l in 0..k {
                                    *out_b.add(l * m + i) = *src_b.add(i * k + l);
                                }
                            }
                        }
                    }
                }
            });
        }
    });
}

/// Transposes the `i` rows `[i0, i1)` (at most 8) of `src[m, k]` into the
/// matching columns of `out[k, m]`.
///
/// Safety: `out_ptr`/`src_ptr` must cover `[k, m]`/`[m, k]` floats; callers
/// partition `i` disjointly; the process probe must have confirmed `avx2`
/// (x86_64 builds).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_block(
    out_ptr: *mut f32,
    src_ptr: *const f32,
    m: usize,
    k: usize,
    i0: usize,
    i1: usize,
) {
    // Safety: guaranteed by the caller contract.
    unsafe {
        use std::arch::x86_64::*;
        let full = i1 - i0 == 8;
        let mut l0 = 0;
        while l0 + 8 <= k {
            if full {
                let r0 = _mm256_loadu_ps(src_ptr.add(i0 * k + l0));
                let r1 = _mm256_loadu_ps(src_ptr.add((i0 + 1) * k + l0));
                let r2 = _mm256_loadu_ps(src_ptr.add((i0 + 2) * k + l0));
                let r3 = _mm256_loadu_ps(src_ptr.add((i0 + 3) * k + l0));
                let r4 = _mm256_loadu_ps(src_ptr.add((i0 + 4) * k + l0));
                let r5 = _mm256_loadu_ps(src_ptr.add((i0 + 5) * k + l0));
                let r6 = _mm256_loadu_ps(src_ptr.add((i0 + 6) * k + l0));
                let r7 = _mm256_loadu_ps(src_ptr.add((i0 + 7) * k + l0));
                let t0 = _mm256_unpacklo_ps(r0, r1);
                let t1 = _mm256_unpackhi_ps(r0, r1);
                let t2 = _mm256_unpacklo_ps(r2, r3);
                let t3 = _mm256_unpackhi_ps(r2, r3);
                let t4 = _mm256_unpacklo_ps(r4, r5);
                let t5 = _mm256_unpackhi_ps(r4, r5);
                let t6 = _mm256_unpacklo_ps(r6, r7);
                let t7 = _mm256_unpackhi_ps(r6, r7);
                let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
                let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
                let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
                let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
                let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
                _mm256_storeu_ps(
                    out_ptr.add(l0 * m + i0),
                    _mm256_permute2f128_ps(s0, s4, 0x20),
                );
                _mm256_storeu_ps(
                    out_ptr.add((l0 + 1) * m + i0),
                    _mm256_permute2f128_ps(s1, s5, 0x20),
                );
                _mm256_storeu_ps(
                    out_ptr.add((l0 + 2) * m + i0),
                    _mm256_permute2f128_ps(s2, s6, 0x20),
                );
                _mm256_storeu_ps(
                    out_ptr.add((l0 + 3) * m + i0),
                    _mm256_permute2f128_ps(s3, s7, 0x20),
                );
                _mm256_storeu_ps(
                    out_ptr.add((l0 + 4) * m + i0),
                    _mm256_permute2f128_ps(s0, s4, 0x31),
                );
                _mm256_storeu_ps(
                    out_ptr.add((l0 + 5) * m + i0),
                    _mm256_permute2f128_ps(s1, s5, 0x31),
                );
                _mm256_storeu_ps(
                    out_ptr.add((l0 + 6) * m + i0),
                    _mm256_permute2f128_ps(s2, s6, 0x31),
                );
                _mm256_storeu_ps(
                    out_ptr.add((l0 + 7) * m + i0),
                    _mm256_permute2f128_ps(s3, s7, 0x31),
                );
            } else {
                for i in i0..i1 {
                    for l in l0..l0 + 8 {
                        *out_ptr.add(l * m + i) = *src_ptr.add(i * k + l);
                    }
                }
            }
            l0 += 8;
        }
        for i in i0..i1 {
            for l in l0..k {
                *out_ptr.add(l * m + i) = *src_ptr.add(i * k + l);
            }
        }
    }
}

/// Rows per parallel task for a kernel whose per-row cost is `row_macs`
/// multiply-accumulates: targets roughly 256k MACs per task.
fn min_rows_for(row_macs: usize) -> usize {
    ((262_144 / row_macs.max(1)) + 1).clamp(1, 256)
}

/// Parallel map over output-row ranges aligned to the register kernels'
/// batch-local 6-row tile grid (plus each batch's sub-6-row tail), so every
/// row's vector-tile-vs-edge-sweep treatment is a pure function of its
/// absolute position. This is what makes kernel results bit-identical across
/// partition widths (asserted by the thread-determinism tests): the kernels'
/// edge sweep rounds differently from the FMA tiles (unfused adds vs fused
/// FMA chains), so a partition-dependent edge assignment would leak into
/// results.
///
/// `rows` must equal `batches * m_per_batch` (the dispatcher contract);
/// `f(start_row, end_row)` receives disjoint global row ranges whose
/// boundaries sit on 6-row group edges within a batch or on batch
/// boundaries. Run width (task count) follows `parallel_threads` with
/// spawn amortization via `min_rows`, mirroring `for_each_chunk_mut`.
fn for_each_row_range_aligned(
    rows: usize,
    m_per_batch: usize,
    min_rows: usize,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if rows == 0 {
        return;
    }
    let groups_per_batch = m_per_batch.div_ceil(6).max(1);
    let batches = rows / m_per_batch;
    let total_groups = batches * groups_per_batch;
    // Global row index of a group boundary (group `total_groups` maps to
    // `rows`, the one-past-the-end row).
    let group_row = |group: usize| -> usize {
        let batch = group / groups_per_batch;
        let local = group % groups_per_batch;
        batch * m_per_batch + (local * 6).min(m_per_batch)
    };
    let threads = parallel_threads();
    let min_groups = min_rows.div_ceil(6).max(1);
    let tasks = if threads <= 1 {
        1
    } else {
        (total_groups / min_groups).min(threads).max(1)
    };
    if tasks <= 1 || total_groups <= 1 {
        f(0, rows);
        return;
    }
    let per_task = total_groups.div_ceil(tasks);
    let f_ref = &f;
    std::thread::scope(|scope| {
        for task in 0..tasks {
            let start_group = task * per_task;
            if start_group >= total_groups {
                break;
            }
            let end_group = ((task + 1) * per_task).min(total_groups);
            let (start, end) = (group_row(start_group), group_row(end_group));
            scope.spawn(move || f_ref(start, end));
        }
    });
}

// ---------------------------------------------------------------------------
// faer GEMM backend (experiment, D-0022-safe: `faer` is a pure-Rust, MIT OR
// Apache-2.0 crate; no C dependency enters the build). Compiled only under the
// `faer-gemm` feature and activated at runtime with
// `BYVA_TRAIN_GEMM_BACKEND` (default ON since D-0031, `=0` escape hatch);
// the default build (without the feature) contains none of this code, so
// the shipped binary is byte-for-byte the legacy one.
//
// Determinism (binding rule from `947bc83`): the parallel partition only
// decides WHICH fixed-width output blocks a task visits. Block width is
// `FAER_ROW_BLOCK` and the block grid is a pure function of the shape (never
// of the thread count), so the matrix shape faer sees per call - and
// therefore faer's internal accumulation order - is deterministic. Blocks are
// disjoint, each is computed by a single `Par::Seq` faer call, and no result
// crosses a block boundary, so outputs are bit-identical for every thread
// count (asserted by the `faer_*_bit_identical_across_thread_counts` tests).
// The internal `Par::rayon` path of faer is deliberately NOT used on the
// adoption path: its k-splitting depends on the operand shape, which would
// make the accumulation order thread-count dependent.
#[cfg(feature = "faer-gemm")]
mod faer_backend {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef, Par};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::SendPtr;
    use crate::parallel_threads;

    /// Fixed output-row block width (rows per batch). Chosen so each faer
    /// call on the tied-CE shapes sees a cache-resident lhs panel (128 x k)
    /// while keeping the grid - and therefore every element's accumulation
    /// order - a pure function of the shape.
    pub(super) const FAER_ROW_BLOCK: usize = 128;

    static FAER_GEMM: AtomicBool = AtomicBool::new(true);
    static FAER_GEMM_INIT: OnceLock<()> = OnceLock::new();

    /// Runtime gate: requires the `faer-gemm` feature (compile time). Default
    /// ON since D-0031 (preregistered defaults-flip, 2026-12-07); the legacy
    /// scalar backend stays reachable as an escape hatch via
    /// `BYVA_TRAIN_GEMM_BACKEND=0`. Plain atomic + OnceLock (same pattern as
    /// `BF16_PROBS`) so tests can toggle without process-env races.
    pub(super) fn faer_gemm_enabled() -> bool {
        FAER_GEMM_INIT.get_or_init(|| {
            if std::env::var("BYVA_TRAIN_GEMM_BACKEND").ok().as_deref() == Some("0") {
                FAER_GEMM.store(false, Ordering::Relaxed);
            }
        });
        FAER_GEMM.load(Ordering::Relaxed)
    }

    /// Test-only override hook (same spirit as `set_forced_parallel_threads`):
    /// lets unit tests flip the backend without touching the process
    /// environment (the harness uses the env var).
    #[cfg(test)]
    pub(super) fn set_faer_gemm_for_test(on: bool) {
        FAER_GEMM.store(on, Ordering::Relaxed);
    }

    /// Gtable row-major-dst variant gate (P1 CE-chain bundle, preregistered
    /// in `docs/TRANSFORMER_BLOCK_AUDIT.md`): `BYVA_TRAIN_GTABLE_ROW_MAJOR=1`
    /// computes the nn-form gtable product into a plain row-major `[k, n]`
    /// scratch and transposes into the production row-major `gtable` (the
    /// study's v2 variant, bit-identical to the production col-major-dst
    /// view). Default OFF; plain atomic + OnceLock (same pattern as
    /// `FAER_GEMM`) so tests can toggle without process-env races.
    static GTABLE_RM: AtomicBool = AtomicBool::new(false);
    static GTABLE_RM_INIT: OnceLock<()> = OnceLock::new();

    pub(super) fn gtable_row_major_enabled() -> bool {
        GTABLE_RM_INIT.get_or_init(|| {
            if std::env::var("BYVA_TRAIN_GTABLE_ROW_MAJOR").ok().as_deref() == Some("1") {
                GTABLE_RM.store(true, Ordering::Relaxed);
            }
        });
        GTABLE_RM.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn set_gtable_row_major_for_test(on: bool) {
        GTABLE_RM.store(on, Ordering::Relaxed);
    }

    /// Parallel map over the fixed block grid: block `b` of batch `o` covers
    /// batch-local output rows `[b*FAER_ROW_BLOCK, min((b+1)*FAER_ROW_BLOCK,
    /// m_per_batch))`. Task `t` visits the contiguous block range
    /// `[t*per_task, (t+1)*per_task)`; per_task is a pure function of
    /// `(batches, m_per_batch, threads)`, so the union of visited blocks is
    /// always the full disjoint grid. Mirrors the spawn pattern of
    /// [`super::for_each_row_range_aligned`] (one scope, no per-batch
    /// spawning).
    fn for_each_faer_block(
        batches: usize,
        m_per_batch: usize,
        f: impl Fn(usize, usize, usize) + Sync + Send,
    ) {
        if batches == 0 || m_per_batch == 0 {
            return;
        }
        let blocks_per_batch = m_per_batch.div_ceil(FAER_ROW_BLOCK);
        let total_blocks = batches * blocks_per_batch;
        let threads = parallel_threads();
        let tasks = if threads <= 1 {
            1
        } else {
            total_blocks.min(threads).max(1)
        };
        let per_task = total_blocks.div_ceil(tasks);
        let f_ref = &f;
        std::thread::scope(|scope| {
            for task in 0..tasks {
                let start_block = task * per_task;
                if start_block >= total_blocks {
                    break;
                }
                let end_block = ((task + 1) * per_task).min(total_blocks);
                scope.spawn(move || {
                    for block in start_block..end_block {
                        let o = block / blocks_per_batch;
                        let local = block % blocks_per_batch;
                        let r0 = local * FAER_ROW_BLOCK;
                        let r1 = (r0 + FAER_ROW_BLOCK).min(m_per_batch);
                        f_ref(o, r0, r1);
                    }
                });
            }
        });
    }

    /// faer path for [`super::batched_nn`]:
    /// `out[batches, m, n] = a[batches, m, k] x b[batches, k, n]`.
    /// Zero-copy views. VIEW-CONSTRUCTION CONTRACT (verified against faer
    /// 0.24.4 kernels in a standalone sweep, 21 shapes incl. the production
    /// tied-CE shapes and all tail cases): `dst` MUST be built through the
    /// contiguous `from_row_major_slice_mut` API - a dst view carrying a
    /// generic (non-`ContiguousFwd`) stride type hits a broken kernel path
    /// in faer 0.24.4 (wrong results, in some shapes heap corruption), even
    /// when the underlying memory is row-major contiguous. A row block of a
    /// row-major buffer IS row-major contiguous, so this costs nothing.
    /// Strided lhs/rhs views are fine. REPLACE contract, identical to the
    /// legacy dispatcher's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn batched_nn_faer(
        out: &mut [f32],
        a: &[f32],
        b: &[f32],
        batches: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let rows = batches * m;
        if rows == 0 || n == 0 || k == 0 || batches == 0 || m == 0 {
            out.fill(0.0);
            return true;
        }
        let out_ptr = SendPtr(out.as_mut_ptr());
        for_each_faer_block(batches, m, |o, r0, r1| {
            let span = r1 - r0;
            // Safety: the fixed block grid keeps every view inside its batch
            // (`r1 <= m`, `l1 <= k` below), and the raw pointer spans exactly
            // the rows this task owns; the underlying buffers outlive the
            // `std::thread::scope` joins.
            unsafe {
                let dst = MatMut::from_row_major_slice_mut(
                    std::slice::from_raw_parts_mut(out_ptr.get().add((o * m + r0) * n), span * n),
                    span,
                    n,
                );
                let lhs =
                    MatRef::from_row_major_slice(&a[(o * m + r0) * k..(o * m + r1) * k], span, k);
                let rhs = MatRef::from_row_major_slice(&b[o * k * n..(o + 1) * k * n], k, n);
                matmul(dst, Accum::Replace, lhs, rhs, 1.0_f32, Par::Seq);
            }
        });
        true
    }

    /// faer path for [`super::batched_nt`]:
    /// `out[batches, m, n] = a[batches, m, k] x b[batches, n, k]^T`. The
    /// rhs transpose is a zero-copy view over the contiguous batch slice,
    /// mirroring how MKL serves transposed operands through a CBLAS flag
    /// without materializing them. Same dst contract as `batched_nn_faer`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn batched_nt_faer(
        out: &mut [f32],
        a: &[f32],
        b: &[f32],
        batches: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        let rows = batches * m;
        if rows == 0 || n == 0 || k == 0 || batches == 0 || m == 0 {
            out.fill(0.0);
            return true;
        }
        let out_ptr = SendPtr(out.as_mut_ptr());
        for_each_faer_block(batches, m, |o, r0, r1| {
            let span = r1 - r0;
            // Safety: same block-grid argument as `batched_nn_faer`.
            unsafe {
                let dst = MatMut::from_row_major_slice_mut(
                    std::slice::from_raw_parts_mut(out_ptr.get().add((o * m + r0) * n), span * n),
                    span,
                    n,
                );
                let lhs =
                    MatRef::from_row_major_slice(&a[(o * m + r0) * k..(o * m + r1) * k], span, k);
                let rhs =
                    MatRef::from_row_major_slice(&b[o * n * k..(o + 1) * n * k], n, k).transpose();
                matmul(dst, Accum::Replace, lhs, rhs, 1.0_f32, Par::Seq);
            }
        });
        true
    }

    /// faer path for [`super::batched_wgrad`]:
    /// `out[batches, k, n] = sum_i a[batches, i, k] (x) g[batches, i, n]`,
    /// computed per batch as `a^T x g` where `a^T` is a zero-copy stride
    /// view - this is the shape where the legacy path pays a full 128 MB
    /// transpose materialization and MKL pays only a CBLAS flag. The lhs
    /// view is built directly as column-major `[span, m]` with column
    /// stride `k` (element `(l, i) = a[o, i, l0 + l]`), no transpose object.
    /// REPLACE contract (the legacy tall-`m` route ends in `batched_nn`,
    /// which also replaces). Same dst contract as `batched_nn_faer`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn batched_wgrad_faer(
        out: &mut [f32],
        a: &[f32],
        g: &[f32],
        batches: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        let rows = batches * k;
        if rows == 0 || n == 0 || m == 0 || batches == 0 || k == 0 {
            out.fill(0.0);
            return true;
        }
        let out_ptr = SendPtr(out.as_mut_ptr());
        // Output rows per batch are the `k` dimension.
        for_each_faer_block(batches, k, |o, l0, l1| {
            let span = l1 - l0;
            // Safety: `span <= k` and the view starts at batch `o`'s first
            // `a` row, so the strided lhs view's last element
            // `k*(m-1) + span` never exceeds the batch slice length
            // (`l1 - l0 <= k - l0`); `out`/`g` views stay inside the batch
            // as in the other forms.
            unsafe {
                let dst = MatMut::from_row_major_slice_mut(
                    std::slice::from_raw_parts_mut(out_ptr.get().add((o * k + l0) * n), span * n),
                    span,
                    n,
                );
                let lhs = MatRef::from_column_major_slice_with_stride(
                    &a[o * m * k + l0..(o + 1) * m * k],
                    span,
                    m,
                    k,
                );
                let rhs = MatRef::from_row_major_slice(&g[o * m * n..(o + 1) * m * n], m, n);
                matmul(dst, Accum::Replace, lhs, rhs, 1.0_f32, Par::Seq);
            }
        });
        true
    }

    /// faer path for [`super::ce_logits_nn_form`]: computes
    /// `probs[m, n] = hidden[m, k] x table[n, k]^T` as the nn product
    /// `table[n, k] x hidden^T[k, m]` whose dst, viewed column-major
    /// `[n, m]` with col_stride `n`, IS the row-major `probs` buffer - the
    /// logits land in their production layout with all three operands read
    /// contiguously. Parallelism is `Par::rayon(parallel_threads())` so the
    /// forced-width contract is genuinely exercised; per-element
    /// contraction order is fixed (output-partitioned parallelism only),
    /// which the micro-bench oracle (bit-identical to `batched_nt` at the
    /// production shape) and the graph determinism tests assert.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ce_logits_nn_form(
        out: &mut [f32],
        hidden: &[f32],
        table: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        if m == 0 || n == 0 || k == 0 {
            return true;
        }
        debug_assert_eq!(out.len(), m * n);
        debug_assert_eq!(hidden.len(), m * k);
        debug_assert_eq!(table.len(), n * k);
        let dst = MatMut::from_column_major_slice_with_stride_mut(out, n, m, n);
        let lhs = MatRef::from_row_major_slice(table, n, k);
        let rhs = MatRef::from_column_major_slice_with_stride(hidden, k, m, k);
        matmul(
            dst,
            Accum::Replace,
            lhs,
            rhs,
            1.0_f32,
            Par::rayon(parallel_threads()),
        );
        true
    }

    /// faer path for [`super::ce_gtable_nn_form`]: computes
    /// `gtable[n, k] = probs^T x h_scaled` as the nn product
    /// `h_scaled^T[k, m] x probs[m, n]` whose dst, viewed column-major
    /// `[k, n]` with row_stride 1, IS the row-major `gtable` buffer. The
    /// big `probs` operand is the rhs read as contiguous rows - the
    /// strided-lhs gather that dominates the wgrad form never happens. Same
    /// parallelism/determinism contract as [`Self::ce_logits_nn_form`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ce_gtable_nn_form(
        gtable: &mut [f32],
        probs: &[f32],
        h_scaled: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        if m == 0 || n == 0 || k == 0 {
            return true;
        }
        debug_assert_eq!(gtable.len(), n * k);
        debug_assert_eq!(probs.len(), m * n);
        debug_assert_eq!(h_scaled.len(), m * k);
        if gtable_row_major_enabled() {
            let mut gtable_t = vec![0.0f32; k * n];
            let dst = MatMut::from_row_major_slice_mut(&mut gtable_t, k, n);
            let lhs = MatRef::from_column_major_slice_with_stride(h_scaled, k, m, k);
            let rhs = MatRef::from_row_major_slice(probs, m, n);
            matmul(
                dst,
                Accum::Replace,
                lhs,
                rhs,
                1.0_f32,
                Par::rayon(parallel_threads()),
            );
            for j in 0..n {
                for l in 0..k {
                    gtable[j * k + l] = gtable_t[l * n + j];
                }
            }
            return true;
        }
        let dst = MatMut::from_column_major_slice_mut(gtable, k, n);
        let lhs = MatRef::from_column_major_slice_with_stride(h_scaled, k, m, k);
        let rhs = MatRef::from_row_major_slice(probs, m, n);
        matmul(
            dst,
            Accum::Replace,
            lhs,
            rhs,
            1.0_f32,
            Par::rayon(parallel_threads()),
        );
        true
    }
}

/// Diagnostic/test hook (feature `faer-gemm`): crate-wide toggle for the
/// faer GEMM backend so the graph-level A/B tests can flip it without
/// process-env races (same spirit and pattern as
/// [`crate::set_forced_parallel_threads`]). Test builds only - production
/// defaults ON since D-0031 (`BYVA_TRAIN_GEMM_BACKEND=0` escape hatch).
#[doc(hidden)]
#[cfg(all(test, feature = "faer-gemm"))]
pub fn set_faer_gemm_backend_for_test(on: bool) {
    faer_backend::set_faer_gemm_for_test(on);
}

/// Diagnostic/test hook (feature `faer-gemm`): crate-wide toggle for the
/// gtable row-major-dst variant so the graph-level A/B tests can flip it
/// without process-env races (same pattern as
/// [`set_faer_gemm_backend_for_test`]).
#[doc(hidden)]
#[cfg(all(test, feature = "faer-gemm"))]
pub fn set_gtable_row_major_for_test(on: bool) {
    faer_backend::set_gtable_row_major_for_test(on);
}

#[cfg(target_arch = "x86_64")]
mod fma {
    use super::{KB, TILE};
    use std::arch::x86_64::*;

    /// `c[i, j] = sum_l a[i, l] * b[l, j]` for `rows` batch-local rows,
    /// written into `c` starting at row `c_row_base`. 6x16 register tiles (12
    /// ymm accumulators) keep the FMA:load ratio near the 2-FMA/cycle roof:
    /// per `l`, 2 `b` loads + 6 broadcasts feed 12 FMAs. Loop nest is
    /// `k-block -> 48-row block -> column tile -> row tile`: k-blocking (KB)
    /// keeps one `B` block L2-resident, and the 48-row block makes the
    /// `B[jt]` column slice (KB x 16 x 4 B = 32 KB) L1-resident across the 8
    /// row tiles of the block while the `a` row block (48 x KB x 4 B =
    /// 96 KB) stays L2-resident across the column sweep - both operands
    /// stream from L3/DRAM ~once. Output tiles are read-modify-written once
    /// per k-block. Edge rows/columns fall back to a scalar sweep with the
    /// same RMW semantics. The loop reordering does not change any output
    /// element's accumulation order (k-blocks and in-block `l` sweeps are
    /// in the same sequence), so results are bit-identical to the previous
    /// row-tile-outer nest.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn nn_rows(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        b: &[f32],
        rows: usize,
        k: usize,
        n: usize,
    ) {
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n16 = n - n % 16;
            const ROW_BLOCK: usize = 48; // row tiles; multiple of 6
            let mut kb = 0;
            while kb < k {
                let k_end = KB.min(k - kb);
                let rmw = kb != 0;
                let mut itb = 0;
                while itb < rows6 {
                    let ib_end = (itb + ROW_BLOCK).min(rows6);
                    let mut jt = 0;
                    while jt < n16 {
                        let mut it = itb;
                        while it < ib_end {
                            let mut acc = [[_mm256_setzero_ps(); 2]; 6];
                            for l in kb..kb + k_end {
                                let bv0 = _mm256_loadu_ps(b_ptr.add(l * n + jt));
                                let bv1 = _mm256_loadu_ps(b_ptr.add(l * n + jt + 8));
                                for r in 0..6 {
                                    let av = _mm256_set1_ps(*a_ptr.add((it + r) * k + l));
                                    acc[r][0] = _mm256_fmadd_ps(av, bv0, acc[r][0]);
                                    acc[r][1] = _mm256_fmadd_ps(av, bv1, acc[r][1]);
                                }
                            }
                            for r in 0..6 {
                                let slot0 = c_ptr.add((c_row_base + it + r) * n + jt);
                                let slot1 = c_ptr.add((c_row_base + it + r) * n + jt + 8);
                                if rmw {
                                    _mm256_storeu_ps(
                                        slot0,
                                        _mm256_add_ps(_mm256_loadu_ps(slot0), acc[r][0]),
                                    );
                                    _mm256_storeu_ps(
                                        slot1,
                                        _mm256_add_ps(_mm256_loadu_ps(slot1), acc[r][1]),
                                    );
                                } else {
                                    _mm256_storeu_ps(slot0, acc[r][0]);
                                    _mm256_storeu_ps(slot1, acc[r][1]);
                                }
                            }
                            it += 6;
                        }
                        jt += 16;
                    }
                    itb += ROW_BLOCK;
                }
                // Edge region: everything the full tiles did not cover.
                for i in 0..rows {
                    let j_start = if i >= rows6 { 0 } else { n16 };
                    for j in j_start..n {
                        let slot = (c_row_base + i) * n + j;
                        let mut sum = if rmw { c[slot] } else { 0.0 };
                        for l in kb..kb + k_end {
                            sum += a[i * k + l] * b[l * n + j];
                        }
                        c[slot] = sum;
                    }
                }
                kb += k_end;
            }
        }
    }

    /// `c[i, j] = sum_l a[i, l] * b[j, l]` for `rows` batch-local rows
    /// (`b` is `[n, k]` row-major). Both operands are contiguous along `k`,
    /// so the reduction vectorizes over `k` with 8-lane accumulators;
    /// 6-row x 2-column tiles (12 ymm accumulators) halve the `b` loads per
    /// FMA vs the single-column form. A fixed horizontal-sum tree and a
    /// scalar k-tail close each tile; one `b` row pair stays L1-hot across
    /// the row tile.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn nt_rows(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        b: &[f32],
        rows: usize,
        n: usize,
        k: usize,
    ) {
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n2 = n - n % 2;
            let mut it = 0;
            while it < rows6 {
                let mut jt = 0;
                while jt < n2 {
                    let mut acc = [[_mm256_setzero_ps(); 2]; 6];
                    let mut l = 0;
                    while l + TILE <= k {
                        let bv0 = _mm256_loadu_ps(b_ptr.add(jt * k + l));
                        let bv1 = _mm256_loadu_ps(b_ptr.add((jt + 1) * k + l));
                        for r in 0..6 {
                            let av = _mm256_loadu_ps(a_ptr.add((it + r) * k + l));
                            acc[r][0] = _mm256_fmadd_ps(av, bv0, acc[r][0]);
                            acc[r][1] = _mm256_fmadd_ps(av, bv1, acc[r][1]);
                        }
                        l += TILE;
                    }
                    for r in 0..6 {
                        for (col, acc_c) in acc[r].iter().enumerate() {
                            let mut sum = hsum_ps(*acc_c);
                            for t in l..k {
                                sum += a[(it + r) * k + t] * b[(jt + col) * k + t];
                            }
                            *c_ptr.add((c_row_base + it + r) * n + jt + col) = sum;
                        }
                    }
                    jt += 2;
                }
                // Column edge for the full-tile rows.
                for r in 0..6 {
                    for j in n2..n {
                        let mut sum = 0.0f32;
                        for l in 0..k {
                            sum += a[(it + r) * k + l] * b[j * k + l];
                        }
                        *c_ptr.add((c_row_base + it + r) * n + j) = sum;
                    }
                }
                it += 6;
            }
            // Row edge.
            for i in rows6..rows {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b[j * k + l];
                    }
                    *c_ptr.add((c_row_base + i) * n + j) = sum;
                }
            }
        }
    }

    /// Packed-panel variant of `nt_rows` for huge-`b` shapes (the tied-CE
    /// shape: k=256, n=32768 makes `b` a 32 MB table). `nt_rows` re-reads the
    /// whole of `b` once per 6-row tile (~170 full 32 MB passes on the CE
    /// shape, purely from L3/DRAM). Here the COLUMNS `[j0, j1)` are one
    /// thread's slice and the row loop is blocked: per `ROW_BLOCK` rows the
    /// thread sweeps only its own `b` slice, so every `b` element is read
    /// ~`rows / ROW_BLOCK` times instead of ~`rows / 6` times, while the
    /// `a` row block (`ROW_BLOCK * k * 4 B` = 256 KB) stays L2-resident and
    /// the 2 KB `b[jt]` tile stays L1-resident across the row block.
    ///
    /// The 6x2 register tile, the `TILE`-step `k` sweep, and the accumulation
    /// order are byte-for-byte the ones in `nt_rows`, and each output element
    /// is computed exactly once, so results are value-identical to the
    /// row-chunked path. `[j0, j1)` must be even-bounded except that the last
    /// slice may end at `n` (odd tail columns are handled scalar).
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`; the
    /// caller must partition `[j0, j1)` disjointly across threads (and per
    /// batch when `batches > 1`).
    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn nt_columns(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        b: &[f32],
        rows: usize,
        n: usize,
        k: usize,
        j0: usize,
        j1: usize,
    ) {
        // Multiple of the 6-row tile so block boundaries never split a tile:
        // tile membership (and therefore the FMA vs scalar path per row) must
        // match `nt_rows` exactly for bit-identical results.
        const ROW_BLOCK: usize = 252;
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n2 = n - n % 2;
            let j_end = j1.min(n);
            // Full 2-column tiles cover `[j0, j_full)`; the odd tail column
            // (only reachable by the slice that ends at an odd `n`) runs
            // scalar below.
            let j_full = j_end.min(n2);
            let mut ib = 0;
            while ib < rows6 {
                let i_end = (ib + ROW_BLOCK).min(rows6);
                let mut jt = j0;
                while jt < j_full {
                    let mut r = ib;
                    while r < i_end {
                        let mut acc = [[_mm256_setzero_ps(); 2]; 6];
                        let mut l = 0;
                        while l + TILE <= k {
                            let bv0 = _mm256_loadu_ps(b_ptr.add(jt * k + l));
                            let bv1 = _mm256_loadu_ps(b_ptr.add((jt + 1) * k + l));
                            for q in 0..6 {
                                let av = _mm256_loadu_ps(a_ptr.add((r + q) * k + l));
                                acc[q][0] = _mm256_fmadd_ps(av, bv0, acc[q][0]);
                                acc[q][1] = _mm256_fmadd_ps(av, bv1, acc[q][1]);
                            }
                            l += TILE;
                        }
                        for q in 0..6 {
                            for (col, acc_c) in acc[q].iter().enumerate() {
                                let mut sum = hsum_ps(*acc_c);
                                for t in l..k {
                                    sum += a[(r + q) * k + t] * b[(jt + col) * k + t];
                                }
                                *c_ptr.add((c_row_base + r + q) * n + jt + col) = sum;
                            }
                        }
                        r += 6;
                    }
                    jt += 2;
                }
                // Odd column edge within this slice's range.
                for j in j_full..j_end {
                    for i in ib..i_end {
                        let mut sum = 0.0f32;
                        for l in 0..k {
                            sum += a[i * k + l] * b[j * k + l];
                        }
                        *c_ptr.add((c_row_base + i) * n + j) = sum;
                    }
                }
                ib += ROW_BLOCK;
            }
            // Global row edge (same scalar path as `nt_rows`).
            for i in rows6..rows {
                for j in j0..j_end {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b[j * k + l];
                    }
                    *c_ptr.add((c_row_base + i) * n + j) = sum;
                }
            }
        }
    }

    /// Fixed horizontal-sum tree for one 8-lane accumulator (deterministic
    /// lane pairing, no reassociation variability).
    #[inline]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        // Safety: caller guarantees `avx2` (and `fma` for the surrounding
        // kernel); this helper only runs inside those kernels.
        unsafe {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let s = _mm_add_ps(lo, hi);
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
            _mm_cvtss_f32(s)
        }
    }

    /// `c[l, j] = sum_i a[i, l] * g[i, j]` for output rows `[l0, l1)`.
    /// 6x16 register tiles; loop order is `jt` outer, `lt` middle, `i` inner
    /// in blocks of `IB = 128`: the `a` column tile (`m` lines of 64 B, one
    /// per `i`) stays L1-resident across the whole `lt` sweep, and the `g`
    /// slice for one `jt` tile (`m` x 64 B) stays L2-resident across `lt`.
    /// The first `i` block writes its tile, later blocks read-modify-write,
    /// so every output element still ends up written exactly once per tile
    /// visit (partial sums fold in fixed order: deterministic).
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn wgrad_rows(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        g: &[f32],
        m: usize,
        k: usize,
        n: usize,
        l0: usize,
        l1: usize,
    ) {
        const IB: usize = 128;
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let g_ptr = g.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let span = l1 - l0;
            let span6 = span - span % 6;
            let n16 = n - n % 16;
            let mut jt = 0;
            while jt < n16 {
                let mut lt = 0;
                while lt < span6 {
                    for (block, ib) in (0..m).step_by(IB).enumerate() {
                        let i_end = (ib + IB).min(m);
                        let mut acc = [[_mm256_setzero_ps(); 2]; 6];
                        for i in ib..i_end {
                            let gv0 = _mm256_loadu_ps(g_ptr.add(i * n + jt));
                            let gv1 = _mm256_loadu_ps(g_ptr.add(i * n + jt + 8));
                            let a_row = a_ptr.add(i * k + l0 + lt);
                            for r in 0..6 {
                                let av = _mm256_broadcast_ss(&*a_row.add(r));
                                acc[r][0] = _mm256_fmadd_ps(av, gv0, acc[r][0]);
                                acc[r][1] = _mm256_fmadd_ps(av, gv1, acc[r][1]);
                            }
                        }
                        for r in 0..6 {
                            let slot0 = c_ptr.add((c_row_base + lt + r) * n + jt);
                            let slot1 = c_ptr.add((c_row_base + lt + r) * n + jt + 8);
                            if block == 0 {
                                _mm256_storeu_ps(slot0, acc[r][0]);
                                _mm256_storeu_ps(slot1, acc[r][1]);
                            } else {
                                _mm256_storeu_ps(
                                    slot0,
                                    _mm256_add_ps(_mm256_loadu_ps(slot0), acc[r][0]),
                                );
                                _mm256_storeu_ps(
                                    slot1,
                                    _mm256_add_ps(_mm256_loadu_ps(slot1), acc[r][1]),
                                );
                            }
                        }
                    }
                    lt += 6;
                }
                jt += 16;
            }
            // Column edge for the full-tile rows.
            for l in 0..span6 {
                for j in n16..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += a[i * k + l0 + l] * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + l) * n + j) = sum;
                }
            }
            // Row edge.
            for r in span6..span {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += a[i * k + l0 + r] * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + r) * n + j) = sum;
                }
            }
        }
    }
    /// bf16-`a` twin: identical loop nest, tile geometry, and accumulation
    /// order to the f32 kernel; the only difference is that `a` elements are
    /// widened from bf16 (`u16` bit pattern) at load. With bf16-representable
    /// `a` values the result is bit-identical to the f32 kernel over the same
    /// values.
    /// `c[i, j] = sum_l a[i, l] * b[l, j]` for `rows` batch-local rows,
    /// written into `c` starting at row `c_row_base`. 6x16 register tiles (12
    /// ymm accumulators) keep the FMA:load ratio near the 2-FMA/cycle roof:
    /// per `l`, 2 `b` loads + 6 broadcasts feed 12 FMAs. Loop nest is
    /// `k-block -> 48-row block -> column tile -> row tile`: k-blocking (KB)
    /// keeps one `B` block L2-resident, and the 48-row block makes the
    /// `B[jt]` column slice (KB x 16 x 4 B = 32 KB) L1-resident across the 8
    /// row tiles of the block while the `a` row block (48 x KB x 4 B =
    /// 96 KB) stays L2-resident across the column sweep - both operands
    /// stream from L3/DRAM ~once. Output tiles are read-modify-written once
    /// per k-block. Edge rows/columns fall back to a scalar sweep with the
    /// same RMW semantics. The loop reordering does not change any output
    /// element's accumulation order (k-blocks and in-block `l` sweeps are
    /// in the same sequence), so results are bit-identical to the previous
    /// row-tile-outer nest.
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn nn_rows_bf16(
        c: &mut [f32],
        c_row_base: usize,
        a: &[u16],
        b: &[f32],
        rows: usize,
        k: usize,
        n: usize,
    ) {
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n16 = n - n % 16;
            const ROW_BLOCK: usize = 48; // row tiles; multiple of 6
            let mut kb = 0;
            while kb < k {
                let k_end = KB.min(k - kb);
                let rmw = kb != 0;
                let mut itb = 0;
                while itb < rows6 {
                    let ib_end = (itb + ROW_BLOCK).min(rows6);
                    let mut jt = 0;
                    while jt < n16 {
                        let mut it = itb;
                        while it < ib_end {
                            let mut acc = [[_mm256_setzero_ps(); 2]; 6];
                            for l in kb..kb + k_end {
                                let bv0 = _mm256_loadu_ps(b_ptr.add(l * n + jt));
                                let bv1 = _mm256_loadu_ps(b_ptr.add(l * n + jt + 8));
                                for r in 0..6 {
                                    let av = _mm256_set1_ps(super::widen_bf16(
                                        *a_ptr.add((it + r) * k + l),
                                    ));
                                    acc[r][0] = _mm256_fmadd_ps(av, bv0, acc[r][0]);
                                    acc[r][1] = _mm256_fmadd_ps(av, bv1, acc[r][1]);
                                }
                            }
                            for r in 0..6 {
                                let slot0 = c_ptr.add((c_row_base + it + r) * n + jt);
                                let slot1 = c_ptr.add((c_row_base + it + r) * n + jt + 8);
                                if rmw {
                                    _mm256_storeu_ps(
                                        slot0,
                                        _mm256_add_ps(_mm256_loadu_ps(slot0), acc[r][0]),
                                    );
                                    _mm256_storeu_ps(
                                        slot1,
                                        _mm256_add_ps(_mm256_loadu_ps(slot1), acc[r][1]),
                                    );
                                } else {
                                    _mm256_storeu_ps(slot0, acc[r][0]);
                                    _mm256_storeu_ps(slot1, acc[r][1]);
                                }
                            }
                            it += 6;
                        }
                        jt += 16;
                    }
                    itb += ROW_BLOCK;
                }
                // Edge region: everything the full tiles did not cover.
                for i in 0..rows {
                    let j_start = if i >= rows6 { 0 } else { n16 };
                    for j in j_start..n {
                        let slot = (c_row_base + i) * n + j;
                        let mut sum = if rmw { c[slot] } else { 0.0 };
                        for l in kb..kb + k_end {
                            sum += super::widen_bf16(a[i * k + l]) * b[l * n + j];
                        }
                        c[slot] = sum;
                    }
                }
                kb += k_end;
            }
        }
    }

    /// bf16-`a` twin: identical loop nest, tile geometry, and accumulation
    /// order to the f32 kernel; the only difference is that `a` elements are
    /// widened from bf16 (`u16` bit pattern) at load. With bf16-representable
    /// `a` values the result is bit-identical to the f32 kernel over the same
    /// values.
    /// `c[l, j] = sum_i a[i, l] * g[i, j]` for output rows `[l0, l1)`.
    /// 6x16 register tiles; loop order is `jt` outer, `lt` middle, `i` inner
    /// in blocks of `IB = 128`: the `a` column tile (`m` lines of 64 B, one
    /// per `i`) stays L1-resident across the whole `lt` sweep, and the `g`
    /// slice for one `jt` tile (`m` x 64 B) stays L2-resident across `lt`.
    /// The first `i` block writes its tile, later blocks read-modify-write,
    /// so every output element still ends up written exactly once per tile
    /// visit (partial sums fold in fixed order: deterministic).
    ///
    /// Safety: the process probe must have confirmed `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn wgrad_rows_bf16(
        c: &mut [f32],
        c_row_base: usize,
        a: &[u16],
        g: &[f32],
        m: usize,
        k: usize,
        n: usize,
        l0: usize,
        l1: usize,
    ) {
        const IB: usize = 128;
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let g_ptr = g.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let span = l1 - l0;
            let span6 = span - span % 6;
            let n16 = n - n % 16;
            let mut jt = 0;
            while jt < n16 {
                let mut lt = 0;
                while lt < span6 {
                    for (block, ib) in (0..m).step_by(IB).enumerate() {
                        let i_end = (ib + IB).min(m);
                        let mut acc = [[_mm256_setzero_ps(); 2]; 6];
                        for i in ib..i_end {
                            let gv0 = _mm256_loadu_ps(g_ptr.add(i * n + jt));
                            let gv1 = _mm256_loadu_ps(g_ptr.add(i * n + jt + 8));
                            let a_row = a_ptr.add(i * k + l0 + lt);
                            for r in 0..6 {
                                let av = _mm256_set1_ps(super::widen_bf16(*a_row.add(r)));
                                acc[r][0] = _mm256_fmadd_ps(av, gv0, acc[r][0]);
                                acc[r][1] = _mm256_fmadd_ps(av, gv1, acc[r][1]);
                            }
                        }
                        for r in 0..6 {
                            let slot0 = c_ptr.add((c_row_base + lt + r) * n + jt);
                            let slot1 = c_ptr.add((c_row_base + lt + r) * n + jt + 8);
                            if block == 0 {
                                _mm256_storeu_ps(slot0, acc[r][0]);
                                _mm256_storeu_ps(slot1, acc[r][1]);
                            } else {
                                _mm256_storeu_ps(
                                    slot0,
                                    _mm256_add_ps(_mm256_loadu_ps(slot0), acc[r][0]),
                                );
                                _mm256_storeu_ps(
                                    slot1,
                                    _mm256_add_ps(_mm256_loadu_ps(slot1), acc[r][1]),
                                );
                            }
                        }
                    }
                    lt += 6;
                }
                jt += 16;
            }
            // Column edge for the full-tile rows.
            for l in 0..span6 {
                for j in n16..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += super::widen_bf16(a[i * k + l0 + l]) * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + l) * n + j) = sum;
                }
            }
            // Row edge.
            for r in span6..span {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += super::widen_bf16(a[i * k + l0 + r]) * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + r) * n + j) = sum;
                }
            }
        }
    }
}

/// AVX-512 GEMM tier: same loop nests and tile geometry as the FMA tier but
/// with 16-lane zmm accumulators (32 zmm registers). Register tiles stay at
/// 6 rows x 2 vectors (12 accumulators + 2 operand vectors + 1 broadcast
/// ~ 15 zmm), well inside the 32-register file, so the wider vectors double
/// the FLOPs per FMA without spilling. The tier keeps its own horizontal-sum
/// tree (`_mm512_reduce_add_ps`, a fixed d8-first balanced reduction in
/// rustc's lowering), so results are deterministic and thread-count
/// independent within the tier but not bit-identical to the AVX2 tier.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::KB;
    use std::arch::x86_64::*;

    /// 16 f32 lanes per zmm register.
    const TILE: usize = 16;

    /// Fixed horizontal-sum tree for one 16-lane accumulator. rustc lowers
    /// `_mm512_reduce_add_ps` to a deterministic pairwise (d8-first) shuffle
    /// tree - no reassociation variability, verified empirically against a
    /// hand-written balanced tree over 100k random inputs.
    #[inline]
    unsafe fn hsum_ps(v: __m512) -> f32 {
        // Safety: caller guarantees `avx512f`.
        unsafe { _mm512_reduce_add_ps(v) }
    }

    /// AVX-512 twin of `fma::nn_rows`: `c[i, j] = sum_l a[i, l] * b[l, j]`
    /// with 6x32 register tiles (two zmm accumulators per row). Same loop
    /// nest (`k-block -> 48-row block -> column tile -> row tile`), same
    /// KB=512 k-blocking, same per-element accumulation order over `l`, and
    /// the same scalar edge sweep - only the vector width differs.
    ///
    /// Safety: the process probe must have confirmed `avx512f`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn nn_rows(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        b: &[f32],
        rows: usize,
        k: usize,
        n: usize,
    ) {
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n32 = n - n % 32;
            const ROW_BLOCK: usize = 48; // row tiles; multiple of 6
            let mut kb = 0;
            while kb < k {
                let k_end = KB.min(k - kb);
                let rmw = kb != 0;
                let mut itb = 0;
                while itb < rows6 {
                    let ib_end = (itb + ROW_BLOCK).min(rows6);
                    let mut jt = 0;
                    while jt < n32 {
                        let mut it = itb;
                        while it < ib_end {
                            let mut acc = [[_mm512_setzero_ps(); 2]; 6];
                            for l in kb..kb + k_end {
                                let bv0 = _mm512_loadu_ps(b_ptr.add(l * n + jt));
                                let bv1 = _mm512_loadu_ps(b_ptr.add(l * n + jt + 16));
                                for r in 0..6 {
                                    let av = _mm512_set1_ps(*a_ptr.add((it + r) * k + l));
                                    acc[r][0] = _mm512_fmadd_ps(av, bv0, acc[r][0]);
                                    acc[r][1] = _mm512_fmadd_ps(av, bv1, acc[r][1]);
                                }
                            }
                            for r in 0..6 {
                                let slot0 = c_ptr.add((c_row_base + it + r) * n + jt);
                                let slot1 = c_ptr.add((c_row_base + it + r) * n + jt + 16);
                                if rmw {
                                    _mm512_storeu_ps(
                                        slot0,
                                        _mm512_add_ps(_mm512_loadu_ps(slot0), acc[r][0]),
                                    );
                                    _mm512_storeu_ps(
                                        slot1,
                                        _mm512_add_ps(_mm512_loadu_ps(slot1), acc[r][1]),
                                    );
                                } else {
                                    _mm512_storeu_ps(slot0, acc[r][0]);
                                    _mm512_storeu_ps(slot1, acc[r][1]);
                                }
                            }
                            it += 6;
                        }
                        jt += 32;
                    }
                    itb += ROW_BLOCK;
                }
                // Edge region: everything the full tiles did not cover.
                for i in 0..rows {
                    let j_start = if i >= rows6 { 0 } else { n32 };
                    for j in j_start..n {
                        let slot = (c_row_base + i) * n + j;
                        let mut sum = if rmw { c[slot] } else { 0.0 };
                        for l in kb..kb + k_end {
                            sum += a[i * k + l] * b[l * n + j];
                        }
                        c[slot] = sum;
                    }
                }
                kb += k_end;
            }
        }
    }

    /// AVX-512 twin of `fma::nt_rows`: 6x2 tiles of 16-lane k-vector
    /// accumulators (12 zmm), 16-lane `k` sweep, scalar `k` tail.
    ///
    /// Safety: the process probe must have confirmed `avx512f`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn nt_rows(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        b: &[f32],
        rows: usize,
        n: usize,
        k: usize,
    ) {
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n2 = n - n % 2;
            let mut it = 0;
            while it < rows6 {
                let mut jt = 0;
                while jt < n2 {
                    let mut acc = [[_mm512_setzero_ps(); 2]; 6];
                    let mut l = 0;
                    while l + TILE <= k {
                        let bv0 = _mm512_loadu_ps(b_ptr.add(jt * k + l));
                        let bv1 = _mm512_loadu_ps(b_ptr.add((jt + 1) * k + l));
                        for r in 0..6 {
                            let av = _mm512_loadu_ps(a_ptr.add((it + r) * k + l));
                            acc[r][0] = _mm512_fmadd_ps(av, bv0, acc[r][0]);
                            acc[r][1] = _mm512_fmadd_ps(av, bv1, acc[r][1]);
                        }
                        l += TILE;
                    }
                    for r in 0..6 {
                        for (col, acc_c) in acc[r].iter().enumerate() {
                            let mut sum = hsum_ps(*acc_c);
                            for t in l..k {
                                sum += a[(it + r) * k + t] * b[(jt + col) * k + t];
                            }
                            *c_ptr.add((c_row_base + it + r) * n + jt + col) = sum;
                        }
                    }
                    jt += 2;
                }
                // Column edge for the full-tile rows.
                for r in 0..6 {
                    for j in n2..n {
                        let mut sum = 0.0f32;
                        for l in 0..k {
                            sum += a[(it + r) * k + l] * b[j * k + l];
                        }
                        *c_ptr.add((c_row_base + it + r) * n + j) = sum;
                    }
                }
                it += 6;
            }
            // Row edge.
            for i in rows6..rows {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b[j * k + l];
                    }
                    *c_ptr.add((c_row_base + i) * n + j) = sum;
                }
            }
        }
    }

    /// AVX-512 twin of `fma::nt_columns`: same packed-panel column
    /// partitioning contract (`[j0, j1)` disjoint slices, `ROW_BLOCK = 252`),
    /// 16-lane accumulators, scalar odd-column edge.
    ///
    /// Safety: the process probe must have confirmed `avx512f`; the caller
    /// must partition `[j0, j1)` disjointly across threads.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn nt_columns(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        b: &[f32],
        rows: usize,
        n: usize,
        k: usize,
        j0: usize,
        j1: usize,
    ) {
        const ROW_BLOCK: usize = 252;
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n2 = n - n % 2;
            let j_end = j1.min(n);
            let j_full = j_end.min(n2);
            let mut ib = 0;
            while ib < rows6 {
                let i_end = (ib + ROW_BLOCK).min(rows6);
                let mut jt = j0;
                while jt < j_full {
                    let mut r = ib;
                    while r < i_end {
                        let mut acc = [[_mm512_setzero_ps(); 2]; 6];
                        let mut l = 0;
                        while l + TILE <= k {
                            let bv0 = _mm512_loadu_ps(b_ptr.add(jt * k + l));
                            let bv1 = _mm512_loadu_ps(b_ptr.add((jt + 1) * k + l));
                            for q in 0..6 {
                                let av = _mm512_loadu_ps(a_ptr.add((r + q) * k + l));
                                acc[q][0] = _mm512_fmadd_ps(av, bv0, acc[q][0]);
                                acc[q][1] = _mm512_fmadd_ps(av, bv1, acc[q][1]);
                            }
                            l += TILE;
                        }
                        for q in 0..6 {
                            for (col, acc_c) in acc[q].iter().enumerate() {
                                let mut sum = hsum_ps(*acc_c);
                                for t in l..k {
                                    sum += a[(r + q) * k + t] * b[(jt + col) * k + t];
                                }
                                *c_ptr.add((c_row_base + r + q) * n + jt + col) = sum;
                            }
                        }
                        r += 6;
                    }
                    jt += 2;
                }
                // Odd column edge within this slice's range.
                for j in j_full..j_end {
                    for i in ib..i_end {
                        let mut sum = 0.0f32;
                        for l in 0..k {
                            sum += a[i * k + l] * b[j * k + l];
                        }
                        *c_ptr.add((c_row_base + i) * n + j) = sum;
                    }
                }
                ib += ROW_BLOCK;
            }
            // Global row edge (same scalar path as `nt_rows`).
            for i in rows6..rows {
                for j in j0..j_end {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b[j * k + l];
                    }
                    *c_ptr.add((c_row_base + i) * n + j) = sum;
                }
            }
        }
    }

    /// AVX-512 twin of `fma::wgrad_rows`: 6x2 tiles of 16-lane accumulators
    /// over the outer-product form, first `i` block writes, later blocks
    /// read-modify-write - same fixed partial-sum fold order as the AVX2
    /// tier.
    ///
    /// Safety: the process probe must have confirmed `avx512f`.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn wgrad_rows(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        g: &[f32],
        m: usize,
        k: usize,
        n: usize,
        l0: usize,
        l1: usize,
    ) {
        const IB: usize = 128;
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let g_ptr = g.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let span = l1 - l0;
            let span6 = span - span % 6;
            let n32 = n - n % 32;
            let mut jt = 0;
            while jt < n32 {
                let mut lt = 0;
                while lt < span6 {
                    for (block, ib) in (0..m).step_by(IB).enumerate() {
                        let i_end = (ib + IB).min(m);
                        let mut acc = [[_mm512_setzero_ps(); 2]; 6];
                        for i in ib..i_end {
                            let gv0 = _mm512_loadu_ps(g_ptr.add(i * n + jt));
                            let gv1 = _mm512_loadu_ps(g_ptr.add(i * n + jt + 16));
                            let a_row = a_ptr.add(i * k + l0 + lt);
                            for r in 0..6 {
                                let av = _mm512_set1_ps(*a_row.add(r));
                                acc[r][0] = _mm512_fmadd_ps(av, gv0, acc[r][0]);
                                acc[r][1] = _mm512_fmadd_ps(av, gv1, acc[r][1]);
                            }
                        }
                        for r in 0..6 {
                            let slot0 = c_ptr.add((c_row_base + lt + r) * n + jt);
                            let slot1 = c_ptr.add((c_row_base + lt + r) * n + jt + 16);
                            if block == 0 {
                                _mm512_storeu_ps(slot0, acc[r][0]);
                                _mm512_storeu_ps(slot1, acc[r][1]);
                            } else {
                                _mm512_storeu_ps(
                                    slot0,
                                    _mm512_add_ps(_mm512_loadu_ps(slot0), acc[r][0]),
                                );
                                _mm512_storeu_ps(
                                    slot1,
                                    _mm512_add_ps(_mm512_loadu_ps(slot1), acc[r][1]),
                                );
                            }
                        }
                    }
                    lt += 6;
                }
                jt += 32;
            }
            // Column edge for the full-tile rows.
            for l in 0..span6 {
                for j in n32..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += a[i * k + l0 + l] * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + l) * n + j) = sum;
                }
            }
            // Row edge.
            for r in span6..span {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += a[i * k + l0 + r] * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + r) * n + j) = sum;
                }
            }
        }
    }
    /// bf16-`a` twin: identical loop nest, tile geometry, and accumulation
    /// order to the f32 kernel; the only difference is that `a` elements are
    /// widened from bf16 (`u16` bit pattern) at load. With bf16-representable
    /// `a` values the result is bit-identical to the f32 kernel over the same
    /// values.
    /// AVX-512 twin of `fma::nn_rows`: `c[i, j] = sum_l a[i, l] * b[l, j]`
    /// with 6x32 register tiles (two zmm accumulators per row). Same loop
    /// nest (`k-block -> 48-row block -> column tile -> row tile`), same
    /// KB=512 k-blocking, same per-element accumulation order over `l`, and
    /// the same scalar edge sweep - only the vector width differs.
    ///
    /// Safety: the process probe must have confirmed `avx512f`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn nn_rows_bf16(
        c: &mut [f32],
        c_row_base: usize,
        a: &[u16],
        b: &[f32],
        rows: usize,
        k: usize,
        n: usize,
    ) {
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let rows6 = rows - rows % 6;
            let n32 = n - n % 32;
            const ROW_BLOCK: usize = 48; // row tiles; multiple of 6
            let mut kb = 0;
            while kb < k {
                let k_end = KB.min(k - kb);
                let rmw = kb != 0;
                let mut itb = 0;
                while itb < rows6 {
                    let ib_end = (itb + ROW_BLOCK).min(rows6);
                    let mut jt = 0;
                    while jt < n32 {
                        let mut it = itb;
                        while it < ib_end {
                            let mut acc = [[_mm512_setzero_ps(); 2]; 6];
                            for l in kb..kb + k_end {
                                let bv0 = _mm512_loadu_ps(b_ptr.add(l * n + jt));
                                let bv1 = _mm512_loadu_ps(b_ptr.add(l * n + jt + 16));
                                for r in 0..6 {
                                    let av = _mm512_set1_ps(super::widen_bf16(
                                        *a_ptr.add((it + r) * k + l),
                                    ));
                                    acc[r][0] = _mm512_fmadd_ps(av, bv0, acc[r][0]);
                                    acc[r][1] = _mm512_fmadd_ps(av, bv1, acc[r][1]);
                                }
                            }
                            for r in 0..6 {
                                let slot0 = c_ptr.add((c_row_base + it + r) * n + jt);
                                let slot1 = c_ptr.add((c_row_base + it + r) * n + jt + 16);
                                if rmw {
                                    _mm512_storeu_ps(
                                        slot0,
                                        _mm512_add_ps(_mm512_loadu_ps(slot0), acc[r][0]),
                                    );
                                    _mm512_storeu_ps(
                                        slot1,
                                        _mm512_add_ps(_mm512_loadu_ps(slot1), acc[r][1]),
                                    );
                                } else {
                                    _mm512_storeu_ps(slot0, acc[r][0]);
                                    _mm512_storeu_ps(slot1, acc[r][1]);
                                }
                            }
                            it += 6;
                        }
                        jt += 32;
                    }
                    itb += ROW_BLOCK;
                }
                // Edge region: everything the full tiles did not cover.
                for i in 0..rows {
                    let j_start = if i >= rows6 { 0 } else { n32 };
                    for j in j_start..n {
                        let slot = (c_row_base + i) * n + j;
                        let mut sum = if rmw { c[slot] } else { 0.0 };
                        for l in kb..kb + k_end {
                            sum += super::widen_bf16(a[i * k + l]) * b[l * n + j];
                        }
                        c[slot] = sum;
                    }
                }
                kb += k_end;
            }
        }
    }

    /// bf16-`a` twin: identical loop nest, tile geometry, and accumulation
    /// order to the f32 kernel; the only difference is that `a` elements are
    /// widened from bf16 (`u16` bit pattern) at load. With bf16-representable
    /// `a` values the result is bit-identical to the f32 kernel over the same
    /// values.
    /// AVX-512 twin of `fma::wgrad_rows`: 6x2 tiles of 16-lane accumulators
    /// over the outer-product form, first `i` block writes, later blocks
    /// read-modify-write - same fixed partial-sum fold order as the AVX2
    /// tier.
    ///
    /// Safety: the process probe must have confirmed `avx512f`.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn wgrad_rows_bf16(
        c: &mut [f32],
        c_row_base: usize,
        a: &[u16],
        g: &[f32],
        m: usize,
        k: usize,
        n: usize,
        l0: usize,
        l1: usize,
    ) {
        const IB: usize = 128;
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let g_ptr = g.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let span = l1 - l0;
            let span6 = span - span % 6;
            let n32 = n - n % 32;
            let mut jt = 0;
            while jt < n32 {
                let mut lt = 0;
                while lt < span6 {
                    for (block, ib) in (0..m).step_by(IB).enumerate() {
                        let i_end = (ib + IB).min(m);
                        let mut acc = [[_mm512_setzero_ps(); 2]; 6];
                        for i in ib..i_end {
                            let gv0 = _mm512_loadu_ps(g_ptr.add(i * n + jt));
                            let gv1 = _mm512_loadu_ps(g_ptr.add(i * n + jt + 16));
                            let a_row = a_ptr.add(i * k + l0 + lt);
                            for r in 0..6 {
                                let av = _mm512_set1_ps(super::widen_bf16(*a_row.add(r)));
                                acc[r][0] = _mm512_fmadd_ps(av, gv0, acc[r][0]);
                                acc[r][1] = _mm512_fmadd_ps(av, gv1, acc[r][1]);
                            }
                        }
                        for r in 0..6 {
                            let slot0 = c_ptr.add((c_row_base + lt + r) * n + jt);
                            let slot1 = c_ptr.add((c_row_base + lt + r) * n + jt + 16);
                            if block == 0 {
                                _mm512_storeu_ps(slot0, acc[r][0]);
                                _mm512_storeu_ps(slot1, acc[r][1]);
                            } else {
                                _mm512_storeu_ps(
                                    slot0,
                                    _mm512_add_ps(_mm512_loadu_ps(slot0), acc[r][0]),
                                );
                                _mm512_storeu_ps(
                                    slot1,
                                    _mm512_add_ps(_mm512_loadu_ps(slot1), acc[r][1]),
                                );
                            }
                        }
                    }
                    lt += 6;
                }
                jt += 32;
            }
            // Column edge for the full-tile rows.
            for l in 0..span6 {
                for j in n32..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += super::widen_bf16(a[i * k + l0 + l]) * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + l) * n + j) = sum;
                }
            }
            // Row edge.
            for r in span6..span {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += super::widen_bf16(a[i * k + l0 + r]) * g[i * n + j];
                    }
                    *c_ptr.add((c_row_base + r) * n + j) = sum;
                }
            }
        }
    }
}

/// FMA fast path for `batched_nn_rows`. Returns `false` when the tier is off,
/// in which case the caller runs its legacy path.
pub(super) fn batched_nn(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    #[cfg(feature = "faer-gemm")]
    {
        if faer_backend::faer_gemm_enabled()
            && faer_backend::batched_nn_faer(out, a, b, batches, m, k, n)
        {
            return true;
        }
    }
    if !fma_enabled() {
        return false;
    }
    let rows = batches * m;
    if rows == 0 || n == 0 || k == 0 || batches == 0 || m == 0 {
        out.fill(0.0);
        return true;
    }
    let min_rows = min_rows_for(k * n);
    let use_512 = avx512_enabled();
    let out_ptr = SendPtr(out.as_mut_ptr());
    for_each_row_range_aligned(rows, m, min_rows, |r, end| {
        // Safety: the tile-aligned partition assigns each task disjoint
        // output rows `[r, end)`; `fma_enabled()` probed `avx2` and `fma`
        // (and `avx512_enabled()` additionally probed `avx512f`).
        unsafe {
            let mut row = r;
            while row < end {
                let o = row / m;
                let seg_end = ((o + 1) * m).min(end);
                let i0 = row - o * m;
                let c =
                    std::slice::from_raw_parts_mut(out_ptr.get().add(row * n), (seg_end - row) * n);
                if use_512 {
                    avx512::nn_rows(
                        c,
                        0,
                        &a[(o * m + i0) * k..],
                        &b[o * k * n..],
                        seg_end - row,
                        k,
                        n,
                    );
                } else {
                    fma::nn_rows(
                        c,
                        0,
                        &a[(o * m + i0) * k..],
                        &b[o * k * n..],
                        seg_end - row,
                        k,
                        n,
                    );
                }
                row = seg_end;
            }
        }
    });
    true
}

/// bf16-`a` twin of [`batched_nn`]: `a` holds bf16 bit patterns (`u16`),
/// widened at load inside the kernels. Same tier gates, same partitioning,
/// same accumulation order. Returns `false` when the FMA tier is off, in
/// which case the caller runs its scalar path (widening inline).
pub(super) fn batched_nn_bf16(
    out: &mut [f32],
    a: &[u16],
    b: &[f32],
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !fma_enabled() {
        return false;
    }
    let rows = batches * m;
    if rows == 0 || n == 0 || k == 0 || batches == 0 || m == 0 {
        out.fill(0.0);
        return true;
    }
    let min_rows = min_rows_for(k * n);
    let use_512 = avx512_enabled();
    let out_ptr = SendPtr(out.as_mut_ptr());
    for_each_row_range_aligned(rows, m, min_rows, |r, end| {
        // Safety: the tile-aligned partition assigns each task disjoint
        // output rows `[r, end)`; `fma_enabled()` probed `avx2` and `fma`
        // (and `avx512_enabled()` additionally probed `avx512f`).
        unsafe {
            let mut row = r;
            while row < end {
                let o = row / m;
                let seg_end = ((o + 1) * m).min(end);
                let i0 = row - o * m;
                let c =
                    std::slice::from_raw_parts_mut(out_ptr.get().add(row * n), (seg_end - row) * n);
                if use_512 {
                    avx512::nn_rows_bf16(
                        c,
                        0,
                        &a[(o * m + i0) * k..],
                        &b[o * k * n..],
                        seg_end - row,
                        k,
                        n,
                    );
                } else {
                    fma::nn_rows_bf16(
                        c,
                        0,
                        &a[(o * m + i0) * k..],
                        &b[o * k * n..],
                        seg_end - row,
                        k,
                        n,
                    );
                }
                row = seg_end;
            }
        }
    });
    true
}

/// Batched u16 transpose (bf16 bit patterns), same partitioning scheme as
/// `transpose_f32_batched` but with scalar inner copies: the transpose is a
/// one-pass streaming op and the bf16 elements are half the bytes, so the
/// simple copy loop is bandwidth-bound and needs no SIMD to keep up.
fn transpose_u16_batched(out: &mut [u16], src: &[u16], batches: usize, m: usize, k: usize) {
    if batches == 0 || m == 0 || k == 0 {
        return;
    }
    let src_ptr = SendPtr(src.as_ptr().cast_mut());
    let out_ptr = SendPtr(out.as_mut_ptr());
    let i_blocks = m.div_ceil(8);
    let total_blocks = batches * i_blocks;
    let threads = parallel_threads().max(1);
    let per_task = total_blocks.div_ceil(threads);
    std::thread::scope(|scope| {
        for task_start in (0..total_blocks).step_by(per_task) {
            let task_end = (task_start + per_task).min(total_blocks);
            let (out_ptr, src_ptr) = (out_ptr, src_ptr);
            scope.spawn(move || {
                // Safety: task writes exactly the out columns
                // `[8*ib, 8*ib+8)` of every row of its own batch -
                // element-wise disjoint from every other task; `src` is
                // read-only.
                unsafe {
                    for block in task_start..task_end {
                        let o = block / i_blocks;
                        let ib = block % i_blocks;
                        let i0 = ib * 8;
                        let i1 = (i0 + 8).min(m);
                        for i in i0..i1 {
                            for j in 0..k {
                                *out_ptr.get().add(o * k * m + j * m + i) =
                                    *src_ptr.get().add(o * m * k + i * k + j);
                            }
                        }
                    }
                }
            });
        }
    });
}

/// bf16-`a` twin of [`batched_wgrad`]: `a` holds bf16 bit patterns, widened
/// at load. The tall-`m` path transposes the u16 buffer (half the bytes of
/// the f32 transpose) and reuses [`batched_nn_bf16`].
pub(super) fn batched_wgrad_bf16(
    out: &mut [f32],
    a: &[u16],
    g: &[f32],
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    if !fma_enabled() {
        return false;
    }
    let rows = batches * k;
    if rows == 0 || n == 0 || m == 0 || batches == 0 || k == 0 {
        out.fill(0.0);
        return true;
    }
    if m >= 128 {
        let mut at = vec![0u16; batches * m * k];
        transpose_u16_batched(&mut at, a, batches, m, k);
        return batched_nn_bf16(out, &at, g, batches, k, m, n);
    }
    let min_rows = min_rows_for(m * n);
    let use_512 = avx512_enabled();
    let out_ptr = SendPtr(out.as_mut_ptr());
    for_each_row_range_aligned(rows, k, min_rows, |r, end| {
        // Safety: the tile-aligned partition assigns each task disjoint
        // output rows `[r, end)`; `fma_enabled()` probed `avx2` and `fma`
        // (and `avx512_enabled()` additionally probed `avx512f`).
        unsafe {
            let mut row = r;
            while row < end {
                let o = row / k;
                let seg_end = ((o + 1) * k).min(end);
                let l0 = row - o * k;
                let c =
                    std::slice::from_raw_parts_mut(out_ptr.get().add(row * n), (seg_end - row) * n);
                if use_512 {
                    avx512::wgrad_rows_bf16(
                        c,
                        0,
                        &a[o * m * k..],
                        &g[o * m * n..],
                        m,
                        k,
                        n,
                        l0,
                        seg_end - o * k,
                    );
                } else {
                    fma::wgrad_rows_bf16(
                        c,
                        0,
                        &a[o * m * k..],
                        &g[o * m * n..],
                        m,
                        k,
                        n,
                        l0,
                        seg_end - o * k,
                    );
                }
                row = seg_end;
            }
        }
    });
    true
}

/// FMA fast path for `out[batches, m, n] = a[batches, m, k] x b[batches, n, k]^T`.
pub(super) fn batched_nt(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    #[cfg(feature = "faer-gemm")]
    {
        if faer_backend::faer_gemm_enabled()
            && faer_backend::batched_nt_faer(out, a, b, batches, m, n, k)
        {
            return true;
        }
    }
    if !fma_enabled() {
        return false;
    }
    let rows = batches * m;
    if rows == 0 || n == 0 || k == 0 || batches == 0 || m == 0 {
        out.fill(0.0);
        return true;
    }
    // NOTE: a transpose-to-nn fast path (b -> [k, n], then the nn kernel)
    // was measured A/B and did NOT win for the CE shape (k=256, n=32768):
    // the nn sweep re-reads all of `b` per row tile from L3/DRAM regardless
    // of layout, so the transpose pass is pure overhead. The direct kernel
    // below stays.
    //
    // Packed-panel fast path for huge-`b` shapes (the tied-CE logits matmul:
    // k=256, n=32768 -> `b` is a 32 MB table). The row-chunked kernel above
    // re-reads ALL of `b` once per 6-row tile (~170 full 32 MB passes on the
    // CE shape, ~5+ GB of L3/DRAM traffic - the measured bottleneck at
    // 124 ms/op / 138 GFLOPS). Instead, partition COLUMNS across threads
    // (disjoint even slices; the last slice absorbs an odd tail) and block
    // rows inside `nt_columns`, so every `b` element is read ~rows/256 times
    // instead of ~rows/6. Small shapes (MLP/attention) never reach the
    // 16 MB threshold and keep the exact legacy path.
    let b_bytes = n.saturating_mul(k).saturating_mul(4);
    if b_bytes >= 16 * 1024 * 1024 && m >= 256 {
        let threads = parallel_threads();
        let tiles_total = n / 2; // 2-column tiles; odd tail handled in-kernel
        let slices = (threads / batches).clamp(1, tiles_total.max(1));
        let per_slice = tiles_total.div_ceil(slices);
        let a_ptr = SendPtr(a.as_ptr().cast_mut());
        let b_ptr = SendPtr(b.as_ptr().cast_mut());
        let c_ptr = SendPtr(out.as_mut_ptr());
        std::thread::scope(|scope| {
            let use_512 = avx512_enabled();
            for o in 0..batches {
                for s in 0..slices {
                    let t0 = s * per_slice;
                    if t0 >= tiles_total {
                        break;
                    }
                    let t1 = ((s + 1) * per_slice).min(tiles_total);
                    let j0 = t0 * 2;
                    // The last slice absorbs the odd tail column (if any).
                    let j1 = if s == slices - 1 { n } else { t1 * 2 };
                    scope.spawn(move || {
                        // Safety: each task touches a disjoint column range of
                        // batch `o`'s output rows and its own `b` batch slice;
                        // the probe confirmed avx2+fma (and avx512f when
                        // `use_512`).
                        unsafe {
                            if use_512 {
                                avx512::nt_columns(
                                    std::slice::from_raw_parts_mut(
                                        c_ptr.get().add(o * m * n),
                                        m * n,
                                    ),
                                    0,
                                    std::slice::from_raw_parts(a_ptr.get().add(o * m * k), m * k),
                                    std::slice::from_raw_parts(b_ptr.get().add(o * n * k), n * k),
                                    m,
                                    n,
                                    k,
                                    j0,
                                    j1,
                                );
                            } else {
                                fma::nt_columns(
                                    std::slice::from_raw_parts_mut(
                                        c_ptr.get().add(o * m * n),
                                        m * n,
                                    ),
                                    0,
                                    std::slice::from_raw_parts(a_ptr.get().add(o * m * k), m * k),
                                    std::slice::from_raw_parts(b_ptr.get().add(o * n * k), n * k),
                                    m,
                                    n,
                                    k,
                                    j0,
                                    j1,
                                );
                            }
                        }
                    });
                }
            }
        });
        return true;
    }
    let min_rows = min_rows_for(k * n);
    let use_512 = avx512_enabled();
    let out_ptr = SendPtr(out.as_mut_ptr());
    for_each_row_range_aligned(rows, m, min_rows, |r, end| {
        // Safety: the tile-aligned partition assigns each task disjoint
        // output rows `[r, end)`; `fma_enabled()` probed `avx2` and `fma`
        // (and `avx512_enabled()` additionally probed `avx512f`).
        unsafe {
            let mut row = r;
            while row < end {
                let o = row / m;
                let seg_end = ((o + 1) * m).min(end);
                let i0 = row - o * m;
                let c =
                    std::slice::from_raw_parts_mut(out_ptr.get().add(row * n), (seg_end - row) * n);
                if use_512 {
                    avx512::nt_rows(
                        c,
                        0,
                        &a[(o * m + i0) * k..],
                        &b[o * n * k..],
                        seg_end - row,
                        n,
                        k,
                    );
                } else {
                    fma::nt_rows(
                        c,
                        0,
                        &a[(o * m + i0) * k..],
                        &b[o * n * k..],
                        seg_end - row,
                        n,
                        k,
                    );
                }
                row = seg_end;
            }
        }
    });
    true
}

/// FMA fast path for `out[batches, k, n] = sum_i a[batches, i, k] (x) g[batches, i, n]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_wgrad(
    out: &mut [f32],
    a: &[f32],
    g: &[f32],
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    #[cfg(feature = "faer-gemm")]
    {
        if faer_backend::faer_gemm_enabled()
            && faer_backend::batched_wgrad_faer(out, a, g, batches, m, k, n)
        {
            return true;
        }
    }
    if !fma_enabled() {
        return false;
    }
    let rows = batches * k;
    if rows == 0 || n == 0 || m == 0 || batches == 0 || k == 0 {
        out.fill(0.0);
        return true;
    }
    // Tall-`m` fast path: the outer-product kernel is load-bound (6 scalar
    // `a` broadcasts + 2 `g` loads feed 12 FMAs per lane step). Materializing
    // `a^T` per batch (one extra streaming pass over `a`) turns the op into
    // the `nn` shape, whose kernel sustains ~2-3x the throughput - a clear
    // win whenever the `a` pass is small next to the FLOPs (m x k x n).
    if m >= 128 {
        let mut at = vec![0.0f32; batches * m * k];
        // One parallel region for ALL batches (see `transpose_f32_batched`:
        // per-batch spawning measured ~7.8 ms of spawn overhead on the
        // attention backward shape alone).
        transpose_f32_batched(&mut at, a, batches, m, k);
        return batched_nn(out, &at, g, batches, k, m, n);
    }
    let min_rows = min_rows_for(m * n);
    let use_512 = avx512_enabled();
    let out_ptr = SendPtr(out.as_mut_ptr());
    for_each_row_range_aligned(rows, k, min_rows, |r, end| {
        // Safety: the tile-aligned partition assigns each task disjoint
        // output rows `[r, end)`; `fma_enabled()` probed `avx2` and `fma`
        // (and `avx512_enabled()` additionally probed `avx512f`).
        unsafe {
            let mut row = r;
            while row < end {
                let o = row / k;
                let seg_end = ((o + 1) * k).min(end);
                let l0 = row - o * k;
                let c =
                    std::slice::from_raw_parts_mut(out_ptr.get().add(row * n), (seg_end - row) * n);
                if use_512 {
                    avx512::wgrad_rows(
                        c,
                        0,
                        &a[o * m * k..],
                        &g[o * m * n..],
                        m,
                        k,
                        n,
                        l0,
                        seg_end - o * k,
                    );
                } else {
                    fma::wgrad_rows(
                        c,
                        0,
                        &a[o * m * k..],
                        &g[o * m * n..],
                        m,
                        k,
                        n,
                        l0,
                        seg_end - o * k,
                    );
                }
                row = seg_end;
            }
        }
    });
    true
}

/// CE nn-form logits kernel (flag `BYVA_TRAIN_CE_NN_FORM`, preregistered in
/// `docs/TRANSFORMER_BLOCK_AUDIT.md`, 2026-12-07): the tied-CE forward
/// logits `probs[m, n] = hidden[m, k] x table[n, k]^T` computed as an nn
/// product whose dst IS the row-major `probs` buffer (layout-equivalent
/// view). faer tier only; returning `false` keeps every legacy path
/// reachable (flag off, feature off, or backend off).
#[allow(clippy::too_many_arguments)]
pub(super) fn ce_logits_nn_form(
    out: &mut [f32],
    hidden: &[f32],
    table: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    #[cfg(feature = "faer-gemm")]
    {
        if faer_backend::faer_gemm_enabled()
            && faer_backend::ce_logits_nn_form(out, hidden, table, m, n, k)
        {
            return true;
        }
    }
    let _ = (out, hidden, table, m, n, k);
    false
}

/// CE nn-form gtable kernel (same gate as [`ce_logits_nn_form`]): the
/// tied-CE backward `gtable[n, k] = probs^T x h_scaled` computed as an nn
/// product whose dst IS the row-major `gtable` buffer, with the big `probs`
/// operand streamed as contiguous rhs rows (the wgrad form's strided-lhs
/// gather is the measured deficit). faer tier only.
#[allow(clippy::too_many_arguments)]
pub(super) fn ce_gtable_nn_form(
    gtable: &mut [f32],
    probs: &[f32],
    h_scaled: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    #[cfg(feature = "faer-gemm")]
    {
        if faer_backend::faer_gemm_enabled()
            && faer_backend::ce_gtable_nn_form(gtable, probs, h_scaled, m, n, k)
        {
            return true;
        }
    }
    let _ = (gtable, probs, h_scaled, m, n, k);
    false
}

/// Fixed column-block width of the fused tied-CE backward (Path F1,
/// `docs/PATH_F_FUSED_CE_PROPOSAL.md`). The block grid is a pure function of
/// `vocab`, so every output element's accumulation order is independent of
/// the thread partition (binding determinism rule from `947bc83`).
const FUSED_CE_COL_BLOCK: usize = 4096;

/// Rows per sub-block of the ghidden contribution GEMMs (mirrors the
/// `CE_BLOCK_ROWS` cache economics of the blocked cross-entropy path).
const FUSED_CE_ROW_BLOCK: usize = 128;

/// Path F1 fused tied-CE backward, column-partitioned and cache-resident
/// (see `docs/PATH_F_FUSED_CE_PROPOSAL.md`). One streaming pass over the
/// probability cache produces BOTH gradients without ever materializing the
/// full `[vocab, n]` transpose of the tall-`m` wgrad (the measured
/// 0.30x-vs-MKL kernel):
///
/// - `gtable[v, :]  = sum_i probs[i, v] * h_scaled[i, :]`
/// - `ghidden[i, :] = sum_v probs[i, v] * table[v, :]`
///
/// The vocab axis is cut into fixed-width [`FUSED_CE_COL_BLOCK`] column
/// blocks (the last block absorbs the tail). Tasks receive contiguous
/// ranges of whole blocks, so the partition only decides which blocks a
/// task visits - never the block width or the accumulation order:
///
/// - each `gtable` row belongs to exactly one block and one nn product over
///   `k = n` rows in ascending order - bit-identical for any partition;
/// - each `ghidden` element is the sum of per-block partials added in
///   ascending block order after the join - bit-identical for any
///   partition.
///
/// Returns `false` when the FMA tier is off; the caller then keeps its
/// legacy path. Raw (unscaled, uncorrected) gradients are written: the
/// caller applies the per-row scale/shift and the target scatter.
///
/// Production entry point: fixed [`FUSED_CE_COL_BLOCK`] column blocks.
#[allow(clippy::too_many_arguments)]
pub(super) fn fused_ce_backward(
    gtable: &mut [f32],
    ghidden: &mut [f32],
    probs: &[f32],
    table: &[f32],
    h_scaled: &[f32],
    n: usize,
    vocab: usize,
    d: usize,
) -> bool {
    fused_ce_backward_with_block(
        gtable,
        ghidden,
        probs,
        table,
        h_scaled,
        n,
        vocab,
        d,
        FUSED_CE_COL_BLOCK,
    )
}

/// Test-visible core with an explicit column-block width so small-shape
/// tests can exercise multi-block partitions, odd tails, and every thread
/// count without a 32 MiB probability cache.
#[allow(clippy::too_many_arguments)]
fn fused_ce_backward_with_block(
    gtable: &mut [f32],
    ghidden: &mut [f32],
    probs: &[f32],
    table: &[f32],
    h_scaled: &[f32],
    n: usize,
    vocab: usize,
    d: usize,
    col_block: usize,
) -> bool {
    if !fma_enabled() {
        return false;
    }
    debug_assert_eq!(gtable.len(), vocab * d);
    debug_assert_eq!(ghidden.len(), n * d);
    debug_assert_eq!(probs.len(), n * vocab);
    debug_assert_eq!(table.len(), vocab * d);
    debug_assert_eq!(h_scaled.len(), n * d);
    gtable.fill(0.0);
    ghidden.fill(0.0);
    if n == 0 || vocab == 0 || d == 0 {
        return true;
    }
    let blocks = vocab.div_ceil(col_block);
    let slices = parallel_threads().min(blocks).max(1);
    let blocks_per_slice = blocks.div_ceil(slices);
    let use_512 = avx512_enabled();

    // One ghidden partial buffer per column block (the real CE shape costs
    // `blocks * n * d` = 8 MiB), owned by the task that computes the block
    // and reduced in ascending block order after the join.
    let mut task_buffers: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); slices];
    for b in 0..blocks {
        let slice = b / blocks_per_slice;
        task_buffers[slice].push((b, vec![0.0f32; n * d]));
    }

    let gt_ptr = SendPtr(gtable.as_mut_ptr());

    let joined: Vec<Vec<(usize, Vec<f32>)>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tasks in task_buffers {
            handles.push(scope.spawn(move || {
                // Reusable task-private scratch: the transposed probability
                // block (`at`, L3-resident at 16 MiB), the packed sub-block
                // panel and its product.
                let mut at = vec![0.0f32; col_block * n];
                let mut packed = vec![0.0f32; FUSED_CE_ROW_BLOCK * col_block];
                let mut prod = vec![0.0f32; FUSED_CE_ROW_BLOCK * d];
                let mut done: Vec<(usize, Vec<f32>)> = Vec::with_capacity(tasks.len());
                for (b, mut partial) in tasks {
                    let j0 = b * col_block;
                    let cb = col_block.min(vocab - j0);
                    // gtable block: small transpose of probs[0..n, j0..j0+cb)
                    // consumed immediately, then ONE nn product - the block's
                    // gtable rows are written exactly once (disjoint across
                    // tasks).
                    let at_block = &mut at[..cb * n];
                    for i in 0..n {
                        let src = &probs[i * vocab + j0..i * vocab + j0 + cb];
                        for (j, &p) in src.iter().enumerate() {
                            at_block[j * n + i] = p;
                        }
                    }
                    // Safety: `c` covers exactly this block's disjoint
                    // gtable rows; `a`/`b` are read-only; the process probe
                    // confirmed avx2+fma (and avx512f when `use_512`).
                    unsafe {
                        let c = std::slice::from_raw_parts_mut(gt_ptr.get().add(j0 * d), cb * d);
                        if use_512 {
                            avx512::nn_rows(c, 0, at_block, h_scaled, cb, n, d);
                        } else {
                            fma::nn_rows(c, 0, at_block, h_scaled, cb, n, d);
                        }
                    }
                    // ghidden partial: one nn product per fixed row
                    // sub-block, accumulated into this block's private
                    // buffer (rows are disjoint across sub-blocks).
                    for rb in (0..n).step_by(FUSED_CE_ROW_BLOCK) {
                        let rows = FUSED_CE_ROW_BLOCK.min(n - rb);
                        let packed_block = &mut packed[..rows * cb];
                        for r in 0..rows {
                            packed_block[r * cb..(r + 1) * cb].copy_from_slice(
                                &probs[(rb + r) * vocab + j0..(rb + r) * vocab + j0 + cb],
                            );
                        }
                        // Safety: `prod` is task-private; `a`/`b` are
                        // read-only; probe contract as above.
                        unsafe {
                            let prod_block = &mut prod[..rows * d];
                            if use_512 {
                                avx512::nn_rows(
                                    prod_block,
                                    0,
                                    packed_block,
                                    &table[j0 * d..(j0 + cb) * d],
                                    rows,
                                    cb,
                                    d,
                                );
                            } else {
                                fma::nn_rows(
                                    prod_block,
                                    0,
                                    packed_block,
                                    &table[j0 * d..(j0 + cb) * d],
                                    rows,
                                    cb,
                                    d,
                                );
                            }
                        }
                        for (dst, &p) in partial[rb * d..(rb + rows) * d]
                            .iter_mut()
                            .zip(&prod[..rows * d])
                        {
                            *dst += p;
                        }
                    }
                    done.push((b, partial));
                }
                done
            }));
        }
        handles
            .into_iter()
            .map(|handle| match handle.join() {
                Ok(done) => done,
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });

    // Deterministic reduction: ascending block order, regardless of which
    // task produced which partial.
    let mut partials: Vec<(usize, Vec<f32>)> = joined.into_iter().flatten().collect();
    partials.sort_by_key(|(b, _)| *b);
    for (_, partial) in partials {
        for (dst, &p) in ghidden.iter_mut().zip(&partial) {
            *dst += p;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scalar reference for the bf16 nn shape: widened `a` times f32 `b`,
    /// accumulating in plain f32 (different order than the kernels, so the
    /// comparison uses a tolerance; for bf16-representable `a` drawn from the
    /// same widen(quantize(x)) pipeline the kernels must match within the
    /// accumulated FMA tolerance).
    #[test]
    fn bf16_nn_matches_scalar_reference() {
        if !fma_enabled() {
            return;
        }
        let mut state = 7u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        for (rows, k, n) in [
            (13usize, 17usize, 9usize),
            (6, 32, 16),
            (18, 64, 33),
            (7, 5, 3),
        ] {
            let a_f32: Vec<f32> = (0..rows * k).map(|_| next()).collect();
            let a: Vec<u16> = a_f32.iter().map(|&v| bf16_quantize_u16(v)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| next()).collect();
            let mut out = vec![0.0f32; rows * n];
            // Safety: fma_enabled() probed avx2+fma; avx512_enabled() probed avx512f when true.
            unsafe {
                if avx512_enabled() {
                    avx512::nn_rows_bf16(&mut out, 0, &a, &b, rows, k, n);
                } else {
                    fma::nn_rows_bf16(&mut out, 0, &a, &b, rows, k, n);
                }
            }
            let mut reference = vec![0.0f32; rows * n];
            for i in 0..rows {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += widen_bf16(a[i * k + l]) * b[l * n + j];
                    }
                    reference[i * n + j] = sum;
                }
            }
            let worst = out
                .iter()
                .zip(&reference)
                .map(|(x, r)| (x - r).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst <= 1e-4 * (k as f32) + 1e-5,
                "rows={rows} k={k} n={n} worst={worst}"
            );
        }
    }

    /// bf16 wgrad shape vs the scalar reference, both tiers reachable.
    #[test]
    fn bf16_wgrad_matches_scalar_reference() {
        if !fma_enabled() {
            return;
        }
        let mut state = 11u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        // m < 128 exercises the wgrad kernel directly; m >= 128 exercises the
        // transpose + nn path inside batched_wgrad_bf16.
        for (m, k, n) in [(5usize, 7usize, 6usize), (130, 8, 16)] {
            let a_f32: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let a: Vec<u16> = a_f32.iter().map(|&v| bf16_quantize_u16(v)).collect();
            let g: Vec<f32> = (0..m * n).map(|_| next()).collect();
            let mut out = vec![0.0f32; k * n];
            let ok = batched_wgrad_bf16(&mut out, &a, &g, 1, m, k, n);
            assert!(ok);
            let mut reference = vec![0.0f32; k * n];
            for l in 0..k {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for i in 0..m {
                        sum += widen_bf16(a[i * k + l]) * g[i * n + j];
                    }
                    reference[l * n + j] = sum;
                }
            }
            let worst = out
                .iter()
                .zip(&reference)
                .map(|(x, r)| (x - r).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst <= 1e-4 * (m as f32) + 1e-5,
                "m={m} k={k} n={n} worst={worst}"
            );
        }
    }

    /// f32->bf16 bit pattern helper mirroring graph.rs's quantize (kept local
    /// so the gemm tests do not depend on graph internals).
    fn bf16_quantize_u16(value: f32) -> u16 {
        let bits = value.to_bits();
        let bias = 0x7fff_u32 + ((bits >> 16) & 1);
        (((bits.wrapping_add(bias)) & 0xffff_0000) >> 16) as u16
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn nt_columns_matches_nt_rows_bitwise_all_partitions() {
        if !super::fma_enabled() {
            return;
        }
        // rows exercise 6-row tiles, block edges (256), and the row tail;
        // n exercises even widths, 2-column tile edges, and the odd tail.
        for (rows, n, k) in [
            (12usize, 8usize, 16usize),
            (13, 9, 17),
            (256, 64, 256),
            (257, 33, 24),
            (300, 7, 40),
            (1024, 32768, 256),
        ] {
            let mut state = 11u64;
            let mut next = move || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as f32 / u32::MAX as f32 - 0.5
            };
            let a: Vec<f32> = (0..rows * k).map(|_| next()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let mut reference = vec![0.0f32; rows * n];
            // Safety: fma_enabled() probed avx2 and fma.
            unsafe {
                super::fma::nt_rows(&mut reference, 0, &a, &b, rows, n, k);
            }
            for slices in [1usize, 2, 3, 5, 8] {
                let mut out = vec![0.0f32; rows * n];
                let tiles_total = n / 2;
                let per_slice = tiles_total.div_ceil(slices);
                let real_slices = tiles_total.div_ceil(per_slice);
                for s in 0..real_slices {
                    let t0 = s * per_slice;
                    let t1 = ((s + 1) * per_slice).min(tiles_total);
                    let j0 = t0 * 2;
                    let j1 = if s == real_slices - 1 { n } else { t1 * 2 };
                    // Safety: disjoint column slices, one at a time here.
                    unsafe {
                        super::fma::nt_columns(&mut out, 0, &a, &b, rows, n, k, j0, j1);
                    }
                }
                assert_eq!(out, reference, "rows={rows} n={n} k={k} slices={slices}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_nt_columns_matches_nt_rows_bitwise_all_partitions() {
        if !super::avx512_enabled() {
            return;
        }
        // Same partition matrix as the AVX2-tier bitwise test: both kernels
        // run in the SAME tier, so their tile membership and accumulation
        // order must agree bit-for-bit on every slice split.
        for (rows, n, k) in [
            (12usize, 8usize, 16usize),
            (13, 9, 17),
            (256, 64, 256),
            (257, 33, 24),
            (300, 7, 40),
        ] {
            let mut state = 11u64;
            let mut next = move || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as f32 / u32::MAX as f32 - 0.5
            };
            let a: Vec<f32> = (0..rows * k).map(|_| next()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let mut reference = vec![0.0f32; rows * n];
            // Safety: avx512_enabled() probed avx512f.
            unsafe {
                super::avx512::nt_rows(&mut reference, 0, &a, &b, rows, n, k);
            }
            for slices in [1usize, 2, 3, 5, 8] {
                let mut out = vec![0.0f32; rows * n];
                let tiles_total = n / 2;
                let per_slice = tiles_total.div_ceil(slices);
                let real_slices = tiles_total.div_ceil(per_slice);
                for s in 0..real_slices {
                    let t0 = s * per_slice;
                    let t1 = ((s + 1) * per_slice).min(tiles_total);
                    let j0 = t0 * 2;
                    let j1 = if s == real_slices - 1 { n } else { t1 * 2 };
                    // Safety: disjoint column slices, one at a time here.
                    unsafe {
                        super::avx512::nt_columns(&mut out, 0, &a, &b, rows, n, k, j0, j1);
                    }
                }
                assert_eq!(out, reference, "rows={rows} n={n} k={k} slices={slices}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_kernels_match_scalar_reference_within_tolerance() {
        if !super::avx512_enabled() {
            return;
        }
        let mut state = 77u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        // Shapes exercise: full tiles, 6-row tails, 32-column tails, odd n,
        // k tails (k not a multiple of 16), and the k-block boundary (k=600
        // > KB=512).
        for (rows, k, n) in [
            (12usize, 16usize, 40usize),
            (13, 17, 33),
            (48, 256, 64),
            (7, 600, 9),
            (19, 130, 70),
        ] {
            let a: Vec<f32> = (0..rows * k).map(|_| next()).collect();
            let b_nn: Vec<f32> = (0..k * n).map(|_| next()).collect();
            let b_nt: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let g: Vec<f32> = (0..rows * n).map(|_| next()).collect();

            // nn
            let mut out = vec![0.0f32; rows * n];
            // Safety: avx512_enabled() probed avx512f.
            unsafe {
                super::avx512::nn_rows(&mut out, 0, &a, &b_nn, rows, k, n);
            }
            let mut want = vec![0.0f32; rows * n];
            for i in 0..rows {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b_nn[l * n + j];
                    }
                    want[i * n + j] = sum;
                }
            }
            for (got, exp) in out.iter().zip(&want) {
                assert!((got - exp).abs() <= 1e-3 * exp.abs().max(1.0) + 1e-4);
            }

            // nt
            let mut out_t = vec![0.0f32; rows * n];
            // Safety: avx512_enabled() probed avx512f.
            unsafe {
                super::avx512::nt_rows(&mut out_t, 0, &a, &b_nt, rows, n, k);
            }
            for i in 0..rows {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b_nt[j * k + l];
                    }
                    assert!(
                        (out_t[i * n + j] - sum).abs() <= 1e-3 * sum.abs().max(1.0) + 1e-4,
                        "nt rows={rows} k={k} n={n} i={i} j={j}"
                    );
                }
            }

            // wgrad: c[l, j] = sum_i a[i, l] * g[i, j]
            let mut out_w = vec![0.0f32; k * n];
            // Safety: avx512_enabled() probed avx512f.
            unsafe {
                super::avx512::wgrad_rows(&mut out_w, 0, &a, &g, rows, k, n, 0, k);
            }
            for l in 0..k {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for i in 0..rows {
                        sum += a[i * k + l] * g[i * n + j];
                    }
                    assert!(
                        (out_w[l * n + j] - sum).abs() <= 1e-3 * sum.abs().max(1.0) + 1e-4,
                        "wgrad rows={rows} k={k} n={n} l={l} j={j}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_dispatch_is_deterministic_across_calls() {
        if !super::avx512_enabled() {
            return;
        }
        let mut state = 91u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        };
        let (batches, m, n, k) = (2usize, 300usize, 96usize, 130usize);
        let a: Vec<f32> = (0..batches * m * k).map(|_| next()).collect();
        let bt: Vec<f32> = (0..batches * n * k).map(|_| next()).collect();
        let mut first = vec![0.0f32; batches * m * n];
        let mut second = vec![0.0f32; batches * m * n];
        assert!(super::batched_nt(&mut first, &a, &bt, batches, m, n, k));
        assert!(super::batched_nt(&mut second, &a, &bt, batches, m, n, k));
        assert_eq!(
            first, second,
            "batched_nt must be deterministic per process"
        );
    }

    #[test]
    fn transpose_f32_batched_matches_naive_reference() {
        // m, k chosen to exercise full 8x8 tiles, edge rows, and edge cols.
        for (m, k) in [
            (16usize, 16usize),
            (13, 41),
            (8, 9),
            (21, 8),
            (1, 1),
            (7, 33),
        ] {
            let src: Vec<f32> = (0..m * k).map(|v| v as f32 * 0.25 - 3.0).collect();
            let mut out = vec![0.0f32; k * m];
            transpose_f32_batched(&mut out, &src, 1, m, k);
            for i in 0..m {
                for l in 0..k {
                    assert_eq!(out[l * m + i], src[i * k + l], "m={m} k={k} i={i} l={l}");
                }
            }
        }
    }

    /// Deterministic RNG shared by the fused-CE tests (same LCG pattern as
    /// the rest of this module).
    fn fused_ce_rng(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        }
    }

    /// Path F1 correctness: the fused column-partitioned backward must
    /// match a scalar f64 reference within accumulated-f32 tolerance, for
    /// shapes with multiple column blocks and an odd tail (the real CE shape
    /// has 8 blocks + no tail; 1000/384 gives 2 full + 232 tail).
    #[test]
    fn fused_ce_backward_matches_scalar_reference() {
        if !fma_enabled() {
            return;
        }
        for (n, vocab, d, col_block) in [
            (200usize, 1000usize, 64usize, 384usize),
            (128, 768, 32, 256),
            (64, 300, 16, 128),
            (1, 1, 8, 4096),
        ] {
            let mut next = fused_ce_rng(0x2026_1204_u64 + n as u64);
            let probs: Vec<f32> = (0..n * vocab).map(|_| next().abs()).collect();
            let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
            let h_scaled: Vec<f32> = (0..n * d).map(|_| next() * 0.5).collect();

            let mut gtable = vec![0.0f32; vocab * d];
            let mut ghidden = vec![0.0f32; n * d];
            assert!(fused_ce_backward_with_block(
                &mut gtable,
                &mut ghidden,
                &probs,
                &table,
                &h_scaled,
                n,
                vocab,
                d,
                col_block
            ));

            // Scalar f64 reference.
            for v in 0..vocab {
                for l in 0..d {
                    let mut acc = 0.0f64;
                    for i in 0..n {
                        acc += f64::from(probs[i * vocab + v]) * f64::from(h_scaled[i * d + l]);
                    }
                    let got = gtable[v * d + l];
                    assert!(
                        (f64::from(got) - acc).abs() <= 1e-4 + 1e-3 * acc.abs(),
                        "gtable n={n} vocab={vocab} d={d} cb={col_block} v={v} l={l}: got={got} want={acc}"
                    );
                }
            }
            for i in 0..n {
                for l in 0..d {
                    let mut acc = 0.0f64;
                    for v in 0..vocab {
                        acc += f64::from(probs[i * vocab + v]) * f64::from(table[v * d + l]);
                    }
                    let got = ghidden[i * d + l];
                    assert!(
                        (f64::from(got) - acc).abs() <= 1e-4 + 1e-3 * acc.abs(),
                        "ghidden n={n} vocab={vocab} d={d} cb={col_block} i={i} l={l}: got={got} want={acc}"
                    );
                }
            }
        }
    }

    /// Binding determinism rule (see `947bc83`): the fused backward must be
    /// bit-identical for every parallel partition width. Blocks are fixed
    /// width and the reduction walks blocks in ascending order, so the
    /// thread partition only decides which blocks a task visits.
    #[test]
    fn fused_ce_backward_bit_identical_across_thread_counts() {
        if !fma_enabled() {
            return;
        }
        let (n, vocab, d, col_block) = (192usize, 1500usize, 64usize, 384usize);
        let mut next = fused_ce_rng(0x5EED_2026_u64);
        let probs: Vec<f32> = (0..n * vocab).map(|_| next().abs()).collect();
        let table: Vec<f32> = (0..vocab * d).map(|_| next() * 0.25).collect();
        let h_scaled: Vec<f32> = (0..n * d).map(|_| next() * 0.5).collect();

        let run = || -> (Vec<f32>, Vec<f32>) {
            let mut gtable = vec![0.0f32; vocab * d];
            let mut ghidden = vec![0.0f32; n * d];
            assert!(fused_ce_backward_with_block(
                &mut gtable,
                &mut ghidden,
                &probs,
                &table,
                &h_scaled,
                n,
                vocab,
                d,
                col_block
            ));
            (gtable, ghidden)
        };

        let baseline = run();
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            crate::set_forced_parallel_threads(threads);
            let candidate = run();
            assert_eq!(
                candidate.0, baseline.0,
                "fused gtable differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "fused ghidden differs at threads={threads}"
            );
        }
        crate::set_forced_parallel_threads(0);
        let restored = run();
        assert_eq!(restored.0, baseline.0, "hook restore must return to auto");
        assert_eq!(restored.1, baseline.1);
    }
}

// ---------------------------------------------------------------------------
// faer GEMM backend tests (feature `faer-gemm`; absent from the default
// build). Every test toggles the process-global backend flag, so they
// serialize on `TEST_HOOK_LOCK` (same discipline as `THREAD_LOCK` in
// `graph.rs`).
// ---------------------------------------------------------------------------
#[cfg(all(test, feature = "faer-gemm"))]
mod faer_gemm_tests {
    use super::faer_backend::{FAER_ROW_BLOCK, set_faer_gemm_for_test};
    use super::{batched_nn, batched_nt, batched_wgrad};
    use crate::{TEST_HOOK_LOCK, set_forced_parallel_threads};

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_HOOK_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Deterministic RNG shared by the faer tests (same LCG pattern as the
    /// rest of this module).
    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f32 / u32::MAX as f32 - 0.5
        }
    }

    fn fill(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut next = rng(seed);
        (0..rows * cols).map(|_| next()).collect()
    }

    #[test]
    fn faer_gate_toggles_without_env() {
        let _guard = lock();
        set_faer_gemm_for_test(false);
        assert!(!super::faer_backend::faer_gemm_enabled());
        set_faer_gemm_for_test(true);
        assert!(super::faer_backend::faer_gemm_enabled());
        set_faer_gemm_for_test(false);
        assert!(!super::faer_backend::faer_gemm_enabled());
    }

    /// Shapes cross the fixed block grid and the tail paths in one sweep:
    /// `m` and `k` are not multiples of `FAER_ROW_BLOCK`, so the nn/nt grids
    /// carry a remainder block (131 = 128 + 3) and the wgrad grid splits `k`
    /// into three blocks (128 + 128 + 1), with two batches exercising the
    /// per-batch boundary handling.
    #[test]
    fn faer_batched_gemm_matches_scalar_reference() {
        let _guard = lock();
        set_faer_gemm_for_test(true);
        const _: () = assert!(FAER_ROW_BLOCK == 128);
        let (batches, m, k, n) = (2usize, 131usize, 257usize, 70usize);
        let a = fill(batches * m, k, 1);
        let b_nn = fill(batches * k, n, 2); // nn layout: [batches, k, n]
        let b_nt = fill(batches * n, k, 3); // nt layout: [batches, n, k]
        let g = fill(batches * m, n, 4); // wgrad gy: [batches, m, n]

        let mut out_nn = vec![0.0f32; batches * m * n];
        assert!(batched_nn(&mut out_nn, &a, &b_nn, batches, m, k, n));
        let mut out_nt = vec![0.0f32; batches * m * n];
        assert!(batched_nt(&mut out_nt, &a, &b_nt, batches, m, n, k));
        let mut out_wg = vec![0.0f32; batches * k * n];
        assert!(batched_wgrad(&mut out_wg, &a, &g, batches, m, k, n));

        for o in 0..batches {
            for i in 0..m {
                for j in 0..n {
                    // nn: out[o, i, j] = sum_l a[o, i, l] * b[o, l, j].
                    let mut acc = 0.0f64;
                    for l in 0..k {
                        acc += f64::from(a[(o * m + i) * k + l])
                            * f64::from(b_nn[(o * k + l) * n + j]);
                    }
                    let got = out_nn[(o * m + i) * n + j];
                    assert!(
                        (f64::from(got) - acc).abs() <= 1e-4 + 1e-3 * acc.abs(),
                        "nn o={o} i={i} j={j}: got={got} want={acc}"
                    );

                    // nt: out[o, i, j] = sum_l a[o, i, l] * b[o, j, l].
                    let mut acc = 0.0f64;
                    for l in 0..k {
                        acc += f64::from(a[(o * m + i) * k + l])
                            * f64::from(b_nt[(o * n + j) * k + l]);
                    }
                    let got = out_nt[(o * m + i) * n + j];
                    assert!(
                        (f64::from(got) - acc).abs() <= 1e-4 + 1e-3 * acc.abs(),
                        "nt o={o} i={i} j={j}: got={got} want={acc}"
                    );
                }
            }
            for l in 0..k {
                for j in 0..n {
                    // wgrad: out[o, l, j] = sum_i a[o, i, l] * g[o, i, j].
                    let mut acc = 0.0f64;
                    for i in 0..m {
                        acc +=
                            f64::from(a[(o * m + i) * k + l]) * f64::from(g[(o * m + i) * n + j]);
                    }
                    let got = out_wg[(o * k + l) * n + j];
                    assert!(
                        (f64::from(got) - acc).abs() <= 1e-4 + 1e-3 * acc.abs(),
                        "wgrad o={o} l={l} j={j}: got={got} want={acc}"
                    );
                }
            }
        }
        set_faer_gemm_for_test(false);
    }

    /// Binding determinism rule (see `947bc83`): the faer block grid is a
    /// pure function of the shape and blocks are disjoint single-`Par::Seq`
    /// calls, so every partition width must produce bit-identical outputs.
    #[test]
    fn faer_batched_gemm_bit_identical_across_thread_counts() {
        let _guard = lock();
        set_faer_gemm_for_test(true);
        let (batches, m, k, n) = (2usize, 300usize, 193usize, 89usize);
        let a = fill(batches * m, k, 5);
        let b_nn = fill(batches * k, n, 6);
        let b_nt = fill(batches * n, k, 7);
        let g = fill(batches * m, n, 8);

        let run = || -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut out_nn = vec![0.0f32; batches * m * n];
            assert!(batched_nn(&mut out_nn, &a, &b_nn, batches, m, k, n));
            let mut out_nt = vec![0.0f32; batches * m * n];
            assert!(batched_nt(&mut out_nt, &a, &b_nt, batches, m, n, k));
            let mut out_wg = vec![0.0f32; batches * k * n];
            assert!(batched_wgrad(&mut out_wg, &a, &g, batches, m, k, n));
            (out_nn, out_nt, out_wg)
        };

        let baseline = run();
        for &threads in &[1usize, 2, 3, 5, 8, 16] {
            set_forced_parallel_threads(threads);
            let candidate = run();
            assert_eq!(
                candidate.0, baseline.0,
                "faer nn differs at forced threads={threads}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "faer nt differs at threads={threads}"
            );
            assert_eq!(
                candidate.2, baseline.2,
                "faer wgrad differs at threads={threads}"
            );
        }
        set_forced_parallel_threads(0);
        let restored = run();
        assert_eq!(restored.0, baseline.0, "hook restore must return to auto");
        assert_eq!(restored.1, baseline.1);
        assert_eq!(restored.2, baseline.2);
        set_faer_gemm_for_test(false);
    }
}

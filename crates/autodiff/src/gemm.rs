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

/// k-block width of the `nn` kernel: one `B` block stays L2-resident while
/// every row tile sweeps it, and the output tiles are read-modify-written
/// once per block.
const KB: usize = 512;

/// Register-tile width: 8 f32 lanes per ymm register.
const TILE: usize = 8;

/// Threads available for output-partitioned parallelism (1 if unknown).
fn parallel_threads() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

/// Splits `buf` into contiguous chunks and runs `f(start, chunk)` on each,
/// spawning threads only when the buffer is large enough to amortize the
/// spawn. Chunks form a fixed partition of the buffer.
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

/// Rows per parallel task for a kernel whose per-row cost is `row_macs`
/// multiply-accumulates: targets roughly 256k MACs per task.
fn min_rows_for(row_macs: usize) -> usize {
    ((262_144 / row_macs.max(1)) + 1).clamp(1, 256)
}

#[cfg(target_arch = "x86_64")]
mod fma {
    use super::{KB, TILE};
    use std::arch::x86_64::*;

    /// `c[i, j] = sum_l a[i, l] * b[l, j]` for `rows` batch-local rows,
    /// written into `c` starting at row `c_row_base`. k-blocking keeps one
    /// `B` block L2-resident; accumulators live in registers per k-block.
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
            let mut kb = 0;
            while kb < k {
                let k_end = KB.min(k - kb);
                for it in (0..rows).step_by(TILE) {
                    let t_rows = TILE.min(rows - it);
                    let mut jt = 0;
                    while jt < n {
                        if it + TILE <= rows && jt + TILE <= n {
                            let mut acc = [_mm256_setzero_ps(); TILE];
                            for l in kb..kb + k_end {
                                let bv = _mm256_loadu_ps(b_ptr.add(l * n + jt));
                                for r in 0..TILE {
                                    let av = _mm256_set1_ps(*a_ptr.add((it + r) * k + l));
                                    acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
                                }
                            }
                            for r in 0..TILE {
                                let slot = c_ptr.add((c_row_base + it + r) * n + jt);
                                if kb == 0 {
                                    _mm256_storeu_ps(slot, acc[r]);
                                } else {
                                    let prev = _mm256_loadu_ps(slot);
                                    _mm256_storeu_ps(slot, _mm256_add_ps(prev, acc[r]));
                                }
                            }
                        } else {
                            scalar_tile(
                                c,
                                c_row_base,
                                a,
                                b,
                                it,
                                jt,
                                t_rows,
                                n.min(jt + TILE) - jt,
                                kb,
                                k_end,
                                k,
                                n,
                                kb == 0,
                            );
                        }
                        jt += TILE;
                    }
                }
                kb += k_end;
            }
        }
    }

    /// `c[i, j] = sum_l a[i, l] * b[j, l]` for `rows` batch-local rows
    /// (`b` is `[n, k]` row-major). Both operands are contiguous along `k`,
    /// so the reduction vectorizes over `k` with 8-lane accumulators per
    /// row and a fixed horizontal-sum tree; one `b` row stays L1-hot across
    /// the 8-row tile.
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
            let mut it = 0;
            while it < rows {
                let t_rows = TILE.min(rows - it);
                if t_rows == TILE {
                    for j in 0..n {
                        let bp = b_ptr.add(j * k);
                        let mut acc = [_mm256_setzero_ps(); TILE];
                        let mut l = 0;
                        while l + TILE <= k {
                            let bv = _mm256_loadu_ps(bp.add(l));
                            for r in 0..TILE {
                                let av = _mm256_loadu_ps(a_ptr.add((it + r) * k + l));
                                acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
                            }
                            l += TILE;
                        }
                        for r in 0..TILE {
                            let mut sum = hsum_ps(acc[r]);
                            for t in l..k {
                                sum += a[(it + r) * k + t] * b[j * k + t];
                            }
                            *c_ptr.add((c_row_base + it + r) * n + j) = sum;
                        }
                    }
                } else {
                    for r in 0..t_rows {
                        for j in 0..n {
                            let mut sum = 0.0f32;
                            for l in 0..k {
                                sum += a[(it + r) * k + l] * b[j * k + l];
                            }
                            *c_ptr.add((c_row_base + it + r) * n + j) = sum;
                        }
                    }
                }
                it += TILE;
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
    /// Register tiles accumulate across the whole `i` sweep; `a` and `g`
    /// column tiles stay L2-hot.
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
        // Safety: guaranteed by the caller contract (see module docs).
        unsafe {
            let a_ptr = a.as_ptr();
            let g_ptr = g.as_ptr();
            let c_ptr = c.as_mut_ptr();
            let mut lt = l0;
            while lt < l1 {
                let mut jt = 0;
                while jt < n {
                    if lt + TILE <= l1 && jt + TILE <= n {
                        let mut acc = [_mm256_setzero_ps(); TILE];
                        for i in 0..m {
                            let gv = _mm256_loadu_ps(g_ptr.add(i * n + jt));
                            for r in 0..TILE {
                                let av = _mm256_set1_ps(*a_ptr.add(i * k + lt + r));
                                acc[r] = _mm256_fmadd_ps(av, gv, acc[r]);
                            }
                        }
                        for r in 0..TILE {
                            _mm256_storeu_ps(
                                c_ptr.add((c_row_base + lt + r - l0) * n + jt),
                                acc[r],
                            );
                        }
                    } else {
                        let t_l = TILE.min(l1 - lt);
                        let t_j = TILE.min(n - jt);
                        for r in 0..t_l {
                            for j in 0..t_j {
                                let mut sum = 0.0f32;
                                for i in 0..m {
                                    sum += a[i * k + lt + r] * g[i * n + jt + j];
                                }
                                c[(c_row_base + lt + r - l0) * n + jt + j] = sum;
                            }
                        }
                    }
                    jt += TILE;
                }
                lt += TILE;
            }
        }
    }

    /// Scalar fallback for edge tiles of `nn_rows`.
    #[allow(clippy::too_many_arguments)]
    fn scalar_tile(
        c: &mut [f32],
        c_row_base: usize,
        a: &[f32],
        b: &[f32],
        it: usize,
        jt: usize,
        t_rows: usize,
        t_cols: usize,
        kb: usize,
        k_end: usize,
        k: usize,
        n: usize,
        store: bool,
    ) {
        for r in 0..t_rows {
            for j in 0..t_cols {
                let slot = (c_row_base + it + r) * n + jt + j;
                let mut sum = if store { 0.0 } else { c[slot] };
                for l in kb..kb + k_end {
                    sum += a[(it + r) * k + l] * b[l * n + jt + j];
                }
                c[slot] = sum;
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
    if !fma_enabled() {
        return false;
    }
    let rows = batches * m;
    if rows == 0 || n == 0 || k == 0 || batches == 0 || m == 0 {
        out.fill(0.0);
        return true;
    }
    let min_rows = min_rows_for(k * n);
    for_each_chunk_mut(out, min_rows * n, |start, chunk| {
        let first_row = start / n;
        let end = first_row + chunk.len() / n;
        let mut r = first_row;
        while r < end {
            let o = r / m;
            let seg_end = ((o + 1) * m).min(end);
            let i0 = r - o * m;
            // Safety: `fma_enabled()` probed `avx2` and `fma`.
            unsafe {
                fma::nn_rows(
                    chunk,
                    r - first_row,
                    &a[(o * m + i0) * k..],
                    &b[o * k * n..],
                    seg_end - r,
                    k,
                    n,
                );
            }
            r = seg_end;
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
    if !fma_enabled() {
        return false;
    }
    let rows = batches * m;
    if rows == 0 || n == 0 || k == 0 || batches == 0 || m == 0 {
        out.fill(0.0);
        return true;
    }
    let min_rows = min_rows_for(k * n);
    for_each_chunk_mut(out, min_rows * n, |start, chunk| {
        let first_row = start / n;
        let end = first_row + chunk.len() / n;
        let mut r = first_row;
        while r < end {
            let o = r / m;
            let seg_end = ((o + 1) * m).min(end);
            let i0 = r - o * m;
            // Safety: `fma_enabled()` probed `avx2` and `fma`.
            unsafe {
                fma::nt_rows(
                    chunk,
                    r - first_row,
                    &a[(o * m + i0) * k..],
                    &b[o * n * k..],
                    seg_end - r,
                    n,
                    k,
                );
            }
            r = seg_end;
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
    if !fma_enabled() {
        return false;
    }
    let rows = batches * k;
    if rows == 0 || n == 0 || m == 0 || batches == 0 || k == 0 {
        out.fill(0.0);
        return true;
    }
    let min_rows = min_rows_for(m * n);
    for_each_chunk_mut(out, min_rows * n, |start, chunk| {
        let first_row = start / n;
        let end = first_row + chunk.len() / n;
        let mut r = first_row;
        while r < end {
            let o = r / k;
            let seg_end = ((o + 1) * k).min(end);
            let l0 = r - o * k;
            // Safety: `fma_enabled()` probed `avx2` and `fma`.
            unsafe {
                fma::wgrad_rows(
                    chunk,
                    r - first_row,
                    &a[o * m * k..],
                    &g[o * m * n..],
                    m,
                    k,
                    n,
                    l0,
                    seg_end - o * k,
                );
            }
            r = seg_end;
        }
    });
    true
}

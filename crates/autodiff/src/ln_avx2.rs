//! AVX2 LayerNorm kernels (TB5): forward in 2 passes and backward in 3
//! passes, replacing the scalar 3-pass forward and 4-pass backward in
//! `Graph::layer_norm` / `Op::LayerNorm` propagation.
//!
//! Determinism contract (D-0012): every output element is a pure function of
//! its own row plus fixed-order reductions. The row grid is a fixed
//! 16-row-block partition (a pure function of `n`), `dgain`/`dbias` are
//! accumulated into per-block f64 partials and reduced in fixed block order,
//! so results never depend on the thread count. f64 sums use fixed 4-lane
//! folds; versus the scalar reference the fold order and the one-pass
//! variance identity (`E[x^2] - mean^2`, clamped at 0) differ, which is f64
//! noise far below one f32 ULP and NOT a bit-identity claim - the parity
//! gates cover it.

use super::parallel_threads;
use std::arch::x86_64::*;

/// Fixed row-block width for the output partition (pure function of `n`).
const LN_ROW_BLOCK: usize = 16;

/// Fixed horizontal sum of one 4-lane f64 vector (deterministic pairing).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_pd(v: __m256d) -> f64 {
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd(v, 1);
    let s = _mm_add_pd(lo, hi);
    let s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    _mm_cvtsd_f64(s)
}

/// Per-row fused moment pass: `(sum, sum_of_squares)` in f64 with fixed
/// 4-lane folds; tail elements fold into lane 0 in index order.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn row_moments(row: &[f32]) -> (f64, f64) {
    // Safety: caller guarantees `avx2`.
    unsafe {
        let d = row.len();
        let mut acc = _mm256_setzero_pd();
        let mut acc_sq = _mm256_setzero_pd();
        let mut j = 0;
        while j + 4 <= d {
            let v = _mm256_cvtps_pd(_mm_loadu_ps(row.as_ptr().add(j)));
            acc = _mm256_add_pd(acc, v);
            acc_sq = _mm256_add_pd(acc_sq, _mm256_mul_pd(v, v));
            j += 4;
        }
        let mut sum = hsum_pd(acc);
        let mut sum_sq = hsum_pd(acc_sq);
        while j < d {
            let v = f64::from(row[j]);
            sum += v;
            sum_sq += v * v;
            j += 1;
        }
        (sum, sum_sq)
    }
}

/// `(mean, inverse_std)` for one row from the fused moments. The one-pass
/// variance is clamped at 0 so near-constant rows cannot reach `sqrt` with a
/// negative argument through fold noise.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn row_stats(row: &[f32], d: usize, eps: f32) -> (f64, f64) {
    // Safety: caller guarantees `avx2`.
    unsafe {
        let (sum, sum_sq) = row_moments(row);
        let mean = sum / d as f64;
        let variance = (sum_sq / d as f64 - mean * mean).max(0.0);
        let inverse_std = 1.0 / f64::sqrt(variance + f64::from(eps));
        (mean, inverse_std)
    }
}

/// AVX2 forward over rows `[row_start, row_end)`: 2 passes per row (fused
/// moments + vectorized normalize). The normalize pass keeps the scalar
/// per-element operation order (`(x - mean) * invstd * gain + bias`) with no
/// FMA, so element arithmetic matches the scalar reference; only the moment
/// sums carry fold noise.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn forward_rows(
    x: &[f32],
    gain: &[f32],
    bias: &[f32],
    d: usize,
    eps: f32,
    row_start: usize,
    row_end: usize,
    out: &mut [f32],
) {
    // Safety: caller guarantees `avx2`.
    unsafe {
        for i in row_start..row_end {
            let row = &x[i * d..(i + 1) * d];
            let (mean, inverse_std) = row_stats(row, d, eps);
            let mean_v = _mm256_set1_pd(mean);
            let inv_v = _mm256_set1_pd(inverse_std);
            let local = i - row_start;
            let out_row = &mut out[local * d..(local + 1) * d];
            let mut j = 0;
            while j + 4 <= d {
                let xv = _mm256_cvtps_pd(_mm_loadu_ps(row.as_ptr().add(j)));
                let gainv = _mm256_cvtps_pd(_mm_loadu_ps(gain.as_ptr().add(j)));
                let biasv = _mm256_cvtps_pd(_mm_loadu_ps(bias.as_ptr().add(j)));
                let normalized = _mm256_mul_pd(_mm256_sub_pd(xv, mean_v), inv_v);
                let y = _mm256_add_pd(_mm256_mul_pd(normalized, gainv), biasv);
                _mm_storeu_ps(out_row.as_mut_ptr().add(j), _mm256_cvtpd_ps(y));
                j += 4;
            }
            while j < d {
                let normalized = (f64::from(row[j]) - mean) * inverse_std;
                out_row[j] = (normalized * f64::from(gain[j]) + f64::from(bias[j])) as f32;
                j += 1;
            }
        }
    }
}

/// AVX2 backward over rows `[row_start, row_end)`: 3 passes per row (fused
/// moments, fused gradient stats, vectorized apply). `dgain_parts` /
/// `dbias_parts` are the caller-owned per-block f64 partials; block `b` of a
/// task covers rows `[b * LN_ROW_BLOCK, ...)`. The apply pass keeps the
/// scalar per-element operation order
/// (`dxhat * invstd + 2 * dvar * centered / d + dmu / d`) with no FMA.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn backward_rows(
    x: &[f32],
    gy: &[f32],
    gain: &[f32],
    d: usize,
    eps: f32,
    row_start: usize,
    row_end: usize,
    gx: &mut [f32],
    dgain_parts: &mut [f64],
    dbias_parts: &mut [f64],
) {
    // Safety: caller guarantees `avx2`.
    unsafe {
        for i in row_start..row_end {
            let row = &x[i * d..(i + 1) * d];
            let gy_row = &gy[i * d..(i + 1) * d];
            let (mean, inverse_std) = row_stats(row, d, eps);
            let mean_v = _mm256_set1_pd(mean);
            let mut dvar = _mm256_setzero_pd();
            let mut sum_dxhat = _mm256_setzero_pd();
            let mut sum_centered = _mm256_setzero_pd();
            let mut j = 0;
            while j + 4 <= d {
                let gyv = _mm256_cvtps_pd(_mm_loadu_ps(gy_row.as_ptr().add(j)));
                let gainv = _mm256_cvtps_pd(_mm_loadu_ps(gain.as_ptr().add(j)));
                let xv = _mm256_cvtps_pd(_mm_loadu_ps(row.as_ptr().add(j)));
                let dxhat = _mm256_mul_pd(gyv, gainv);
                let centered = _mm256_sub_pd(xv, mean_v);
                let scale = _mm256_set1_pd(-0.5 * inverse_std * inverse_std * inverse_std);
                dvar = _mm256_add_pd(dvar, _mm256_mul_pd(_mm256_mul_pd(dxhat, centered), scale));
                sum_dxhat = _mm256_add_pd(sum_dxhat, dxhat);
                sum_centered = _mm256_add_pd(sum_centered, centered);
                j += 4;
            }
            let mut dvar_s = hsum_pd(dvar);
            let mut sum_dxhat_s = hsum_pd(sum_dxhat);
            let mut sum_centered_s = hsum_pd(sum_centered);
            while j < d {
                let dxhat = f64::from(gy_row[j]) * f64::from(gain[j]);
                let centered = f64::from(row[j]) - mean;
                dvar_s += dxhat * centered * -0.5 * inverse_std * inverse_std * inverse_std;
                sum_dxhat_s += dxhat;
                sum_centered_s += centered;
                j += 1;
            }
            let dmu = -sum_dxhat_s * inverse_std - 2.0 / d as f64 * dvar_s * sum_centered_s;
            let inv_v = _mm256_set1_pd(inverse_std);
            let dvar_v = _mm256_set1_pd(2.0 * dvar_s);
            let d_v = _mm256_set1_pd(d as f64);
            let dmu_over_d = _mm256_set1_pd(dmu / d as f64);
            let local = i - row_start;
            let gx_row = &mut gx[local * d..(local + 1) * d];
            let block = local / LN_ROW_BLOCK;
            let dgain_row = &mut dgain_parts[block * d..(block + 1) * d];
            let dbias_row = &mut dbias_parts[block * d..(block + 1) * d];
            j = 0;
            while j + 4 <= d {
                let gyv = _mm256_cvtps_pd(_mm_loadu_ps(gy_row.as_ptr().add(j)));
                let gainv = _mm256_cvtps_pd(_mm_loadu_ps(gain.as_ptr().add(j)));
                let xv = _mm256_cvtps_pd(_mm_loadu_ps(row.as_ptr().add(j)));
                let dxhat = _mm256_mul_pd(gyv, gainv);
                let centered = _mm256_sub_pd(xv, mean_v);
                let t1 = _mm256_mul_pd(dxhat, inv_v);
                let term2 = _mm256_div_pd(_mm256_mul_pd(dvar_v, centered), d_v);
                let value = _mm256_add_pd(_mm256_add_pd(t1, term2), dmu_over_d);
                _mm_storeu_ps(gx_row.as_mut_ptr().add(j), _mm256_cvtpd_ps(value));
                let dgain_add = _mm256_mul_pd(_mm256_mul_pd(gyv, centered), inv_v);
                let dgain_cur = _mm256_loadu_pd(dgain_row.as_ptr().add(j));
                _mm256_storeu_pd(
                    dgain_row.as_mut_ptr().add(j),
                    _mm256_add_pd(dgain_cur, dgain_add),
                );
                let dbias_cur = _mm256_loadu_pd(dbias_row.as_ptr().add(j));
                _mm256_storeu_pd(dbias_row.as_mut_ptr().add(j), _mm256_add_pd(dbias_cur, gyv));
                j += 4;
            }
            while j < d {
                let dxhat = f64::from(gy_row[j]) * f64::from(gain[j]);
                let centered = f64::from(row[j]) - mean;
                gx_row[j] = (dxhat * inverse_std
                    + 2.0 * dvar_s * centered / d as f64
                    + dmu / d as f64) as f32;
                dgain_row[j] += f64::from(gy_row[j]) * centered * inverse_std;
                dbias_row[j] += f64::from(gy_row[j]);
                j += 1;
            }
        }
    }
}

/// Task ranges over the fixed block grid: per-thread contiguous block
/// ranges whose union is always the full disjoint grid (each range is a pure
/// function of `(blocks, threads)`).
fn task_ranges(n: usize) -> Vec<(usize, usize)> {
    let blocks = n.div_ceil(LN_ROW_BLOCK);
    let threads = parallel_threads().min(blocks);
    let per_task = blocks.div_ceil(threads);
    let mut ranges = Vec::with_capacity(threads);
    for task in 0..threads {
        let block_start = task * per_task;
        let block_end = ((task + 1) * per_task).min(blocks);
        if block_start >= block_end {
            break;
        }
        let row_start = block_start * LN_ROW_BLOCK;
        let row_end = (block_end * LN_ROW_BLOCK).min(n);
        ranges.push((row_start, row_end));
    }
    ranges
}

/// Splits `buf` into consecutive disjoint slices with the given lengths
/// (safe `split_at_mut` chaining; the lengths must tile the buffer).
fn split_lens<'a, T>(buf: &'a mut [T], lens: &[usize]) -> Vec<&'a mut [T]> {
    let mut rest = buf;
    let mut slices = Vec::with_capacity(lens.len());
    for &len in lens {
        let (head, tail) = rest.split_at_mut(len);
        rest = tail;
        slices.push(head);
    }
    slices
}

/// Dispatch wrapper used by `Graph::layer_norm`; safe because the graph
/// dispatch only calls here after `simd_enabled()` probed `avx2` for the
/// process.
pub(super) fn layer_norm_forward(
    x: &[f32],
    gain: &[f32],
    bias: &[f32],
    n: usize,
    d: usize,
    eps: f32,
    out: &mut [f32],
) {
    let ranges = task_ranges(n);
    let lens: Vec<usize> = ranges.iter().map(|&(r0, r1)| (r1 - r0) * d).collect();
    let out_slices = split_lens(out, &lens);
    std::thread::scope(|scope| {
        for ((row_start, row_end), out_slice) in ranges.iter().zip(out_slices) {
            // Safety: the graph dispatch probed `avx2` via `simd_enabled`.
            scope.spawn(move || unsafe {
                forward_rows(x, gain, bias, d, eps, *row_start, *row_end, out_slice);
            });
        }
    });
}

/// Dispatch wrapper used by the `Op::LayerNorm` backward propagation; safe
/// because the graph dispatch only calls here after `simd_enabled()` probed
/// `avx2` for the process. Returns `(dgain, dbias)` reduced in fixed block
/// order.
pub(super) fn layer_norm_backward(
    x: &[f32],
    gy: &[f32],
    gain: &[f32],
    n: usize,
    d: usize,
    eps: f32,
    gx: &mut [f32],
) -> (Vec<f32>, Vec<f32>) {
    let blocks = n.div_ceil(LN_ROW_BLOCK);
    let mut dgain_parts = vec![0.0f64; blocks * d];
    let mut dbias_parts = vec![0.0f64; blocks * d];
    let ranges = task_ranges(n);
    let lens: Vec<usize> = ranges.iter().map(|&(r0, r1)| (r1 - r0) * d).collect();
    let part_lens: Vec<usize> = ranges
        .iter()
        .map(|&(r0, r1)| r1.div_ceil(LN_ROW_BLOCK) * d - r0 / LN_ROW_BLOCK * d)
        .collect();
    let gx_slices = split_lens(gx, &lens);
    let dgain_slices = split_lens(&mut dgain_parts, &part_lens);
    let dbias_slices = split_lens(&mut dbias_parts, &part_lens);
    std::thread::scope(|scope| {
        for (((row_start, row_end), gx_slice), (dgain_slice, dbias_slice)) in ranges
            .iter()
            .zip(gx_slices)
            .zip(dgain_slices.into_iter().zip(dbias_slices))
        {
            // Safety: the graph dispatch probed `avx2` via `simd_enabled`.
            scope.spawn(move || unsafe {
                backward_rows(
                    x,
                    gy,
                    gain,
                    d,
                    eps,
                    *row_start,
                    *row_end,
                    gx_slice,
                    dgain_slice,
                    dbias_slice,
                );
            });
        }
    });
    let mut dgain = vec![0.0f32; d];
    let mut dbias = vec![0.0f32; d];
    for block in 0..blocks {
        for j in 0..d {
            dgain[j] += dgain_parts[block * d + j] as f32;
            dbias[j] += dbias_parts[block * d + j] as f32;
        }
    }
    (dgain, dbias)
}

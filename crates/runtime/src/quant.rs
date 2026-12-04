//! Weight-only int8 quantization for the Phase 7 decode path (D-0019).
//!
//! Every quantized matrix is symmetric per output row: row `j` of the fp32
//! weight matrix maps to `round(w / s_j)` in i8 with a single f32 scale
//! `s_j = max|w| / 127`. Activations stay fp32; the matvec accumulates f32
//! products of the i8 values and applies the row scale at the end. Greedy
//! decode is memory-bandwidth bound (the tied 32,768-row projection alone
//! streams ~33.5 MB per token in fp32), so streaming 1-byte weights instead
//! of 4-byte floats is the dominant win, while f32 accumulation keeps the
//! numerics inside the recorded held-out loss threshold. Accumulation order
//! is fixed, so results are bit-identical across runs and thread counts.
//!
//! The inner row product uses a widening SIMD backend when the CPU supports
//! it: i8 weights are widened to i32/f32 in vector registers so one pass
//! streams 4-8x fewer weight bytes than the fp32 dot. The backend is probed
//! once at first use and fixed for the process, so a single run never mixes
//! accumulation orders. Across machines the AVX2+FMA path may differ from
//! the scalar fallback in the last ulp (fused vs separate add), which is why
//! quality gates compare against a tolerance, not bit equality.

use crate::error::RuntimeError;

/// The widening backend picked once per process from CPU support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimdBackend {
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    Scalar,
}

#[cfg(target_arch = "x86_64")]
static BACKEND: std::sync::OnceLock<SimdBackend> = std::sync::OnceLock::new();

#[cfg(target_arch = "x86_64")]
fn detect_backend() -> SimdBackend {
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        SimdBackend::Avx2Fma
    } else if std::arch::is_x86_feature_detected!("sse4.1") {
        SimdBackend::Sse41
    } else {
        SimdBackend::Scalar
    }
}

#[cfg(target_arch = "x86_64")]
fn backend() -> SimdBackend {
    *BACKEND.get_or_init(detect_backend)
}

#[cfg(not(target_arch = "x86_64"))]
fn backend() -> SimdBackend {
    SimdBackend::Scalar
}

/// A weight matrix quantized to symmetric per-output-row int8.
#[derive(Debug, Clone)]
pub struct QuantizedMatrix {
    rows: usize,
    cols: usize,
    data: Vec<i8>,
    scales: Vec<f32>,
}

impl QuantizedMatrix {
    /// Quantizes a row-major fp32 matrix with `rows * cols` elements.
    ///
    /// # Errors
    /// Fails when the element count mismatches or any value is non-finite.
    pub fn from_fp32(values: &[f32], rows: usize, cols: usize) -> Result<Self, RuntimeError> {
        if values.len() != rows * cols {
            return Err(RuntimeError::TensorSize {
                name: "quantized matrix".to_string(),
                got: values.len() as u64,
                expected: (rows * cols) as u64,
            });
        }
        let mut data = vec![0i8; values.len()];
        let mut scales = vec![0.0f32; rows];
        for (row_index, (row_values, row_data)) in values
            .chunks_exact(cols)
            .zip(data.chunks_exact_mut(cols))
            .enumerate()
        {
            let mut max_abs = 0.0f32;
            for &value in row_values {
                if !value.is_finite() {
                    return Err(RuntimeError::NonFiniteTensor {
                        name: "quantized matrix".to_string(),
                    });
                }
                max_abs = max_abs.max(value.abs());
            }
            let scale = max_abs / 127.0;
            scales[row_index] = scale;
            if scale == 0.0 {
                continue;
            }
            let inverse = 1.0 / scale;
            for (slot, &value) in row_data.iter_mut().zip(row_values) {
                *slot = (value * inverse).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(Self {
            rows,
            cols,
            data,
            scales,
        })
    }

    /// Number of output rows.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of input columns.
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The fp32 scale of one output row.
    pub fn row_scale(&self, row: usize) -> f32 {
        self.scales[row]
    }

    /// Writes the dequantized fp32 values of one row into `out`.
    ///
    /// # Panics
    /// Panics when `out` does not match the row width (programmer error;
    /// callers own the buffer geometry).
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        let start = row * self.cols;
        let scale = self.scales[row];
        for (slot, &value) in out.iter_mut().zip(&self.data[start..start + self.cols]) {
            *slot = scale * f32::from(value);
        }
    }

    /// Computes `weight @ x` into `out` (one f32 output per row).
    ///
    /// Dispatches once per call to the widest SIMD backend the CPU supports
    /// (AVX2+FMA, then SSE4.1, then scalar); the chosen backend is fixed for
    /// the process so accumulation order never changes mid-run.
    ///
    /// # Panics
    /// Panics when `x` or `out` do not match the matrix geometry (programmer
    /// error; callers own the buffer geometry).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        for (row_index, (row, out_slot)) in self
            .data
            .chunks_exact(self.cols)
            .zip(out.iter_mut())
            .enumerate()
        {
            let accumulator = match backend() {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2Fma => row_product_avx2_fma(row, x),
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Sse41 => row_product_sse41(row, x),
                SimdBackend::Scalar => row_product_scalar(row, x),
            };
            *out_slot = accumulator * self.scales[row_index];
        }
    }
}

fn row_product_scalar(row: &[i8], x: &[f32]) -> f32 {
    let mut accumulator = 0.0f32;
    for (&weight, &activation) in row.iter().zip(x) {
        accumulator += f32::from(weight) * activation;
    }
    accumulator
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// 8-lane widening dot with fused multiply-add.
    ///
    /// # Safety
    /// Callers must ensure the CPU supports `avx2` and `fma` (the runtime
    /// probe in [`detect_backend`] guarantees this on the chosen path) and
    /// that `row` and `x` are valid for reads of their own lengths; only
    /// in-bounds elements are dereferenced through unaligned loads.
    #[target_feature(enable = "avx2,fma")]
    // The iterators' remainders feed the scalar tail below, so `as_chunks`
    // is not a drop-in replacement here (clippy::chunks_exact_to_as_chunks).
    #[allow(clippy::chunks_exact_to_as_chunks)]
    pub(super) unsafe fn row_product_avx2_fma(row: &[i8], x: &[f32]) -> f32 {
        let mut accumulator = _mm256_setzero_ps();
        let mut weights = row.chunks_exact(8);
        let mut activations = x.chunks_exact(8);
        for (weight, activation) in weights.by_ref().zip(activations.by_ref()) {
            // Safety: the 8-byte weight chunk and 32-byte activation chunk
            // are in bounds; the loads are unaligned by design.
            let wide = unsafe {
                let bytes = _mm_loadl_epi64(weight.as_ptr().cast::<__m128i>());
                let integers = _mm256_cvtepi8_epi32(bytes);
                let values = _mm256_cvtepi32_ps(integers);
                _mm256_fmadd_ps(values, _mm256_loadu_ps(activation.as_ptr()), accumulator)
            };
            accumulator = wide;
        }
        let mut lanes = [0.0f32; 8];
        // Safety: `lanes` is a valid 32-byte stack buffer for the store.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), accumulator) };
        let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        sum += (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
        for (&weight, &activation) in weights.remainder().iter().zip(activations.remainder()) {
            sum += f32::from(weight) * activation;
        }
        sum
    }

    /// 4-lane widening dot for CPUs without AVX2 (SSE4.1 widen + SSE2 f32).
    ///
    /// # Safety
    /// Callers must ensure the CPU supports `sse4.1` (guaranteed by the
    /// runtime probe) and that `row` and `x` are valid for reads of their
    /// own lengths; only in-bounds elements are dereferenced.
    #[target_feature(enable = "sse4.1")]
    // Same remainder-driven tail as the AVX2 kernel (see above).
    #[allow(clippy::chunks_exact_to_as_chunks)]
    pub(super) unsafe fn row_product_sse41(row: &[i8], x: &[f32]) -> f32 {
        let mut accumulator = _mm_setzero_ps();
        let mut weights = row.chunks_exact(4);
        let mut activations = x.chunks_exact(4);
        for (weight, activation) in weights.by_ref().zip(activations.by_ref()) {
            let mut bytes = [0u8; 4];
            for (slot, &value) in bytes.iter_mut().zip(weight) {
                *slot = value as u8;
            }
            let packed = _mm_cvtsi32_si128(i32::from_le_bytes(bytes));
            let integers = _mm_cvtepi8_epi32(packed);
            let values = _mm_cvtepi32_ps(integers);
            // Safety: the 16-byte activation chunk is in bounds; the load
            // is unaligned by design.
            accumulator = unsafe {
                _mm_add_ps(
                    accumulator,
                    _mm_mul_ps(values, _mm_loadu_ps(activation.as_ptr())),
                )
            };
        }
        let mut lanes = [0.0f32; 4];
        // Safety: `lanes` is a valid 16-byte stack buffer for the store.
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), accumulator) };
        let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        for (&weight, &activation) in weights.remainder().iter().zip(activations.remainder()) {
            sum += f32::from(weight) * activation;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
fn row_product_avx2_fma(row: &[i8], x: &[f32]) -> f32 {
    // Safety: the runtime probe confirmed avx2+fma before this path was
    // selected, and the slices are valid for reads of their own lengths.
    unsafe { x86::row_product_avx2_fma(row, x) }
}

#[cfg(target_arch = "x86_64")]
fn row_product_sse41(row: &[i8], x: &[f32]) -> f32 {
    // Safety: the runtime probe confirmed sse4.1 before this path was
    // selected, and the slices are valid for reads of their own lengths.
    unsafe { x86::row_product_sse41(row, x) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: usize = 16;
    const COLS: usize = 48;

    fn synthetic_values() -> Vec<f32> {
        let mut values = Vec::with_capacity(ROWS * COLS);
        let mut state = 0u64;
        for _ in 0..ROWS * COLS {
            state = state
                .wrapping_mul(0x2545F4914F6CDD1D)
                .wrapping_add(0x9E3779B97F4A7C15);
            let mantissa = ((state >> 11) & ((1 << 52) - 1)) as f64;
            values.push((mantissa / (1u64 << 52) as f64 - 0.5) as f32 * 0.04);
        }
        values
    }

    #[test]
    fn dequantization_error_is_bounded_by_half_scale() {
        let values = synthetic_values();
        let quantized = QuantizedMatrix::from_fp32(&values, ROWS, COLS)
            .unwrap_or_else(|error| panic!("{error}"));
        let mut row_out = vec![0.0f32; COLS];
        for row in 0..ROWS {
            quantized.dequantize_row(row, &mut row_out);
            let scale = quantized.row_scale(row);
            let start = row * COLS;
            for (recovered, &original) in row_out.iter().zip(&values[start..start + COLS]) {
                assert!(
                    (recovered - original).abs() <= scale / 2.0 + 1e-12,
                    "dequantized {recovered} vs original {original} exceeds half scale {}",
                    scale / 2.0
                );
            }
        }
    }

    #[test]
    fn int8_matvec_tracks_fp32_within_relative_tolerance() {
        let values = synthetic_values();
        let x: Vec<f32> = (0..COLS)
            .map(|index| ((index * 13) % 7) as f32 - 3.0)
            .collect();
        let quantized = QuantizedMatrix::from_fp32(&values, ROWS, COLS)
            .unwrap_or_else(|error| panic!("{error}"));
        let mut int8_out = vec![0.0f32; ROWS];
        quantized.matvec(&x, &mut int8_out);

        for (row_index, (row_values, out_slot)) in values
            .as_chunks::<COLS>()
            .0
            .iter()
            .zip(int8_out.iter_mut())
            .enumerate()
        {
            let expected: f32 = row_values.iter().zip(&x).map(|(&w, &xi)| w * xi).sum();
            let tolerance = quantized.row_scale(row_index) * (COLS as f32).sqrt() * 3.0 + 1e-9;
            assert!(
                (*out_slot - expected).abs() <= tolerance,
                "row {row_index}: int8 {} vs fp32 {expected} exceeds tolerance {tolerance}",
                *out_slot
            );
        }
    }

    #[test]
    fn matvec_is_deterministic_across_calls() {
        let values = synthetic_values();
        let x: Vec<f32> = (0..COLS)
            .map(|index| ((index * 7) % 5) as f32 - 2.0)
            .collect();
        let quantized = QuantizedMatrix::from_fp32(&values, ROWS, COLS)
            .unwrap_or_else(|error| panic!("{error}"));
        let mut first = vec![0.0f32; ROWS];
        let mut second = vec![0.0f32; ROWS];
        quantized.matvec(&x, &mut first);
        quantized.matvec(&x, &mut second);
        assert_eq!(first, second);
    }

    #[test]
    fn zero_row_quantizes_to_zero_scale_and_zero_output() {
        let mut values = synthetic_values();
        for value in &mut values[..COLS] {
            *value = 0.0;
        }
        let quantized = QuantizedMatrix::from_fp32(&values, ROWS, COLS)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(quantized.row_scale(0), 0.0);
        let x = vec![1.0f32; COLS];
        let mut out = vec![1.0f32; ROWS];
        quantized.matvec(&x, &mut out);
        assert_eq!(out[0], 0.0);
    }

    #[test]
    fn dispatched_matvec_matches_scalar_reference() {
        let values = synthetic_values();
        let x: Vec<f32> = (0..COLS)
            .map(|index| ((index * 11) % 9) as f32 - 4.0)
            .collect();
        let quantized = QuantizedMatrix::from_fp32(&values, ROWS, COLS)
            .unwrap_or_else(|error| panic!("{error}"));
        let mut dispatched = vec![0.0f32; ROWS];
        quantized.matvec(&x, &mut dispatched);
        for (row_index, (row, out_slot)) in quantized
            .data
            .as_chunks::<COLS>()
            .0
            .iter()
            .zip(dispatched.iter_mut())
            .enumerate()
        {
            let mut expected = 0.0f32;
            for (&weight, &activation) in row.iter().zip(&x) {
                expected += f32::from(weight) * activation;
            }
            expected *= quantized.scales[row_index];
            let tolerance = quantized.scales[row_index] * (COLS as f32).sqrt() * 3.0 + 1e-9;
            assert!(
                (*out_slot - expected).abs() <= tolerance,
                "row {row_index}: dispatched {} vs scalar {expected} exceeds {tolerance}",
                *out_slot
            );
        }
    }

    #[test]
    fn rejects_wrong_length_and_non_finite_values() {
        let values = synthetic_values();
        assert!(QuantizedMatrix::from_fp32(&values[..values.len() - 1], ROWS, COLS).is_err());
        let mut non_finite = values;
        non_finite[0] = f32::NAN;
        assert!(QuantizedMatrix::from_fp32(&non_finite, ROWS, COLS).is_err());
    }
}

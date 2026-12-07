//! Optimizer updates for the Rust training path (D-0022).
//!
//! Two options, both fully deterministic (no RNG):
//!
//! - `AdamW` (Option 1, default): decoupled weight decay, bias-corrected
//!   first and second moments.
//! - `SignTrust` (Option 2, BYVA's own design, K3): one EMA momentum buffer
//!   per parameter (half of AdamW's optimizer state), update
//!   `w -= lr * sign(m) * c_l` with per-layer trust ratio
//!   `c_l = rms(w) / rms(m)` clamped to a fixed band. The trust ratio plays
//!   the role of Adam's second moment, paid once per layer instead of once
//!   per parameter; because the sign and the ratio are both scale-free, no
//!   bias correction is needed.

use crate::parallel_threads;
use thiserror::Error;

/// Errors produced by optimizer construction and update steps.
#[derive(Debug, Error)]
pub enum OptimError {
    /// Parameter or gradient length does not match the optimizer state.
    #[error("optimizer state was created for {expected} parameters but {found} were provided")]
    LengthMismatch {
        /// Parameter count the state was created for.
        expected: usize,
        /// Number of parameters supplied.
        found: usize,
    },
    /// The layer index has no state.
    #[error("optimizer has state for {layers} layers but layer {layer} was requested")]
    UnknownLayer {
        /// Number of layers with state.
        layers: usize,
        /// Requested layer index.
        layer: usize,
    },
    /// A configuration value is outside its valid range.
    #[error("invalid optimizer configuration: {reason}")]
    InvalidConfig {
        /// What the validation rejected.
        reason: String,
    },
}

/// Configuration for `AdamW`.
#[derive(Debug, Clone)]
pub struct AdamWConfig {
    /// Learning rate.
    pub lr: f32,
    /// Exponential decay rate for the first moment.
    pub beta1: f32,
    /// Exponential decay rate for the second moment.
    pub beta2: f32,
    /// Epsilon added to the square-root of the second moment.
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
}

/// AdamW optimizer state (Option 1, default; D-0022).
pub struct AdamW {
    config: AdamWConfig,
    m: Vec<f32>,
    v: Vec<f32>,
    step: u64,
}

impl AdamW {
    /// Creates state for `param_count` parameters and validates the config.
    pub fn new(config: AdamWConfig, param_count: usize) -> Result<Self, OptimError> {
        validate_adamw(&config)?;
        Ok(Self {
            config,
            m: vec![0.0; param_count],
            v: vec![0.0; param_count],
            step: 0,
        })
    }

    /// Advances one update step over the flat parameter vector.
    pub fn step(&mut self, params: &mut [f32], grads: &[f32]) -> Result<(), OptimError> {
        if params.len() != self.m.len() || grads.len() != self.m.len() {
            return Err(OptimError::LengthMismatch {
                expected: self.m.len(),
                found: params.len(),
            });
        }
        self.step += 1;
        let t = self.step as f64;
        let bias1 = 1.0 - f64::from(self.config.beta1).powf(t);
        let bias2 = 1.0 - f64::from(self.config.beta2).powf(t);
        // Every element's update depends only on its own m/v/param/grad, so
        // partitioning the flat vectors across threads changes nothing about
        // the computed values (bit-identical to the serial loop). The update
        // is pure bandwidth + f64 sqrt/div work, so it scales with cores.
        let threads = parallel_threads();
        if threads > 1 && params.len() >= 262_144 {
            let chunk = params.len().div_ceil(threads);
            let p_chunks: Vec<&mut [f32]> = params.chunks_mut(chunk).collect();
            let g_chunks: Vec<&[f32]> = grads.chunks(chunk).collect();
            let m_chunks: Vec<&mut [f32]> = self.m.chunks_mut(chunk).collect();
            let v_chunks: Vec<&mut [f32]> = self.v.chunks_mut(chunk).collect();
            let config = self.config.clone();
            std::thread::scope(|scope| {
                for (((p, g), m), v) in p_chunks
                    .into_iter()
                    .zip(g_chunks)
                    .zip(m_chunks)
                    .zip(v_chunks)
                {
                    let config = config.clone();
                    scope.spawn(move || {
                        adamw_update_slice(p, g, m, v, &config, bias1, bias2);
                    });
                }
            });
        } else {
            adamw_update_slice(
                params,
                grads,
                &mut self.m,
                &mut self.v,
                &self.config,
                bias1,
                bias2,
            );
        }
        Ok(())
    }

    /// Number of update steps taken.
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// Overrides the learning rate (used by the trainer's LR schedule).
    pub fn set_learning_rate(&mut self, lr: f32) -> Result<(), OptimError> {
        if lr <= 0.0 {
            return Err(OptimError::InvalidConfig {
                reason: format!("lr must be positive, found {lr}"),
            });
        }
        self.config.lr = lr;
        Ok(())
    }

    /// Immutable snapshot of the optimizer state for checkpointing.
    pub fn state(&self) -> AdamWState {
        AdamWState {
            m: self.m.clone(),
            v: self.v.clone(),
            step: self.step,
        }
    }

    /// Restores a snapshot; lengths must match the current state.
    pub fn restore(&mut self, state: AdamWState) -> Result<(), OptimError> {
        if state.m.len() != self.m.len() || state.v.len() != self.v.len() {
            return Err(OptimError::LengthMismatch {
                expected: self.m.len(),
                found: state.m.len(),
            });
        }
        self.m = state.m;
        self.v = state.v;
        self.step = state.step;
        Ok(())
    }
}

/// Serializable snapshot of `AdamW` state (moments and step count).
#[derive(Debug, Clone, PartialEq)]
pub struct AdamWState {
    /// First-moment buffer.
    pub m: Vec<f32>,
    /// Second-moment buffer.
    pub v: Vec<f32>,
    /// Number of update steps taken.
    pub step: u64,
}

/// One AdamW elementwise update pass over a disjoint slice. Each element's
/// arithmetic is identical to the historical serial loop (same f32/f64 op
/// sequence, `decay` hoisted out of the loop - a loop-invariant f32 value),
/// so results are bit-identical regardless of slicing.
fn adamw_update_slice(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    config: &AdamWConfig,
    bias1: f64,
    bias2: f64,
) {
    let decay = 1.0 - config.lr * config.weight_decay;
    for index in 0..params.len() {
        m[index] = config.beta1 * m[index] + (1.0 - config.beta1) * grads[index];
        v[index] = config.beta2 * v[index] + (1.0 - config.beta2) * grads[index] * grads[index];
        let m_hat = f64::from(m[index]) / bias1;
        let v_hat = f64::from(v[index]) / bias2;
        params[index] = (f64::from(params[index]) * f64::from(decay)
            - f64::from(config.lr) * m_hat / (v_hat.sqrt() + f64::from(config.eps)))
            as f32;
    }
}

fn validate_adamw(config: &AdamWConfig) -> Result<(), OptimError> {
    if config.lr <= 0.0 {
        return Err(OptimError::InvalidConfig {
            reason: format!("lr must be positive, found {}", config.lr),
        });
    }
    if !((0.0..1.0).contains(&config.beta1) && (0.0..1.0).contains(&config.beta2)) {
        return Err(OptimError::InvalidConfig {
            reason: format!(
                "betas must be in [0, 1), found {} and {}",
                config.beta1, config.beta2
            ),
        });
    }
    if config.eps <= 0.0 {
        return Err(OptimError::InvalidConfig {
            reason: format!("eps must be positive, found {}", config.eps),
        });
    }
    if config.weight_decay < 0.0 {
        return Err(OptimError::InvalidConfig {
            reason: format!(
                "weight_decay must be non-negative, found {}",
                config.weight_decay
            ),
        });
    }
    Ok(())
}

/// Configuration for `SignTrust`. The clamp band is provisional; per D-0022
/// it is fixed in the decision's first revision after the first measured
/// comparison against AdamW.
#[derive(Debug, Clone)]
pub struct SignTrustConfig {
    /// Learning rate.
    pub lr: f32,
    /// Exponential decay rate for the momentum buffer.
    pub beta1: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Lower bound of the trust-ratio clamp band.
    pub clamp_min: f32,
    /// Upper bound of the trust-ratio clamp band.
    pub clamp_max: f32,
}

impl Default for SignTrustConfig {
    fn default() -> Self {
        Self {
            lr: 0.01,
            beta1: 0.9,
            weight_decay: 0.0,
            clamp_min: 0.25,
            clamp_max: 4.0,
        }
    }
}

/// SignTrust optimizer state (Option 2, BYVA's own design; D-0022).
/// One momentum buffer per layer; the trust ratio is computed per layer.
pub struct SignTrust {
    config: SignTrustConfig,
    momenta: Vec<Vec<f32>>,
    steps: u64,
}

impl SignTrust {
    /// Creates per-layer state from each layer's parameter count.
    pub fn new(config: SignTrustConfig, layer_param_counts: &[usize]) -> Result<Self, OptimError> {
        validate_signtrust(&config)?;
        Ok(Self {
            config,
            momenta: layer_param_counts
                .iter()
                .map(|&len| vec![0.0; len])
                .collect(),
            steps: 0,
        })
    }

    /// Advances one update step for a single layer's parameter tensor.
    pub fn step_layer(
        &mut self,
        layer: usize,
        params: &mut [f32],
        grads: &[f32],
    ) -> Result<(), OptimError> {
        let layers = self.momenta.len();
        let momentum = self
            .momenta
            .get_mut(layer)
            .ok_or(OptimError::UnknownLayer { layers, layer })?;
        if params.len() != momentum.len() || grads.len() != momentum.len() {
            return Err(OptimError::LengthMismatch {
                expected: momentum.len(),
                found: params.len(),
            });
        }
        self.steps += 1;
        for (slot, &g) in momentum.iter_mut().zip(grads) {
            *slot = self.config.beta1 * *slot + (1.0 - self.config.beta1) * g;
        }
        let rms_w = rms(params);
        let rms_m = rms(momentum);
        let trust = if rms_m == 0.0 {
            1.0
        } else {
            (rms_w / rms_m).clamp(self.config.clamp_min, self.config.clamp_max)
        };
        let decay = 1.0 - self.config.lr * self.config.weight_decay;
        for (param, &m) in params.iter_mut().zip(momentum.iter()) {
            let sign = if m > 0.0 {
                1.0
            } else if m < 0.0 {
                -1.0
            } else {
                0.0
            };
            *param = (f64::from(*param) * f64::from(decay)
                - f64::from(self.config.lr) * sign * f64::from(trust)) as f32;
        }
        Ok(())
    }

    /// Number of update steps taken across all layers.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Overrides the learning rate (used by the trainer's LR schedule).
    pub fn set_learning_rate(&mut self, lr: f32) -> Result<(), OptimError> {
        if lr <= 0.0 {
            return Err(OptimError::InvalidConfig {
                reason: format!("lr must be positive, found {lr}"),
            });
        }
        self.config.lr = lr;
        Ok(())
    }

    /// Immutable snapshot of the optimizer state for checkpointing.
    pub fn state(&self) -> SignTrustState {
        SignTrustState {
            momenta: self.momenta.clone(),
            steps: self.steps,
        }
    }

    /// Restores a snapshot; the layer layout must match the current state.
    pub fn restore(&mut self, state: SignTrustState) -> Result<(), OptimError> {
        if state.momenta.len() != self.momenta.len() {
            return Err(OptimError::UnknownLayer {
                layers: self.momenta.len(),
                layer: state.momenta.len(),
            });
        }
        for (momentum, restored) in self.momenta.iter_mut().zip(&state.momenta) {
            if momentum.len() != restored.len() {
                return Err(OptimError::LengthMismatch {
                    expected: momentum.len(),
                    found: restored.len(),
                });
            }
        }
        self.momenta = state.momenta;
        self.steps = state.steps;
        Ok(())
    }
}

/// Serializable snapshot of `SignTrust` state (per-layer momenta).
#[derive(Debug, Clone, PartialEq)]
pub struct SignTrustState {
    /// One momentum buffer per layer.
    pub momenta: Vec<Vec<f32>>,
    /// Number of layer updates taken.
    pub steps: u64,
}

fn validate_signtrust(config: &SignTrustConfig) -> Result<(), OptimError> {
    if config.lr <= 0.0 {
        return Err(OptimError::InvalidConfig {
            reason: format!("lr must be positive, found {}", config.lr),
        });
    }
    if !(0.0..1.0).contains(&config.beta1) {
        return Err(OptimError::InvalidConfig {
            reason: format!("beta1 must be in [0, 1), found {}", config.beta1),
        });
    }
    if config.weight_decay < 0.0 {
        return Err(OptimError::InvalidConfig {
            reason: format!(
                "weight_decay must be non-negative, found {}",
                config.weight_decay
            ),
        });
    }
    if !(config.clamp_min > 0.0 && config.clamp_min <= config.clamp_max) {
        return Err(OptimError::InvalidConfig {
            reason: format!(
                "clamp band must satisfy 0 < clamp_min <= clamp_max, found {} and {}",
                config.clamp_min, config.clamp_max
            ),
        });
    }
    Ok(())
}

fn rms(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let sum: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (sum / values.len() as f64).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64-style stream (no external RNG). The parallel
    /// threshold is 262_144 elements, so `n` below forces the multi-threaded
    /// chunked path on every reasonable CI machine.
    fn fill_pseudo_random(sink: &mut [f32], seed: u64) {
        let mut state = seed;
        for slot in sink.iter_mut() {
            state = state
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0xB529_7A4D_3C8E_6FBA);
            let bits = (state >> 40) | 0x3F80_0000; // [1.0, 2.0) via exponent trick
            *slot = f32::from_bits(bits as u32) - 1.5;
        }
    }

    /// The multi-threaded chunked step must be bit-identical to a serial
    /// reference replication of the per-element formula (same f32/f64 op
    /// sequence). Guards the chunking in `AdamW::step` against any future
    /// edit that would make results depend on thread count or slice bounds.
    #[test]
    fn adamw_parallel_step_matches_serial_reference_bitwise() {
        let n = 300_000usize; // above the 262_144 parallel threshold
        let config = AdamWConfig {
            lr: 2e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let mut params = vec![0.0f32; n];
        fill_pseudo_random(&mut params, 0x1234_5678_9ABC_DEF0);
        let grads = vec![0.0f32; n];
        let mut grad_ref = grads.clone();
        fill_pseudo_random(&mut grad_ref, 0x0FED_CBA9_8765_4321);
        let grads = grad_ref;

        let mut optimizer = AdamW::new(config.clone(), n).unwrap_or_else(|e| panic!("{e}"));
        optimizer
            .step(&mut params, &grads)
            .unwrap_or_else(|e| panic!("{e}"));
        optimizer
            .step(&mut params, &grads)
            .unwrap_or_else(|e| panic!("{e}"));

        // Serial reference: exact same arithmetic as `adamw_update_slice`,
        // replicated here so a regression in either path is caught.
        let mut ref_params = params.clone();
        fill_pseudo_random(&mut ref_params, 0x1234_5678_9ABC_DEF0);
        let mut m = vec![0.0f32; n];
        let mut v = vec![0.0f32; n];
        let decay = 1.0 - config.lr * config.weight_decay;
        for step in 1u64..=2 {
            let bias1 = 1.0 - f64::from(config.beta1).powf(step as f64);
            let bias2 = 1.0 - f64::from(config.beta2).powf(step as f64);
            for i in 0..n {
                m[i] = config.beta1 * m[i] + (1.0 - config.beta1) * grads[i];
                v[i] = config.beta2 * v[i] + (1.0 - config.beta2) * grads[i] * grads[i];
                let m_hat = f64::from(m[i]) / bias1;
                let v_hat = f64::from(v[i]) / bias2;
                ref_params[i] = (f64::from(ref_params[i]) * f64::from(decay)
                    - f64::from(config.lr) * m_hat / (v_hat.sqrt() + f64::from(config.eps)))
                    as f32;
            }
        }

        let state = optimizer.state();
        assert_eq!(optimizer.steps(), 2, "two updates must have been applied");
        assert_eq!(ref_params, params, "params diverged from serial reference");
        assert_eq!(state.m, m, "first moment diverged from serial reference");
        assert_eq!(state.v, v, "second moment diverged from serial reference");
    }

    /// One update pass over a flat vector must give the same bits no matter
    /// how the vector is split into disjoint slices (the core assumption
    /// behind the parallel AdamW implementation).
    #[test]
    fn adamw_update_slice_is_chunk_invariant() {
        let n = 100_003usize; // deliberately not divisible by the chunk sizes
        let config = AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let mut params = vec![0.0f32; n];
        fill_pseudo_random(&mut params, 42);
        let mut grads = vec![0.0f32; n];
        fill_pseudo_random(&mut grads, 1337);
        let mut m = vec![0.0f32; n];
        let mut v = vec![0.0f32; n];

        // Whole-vector pass.
        adamw_update_slice(&mut params, &grads, &mut m, &mut v, &config, 0.1, 0.001);

        // Same data, split into oddly sized chunks.
        let mut params2 = params.clone();
        fill_pseudo_random(&mut params2, 42);
        let mut m2 = vec![0.0f32; n];
        let mut v2 = vec![0.0f32; n];
        for (range, offset) in [
            (0..40_000, 0usize),
            (40_000..40_001, 40_000),
            (40_001..n, 40_001),
        ] {
            adamw_update_slice(
                &mut params2[range.clone()],
                &grads[range.clone()],
                &mut m2[range.clone()],
                &mut v2[range],
                &config,
                0.1,
                0.001,
            );
            let _ = offset;
        }

        assert_eq!(params, params2, "params depend on chunk boundaries");
        assert_eq!(m, m2, "first moment depends on chunk boundaries");
        assert_eq!(v, v2, "second moment depends on chunk boundaries");
    }

    #[test]
    fn adamw_first_step_matches_bias_corrected_update() {
        let mut optimizer = AdamW::new(
            AdamWConfig {
                lr: 0.1,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
            },
            1,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut params = [1.0f32];
        optimizer
            .step(&mut params, &[1.0])
            .unwrap_or_else(|e| panic!("{e}"));
        // With eps = 1e-8 the first step is lr * mhat / (sqrt(vhat) + eps).
        assert!((params[0] - 0.9).abs() < 1e-6, "got {}", params[0]);
        assert_eq!(optimizer.steps(), 1);
    }

    #[test]
    fn adamw_decoupled_weight_decay_scales_params() {
        let mut optimizer = AdamW::new(
            AdamWConfig {
                lr: 0.1,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 1.0,
            },
            1,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut params = [1.0f32];
        optimizer
            .step(&mut params, &[0.0])
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((params[0] - 0.9).abs() < 1e-6, "got {}", params[0]);
    }

    #[test]
    fn adamw_rejects_length_mismatch_and_bad_config() {
        let mut optimizer = AdamW::new(
            AdamWConfig {
                lr: 0.1,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
            },
            2,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut params = [1.0f32];
        assert!(matches!(
            optimizer.step(&mut params, &[1.0]),
            Err(OptimError::LengthMismatch {
                expected: 2,
                found: 1
            })
        ));
        assert!(matches!(
            AdamW::new(
                AdamWConfig {
                    lr: 0.0,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.0,
                },
                1
            ),
            Err(OptimError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn signtrust_trust_ratio_is_clamped_to_the_band() {
        let mut optimizer = SignTrust::new(
            SignTrustConfig {
                lr: 0.01,
                beta1: 0.9,
                weight_decay: 0.0,
                clamp_min: 0.25,
                clamp_max: 4.0,
            },
            &[2],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut params = [2.0f32, -2.0];
        optimizer
            .step_layer(0, &mut params, &[1.0, -1.0])
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((params[0] - 1.96).abs() < 1e-6, "got {}", params[0]);
        assert!((params[1] + 1.96).abs() < 1e-6, "got {}", params[1]);
    }

    #[test]
    fn signtrust_zero_momentum_leaves_params_unchanged() {
        let mut optimizer =
            SignTrust::new(SignTrustConfig::default(), &[2]).unwrap_or_else(|e| panic!("{e}"));
        let mut params = [1.5f32, -0.5];
        optimizer
            .step_layer(0, &mut params, &[0.0, 0.0])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(params, [1.5, -0.5]);
    }

    #[test]
    fn signtrust_clamps_small_trust_ratio_up() {
        let mut optimizer = SignTrust::new(
            SignTrustConfig {
                lr: 0.01,
                beta1: 0.9,
                weight_decay: 0.0,
                clamp_min: 0.25,
                clamp_max: 4.0,
            },
            &[1],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut params = [0.0001f32];
        optimizer
            .step_layer(0, &mut params, &[1.0])
            .unwrap_or_else(|e| panic!("{e}"));
        let expected = 0.0001f32 - 0.01 * 0.25;
        assert!((params[0] - expected).abs() < 1e-9, "got {}", params[0]);
    }

    #[test]
    fn adamw_state_round_trip_preserves_update_trajectory() {
        let config = AdamWConfig {
            lr: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.1,
        };
        let mut a = AdamW::new(config.clone(), 3).unwrap_or_else(|e| panic!("{e}"));
        let mut b = AdamW::new(config.clone(), 3).unwrap_or_else(|e| panic!("{e}"));
        let mut params_a = [1.0f32, -2.0, 0.5];
        let mut params_b = params_a;
        a.step(&mut params_a, &[0.3, -0.1, 0.9])
            .unwrap_or_else(|e| panic!("{e}"));

        b.step(&mut params_b, &[0.3, -0.1, 0.9])
            .unwrap_or_else(|e| panic!("{e}"));
        let restored = b.state();
        let mut c = AdamW::new(
            AdamWConfig {
                lr: 0.5,
                ..config.clone()
            },
            3,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        c.restore(restored).unwrap_or_else(|e| panic!("{e}"));
        c.set_learning_rate(0.1).unwrap_or_else(|e| panic!("{e}"));

        let tail = [-0.2f32, 0.4, 0.1];
        a.step(&mut params_a, &tail)
            .unwrap_or_else(|e| panic!("{e}"));
        c.step(&mut params_b, &tail)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(params_a, params_b);
        assert_eq!(a.state(), c.state());
    }

    #[test]
    fn signtrust_state_round_trip_preserves_update_trajectory() {
        let config = SignTrustConfig {
            lr: 0.01,
            beta1: 0.9,
            weight_decay: 0.0,
            clamp_min: 0.25,
            clamp_max: 4.0,
        };
        let mut a = SignTrust::new(config.clone(), &[2, 1]).unwrap_or_else(|e| panic!("{e}"));
        let mut params_a = [1.0f32, -2.0];
        a.step_layer(0, &mut params_a, &[0.5, -0.5])
            .unwrap_or_else(|e| panic!("{e}"));

        let restored = a.state();
        let mut b = SignTrust::new(
            SignTrustConfig {
                lr: 0.9,
                ..config.clone()
            },
            &[2, 1],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        b.restore(restored).unwrap_or_else(|e| panic!("{e}"));
        b.set_learning_rate(0.01).unwrap_or_else(|e| panic!("{e}"));

        let mut params_b = params_a;
        a.step_layer(0, &mut params_a, &[-0.2, 0.1])
            .unwrap_or_else(|e| panic!("{e}"));
        b.step_layer(0, &mut params_b, &[-0.2, 0.1])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(params_a, params_b);
        assert_eq!(a.state(), b.state());
    }

    #[test]
    fn signtrust_rejects_unknown_layer_and_bad_config() {
        let mut optimizer =
            SignTrust::new(SignTrustConfig::default(), &[1]).unwrap_or_else(|e| panic!("{e}"));
        let mut params = [1.0f32];
        assert!(matches!(
            optimizer.step_layer(3, &mut params, &[1.0]),
            Err(OptimError::UnknownLayer {
                layers: 1,
                layer: 3
            })
        ));
        assert!(matches!(
            SignTrust::new(
                SignTrustConfig {
                    lr: 0.01,
                    beta1: 0.9,
                    weight_decay: 0.0,
                    clamp_min: 4.0,
                    clamp_max: 0.25,
                },
                &[1]
            ),
            Err(OptimError::InvalidConfig { .. })
        ));
    }
}

#[cfg(test)]
mod thread_determinism_tests {
    use super::*;
    use crate::set_forced_parallel_threads;

    static THREAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The AdamW elementwise partition must be bit-identical for every
    /// parallel width: each element's update touches only its own slot, so
    /// chunk boundaries may never be observable in the output.
    #[test]
    fn adamw_step_bit_identical_across_thread_counts() {
        let _guard = THREAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let n = 300_000usize; // above the 262_144 parallel threshold
        let config = AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };

        let run = |threads: usize| -> Vec<f32> {
            set_forced_parallel_threads(threads);
            let mut optimizer = AdamW::new(config.clone(), n).unwrap_or_else(|e| panic!("{e}"));
            let mut params: Vec<f32> = (0..n).map(|i| (i as f32 * 0.001) - 100.0).collect();
            let grads: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect();
            for _ in 0..3 {
                optimizer
                    .step(&mut params, &grads)
                    .unwrap_or_else(|e| panic!("{e}"));
            }
            params
        };

        let baseline = run(1);
        for &threads in &[2usize, 3, 5, 8, 16] {
            let candidate = run(threads);
            assert_eq!(
                candidate, baseline,
                "params differ at forced threads={threads}"
            );
        }
        set_forced_parallel_threads(0);
        let restored = run(0);
        assert_eq!(restored, baseline, "params differ after hook restore");
    }
}

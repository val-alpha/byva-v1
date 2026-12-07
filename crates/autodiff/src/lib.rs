//! Reverse-mode autodiff tape for the BYVA Rust training path (D-0022,
//! method ne2410).
//!
//! R1: the engine is in place. `Graph` records forward ops (mirroring the
//! frozen D-0013 architecture: pre-norm layernorm, causal MHA, exact-erf
//! GELU MLP, tied-logit-free cross-entropy per K2) and runs a deterministic
//! reverse pass; `AdamW` (Option 1, default) and `SignTrust` (Option 2,
//! K3) provide the optimizer updates. Every op is validated against
//! finite-difference gradchecks in `tests/gradcheck.rs`.

#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::atomic::{AtomicUsize, Ordering};

mod error;
mod gemm;
mod graph;
#[cfg(target_arch = "x86_64")]
mod ln_avx2;
mod optim;

static FORCED_PARALLEL_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Threads available for output-partitioned parallelism (1 if unknown).
///
/// `BYVA_TRAIN_THREADS=N` (N >= 1) forces a fixed partition width so runs and
/// benchmarks are reproducible at a chosen thread count; unset or invalid
/// values fall back to `available_parallelism()`. Output-partitioned kernels
/// give bit-identical results for any width (every output element depends
/// only on its own chunk), which the graph and optimizer tests assert
/// directly. The `set_forced_parallel_threads` hook (checked first) wins over
/// the environment variable.
pub(crate) fn parallel_threads() -> usize {
    let forced = FORCED_PARALLEL_THREADS.load(Ordering::Relaxed);
    if forced != 0 {
        return forced;
    }
    static FROM_ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let from_env = *FROM_ENV.get_or_init(|| {
        std::env::var("BYVA_TRAIN_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&count| count >= 1)
            .unwrap_or(0)
    });
    if from_env != 0 {
        return from_env;
    }
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

/// Diagnostic/test hook: force the parallel partition width (`0` restores
/// automatic detection). Process-global, so tests must serialize their use
/// with a mutex while it is non-zero.
#[doc(hidden)]
pub fn set_forced_parallel_threads(count: usize) {
    FORCED_PARALLEL_THREADS.store(count, Ordering::Relaxed);
}

/// Serializing hook for tests that flip process-global experiment flags
/// (the faer GEMM backend toggle under the `faer-gemm` feature): every such
/// test holds this mutex while its flag is non-default, so toggles from
/// different modules cannot interleave (same discipline as `THREAD_LOCK` in
/// `graph.rs`). Compiled only when its consumers exist.
#[doc(hidden)]
#[cfg(all(test, feature = "faer-gemm"))]
pub(crate) static TEST_HOOK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub use error::AutodiffError;
pub use graph::{Graph, NodeId};
pub use optim::{
    AdamW, AdamWConfig, AdamWState, OptimError, SignTrust, SignTrustConfig, SignTrustState,
};

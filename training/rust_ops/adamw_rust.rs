// Rust AdamW optimizer step as a standalone shared library (cdylib), called
// from Python via ctypes directly on torch tensor memory (zero copy, via
// data_ptr). Math matches torch.optim.AdamW (decoupled weight decay, bias
// correction, eps added after the bias-corrected sqrt of v).
//
// EXPERIMENTAL: research mode only, not an adopted default (no D-record).
// Origin: training/research/hybrid_adamw (2026-12-04); this copy adds a
// thread-count argument (0 = runtime auto-detect) and otherwise keeps the
// same update math that passed the 300-step parity check.
//
// Build (also performed on demand by training/rust_adamw.py):
//   rustc --crate-type=cdylib -C opt-level=3 -C target-cpu=native \
//       -o libadamw_rust.so adamw_rust.rs
use std::thread;

#[no_mangle]
pub extern "C" fn adamw_f32(
    p_ptr: *mut f32,
    g_ptr: *const f32,
    m_ptr: *mut f32,
    v_ptr: *mut f32,
    n: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
    step: f64,
    threads: usize,
) {
    if n == 0 || p_ptr.is_null() || g_ptr.is_null() || m_ptr.is_null() || v_ptr.is_null() {
        return;
    }
    let lr = lr as f32;
    let b1 = beta1 as f32;
    let b2 = beta2 as f32;
    let eps = eps as f32;
    let wd = wd as f32;
    let bc1 = (1.0 - beta1.powf(step)) as f32;
    let bc2_sqrt = (1.0 - beta2.powf(step)).sqrt() as f32;
    let step_size = lr / bc1;
    let wd_factor = 1.0 - lr * wd;

    let n_threads = if threads == 0 {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    let chunk = n.div_ceil(n_threads);
    thread::scope(|s| {
        for t in 0..n_threads {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(n);
            if lo >= hi {
                continue;
            }
            let pp = SendPtr(p_ptr);
            let gg = SendPtr(g_ptr as *mut f32);
            let mm = SendPtr(m_ptr);
            let vv = SendPtr(v_ptr);
            s.spawn(move || unsafe {
                for i in lo..hi {
                    let p = pp.0.add(i);
                    let g = *gg.0.add(i);
                    let m = mm.0.add(i);
                    let v = vv.0.add(i);

                    let m_new = *m * b1 + (1.0 - b1) * g;
                    let v_new = *v * b2 + (1.0 - b2) * g * g;
                    *m = m_new;
                    *v = v_new;

                    let denom = (v_new.sqrt() / bc2_sqrt) + eps;
                    let p_new = (*p * wd_factor) - step_size * (m_new / denom);
                    *p = p_new;
                }
            });
        }
    });
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

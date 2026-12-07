// Hybrid experiment: AdamW optimizer step as a standalone Rust shared library
// (cdylib). Called from Python via ctypes directly on torch tensor memory
// (zero copy, via data_ptr). Math matches torch.optim.AdamW (decoupled weight
// decay, bias correction).
//
// NOTE: intentionally NOT part of the cargo workspace — reference artifact
// for the hybrid-step research documented in README.md.
//
// Build:
//   rustc --crate-type=cdylib -C opt-level=3 -C target-cpu=native \
//       -o libadamw_rust.so adamw_rust.rs
use std::thread;

const THREADS: usize = 4;

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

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

    let chunk = n.div_ceil(THREADS);
    thread::scope(|s| {
        for t in 0..THREADS {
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

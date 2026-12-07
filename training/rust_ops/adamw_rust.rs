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
//
// P6 adds the batched entry `adamw_f32_batch`: one call processes a list of
// tensors through a virtual flat index (prefix-sum walk), removing the
// per-call spawn tax measured in the P5 wrapper. Per-element math is
// unchanged, so the batched entry must stay bit-identical to `adamw_f32`.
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
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

#[no_mangle]
pub extern "C" fn adamw_f32_batch(
    p_ptrs: *const *mut f32,
    g_ptrs: *const *mut f32,
    m_ptrs: *const *mut f32,
    v_ptrs: *const *mut f32,
    sizes: *const usize,
    n_tensors: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
    step: f64,
    threads: usize,
) {
    if n_tensors == 0 || p_ptrs.is_null() || g_ptrs.is_null() || m_ptrs.is_null()
        || v_ptrs.is_null() || sizes.is_null()
    {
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

    let mut total = 0usize;
    for t in 0..n_tensors {
        total += unsafe { *sizes.add(t) };
    }
    if total == 0 {
        return;
    }
    let n_threads = if threads == 0 {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    let chunk = total.div_ceil(n_threads);

    thread::scope(|s| {
        for w in 0..n_threads {
            let lo = w * chunk;
            let hi = ((w + 1) * chunk).min(total);
            if lo >= hi {
                continue;
            }
            let pp = SendPtr(p_ptrs as *mut *mut f32);
            let gg = SendPtr(g_ptrs as *mut *mut f32);
            let mm = SendPtr(m_ptrs as *mut *mut f32);
            let vv = SendPtr(v_ptrs as *mut *mut f32);
            let ss = SendPtr(sizes as *mut usize);
            s.spawn(move || unsafe {
                let mut remaining = hi - lo;
                let mut pos = lo;
                let mut t = 0usize;
                let mut prefix = 0usize;
                while prefix + *ss.0.add(t) <= pos {
                    prefix += *ss.0.add(t);
                    t += 1;
                }
                let mut offset = pos - prefix;
                while remaining > 0 {
                    let n = *ss.0.add(t);
                    let take = (n - offset).min(remaining);
                    let p = (*pp.0.add(t)).add(offset);
                    let g = (*gg.0.add(t)).add(offset);
                    let m = (*mm.0.add(t)).add(offset);
                    let v = (*vv.0.add(t)).add(offset);
                    for i in 0..take {
                        let pv = p.add(i);
                        let gv = g.add(i);
                        let mv = m.add(i);
                        let vv2 = v.add(i);
                        let m_new = *mv * b1 + (1.0 - b1) * *gv;
                        let v_new = *vv2 * b2 + (1.0 - b2) * *gv * *gv;
                        *mv = m_new;
                        *vv2 = v_new;
                        let denom = (v_new.sqrt() / bc2_sqrt) + eps;
                        *pv = (*pv * wd_factor) - step_size * (m_new / denom);
                    }
                    remaining -= take;
                    offset += take;
                    if offset == n {
                        t += 1;
                        offset = 0;
                    }
                }
            });
        }
    });
}

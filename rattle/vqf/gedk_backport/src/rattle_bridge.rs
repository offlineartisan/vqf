//! Optional FFI bridge to the proved Rattle `vqf` kernels.
//!
//! Runtime selection via `VQF_RATTLE`:
//! - `rust` (default): pure-Rust Bucket A backport
//! - `base`: proved scalar Rattle kernels (`vqf_base`)
//! - `opt` | `all`: proved AVX2 `f64x4` SIMD Rattle kernels (`vqf_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VQF_RATTLE").ok().as_deref().map(str::trim) {
        Some("base") => RattleMode::Base,
        Some("opt") | Some("all") => RattleMode::Opt,
        _ => RattleMode::Rust,
    })
}

unsafe extern "C" {
    fn vqf_rattle_filter_vec_steady_base(
        buf_ptr: *mut f64,
        buf_len: usize,
        b_ptr: *const f64,
        b_len: usize,
        a_ptr: *const f64,
        a_len: usize,
        state_ptr: *mut f64,
        state_len: usize,
        n: usize,
    );

    fn vqf_rattle_kalman_bias_step_base(
        r_ptr: *const f64,
        r_len: usize,
        w_ptr: *const f64,
        w_len: usize,
        e_ptr: *const f64,
        e_len: usize,
        bias_ptr: *mut f64,
        bias_len: usize,
        bias_p_ptr: *mut f64,
        bias_p_len: usize,
        bias_clip: f64,
    );

    fn vqf_rattle_filter_vec9_steady_opt(
        r_ptr: *mut f64,
        r_len: usize,
        b_ptr: *const f64,
        b_len: usize,
        a_ptr: *const f64,
        a_len: usize,
        state_ptr: *mut f64,
        state_len: usize,
    );

    fn vqf_rattle_kalman_bias_step_opt(
        r_ptr: *const f64,
        r_len: usize,
        w_ptr: *const f64,
        w_len: usize,
        e_ptr: *const f64,
        e_len: usize,
        bias_ptr: *mut f64,
        bias_len: usize,
        bias_p_ptr: *mut f64,
        bias_p_len: usize,
        bias_clip: f64,
    );
}

#[inline]
pub fn filter_vec_steady(
    mode: RattleMode,
    buf: &mut [f64],
    b: &[f64; 3],
    a: &[f64; 2],
    state: &mut [f64],
) {
    let n = buf.len();
    unsafe {
        if mode == RattleMode::Opt && n == 9 {
            vqf_rattle_filter_vec9_steady_opt(
                buf.as_mut_ptr(),
                n,
                b.as_ptr(),
                3,
                a.as_ptr(),
                2,
                state.as_mut_ptr(),
                state.len(),
            );
        } else {
            vqf_rattle_filter_vec_steady_base(
                buf.as_mut_ptr(),
                n,
                b.as_ptr(),
                3,
                a.as_ptr(),
                2,
                state.as_mut_ptr(),
                state.len(),
                n,
            );
        }
    }
}

#[inline]
pub fn kalman_bias_step(
    mode: RattleMode,
    r: &[f64; 9],
    w: &[f64; 3],
    e: &[f64; 3],
    bias: &mut [f64; 3],
    bias_p: &mut [f64; 9],
    bias_clip: f64,
) {
    unsafe {
        match mode {
            RattleMode::Base => vqf_rattle_kalman_bias_step_base(
                r.as_ptr(),
                9,
                w.as_ptr(),
                3,
                e.as_ptr(),
                3,
                bias.as_mut_ptr(),
                3,
                bias_p.as_mut_ptr(),
                9,
                bias_clip,
            ),
            RattleMode::Opt => vqf_rattle_kalman_bias_step_opt(
                r.as_ptr(),
                9,
                w.as_ptr(),
                3,
                e.as_ptr(),
                3,
                bias.as_mut_ptr(),
                3,
                bias_p.as_mut_ptr(),
                9,
                bias_clip,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

//! Pure-Rust double-precision port of `dlaidig/vqf` (`BasicVQF` and full `VQF`).
//!
//! Matches upstream C++ defaults:
//! - `VQF_SINGLE_PRECISION = OFF` (`f64`, IEEE-754 binary64)
//! - `VQF_NO_MOTION_BIAS_ESTIMATION = OFF` (full 3x3 covariance motion + rest gyro bias estimation)
//!
//! All hot paths avoid heap allocation and expose narrow slice/array entry points.

pub const EPS: f64 = f64::EPSILON;
pub const PI: f64 = 3.14159265358979323846264338327950288;
pub const SQRT2: f64 = 1.41421356237309504880168872420969808;

#[inline(always)]
fn square(x: f64) -> f64 {
    x * x
}

#[inline(always)]
fn cpp_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[inline(always)]
fn cpp_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

// ---------------------------------------------------------------------------
// Shared math & filter primitives (exact order of operations vs upstream C++)
// ---------------------------------------------------------------------------

#[inline]
pub fn quat_multiply(q1: &[f64; 4], q2: &[f64; 4]) -> [f64; 4] {
    let w = q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3];
    let x = q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2];
    let y = q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1];
    let z = q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0];
    [w, x, y, z]
}

#[inline]
pub fn quat_conj(q: &[f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
pub fn quat_identity() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

#[inline]
pub fn quat_apply_delta(q: &[f64; 4], delta: f64) -> [f64; 4] {
    let c = (delta / 2.0).cos();
    let s = (delta / 2.0).sin();
    let w = c * q[0] - s * q[3];
    let x = c * q[1] - s * q[2];
    let y = c * q[2] + s * q[1];
    let z = c * q[3] + s * q[0];
    [w, x, y, z]
}

#[inline]
pub fn quat_rotate(q: &[f64; 4], v: &[f64; 3]) -> [f64; 3] {
    let x = (1.0 - 2.0 * q[2] * q[2] - 2.0 * q[3] * q[3]) * v[0]
        + 2.0 * v[1] * (q[2] * q[1] - q[0] * q[3])
        + 2.0 * v[2] * (q[0] * q[2] + q[3] * q[1]);
    let y = 2.0 * v[0] * (q[0] * q[3] + q[2] * q[1])
        + v[1] * (1.0 - 2.0 * q[1] * q[1] - 2.0 * q[3] * q[3])
        + 2.0 * v[2] * (q[2] * q[3] - q[1] * q[0]);
    let z = 2.0 * v[0] * (q[3] * q[1] - q[0] * q[2])
        + 2.0 * v[1] * (q[0] * q[1] + q[3] * q[2])
        + v[2] * (1.0 - 2.0 * q[1] * q[1] - 2.0 * q[2] * q[2]);
    [x, y, z]
}

#[inline]
pub fn norm(vec: &[f64]) -> f64 {
    let mut s = 0.0;
    for &v in vec {
        s += v * v;
    }
    s.sqrt()
}

#[inline]
pub fn normalize(vec: &mut [f64]) {
    let n = norm(vec);
    if n < EPS {
        return;
    }
    for v in vec.iter_mut() {
        *v /= n;
    }
}

#[inline]
pub fn clip(vec: &mut [f64], min: f64, max: f64) {
    for v in vec.iter_mut() {
        if *v < min {
            *v = min;
        } else if *v > max {
            *v = max;
        }
    }
}

pub fn gain_from_tau(tau: f64, ts: f64) -> f64 {
    assert!(ts > 0.0);
    if tau < 0.0 {
        0.0
    } else if tau == 0.0 {
        1.0
    } else {
        1.0 - (-ts / tau).exp()
    }
}

pub fn filter_coeffs(tau: f64, ts: f64) -> ([f64; 3], [f64; 2]) {
    assert!(tau > 0.0);
    assert!(ts > 0.0);

    if tau < ts / 2.0 {
        return ([1.0, 0.0, 0.0], [0.0, 0.0]);
    }

    let fc = (SQRT2 / (2.0 * PI)) / tau;
    let c = (PI * fc * ts).tan();
    let sqrt2 = 2.0_f64.sqrt();
    let d = c * c + sqrt2 * c + 1.0;
    let b0 = c * c / d;
    let out_b = [b0, 2.0 * b0, b0];
    let out_a = [2.0 * (c * c - 1.0) / d, (1.0 - sqrt2 * c + c * c) / d];
    (out_b, out_a)
}

#[inline]
pub fn filter_initial_state(x0: f64, b: &[f64; 3], a: &[f64; 2], out: &mut [f64]) {
    out[0] = x0 * (1.0 - b[0]);
    out[1] = x0 * (b[2] - a[1]);
}

pub fn filter_adapt_state_for_coeff_change(
    last_y: &[f64],
    b_old: &[f64; 3],
    a_old: &[f64; 2],
    b_new: &[f64; 3],
    a_new: &[f64; 2],
    state: &mut [f64],
) {
    if state[0].is_nan() {
        return;
    }
    for (i, &ly) in last_y.iter().enumerate() {
        state[2 * i] = state[2 * i] + (b_old[0] - b_new[0]) * ly;
        state[1 + 2 * i] = state[1 + 2 * i] + (b_old[1] - b_new[1] - a_old[0] + a_new[0]) * ly;
    }
}

#[inline]
pub fn filter_step(x: f64, b: &[f64; 3], a: &[f64; 2], state: &mut [f64]) -> f64 {
    let y = b[0] * x + state[0];
    state[0] = b[1] * x - a[0] * y + state[1];
    state[1] = b[2] * x - a[1] * y;
    y
}

pub fn filter_vec(
    x: &[f64],
    tau: f64,
    ts: f64,
    b: &[f64; 3],
    a: &[f64; 2],
    state: &mut [f64],
    out: &mut [f64],
) {
    let n = x.len();
    debug_assert!(n >= 2);
    debug_assert_eq!(out.len(), n);
    debug_assert_eq!(state.len(), 2 * n);

    if state[0].is_nan() {
        if state[1].is_nan() {
            state[1] = 0.0;
            for i in 0..n {
                state[2 + i] = 0.0;
            }
        }
        state[1] += 1.0;
        let count = state[1];
        for i in 0..n {
            state[2 + i] += x[i];
            out[i] = state[2 + i] / count;
        }
        if count * ts >= tau {
            for i in 0..n {
                filter_initial_state(out[i], b, a, &mut state[2 * i..2 * i + 2]);
            }
        }
        return;
    }

    for i in 0..n {
        out[i] = filter_step(x[i], b, a, &mut state[2 * i..2 * i + 2]);
    }
}

pub fn filter_vec_in_place(
    buf: &mut [f64],
    tau: f64,
    ts: f64,
    b: &[f64; 3],
    a: &[f64; 2],
    state: &mut [f64],
) {
    let n = buf.len();
    debug_assert!(n >= 2);
    debug_assert_eq!(state.len(), 2 * n);

    if state[0].is_nan() {
        if state[1].is_nan() {
            state[1] = 0.0;
            for i in 0..n {
                state[2 + i] = 0.0;
            }
        }
        state[1] += 1.0;
        let count = state[1];
        for i in 0..n {
            state[2 + i] += buf[i];
            buf[i] = state[2 + i] / count;
        }
        if count * ts >= tau {
            for i in 0..n {
                filter_initial_state(buf[i], b, a, &mut state[2 * i..2 * i + 2]);
            }
        }
        return;
    }

    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && n == 9 {
            crate::rattle_bridge::filter_vec_steady(mode, buf, b, a, state);
            return;
        }
    }

    if n == 9 {
        let b0 = b[0];
        let b1 = b[1];
        let b2 = b[2];
        let a0 = a[0];
        let a1 = a[1];
        for i in 0..9 {
            let x = buf[i];
            let s0 = state[2 * i];
            let s1 = state[2 * i + 1];
            let y = b0 * x + s0;
            state[2 * i] = b1 * x - a0 * y + s1;
            state[2 * i + 1] = b2 * x - a1 * y;
            buf[i] = y;
        }
        return;
    }

    for i in 0..n {
        buf[i] = filter_step(buf[i], b, a, &mut state[2 * i..2 * i + 2]);
    }
}

#[inline]
pub fn matrix3_scaled_identity(scale: f64) -> [f64; 9] {
    [scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale]
}

#[inline]
pub fn matrix3_multiply(in1: &[f64; 9], in2: &[f64; 9]) -> [f64; 9] {
    [
        in1[0] * in2[0] + in1[1] * in2[3] + in1[2] * in2[6],
        in1[0] * in2[1] + in1[1] * in2[4] + in1[2] * in2[7],
        in1[0] * in2[2] + in1[1] * in2[5] + in1[2] * in2[8],
        in1[3] * in2[0] + in1[4] * in2[3] + in1[5] * in2[6],
        in1[3] * in2[1] + in1[4] * in2[4] + in1[5] * in2[7],
        in1[3] * in2[2] + in1[4] * in2[5] + in1[5] * in2[8],
        in1[6] * in2[0] + in1[7] * in2[3] + in1[8] * in2[6],
        in1[6] * in2[1] + in1[7] * in2[4] + in1[8] * in2[7],
        in1[6] * in2[2] + in1[7] * in2[5] + in1[8] * in2[8],
    ]
}

#[inline]
pub fn matrix3_multiply_tps_first(in1: &[f64; 9], in2: &[f64; 9]) -> [f64; 9] {
    [
        in1[0] * in2[0] + in1[3] * in2[3] + in1[6] * in2[6],
        in1[0] * in2[1] + in1[3] * in2[4] + in1[6] * in2[7],
        in1[0] * in2[2] + in1[3] * in2[5] + in1[6] * in2[8],
        in1[1] * in2[0] + in1[4] * in2[3] + in1[7] * in2[6],
        in1[1] * in2[1] + in1[4] * in2[4] + in1[7] * in2[7],
        in1[1] * in2[2] + in1[4] * in2[5] + in1[7] * in2[8],
        in1[2] * in2[0] + in1[5] * in2[3] + in1[8] * in2[6],
        in1[2] * in2[1] + in1[5] * in2[4] + in1[8] * in2[7],
        in1[2] * in2[2] + in1[5] * in2[5] + in1[8] * in2[8],
    ]
}

#[inline]
pub fn matrix3_multiply_tps_second(in1: &[f64; 9], in2: &[f64; 9]) -> [f64; 9] {
    [
        in1[0] * in2[0] + in1[1] * in2[1] + in1[2] * in2[2],
        in1[0] * in2[3] + in1[1] * in2[4] + in1[2] * in2[5],
        in1[0] * in2[6] + in1[1] * in2[7] + in1[2] * in2[8],
        in1[3] * in2[0] + in1[4] * in2[1] + in1[5] * in2[2],
        in1[3] * in2[3] + in1[4] * in2[4] + in1[5] * in2[5],
        in1[3] * in2[6] + in1[4] * in2[7] + in1[5] * in2[8],
        in1[6] * in2[0] + in1[7] * in2[1] + in1[8] * in2[2],
        in1[6] * in2[3] + in1[7] * in2[4] + in1[8] * in2[5],
        in1[6] * in2[6] + in1[7] * in2[7] + in1[8] * in2[8],
    ]
}

#[inline]
pub fn matrix3_inv(m: &[f64; 9]) -> (bool, [f64; 9]) {
    let a = m[4] * m[8] - m[5] * m[7];
    let d = m[2] * m[7] - m[1] * m[8];
    let g = m[1] * m[5] - m[2] * m[4];
    let b = m[5] * m[6] - m[3] * m[8];
    let e = m[0] * m[8] - m[2] * m[6];
    let h = m[2] * m[3] - m[0] * m[5];
    let c = m[3] * m[7] - m[4] * m[6];
    let f = m[1] * m[6] - m[0] * m[7];
    let i = m[0] * m[4] - m[1] * m[3];

    let det = m[0] * a + m[1] * b + m[2] * c;

    if det >= -EPS && det <= EPS {
        return (false, [0.0; 9]);
    }

    (
        true,
        [
            a / det,
            d / det,
            g / det,
            b / det,
            e / det,
            h / det,
            c / det,
            f / det,
            i / det,
        ],
    )
}

// ---------------------------------------------------------------------------
// BasicVQF
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct BasicVqfParams {
    pub tau_acc: f64,
    pub tau_mag: f64,
}

impl Default for BasicVqfParams {
    fn default() -> Self {
        Self {
            tau_acc: 3.0,
            tau_mag: 9.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BasicVqfState {
    pub gyr_quat: [f64; 4],
    pub acc_quat: [f64; 4],
    pub delta: f64,
    pub last_acc_lp: [f64; 3],
    pub acc_lp_state: [f64; 6],
    pub k_mag_init: f64,
}

impl Default for BasicVqfState {
    fn default() -> Self {
        Self {
            gyr_quat: quat_identity(),
            acc_quat: quat_identity(),
            delta: 0.0,
            last_acc_lp: [0.0; 3],
            acc_lp_state: [f64::NAN; 6],
            k_mag_init: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BasicVqfCoeffs {
    pub gyr_ts: f64,
    pub acc_ts: f64,
    pub mag_ts: f64,
    pub acc_lp_b: [f64; 3],
    pub acc_lp_a: [f64; 2],
    pub k_mag: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BasicVqf {
    params: BasicVqfParams,
    state: BasicVqfState,
    coeffs: BasicVqfCoeffs,
}

impl BasicVqf {
    pub fn new(gyr_ts: f64) -> Self {
        Self::with_params_and_rates(BasicVqfParams::default(), gyr_ts, -1.0, -1.0)
    }

    pub fn with_params(params: BasicVqfParams, gyr_ts: f64) -> Self {
        Self::with_params_and_rates(params, gyr_ts, -1.0, -1.0)
    }

    pub fn with_params_and_rates(
        params: BasicVqfParams,
        gyr_ts: f64,
        acc_ts: f64,
        mag_ts: f64,
    ) -> Self {
        let acc_ts = if acc_ts > 0.0 { acc_ts } else { gyr_ts };
        let mag_ts = if mag_ts > 0.0 { mag_ts } else { gyr_ts };
        assert!(gyr_ts > 0.0);
        assert!(acc_ts > 0.0);
        assert!(mag_ts > 0.0);

        let (acc_lp_b, acc_lp_a) = filter_coeffs(params.tau_acc, acc_ts);
        let k_mag = gain_from_tau(params.tau_mag, mag_ts);

        let mut s = Self {
            params,
            state: BasicVqfState::default(),
            coeffs: BasicVqfCoeffs {
                gyr_ts,
                acc_ts,
                mag_ts,
                acc_lp_b,
                acc_lp_a,
                k_mag,
            },
        };
        s.reset_state();
        s
    }

    pub fn reset_state(&mut self) {
        self.state = BasicVqfState::default();
    }

    pub fn update_gyr(&mut self, gyr: [f64; 3]) {
        let gyr_norm = norm(&gyr);
        let angle = gyr_norm * self.coeffs.gyr_ts;
        if gyr_norm > EPS {
            let c = (angle / 2.0).cos();
            let s = (angle / 2.0).sin() / gyr_norm;
            let gyr_step_quat = [c, s * gyr[0], s * gyr[1], s * gyr[2]];
            self.state.gyr_quat = quat_multiply(&self.state.gyr_quat, &gyr_step_quat);
            normalize(&mut self.state.gyr_quat);
        }
    }

    pub fn update_acc(&mut self, acc: [f64; 3]) {
        if acc[0] == 0.0 && acc[1] == 0.0 && acc[2] == 0.0 {
            return;
        }

        let acc_earth = quat_rotate(&self.state.gyr_quat, &acc);
        filter_vec(
            &acc_earth,
            self.params.tau_acc,
            self.coeffs.acc_ts,
            &self.coeffs.acc_lp_b,
            &self.coeffs.acc_lp_a,
            &mut self.state.acc_lp_state,
            &mut self.state.last_acc_lp,
        );

        let mut acc_earth = quat_rotate(&self.state.acc_quat, &self.state.last_acc_lp);
        normalize(&mut acc_earth);

        let q_w = ((acc_earth[2] + 1.0) / 2.0).sqrt();
        let acc_corr_quat = if q_w > 1e-6 {
            [
                q_w,
                0.5 * acc_earth[1] / q_w,
                -0.5 * acc_earth[0] / q_w,
                0.0,
            ]
        } else {
            [0.0, 1.0, 0.0, 0.0]
        };
        self.state.acc_quat = quat_multiply(&acc_corr_quat, &self.state.acc_quat);
        normalize(&mut self.state.acc_quat);
    }

    pub fn update_mag(&mut self, mag: [f64; 3]) {
        if mag[0] == 0.0 && mag[1] == 0.0 && mag[2] == 0.0 {
            return;
        }

        let acc_gyr_quat = self.get_quat_6d();
        let mag_earth = quat_rotate(&acc_gyr_quat, &mag);

        let mut mag_dis_angle = mag_earth[0].atan2(mag_earth[1]) - self.state.delta;
        if mag_dis_angle > PI {
            mag_dis_angle -= 2.0 * PI;
        } else if mag_dis_angle < -PI {
            mag_dis_angle += 2.0 * PI;
        }

        let mut k = self.coeffs.k_mag;
        if self.state.k_mag_init != 0.0 {
            if k < self.state.k_mag_init {
                k = self.state.k_mag_init;
            }
            self.state.k_mag_init = self.state.k_mag_init / (self.state.k_mag_init + 1.0);
            if self.state.k_mag_init * self.params.tau_mag < self.coeffs.mag_ts {
                self.state.k_mag_init = 0.0;
            }
        }

        self.state.delta += k * mag_dis_angle;
        if self.state.delta > PI {
            self.state.delta -= 2.0 * PI;
        } else if self.state.delta < -PI {
            self.state.delta += 2.0 * PI;
        }
    }

    #[inline]
    pub fn update_6d(&mut self, gyr: [f64; 3], acc: [f64; 3]) {
        self.update_gyr(gyr);
        self.update_acc(acc);
    }

    #[inline]
    pub fn update(&mut self, gyr: [f64; 3], acc: [f64; 3], mag: [f64; 3]) {
        self.update_gyr(gyr);
        self.update_acc(acc);
        self.update_mag(mag);
    }

    /// Slice-based batch update matching `BasicVQF::updateBatch`.
    pub fn update_batch(
        &mut self,
        gyr: &[f64],
        acc: &[f64],
        mag: Option<&[f64]>,
        n: usize,
        mut out_6d: Option<&mut [f64]>,
        mut out_9d: Option<&mut [f64]>,
        mut out_delta: Option<&mut [f64]>,
    ) {
        assert!(gyr.len() >= 3 * n);
        assert!(acc.len() >= 3 * n);
        if let Some(m) = mag {
            assert!(m.len() >= 3 * n);
        }
        if let Some(ref o) = out_6d {
            assert!(o.len() >= 4 * n);
        }
        if let Some(ref o) = out_9d {
            assert!(o.len() >= 4 * n);
        }
        if let Some(ref o) = out_delta {
            assert!(o.len() >= n);
        }

        for i in 0..n {
            let g = [gyr[3 * i], gyr[3 * i + 1], gyr[3 * i + 2]];
            let a = [acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]];
            if let Some(m) = mag {
                let mv = [m[3 * i], m[3 * i + 1], m[3 * i + 2]];
                self.update(g, a, mv);
            } else {
                self.update_6d(g, a);
            }
            let need_q6 = out_6d.is_some() || out_9d.is_some();
            if need_q6 {
                let q6 = self.get_quat_6d();
                if let Some(o) = out_6d.as_deref_mut() {
                    o[4 * i..4 * i + 4].copy_from_slice(&q6);
                }
                if let Some(o) = out_9d.as_deref_mut() {
                    let q9 = quat_apply_delta(&q6, self.state.delta);
                    o[4 * i..4 * i + 4].copy_from_slice(&q9);
                }
            }
            if let Some(o) = out_delta.as_deref_mut() {
                o[i] = self.state.delta;
            }
        }
    }

    #[inline]
    pub fn get_quat_3d(&self) -> [f64; 4] {
        self.state.gyr_quat
    }

    #[inline]
    pub fn get_quat_6d(&self) -> [f64; 4] {
        quat_multiply(&self.state.acc_quat, &self.state.gyr_quat)
    }

    #[inline]
    pub fn get_quat_9d(&self) -> [f64; 4] {
        let q6 = quat_multiply(&self.state.acc_quat, &self.state.gyr_quat);
        quat_apply_delta(&q6, self.state.delta)
    }

    #[inline]
    pub fn get_delta(&self) -> f64 {
        self.state.delta
    }

    pub fn set_tau_acc(&mut self, tau_acc: f64) {
        if self.params.tau_acc == tau_acc {
            return;
        }
        self.params.tau_acc = tau_acc;
        let (new_b, new_a) = filter_coeffs(self.params.tau_acc, self.coeffs.acc_ts);
        filter_adapt_state_for_coeff_change(
            &self.state.last_acc_lp,
            &self.coeffs.acc_lp_b,
            &self.coeffs.acc_lp_a,
            &new_b,
            &new_a,
            &mut self.state.acc_lp_state,
        );
        self.coeffs.acc_lp_b = new_b;
        self.coeffs.acc_lp_a = new_a;
    }

    pub fn set_tau_mag(&mut self, tau_mag: f64) {
        self.params.tau_mag = tau_mag;
        self.coeffs.k_mag = gain_from_tau(self.params.tau_mag, self.coeffs.mag_ts);
    }

    pub fn get_params(&self) -> &BasicVqfParams {
        &self.params
    }

    pub fn get_coeffs(&self) -> &BasicVqfCoeffs {
        &self.coeffs
    }

    pub fn get_state(&self) -> &BasicVqfState {
        &self.state
    }

    pub fn set_state(&mut self, state: BasicVqfState) {
        self.state = state;
    }
}

// ---------------------------------------------------------------------------
// Full VQF (with motion & rest gyro bias estimation + mag dist rejection)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct VqfParams {
    pub tau_acc: f64,
    pub tau_mag: f64,
    pub motion_bias_est_enabled: bool,
    pub rest_bias_est_enabled: bool,
    pub mag_dist_rejection_enabled: bool,
    pub bias_sigma_init: f64,
    pub bias_forgetting_time: f64,
    pub bias_clip: f64,
    pub bias_sigma_motion: f64,
    pub bias_vertical_forgetting_factor: f64,
    pub bias_sigma_rest: f64,
    pub rest_min_t: f64,
    pub rest_filter_tau: f64,
    pub rest_th_gyr: f64,
    pub rest_th_acc: f64,
    pub mag_current_tau: f64,
    pub mag_ref_tau: f64,
    pub mag_norm_th: f64,
    pub mag_dip_th: f64,
    pub mag_new_time: f64,
    pub mag_new_first_time: f64,
    pub mag_new_min_gyr: f64,
    pub mag_min_undisturbed_time: f64,
    pub mag_max_rejection_time: f64,
    pub mag_rejection_factor: f64,
}

impl Default for VqfParams {
    fn default() -> Self {
        Self {
            tau_acc: 3.0,
            tau_mag: 9.0,
            motion_bias_est_enabled: true,
            rest_bias_est_enabled: true,
            mag_dist_rejection_enabled: true,
            bias_sigma_init: 0.5,
            bias_forgetting_time: 100.0,
            bias_clip: 2.0,
            bias_sigma_motion: 0.1,
            bias_vertical_forgetting_factor: 0.0001,
            bias_sigma_rest: 0.03,
            rest_min_t: 1.5,
            rest_filter_tau: 0.5,
            rest_th_gyr: 2.0,
            rest_th_acc: 0.5,
            mag_current_tau: 0.05,
            mag_ref_tau: 20.0,
            mag_norm_th: 0.1,
            mag_dip_th: 10.0,
            mag_new_time: 20.0,
            mag_new_first_time: 5.0,
            mag_new_min_gyr: 20.0,
            mag_min_undisturbed_time: 0.5,
            mag_max_rejection_time: 60.0,
            mag_rejection_factor: 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VqfState {
    pub gyr_quat: [f64; 4],
    pub acc_quat: [f64; 4],
    pub delta: f64,
    pub rest_detected: bool,
    pub mag_dist_detected: bool,

    pub last_acc_lp: [f64; 3],
    pub acc_lp_state: [f64; 6],
    pub last_acc_corr_angular_rate: f64,

    pub k_mag_init: f64,
    pub last_mag_dis_angle: f64,
    pub last_mag_corr_angular_rate: f64,

    pub bias: [f64; 3],
    pub bias_p: [f64; 9],

    pub motion_bias_est_r_lp_state: [f64; 18],
    pub motion_bias_est_bias_lp_state: [f64; 4],

    pub rest_last_squared_deviations: [f64; 2],
    pub rest_t: f64,
    pub rest_last_gyr_lp: [f64; 3],
    pub rest_gyr_lp_state: [f64; 6],
    pub rest_last_acc_lp: [f64; 3],
    pub rest_acc_lp_state: [f64; 6],

    pub mag_ref_norm: f64,
    pub mag_ref_dip: f64,
    pub mag_undisturbed_t: f64,
    pub mag_reject_t: f64,
    pub mag_candidate_norm: f64,
    pub mag_candidate_dip: f64,
    pub mag_candidate_t: f64,
    pub mag_norm_dip: [f64; 2],
    pub mag_norm_dip_lp_state: [f64; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct VqfCoeffs {
    pub gyr_ts: f64,
    pub acc_ts: f64,
    pub mag_ts: f64,
    pub acc_lp_b: [f64; 3],
    pub acc_lp_a: [f64; 2],
    pub k_mag: f64,
    pub bias_p0: f64,
    pub bias_v: f64,
    pub bias_motion_w: f64,
    pub bias_vertical_w: f64,
    pub bias_rest_w: f64,
    pub rest_gyr_lp_b: [f64; 3],
    pub rest_gyr_lp_a: [f64; 2],
    pub rest_acc_lp_b: [f64; 3],
    pub rest_acc_lp_a: [f64; 2],
    pub k_mag_ref: f64,
    pub mag_norm_dip_lp_b: [f64; 3],
    pub mag_norm_dip_lp_a: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Vqf {
    params: VqfParams,
    state: VqfState,
    coeffs: VqfCoeffs,
}

impl Vqf {
    pub fn new(gyr_ts: f64) -> Self {
        Self::with_params_and_rates(VqfParams::default(), gyr_ts, -1.0, -1.0)
    }

    pub fn with_params(params: VqfParams, gyr_ts: f64) -> Self {
        Self::with_params_and_rates(params, gyr_ts, -1.0, -1.0)
    }

    pub fn with_params_and_rates(params: VqfParams, gyr_ts: f64, acc_ts: f64, mag_ts: f64) -> Self {
        let acc_ts = if acc_ts > 0.0 { acc_ts } else { gyr_ts };
        let mag_ts = if mag_ts > 0.0 { mag_ts } else { gyr_ts };
        assert!(gyr_ts > 0.0);
        assert!(acc_ts > 0.0);
        assert!(mag_ts > 0.0);

        let (acc_lp_b, acc_lp_a) = filter_coeffs(params.tau_acc, acc_ts);
        let k_mag = gain_from_tau(params.tau_mag, mag_ts);

        let bias_p0 = square(params.bias_sigma_init * 100.0);
        let bias_v = square(0.1 * 100.0) * acc_ts / params.bias_forgetting_time;

        let p_motion = square(params.bias_sigma_motion * 100.0);
        let bias_motion_w = square(p_motion) / bias_v + p_motion;
        let bias_vertical_w =
            bias_motion_w / cpp_max(params.bias_vertical_forgetting_factor, 1e-10);

        let p_rest = square(params.bias_sigma_rest * 100.0);
        let bias_rest_w = square(p_rest) / bias_v + p_rest;

        let (rest_gyr_lp_b, rest_gyr_lp_a) = filter_coeffs(params.rest_filter_tau, gyr_ts);
        let (rest_acc_lp_b, rest_acc_lp_a) = filter_coeffs(params.rest_filter_tau, acc_ts);

        let k_mag_ref = gain_from_tau(params.mag_ref_tau, mag_ts);
        let (mag_norm_dip_lp_b, mag_norm_dip_lp_a) = if params.mag_current_tau > 0.0 {
            filter_coeffs(params.mag_current_tau, mag_ts)
        } else {
            ([f64::NAN; 3], [f64::NAN; 2])
        };

        let coeffs = VqfCoeffs {
            gyr_ts,
            acc_ts,
            mag_ts,
            acc_lp_b,
            acc_lp_a,
            k_mag,
            bias_p0,
            bias_v,
            bias_motion_w,
            bias_vertical_w,
            bias_rest_w,
            rest_gyr_lp_b,
            rest_gyr_lp_a,
            rest_acc_lp_b,
            rest_acc_lp_a,
            k_mag_ref,
            mag_norm_dip_lp_b,
            mag_norm_dip_lp_a,
        };

        let state = Self::initial_state(&params, &coeffs);
        Self {
            params,
            state,
            coeffs,
        }
    }

    fn initial_state(params: &VqfParams, coeffs: &VqfCoeffs) -> VqfState {
        VqfState {
            gyr_quat: quat_identity(),
            acc_quat: quat_identity(),
            delta: 0.0,
            rest_detected: false,
            mag_dist_detected: true,
            last_acc_lp: [0.0; 3],
            acc_lp_state: [f64::NAN; 6],
            last_acc_corr_angular_rate: 0.0,
            k_mag_init: 1.0,
            last_mag_dis_angle: 0.0,
            last_mag_corr_angular_rate: 0.0,
            bias: [0.0; 3],
            bias_p: matrix3_scaled_identity(coeffs.bias_p0),
            motion_bias_est_r_lp_state: [f64::NAN; 18],
            motion_bias_est_bias_lp_state: [f64::NAN; 4],
            rest_last_squared_deviations: [0.0; 2],
            rest_t: 0.0,
            rest_last_gyr_lp: [0.0; 3],
            rest_gyr_lp_state: [f64::NAN; 6],
            rest_last_acc_lp: [0.0; 3],
            rest_acc_lp_state: [f64::NAN; 6],
            mag_ref_norm: 0.0,
            mag_ref_dip: 0.0,
            mag_undisturbed_t: 0.0,
            mag_reject_t: params.mag_max_rejection_time,
            mag_candidate_norm: -1.0,
            mag_candidate_dip: 0.0,
            mag_candidate_t: 0.0,
            mag_norm_dip: [0.0; 2],
            mag_norm_dip_lp_state: [f64::NAN; 4],
        }
    }

    pub fn reset_state(&mut self) {
        self.state = Self::initial_state(&self.params, &self.coeffs);
    }

    pub fn update_gyr(&mut self, gyr: [f64; 3]) {
        if self.params.rest_bias_est_enabled || self.params.mag_dist_rejection_enabled {
            filter_vec(
                &gyr,
                self.params.rest_filter_tau,
                self.coeffs.gyr_ts,
                &self.coeffs.rest_gyr_lp_b,
                &self.coeffs.rest_gyr_lp_a,
                &mut self.state.rest_gyr_lp_state,
                &mut self.state.rest_last_gyr_lp,
            );

            self.state.rest_last_squared_deviations[0] =
                square(gyr[0] - self.state.rest_last_gyr_lp[0])
                    + square(gyr[1] - self.state.rest_last_gyr_lp[1])
                    + square(gyr[2] - self.state.rest_last_gyr_lp[2]);

            let bias_clip = self.params.bias_clip * (PI / 180.0);
            if self.state.rest_last_squared_deviations[0]
                >= square(self.params.rest_th_gyr * (PI / 180.0))
                || self.state.rest_last_gyr_lp[0].abs() > bias_clip
                || self.state.rest_last_gyr_lp[1].abs() > bias_clip
                || self.state.rest_last_gyr_lp[2].abs() > bias_clip
            {
                self.state.rest_t = 0.0;
                self.state.rest_detected = false;
            }
        }

        let gyr_no_bias = [
            gyr[0] - self.state.bias[0],
            gyr[1] - self.state.bias[1],
            gyr[2] - self.state.bias[2],
        ];

        let gyr_norm = norm(&gyr_no_bias);
        let angle = gyr_norm * self.coeffs.gyr_ts;
        if gyr_norm > EPS {
            let c = (angle / 2.0).cos();
            let s = (angle / 2.0).sin() / gyr_norm;
            let gyr_step_quat = [
                c,
                s * gyr_no_bias[0],
                s * gyr_no_bias[1],
                s * gyr_no_bias[2],
            ];
            self.state.gyr_quat = quat_multiply(&self.state.gyr_quat, &gyr_step_quat);
            normalize(&mut self.state.gyr_quat);
        }
    }

    pub fn update_acc(&mut self, acc: [f64; 3]) {
        if acc[0] == 0.0 && acc[1] == 0.0 && acc[2] == 0.0 {
            return;
        }

        if self.params.rest_bias_est_enabled {
            filter_vec(
                &acc,
                self.params.rest_filter_tau,
                self.coeffs.acc_ts,
                &self.coeffs.rest_acc_lp_b,
                &self.coeffs.rest_acc_lp_a,
                &mut self.state.rest_acc_lp_state,
                &mut self.state.rest_last_acc_lp,
            );

            self.state.rest_last_squared_deviations[1] =
                square(acc[0] - self.state.rest_last_acc_lp[0])
                    + square(acc[1] - self.state.rest_last_acc_lp[1])
                    + square(acc[2] - self.state.rest_last_acc_lp[2]);

            if self.state.rest_last_squared_deviations[1] >= square(self.params.rest_th_acc) {
                self.state.rest_t = 0.0;
                self.state.rest_detected = false;
            } else {
                self.state.rest_t += self.coeffs.acc_ts;
                if self.state.rest_t >= self.params.rest_min_t {
                    self.state.rest_detected = true;
                }
            }
        }

        let acc_earth = quat_rotate(&self.state.gyr_quat, &acc);
        filter_vec(
            &acc_earth,
            self.params.tau_acc,
            self.coeffs.acc_ts,
            &self.coeffs.acc_lp_b,
            &self.coeffs.acc_lp_a,
            &mut self.state.acc_lp_state,
            &mut self.state.last_acc_lp,
        );

        let mut acc_earth = quat_rotate(&self.state.acc_quat, &self.state.last_acc_lp);
        normalize(&mut acc_earth);

        let q_w = ((acc_earth[2] + 1.0) / 2.0).sqrt();
        let acc_corr_quat = if q_w > 1e-6 {
            [
                q_w,
                0.5 * acc_earth[1] / q_w,
                -0.5 * acc_earth[0] / q_w,
                0.0,
            ]
        } else {
            [0.0, 1.0, 0.0, 0.0]
        };
        self.state.acc_quat = quat_multiply(&acc_corr_quat, &self.state.acc_quat);
        normalize(&mut self.state.acc_quat);

        self.state.last_acc_corr_angular_rate = acc_earth[2].acos() / self.coeffs.acc_ts;

        if self.params.motion_bias_est_enabled || self.params.rest_bias_est_enabled {
            let bias_clip = self.params.bias_clip * (PI / 180.0);

            let acc_gyr_quat = self.get_quat_6d();
            let mut r = [
                1.0 - 2.0 * square(acc_gyr_quat[2]) - 2.0 * square(acc_gyr_quat[3]),
                2.0 * (acc_gyr_quat[2] * acc_gyr_quat[1] - acc_gyr_quat[0] * acc_gyr_quat[3]),
                2.0 * (acc_gyr_quat[0] * acc_gyr_quat[2] + acc_gyr_quat[3] * acc_gyr_quat[1]),
                2.0 * (acc_gyr_quat[0] * acc_gyr_quat[3] + acc_gyr_quat[2] * acc_gyr_quat[1]),
                1.0 - 2.0 * square(acc_gyr_quat[1]) - 2.0 * square(acc_gyr_quat[3]),
                2.0 * (acc_gyr_quat[2] * acc_gyr_quat[3] - acc_gyr_quat[1] * acc_gyr_quat[0]),
                2.0 * (acc_gyr_quat[3] * acc_gyr_quat[1] - acc_gyr_quat[0] * acc_gyr_quat[2]),
                2.0 * (acc_gyr_quat[0] * acc_gyr_quat[1] + acc_gyr_quat[3] * acc_gyr_quat[2]),
                1.0 - 2.0 * square(acc_gyr_quat[1]) - 2.0 * square(acc_gyr_quat[2]),
            ];

            let mut bias_lp = [
                r[0] * self.state.bias[0] + r[1] * self.state.bias[1] + r[2] * self.state.bias[2],
                r[3] * self.state.bias[0] + r[4] * self.state.bias[1] + r[5] * self.state.bias[2],
            ];

            filter_vec_in_place(
                &mut r,
                self.params.tau_acc,
                self.coeffs.acc_ts,
                &self.coeffs.acc_lp_b,
                &self.coeffs.acc_lp_a,
                &mut self.state.motion_bias_est_r_lp_state,
            );
            filter_vec_in_place(
                &mut bias_lp,
                self.params.tau_acc,
                self.coeffs.acc_ts,
                &self.coeffs.acc_lp_b,
                &self.coeffs.acc_lp_a,
                &mut self.state.motion_bias_est_bias_lp_state,
            );

            let w: [f64; 3];
            let mut e = [0.0; 3];
            if self.state.rest_detected && self.params.rest_bias_est_enabled {
                e[0] = self.state.rest_last_gyr_lp[0] - self.state.bias[0];
                e[1] = self.state.rest_last_gyr_lp[1] - self.state.bias[1];
                e[2] = self.state.rest_last_gyr_lp[2] - self.state.bias[2];
                r = matrix3_scaled_identity(1.0);
                w = [self.coeffs.bias_rest_w; 3];
            } else if self.params.motion_bias_est_enabled {
                e[0] = -acc_earth[1] / self.coeffs.acc_ts + bias_lp[0]
                    - r[0] * self.state.bias[0]
                    - r[1] * self.state.bias[1]
                    - r[2] * self.state.bias[2];
                e[1] = acc_earth[0] / self.coeffs.acc_ts + bias_lp[1]
                    - r[3] * self.state.bias[0]
                    - r[4] * self.state.bias[1]
                    - r[5] * self.state.bias[2];
                e[2] = -r[6] * self.state.bias[0]
                    - r[7] * self.state.bias[1]
                    - r[8] * self.state.bias[2];
                w = [
                    self.coeffs.bias_motion_w,
                    self.coeffs.bias_motion_w,
                    self.coeffs.bias_vertical_w,
                ];
            } else {
                w = [-1.0; 3];
            }

            if self.state.bias_p[0] < self.coeffs.bias_p0 {
                self.state.bias_p[0] += self.coeffs.bias_v;
            }
            if self.state.bias_p[4] < self.coeffs.bias_p0 {
                self.state.bias_p[4] += self.coeffs.bias_v;
            }
            if self.state.bias_p[8] < self.coeffs.bias_p0 {
                self.state.bias_p[8] += self.coeffs.bias_v;
            }

            if w[0] >= 0.0 {
                #[cfg(feature = "rattle")]
                {
                    let mode = crate::rattle_bridge::current_mode();
                    if mode != crate::rattle_bridge::RattleMode::Rust {
                        crate::rattle_bridge::kalman_bias_step(
                            mode,
                            &r,
                            &w,
                            &e,
                            &mut self.state.bias,
                            &mut self.state.bias_p,
                            bias_clip,
                        );
                    } else {
                        clip(&mut e, -bias_clip, bias_clip);
                        let mut k = matrix3_multiply_tps_second(&self.state.bias_p, &r);
                        k = matrix3_multiply(&r, &k);
                        k[0] += w[0];
                        k[4] += w[1];
                        k[8] += w[2];
                        let (_, inv_k) = matrix3_inv(&k);
                        k = matrix3_multiply_tps_first(&r, &inv_k);
                        k = matrix3_multiply(&self.state.bias_p, &k);
                        self.state.bias[0] += k[0] * e[0] + k[1] * e[1] + k[2] * e[2];
                        self.state.bias[1] += k[3] * e[0] + k[4] * e[1] + k[5] * e[2];
                        self.state.bias[2] += k[6] * e[0] + k[7] * e[1] + k[8] * e[2];
                        k = matrix3_multiply(&k, &r);
                        k = matrix3_multiply(&k, &self.state.bias_p);
                        for i in 0..9 {
                            self.state.bias_p[i] -= k[i];
                        }
                        clip(&mut self.state.bias, -bias_clip, bias_clip);
                    }
                }
                #[cfg(not(feature = "rattle"))]
                {
                    clip(&mut e, -bias_clip, bias_clip);

                    let mut k = matrix3_multiply_tps_second(&self.state.bias_p, &r);
                    k = matrix3_multiply(&r, &k);
                    k[0] += w[0];
                    k[4] += w[1];
                    k[8] += w[2];
                    let (_, inv_k) = matrix3_inv(&k);
                    k = matrix3_multiply_tps_first(&r, &inv_k);
                    k = matrix3_multiply(&self.state.bias_p, &k);

                    self.state.bias[0] += k[0] * e[0] + k[1] * e[1] + k[2] * e[2];
                    self.state.bias[1] += k[3] * e[0] + k[4] * e[1] + k[5] * e[2];
                    self.state.bias[2] += k[6] * e[0] + k[7] * e[1] + k[8] * e[2];

                    k = matrix3_multiply(&k, &r);
                    k = matrix3_multiply(&k, &self.state.bias_p);
                    for i in 0..9 {
                        self.state.bias_p[i] -= k[i];
                    }

                    clip(&mut self.state.bias, -bias_clip, bias_clip);
                }
            }
        }
    }

    pub fn update_mag(&mut self, mag: [f64; 3]) {
        if mag[0] == 0.0 && mag[1] == 0.0 && mag[2] == 0.0 {
            return;
        }

        let acc_gyr_quat = self.get_quat_6d();
        let mag_earth = quat_rotate(&acc_gyr_quat, &mag);

        if self.params.mag_dist_rejection_enabled {
            self.state.mag_norm_dip[0] = norm(&mag_earth);
            self.state.mag_norm_dip[1] = -(mag_earth[2] / self.state.mag_norm_dip[0]).asin();

            if self.params.mag_current_tau > 0.0 {
                filter_vec_in_place(
                    &mut self.state.mag_norm_dip,
                    self.params.mag_current_tau,
                    self.coeffs.mag_ts,
                    &self.coeffs.mag_norm_dip_lp_b,
                    &self.coeffs.mag_norm_dip_lp_a,
                    &mut self.state.mag_norm_dip_lp_state,
                );
            }

            if (self.state.mag_norm_dip[0] - self.state.mag_ref_norm).abs()
                < self.params.mag_norm_th * self.state.mag_ref_norm
                && (self.state.mag_norm_dip[1] - self.state.mag_ref_dip).abs()
                    < self.params.mag_dip_th * (PI / 180.0)
            {
                self.state.mag_undisturbed_t += self.coeffs.mag_ts;
                if self.state.mag_undisturbed_t >= self.params.mag_min_undisturbed_time {
                    self.state.mag_dist_detected = false;
                    self.state.mag_ref_norm += self.coeffs.k_mag_ref
                        * (self.state.mag_norm_dip[0] - self.state.mag_ref_norm);
                    self.state.mag_ref_dip += self.coeffs.k_mag_ref
                        * (self.state.mag_norm_dip[1] - self.state.mag_ref_dip);
                }
            } else {
                self.state.mag_undisturbed_t = 0.0;
                self.state.mag_dist_detected = true;
            }

            if (self.state.mag_norm_dip[0] - self.state.mag_candidate_norm).abs()
                < self.params.mag_norm_th * self.state.mag_candidate_norm
                && (self.state.mag_norm_dip[1] - self.state.mag_candidate_dip).abs()
                    < self.params.mag_dip_th * (PI / 180.0)
            {
                if norm(&self.state.rest_last_gyr_lp) >= self.params.mag_new_min_gyr * (PI / 180.0)
                {
                    self.state.mag_candidate_t += self.coeffs.mag_ts;
                }
                self.state.mag_candidate_norm += self.coeffs.k_mag_ref
                    * (self.state.mag_norm_dip[0] - self.state.mag_candidate_norm);
                self.state.mag_candidate_dip += self.coeffs.k_mag_ref
                    * (self.state.mag_norm_dip[1] - self.state.mag_candidate_dip);

                if self.state.mag_dist_detected
                    && (self.state.mag_candidate_t >= self.params.mag_new_time
                        || (self.state.mag_ref_norm == 0.0
                            && self.state.mag_candidate_t >= self.params.mag_new_first_time))
                {
                    self.state.mag_ref_norm = self.state.mag_candidate_norm;
                    self.state.mag_ref_dip = self.state.mag_candidate_dip;
                    self.state.mag_dist_detected = false;
                    self.state.mag_undisturbed_t = self.params.mag_min_undisturbed_time;
                }
            } else {
                self.state.mag_candidate_t = 0.0;
                self.state.mag_candidate_norm = self.state.mag_norm_dip[0];
                self.state.mag_candidate_dip = self.state.mag_norm_dip[1];
            }
        }

        self.state.last_mag_dis_angle = mag_earth[0].atan2(mag_earth[1]) - self.state.delta;
        if self.state.last_mag_dis_angle > PI {
            self.state.last_mag_dis_angle -= 2.0 * PI;
        } else if self.state.last_mag_dis_angle < -PI {
            self.state.last_mag_dis_angle += 2.0 * PI;
        }

        let mut k = self.coeffs.k_mag;
        if self.params.mag_dist_rejection_enabled {
            if self.state.mag_dist_detected {
                if self.state.mag_reject_t <= self.params.mag_max_rejection_time {
                    self.state.mag_reject_t += self.coeffs.mag_ts;
                    k = 0.0;
                } else {
                    k /= self.params.mag_rejection_factor;
                }
            } else {
                self.state.mag_reject_t = cpp_max(
                    self.state.mag_reject_t - self.params.mag_rejection_factor * self.coeffs.mag_ts,
                    0.0,
                );
            }
        }

        if self.state.k_mag_init != 0.0 {
            if k < self.state.k_mag_init {
                k = self.state.k_mag_init;
            }
            self.state.k_mag_init = self.state.k_mag_init / (self.state.k_mag_init + 1.0);
            if self.state.k_mag_init * self.params.tau_mag < self.coeffs.mag_ts {
                self.state.k_mag_init = 0.0;
            }
        }

        self.state.delta += k * self.state.last_mag_dis_angle;
        self.state.last_mag_corr_angular_rate =
            k * self.state.last_mag_dis_angle / self.coeffs.mag_ts;

        if self.state.delta > PI {
            self.state.delta -= 2.0 * PI;
        } else if self.state.delta < -PI {
            self.state.delta += 2.0 * PI;
        }
    }

    #[inline]
    pub fn update_6d(&mut self, gyr: [f64; 3], acc: [f64; 3]) {
        self.update_gyr(gyr);
        self.update_acc(acc);
    }

    #[inline]
    pub fn update(&mut self, gyr: [f64; 3], acc: [f64; 3], mag: [f64; 3]) {
        self.update_gyr(gyr);
        self.update_acc(acc);
        self.update_mag(mag);
    }

    /// Slice-based batch update matching `VQF::updateBatch`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_batch(
        &mut self,
        gyr: &[f64],
        acc: &[f64],
        mag: Option<&[f64]>,
        n: usize,
        mut out_6d: Option<&mut [f64]>,
        mut out_9d: Option<&mut [f64]>,
        mut out_delta: Option<&mut [f64]>,
        mut out_bias: Option<&mut [f64]>,
        mut out_bias_sigma: Option<&mut [f64]>,
        mut out_rest: Option<&mut [bool]>,
        mut out_mag_dist: Option<&mut [bool]>,
    ) {
        assert!(gyr.len() >= 3 * n);
        assert!(acc.len() >= 3 * n);
        if let Some(m) = mag {
            assert!(m.len() >= 3 * n);
        }
        if let Some(ref o) = out_6d {
            assert!(o.len() >= 4 * n);
        }
        if let Some(ref o) = out_9d {
            assert!(o.len() >= 4 * n);
        }
        if let Some(ref o) = out_delta {
            assert!(o.len() >= n);
        }
        if let Some(ref o) = out_bias {
            assert!(o.len() >= 3 * n);
        }
        if let Some(ref o) = out_bias_sigma {
            assert!(o.len() >= n);
        }
        if let Some(ref o) = out_rest {
            assert!(o.len() >= n);
        }
        if let Some(ref o) = out_mag_dist {
            assert!(o.len() >= n);
        }

        for i in 0..n {
            let g = [gyr[3 * i], gyr[3 * i + 1], gyr[3 * i + 2]];
            let a = [acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]];
            if let Some(m) = mag {
                let mv = [m[3 * i], m[3 * i + 1], m[3 * i + 2]];
                self.update(g, a, mv);
            } else {
                self.update_6d(g, a);
            }
            if out_6d.is_some() || out_9d.is_some() {
                let q6 = self.get_quat_6d();
                if let Some(o) = out_6d.as_deref_mut() {
                    o[4 * i..4 * i + 4].copy_from_slice(&q6);
                }
                if let Some(o) = out_9d.as_deref_mut() {
                    let q9 = quat_apply_delta(&q6, self.state.delta);
                    o[4 * i..4 * i + 4].copy_from_slice(&q9);
                }
            }
            if let Some(o) = out_delta.as_deref_mut() {
                o[i] = self.state.delta;
            }
            if let Some(o) = out_bias.as_deref_mut() {
                o[3 * i..3 * i + 3].copy_from_slice(&self.state.bias);
            }
            if let Some(o) = out_bias_sigma.as_deref_mut() {
                o[i] = self.get_bias_sigma();
            }
            if let Some(o) = out_rest.as_deref_mut() {
                o[i] = self.state.rest_detected;
            }
            if let Some(o) = out_mag_dist.as_deref_mut() {
                o[i] = self.state.mag_dist_detected;
            }
        }
    }

    #[inline]
    pub fn get_quat_3d(&self) -> [f64; 4] {
        self.state.gyr_quat
    }

    #[inline]
    pub fn get_quat_6d(&self) -> [f64; 4] {
        quat_multiply(&self.state.acc_quat, &self.state.gyr_quat)
    }

    #[inline]
    pub fn get_quat_9d(&self) -> [f64; 4] {
        let q6 = quat_multiply(&self.state.acc_quat, &self.state.gyr_quat);
        quat_apply_delta(&q6, self.state.delta)
    }

    #[inline]
    pub fn get_delta(&self) -> f64 {
        self.state.delta
    }

    #[inline]
    pub fn get_bias_sigma(&self) -> f64 {
        let sum1 =
            self.state.bias_p[0].abs() + self.state.bias_p[1].abs() + self.state.bias_p[2].abs();
        let sum2 =
            self.state.bias_p[3].abs() + self.state.bias_p[4].abs() + self.state.bias_p[5].abs();
        let sum3 =
            self.state.bias_p[6].abs() + self.state.bias_p[7].abs() + self.state.bias_p[8].abs();
        let p = cpp_min(cpp_max(cpp_max(sum1, sum2), sum3), self.coeffs.bias_p0);
        p.sqrt() * (PI / 100.0 / 180.0)
    }

    #[inline]
    pub fn get_bias_estimate(&self) -> ([f64; 3], f64) {
        (self.state.bias, self.get_bias_sigma())
    }

    pub fn set_bias_estimate(&mut self, bias: [f64; 3], sigma: f64) {
        self.state.bias = bias;
        if sigma > 0.0 {
            let p = square(sigma * (180.0 * 100.0 / PI));
            self.state.bias_p = matrix3_scaled_identity(p);
        }
    }

    #[inline]
    pub fn get_rest_detected(&self) -> bool {
        self.state.rest_detected
    }

    #[inline]
    pub fn get_mag_dist_detected(&self) -> bool {
        self.state.mag_dist_detected
    }

    pub fn get_relative_rest_deviations(&self) -> [f64; 2] {
        [
            self.state.rest_last_squared_deviations[0].sqrt()
                / (self.params.rest_th_gyr * (PI / 180.0)),
            self.state.rest_last_squared_deviations[1].sqrt() / self.params.rest_th_acc,
        ]
    }

    #[inline]
    pub fn get_mag_ref_norm(&self) -> f64 {
        self.state.mag_ref_norm
    }

    #[inline]
    pub fn get_mag_ref_dip(&self) -> f64 {
        self.state.mag_ref_dip
    }

    pub fn set_mag_ref(&mut self, norm: f64, dip: f64) {
        self.state.mag_ref_norm = norm;
        self.state.mag_ref_dip = dip;
    }

    pub fn set_motion_bias_est_enabled(&mut self, enabled: bool) {
        if self.params.motion_bias_est_enabled == enabled {
            return;
        }
        self.params.motion_bias_est_enabled = enabled;
        self.state.motion_bias_est_r_lp_state = [f64::NAN; 18];
        self.state.motion_bias_est_bias_lp_state = [f64::NAN; 4];
    }

    pub fn set_rest_bias_est_enabled(&mut self, enabled: bool) {
        if self.params.rest_bias_est_enabled == enabled {
            return;
        }
        self.params.rest_bias_est_enabled = enabled;
        self.state.rest_detected = false;
        self.state.rest_last_squared_deviations = [0.0; 2];
        self.state.rest_t = 0.0;
        self.state.rest_last_gyr_lp = [0.0; 3];
        self.state.rest_gyr_lp_state = [f64::NAN; 6];
        self.state.rest_last_acc_lp = [0.0; 3];
        self.state.rest_acc_lp_state = [f64::NAN; 6];
    }

    pub fn set_mag_dist_rejection_enabled(&mut self, enabled: bool) {
        if self.params.mag_dist_rejection_enabled == enabled {
            return;
        }
        self.params.mag_dist_rejection_enabled = enabled;
        self.state.mag_dist_detected = true;
        self.state.mag_ref_norm = 0.0;
        self.state.mag_ref_dip = 0.0;
        self.state.mag_undisturbed_t = 0.0;
        self.state.mag_reject_t = self.params.mag_max_rejection_time;
        self.state.mag_candidate_norm = -1.0;
        self.state.mag_candidate_dip = 0.0;
        self.state.mag_candidate_t = 0.0;
        self.state.mag_norm_dip_lp_state = [f64::NAN; 4];
    }

    pub fn set_tau_acc(&mut self, tau_acc: f64) {
        if self.params.tau_acc == tau_acc {
            return;
        }
        self.params.tau_acc = tau_acc;
        let (new_b, new_a) = filter_coeffs(self.params.tau_acc, self.coeffs.acc_ts);
        filter_adapt_state_for_coeff_change(
            &self.state.last_acc_lp,
            &self.coeffs.acc_lp_b,
            &self.coeffs.acc_lp_a,
            &new_b,
            &new_a,
            &mut self.state.acc_lp_state,
        );

        let mut r = [0.0; 9];
        for (i, rv) in r.iter_mut().enumerate() {
            *rv = self.state.motion_bias_est_r_lp_state[2 * i];
        }
        filter_adapt_state_for_coeff_change(
            &r,
            &self.coeffs.acc_lp_b,
            &self.coeffs.acc_lp_a,
            &new_b,
            &new_a,
            &mut self.state.motion_bias_est_r_lp_state,
        );

        let mut bias_lp = [0.0; 2];
        for (i, bv) in bias_lp.iter_mut().enumerate() {
            *bv = self.state.motion_bias_est_bias_lp_state[2 * i];
        }
        filter_adapt_state_for_coeff_change(
            &bias_lp,
            &self.coeffs.acc_lp_b,
            &self.coeffs.acc_lp_a,
            &new_b,
            &new_a,
            &mut self.state.motion_bias_est_bias_lp_state,
        );

        self.coeffs.acc_lp_b = new_b;
        self.coeffs.acc_lp_a = new_a;
    }

    pub fn set_tau_mag(&mut self, tau_mag: f64) {
        self.params.tau_mag = tau_mag;
        self.coeffs.k_mag = gain_from_tau(self.params.tau_mag, self.coeffs.mag_ts);
    }

    pub fn set_rest_detection_thresholds(&mut self, th_gyr: f64, th_acc: f64) {
        self.params.rest_th_gyr = th_gyr;
        self.params.rest_th_acc = th_acc;
    }

    pub fn get_params(&self) -> &VqfParams {
        &self.params
    }

    pub fn get_coeffs(&self) -> &VqfCoeffs {
        &self.coeffs
    }

    pub fn get_state(&self) -> &VqfState {
        &self.state
    }

    pub fn set_state(&mut self, state: VqfState) {
        self.state = state;
    }
}

/// Stateless slice-based batch entry point for `BasicVqf` over row-major `3*n` IMU arrays.
pub fn run_basic_vqf_batch(
    ts: f64,
    gyr: &[f64],
    acc: &[f64],
    mag: Option<&[f64]>,
    n: usize,
    out_6d: &mut [f64],
    out_9d: &mut [f64],
    out_delta: &mut [f64],
) {
    let mut filter = BasicVqf::new(ts);
    filter.update_batch(
        gyr,
        acc,
        mag,
        n,
        Some(out_6d),
        Some(out_9d),
        Some(out_delta),
    );
}

/// Stateless slice-based batch entry point for full `Vqf` over row-major `3*n` IMU arrays.
#[allow(clippy::too_many_arguments)]
pub fn run_vqf_batch(
    ts: f64,
    gyr: &[f64],
    acc: &[f64],
    mag: Option<&[f64]>,
    n: usize,
    out_6d: &mut [f64],
    out_9d: &mut [f64],
    out_delta: &mut [f64],
    out_bias: &mut [f64],
    out_bias_sigma: &mut [f64],
    out_rest: &mut [bool],
    out_mag_dist: &mut [bool],
) -> (f64, f64) {
    let mut filter = Vqf::new(ts);
    filter.update_batch(
        gyr,
        acc,
        mag,
        n,
        Some(out_6d),
        Some(out_9d),
        Some(out_delta),
        Some(out_bias),
        Some(out_bias_sigma),
        Some(out_rest),
        Some(out_mag_dist),
    );
    (filter.get_mag_ref_norm(), filter.get_mag_ref_dip())
}

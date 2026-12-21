use std::fs;
use std::path::PathBuf;

use vqf_gedk::dsp::{BasicVqf, Vqf};
use vqf_gedk::ui::VqfView;

const TS: f64 = 0.01;
const DEG_PER_RAD: f64 = 180.0 / vqf_gedk::dsp::PI;

struct SuiteSpec {
    name: &'static str,
    frames: usize,
    expected_mag_ref_norm: f64,
    expected_mag_ref_dip_deg: f64,
    expected_rest_frames: usize,
    expected_mag_dist_frames: usize,
}

const SUITES: [SuiteSpec; 4] = [
    SuiteSpec {
        name: "motion_6d_9d",
        frames: 4096,
        expected_mag_ref_norm: 49.374_671_453_004_53,
        expected_mag_ref_dip_deg: 63.046_640_335_701_51,
        expected_rest_frames: 778,
        expected_mag_dist_frames: 1841,
    },
    SuiteSpec {
        name: "silence_zero",
        frames: 1024,
        expected_mag_ref_norm: 0.0,
        expected_mag_ref_dip_deg: 0.0,
        expected_rest_frames: 0,
        expected_mag_dist_frames: 1024,
    },
    SuiteSpec {
        name: "extreme_impulse",
        frames: 1024,
        expected_mag_ref_norm: 47.244_047_244_070_86,
        expected_mag_ref_dip_deg: 62.931_176_588_100_03,
        expected_rest_frames: 0,
        expected_mag_dist_frames: 723,
    },
    SuiteSpec {
        name: "long_horizon_50k",
        frames: 50000,
        expected_mag_ref_norm: 49.356_302_481_747_96,
        expected_mag_ref_dip_deg: 63.063_982_620_067_92,
        expected_rest_frames: 3916,
        expected_mag_dist_frames: 3876,
    },
];

fn oracle_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
}

fn read_f64_le(path: &PathBuf, expected_elems: usize) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(
        bytes.len(),
        expected_elems * 8,
        "unexpected byte length for {}",
        path.display()
    );
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    let to_ordered = |x: f64| -> i64 {
        let bits = x.to_bits() as i64;
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    let oa = to_ordered(a);
    let ob = to_ordered(b);
    oa.abs_diff(ob)
}

fn quat_norm(q: &[f64]) -> f64 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt()
}

fn load_inputs(suite: &SuiteSpec) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let path = oracle_root()
        .join("inputs")
        .join(format!("{}.bin", suite.name));
    let raw = read_f64_le(&path, 9 * suite.frames);
    let mut gyr = vec![0.0; 3 * suite.frames];
    let mut acc = vec![0.0; 3 * suite.frames];
    let mut mag = vec![0.0; 3 * suite.frames];
    for i in 0..suite.frames {
        gyr[3 * i..3 * i + 3].copy_from_slice(&raw[9 * i..9 * i + 3]);
        acc[3 * i..3 * i + 3].copy_from_slice(&raw[9 * i + 3..9 * i + 6]);
        mag[3 * i..3 * i + 3].copy_from_slice(&raw[9 * i + 6..9 * i + 9]);
    }
    (gyr, acc, mag)
}

#[derive(Default)]
struct DiffStats {
    max_ulp: u64,
    max_abs: f64,
    mismatches: usize,
    nonfinite: usize,
    q6d_norm_min: f64,
    q6d_norm_max: f64,
    q9d_norm_min: f64,
    q9d_norm_max: f64,
}

impl DiffStats {
    fn new() -> Self {
        Self {
            q6d_norm_min: f64::INFINITY,
            q6d_norm_max: f64::NEG_INFINITY,
            q9d_norm_min: f64::INFINITY,
            q9d_norm_max: f64::NEG_INFINITY,
            ..Self::default()
        }
    }

    fn record(&mut self, got: f64, want: f64) {
        if !got.is_finite() {
            self.nonfinite += 1;
        }
        let ulp = ulp_diff_f64(got, want);
        if ulp != 0 {
            self.mismatches += 1;
            if ulp > self.max_ulp {
                self.max_ulp = ulp;
            }
            let err = (got - want).abs();
            if err > self.max_abs {
                self.max_abs = err;
            }
        }
    }

    fn record_norms(&mut self, q6: &[f64], q9: &[f64]) {
        let n6 = quat_norm(q6);
        let n9 = quat_norm(q9);
        self.q6d_norm_min = self.q6d_norm_min.min(n6);
        self.q6d_norm_max = self.q6d_norm_max.max(n6);
        self.q9d_norm_min = self.q9d_norm_min.min(n9);
        self.q9d_norm_max = self.q9d_norm_max.max(n9);
    }
}

fn verify_basic_suite(suite: &SuiteSpec) {
    let n = suite.frames;
    let (gyr, acc, mag) = load_inputs(suite);
    let golden_path = oracle_root()
        .join("golden")
        .join(format!("basic_{}.bin", suite.name));
    let golden = read_f64_le(&golden_path, 9 * n);

    let mut q6d = vec![0.0; 4 * n];
    let mut q9d = vec![0.0; 4 * n];
    let mut delta = vec![0.0; n];

    let mut batch = BasicVqf::new(TS);
    batch.update_batch(
        &gyr,
        &acc,
        Some(&mag),
        n,
        Some(&mut q6d),
        Some(&mut q9d),
        Some(&mut delta),
    );

    let mut stream = BasicVqf::new(TS);
    let mut stream_mismatches = 0usize;
    let mut stats = DiffStats::new();

    for i in 0..n {
        let g = [gyr[3 * i], gyr[3 * i + 1], gyr[3 * i + 2]];
        let a = [acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]];
        let m = [mag[3 * i], mag[3 * i + 1], mag[3 * i + 2]];
        stream.update(g, a, m);

        let sq6 = stream.get_quat_6d();
        let sq9 = stream.get_quat_9d();
        let sdel = stream.get_delta();
        for k in 0..4 {
            if sq6[k].to_bits() != q6d[4 * i + k].to_bits()
                || sq9[k].to_bits() != q9d[4 * i + k].to_bits()
            {
                stream_mismatches += 1;
            }
            stats.record(q6d[4 * i + k], golden[9 * i + k]);
            stats.record(q9d[4 * i + k], golden[9 * i + 4 + k]);
        }
        if sdel.to_bits() != delta[i].to_bits() {
            stream_mismatches += 1;
        }
        stats.record(delta[i], golden[9 * i + 8]);
        stats.record_norms(&q6d[4 * i..4 * i + 4], &q9d[4 * i..4 * i + 4]);
    }

    println!(
        "PARITY basic_{:<17} frames={:<5} max_ulp={:<4} max_abs={:.3e} mismatches={:<6} nonfinite={} stream_mm={} q6_err={:.3e} q9_err={:.3e}",
        suite.name,
        n,
        stats.max_ulp,
        stats.max_abs,
        stats.mismatches,
        stats.nonfinite,
        stream_mismatches,
        (stats.q6d_norm_min - 1.0)
            .abs()
            .max((stats.q6d_norm_max - 1.0).abs()),
        (stats.q9d_norm_min - 1.0)
            .abs()
            .max((stats.q9d_norm_max - 1.0).abs()),
    );

    assert_eq!(
        stats.nonfinite, 0,
        "basic_{} had non-finite outputs",
        suite.name
    );
    assert_eq!(
        stream_mismatches, 0,
        "basic_{} streaming vs batch mismatch",
        suite.name
    );
    assert!(
        (stats.q6d_norm_min - 1.0).abs() <= 1e-14 && (stats.q6d_norm_max - 1.0).abs() <= 1e-14,
        "basic_{} q6d norm out of bounds: [{}, {}]",
        suite.name,
        stats.q6d_norm_min,
        stats.q6d_norm_max
    );
    assert!(
        (stats.q9d_norm_min - 1.0).abs() <= 1e-14 && (stats.q9d_norm_max - 1.0).abs() <= 1e-14,
        "basic_{} q9d norm out of bounds: [{}, {}]",
        suite.name,
        stats.q9d_norm_min,
        stats.q9d_norm_max
    );
    assert_eq!(
        stats.mismatches, 0,
        "basic_{} not 0 ULP bit-exact: max_ulp={} max_abs={:.3e} mismatches={}",
        suite.name, stats.max_ulp, stats.max_abs, stats.mismatches
    );
}

fn verify_vqf_suite(suite: &SuiteSpec) {
    let n = suite.frames;
    let (gyr, acc, mag) = load_inputs(suite);
    let golden_path = oracle_root()
        .join("golden")
        .join(format!("vqf_{}.bin", suite.name));
    let golden = read_f64_le(&golden_path, 15 * n);

    let mut q6d = vec![0.0; 4 * n];
    let mut q9d = vec![0.0; 4 * n];
    let mut delta = vec![0.0; n];
    let mut bias = vec![0.0; 3 * n];
    let mut bias_sigma = vec![0.0; n];
    let mut rest = vec![false; n];
    let mut mag_dist = vec![false; n];

    let mut batch = Vqf::new(TS);
    batch.update_batch(
        &gyr,
        &acc,
        Some(&mag),
        n,
        Some(&mut q6d),
        Some(&mut q9d),
        Some(&mut delta),
        Some(&mut bias),
        Some(&mut bias_sigma),
        Some(&mut rest),
        Some(&mut mag_dist),
    );

    let mut stream = Vqf::new(TS);
    let mut stream_mismatches = 0usize;
    let mut stats = DiffStats::new();
    let mut rest_frames = 0usize;
    let mut mag_dist_frames = 0usize;

    for i in 0..n {
        let g = [gyr[3 * i], gyr[3 * i + 1], gyr[3 * i + 2]];
        let a = [acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]];
        let m = [mag[3 * i], mag[3 * i + 1], mag[3 * i + 2]];
        stream.update(g, a, m);

        let sq6 = stream.get_quat_6d();
        let sq9 = stream.get_quat_9d();
        let sdel = stream.get_delta();
        let (sbias, ssig) = stream.get_bias_estimate();
        let srest = stream.get_rest_detected();
        let smd = stream.get_mag_dist_detected();

        for k in 0..4 {
            if sq6[k].to_bits() != q6d[4 * i + k].to_bits()
                || sq9[k].to_bits() != q9d[4 * i + k].to_bits()
            {
                stream_mismatches += 1;
            }
            stats.record(q6d[4 * i + k], golden[15 * i + k]);
            stats.record(q9d[4 * i + k], golden[15 * i + 4 + k]);
        }
        if sdel.to_bits() != delta[i].to_bits() {
            stream_mismatches += 1;
        }
        stats.record(delta[i], golden[15 * i + 8]);

        for k in 0..3 {
            if sbias[k].to_bits() != bias[3 * i + k].to_bits() {
                stream_mismatches += 1;
            }
            stats.record(bias[3 * i + k], golden[15 * i + 9 + k]);
        }
        if ssig.to_bits() != bias_sigma[i].to_bits() {
            stream_mismatches += 1;
        }
        stats.record(bias_sigma[i], golden[15 * i + 12]);

        let rest_f = if rest[i] { 1.0 } else { 0.0 };
        let md_f = if mag_dist[i] { 1.0 } else { 0.0 };
        if srest != rest[i] || smd != mag_dist[i] {
            stream_mismatches += 1;
        }
        stats.record(rest_f, golden[15 * i + 13]);
        stats.record(md_f, golden[15 * i + 14]);
        if rest[i] {
            rest_frames += 1;
        }
        if mag_dist[i] {
            mag_dist_frames += 1;
        }
        stats.record_norms(&q6d[4 * i..4 * i + 4], &q9d[4 * i..4 * i + 4]);
    }

    let ref_norm_ulp = ulp_diff_f64(batch.get_mag_ref_norm(), suite.expected_mag_ref_norm);
    let ref_dip_ulp = ulp_diff_f64(
        batch.get_mag_ref_dip() * DEG_PER_RAD,
        suite.expected_mag_ref_dip_deg,
    );

    println!(
        "PARITY vqf_{:<19} frames={:<5} max_ulp={:<4} max_abs={:.3e} mismatches={:<6} nonfinite={} stream_mm={} rest={}/{} mag_dist={}/{} ref_ulp=({},{}) q6_err={:.3e} q9_err={:.3e}",
        suite.name,
        n,
        stats.max_ulp,
        stats.max_abs,
        stats.mismatches,
        stats.nonfinite,
        stream_mismatches,
        rest_frames,
        suite.expected_rest_frames,
        mag_dist_frames,
        suite.expected_mag_dist_frames,
        ref_norm_ulp,
        ref_dip_ulp,
        (stats.q6d_norm_min - 1.0)
            .abs()
            .max((stats.q6d_norm_max - 1.0).abs()),
        (stats.q9d_norm_min - 1.0)
            .abs()
            .max((stats.q9d_norm_max - 1.0).abs()),
    );

    assert_eq!(
        stats.nonfinite, 0,
        "vqf_{} had non-finite outputs",
        suite.name
    );
    assert_eq!(
        stream_mismatches, 0,
        "vqf_{} streaming vs batch mismatch",
        suite.name
    );
    assert_eq!(
        rest_frames, suite.expected_rest_frames,
        "vqf_{} rest frame count",
        suite.name
    );
    assert_eq!(
        mag_dist_frames, suite.expected_mag_dist_frames,
        "vqf_{} mag_dist frame count",
        suite.name
    );
    assert!(
        (stats.q6d_norm_min - 1.0).abs() <= 1e-14 && (stats.q6d_norm_max - 1.0).abs() <= 1e-14,
        "vqf_{} q6d norm out of bounds: [{}, {}]",
        suite.name,
        stats.q6d_norm_min,
        stats.q6d_norm_max
    );
    assert!(
        (stats.q9d_norm_min - 1.0).abs() <= 1e-14 && (stats.q9d_norm_max - 1.0).abs() <= 1e-14,
        "vqf_{} q9d norm out of bounds: [{}, {}]",
        suite.name,
        stats.q9d_norm_min,
        stats.q9d_norm_max
    );
    assert_eq!(
        ref_norm_ulp,
        0,
        "vqf_{} mag_ref_norm mismatch: got={:.17} want={:.17}",
        suite.name,
        batch.get_mag_ref_norm(),
        suite.expected_mag_ref_norm
    );
    assert_eq!(
        ref_dip_ulp,
        0,
        "vqf_{} mag_ref_dip_deg mismatch: got={:.17} want={:.17}",
        suite.name,
        batch.get_mag_ref_dip() * DEG_PER_RAD,
        suite.expected_mag_ref_dip_deg
    );
    assert_eq!(
        stats.mismatches, 0,
        "vqf_{} not 0 ULP bit-exact: max_ulp={} max_abs={:.3e} mismatches={}",
        suite.name, stats.max_ulp, stats.max_abs, stats.mismatches
    );
}

#[test]
fn basic_motion_6d_9d_parity() {
    verify_basic_suite(&SUITES[0]);
}

#[test]
fn basic_silence_zero_parity() {
    verify_basic_suite(&SUITES[1]);
}

#[test]
fn basic_extreme_impulse_parity() {
    verify_basic_suite(&SUITES[2]);
}

#[test]
fn basic_long_horizon_50k_parity() {
    verify_basic_suite(&SUITES[3]);
}

#[test]
fn vqf_motion_6d_9d_parity() {
    verify_vqf_suite(&SUITES[0]);
}

#[test]
fn vqf_silence_zero_parity() {
    verify_vqf_suite(&SUITES[1]);
}

#[test]
fn vqf_extreme_impulse_parity() {
    verify_vqf_suite(&SUITES[2]);
}

#[test]
fn vqf_long_horizon_50k_parity() {
    verify_vqf_suite(&SUITES[3]);
}

#[test]
fn ui_view_implements_render() {
    fn assert_render<T: gedk::prelude::Render>() {}
    assert_render::<VqfView>();
    let v = VqfView::default();
    assert_eq!(v.backend, "rust");
    assert_eq!(v.precision, "f64");
}

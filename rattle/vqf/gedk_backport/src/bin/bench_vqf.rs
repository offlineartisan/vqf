use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use vqf_gedk::dsp::{run_basic_vqf_batch, run_vqf_batch};

const TS: f64 = 0.01;
const WARMUP_ROUNDS: usize = 5;
const MEASURED_ROUNDS: usize = 35;

fn load_suite_inputs(name: &str, frames: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
        .join("inputs")
        .join(format!("{name}.bin"));
    let bytes =
        fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(bytes.len(), 9 * frames * 8);

    let mut gyr = vec![0.0; 3 * frames];
    let mut acc = vec![0.0; 3 * frames];
    let mut mag = vec![0.0; 3 * frames];
    for (i, frame) in bytes.chunks_exact(9 * 8).enumerate() {
        for a in 0..3 {
            gyr[3 * i + a] = f64::from_le_bytes(frame[8 * a..8 * a + 8].try_into().unwrap());
            acc[3 * i + a] =
                f64::from_le_bytes(frame[8 * (3 + a)..8 * (3 + a) + 8].try_into().unwrap());
            mag[3 * i + a] =
                f64::from_le_bytes(frame[8 * (6 + a)..8 * (6 + a) + 8].try_into().unwrap());
        }
    }
    (gyr, acc, mag)
}

fn percentile_ns(sorted: &[u128], pct: usize) -> u128 {
    let idx = (sorted.len() - 1) * pct / 100;
    sorted[idx]
}

fn bench_basic(label: &str, frames: usize, gyr: &[f64], acc: &[f64], mag: &[f64]) {
    let mut q6d = vec![0.0; 4 * frames];
    let mut q9d = vec![0.0; 4 * frames];
    let mut delta = vec![0.0; frames];

    for _ in 0..WARMUP_ROUNDS {
        run_basic_vqf_batch(
            TS,
            black_box(gyr),
            black_box(acc),
            Some(black_box(mag)),
            frames,
            &mut q6d,
            &mut q9d,
            &mut delta,
        );
        black_box((q6d[4 * frames - 4], q9d[4 * frames - 4], delta[frames - 1]));
    }

    let mut times_ns = Vec::with_capacity(MEASURED_ROUNDS);
    for _ in 0..MEASURED_ROUNDS {
        let t0 = Instant::now();
        run_basic_vqf_batch(
            TS,
            black_box(gyr),
            black_box(acc),
            Some(black_box(mag)),
            frames,
            &mut q6d,
            &mut q9d,
            &mut delta,
        );
        let dt = t0.elapsed().as_nanos();
        black_box((q6d[4 * frames - 4], q9d[4 * frames - 4], delta[frames - 1]));
        times_ns.push(dt);
    }

    times_ns.sort_unstable();
    let min_ns = times_ns[0];
    let med_ns = percentile_ns(&times_ns, 50);
    let p99_ns = percentile_ns(&times_ns, 99);
    let ns_per_frame = med_ns as f64 / frames as f64;
    let mfps = frames as f64 / (med_ns as f64 * 1e-3);
    let checksum = q6d[4 * frames - 4] + q9d[4 * frames - 1] + delta[frames - 1];
    assert!(checksum.is_finite());

    println!(
        "BENCH kernel=basic_vqf suite={:<17} frames={:<5} rounds={} min_us={:.2} median_us={:.2} p99_us={:.2} ns_per_frame={:.2} Mframes_s={:.3} checksum={:.12}",
        label,
        frames,
        MEASURED_ROUNDS,
        min_ns as f64 * 1e-3,
        med_ns as f64 * 1e-3,
        p99_ns as f64 * 1e-3,
        ns_per_frame,
        mfps,
        checksum
    );
}

fn bench_vqf(label: &str, frames: usize, gyr: &[f64], acc: &[f64], mag: &[f64]) {
    let mut q6d = vec![0.0; 4 * frames];
    let mut q9d = vec![0.0; 4 * frames];
    let mut delta = vec![0.0; frames];
    let mut bias = vec![0.0; 3 * frames];
    let mut bias_sigma = vec![0.0; frames];
    let mut rest = vec![false; frames];
    let mut mag_dist = vec![false; frames];

    let mut ref_norm = 0.0;
    let mut ref_dip = 0.0;

    for _ in 0..WARMUP_ROUNDS {
        let (rn, rd) = run_vqf_batch(
            TS,
            black_box(gyr),
            black_box(acc),
            Some(black_box(mag)),
            frames,
            &mut q6d,
            &mut q9d,
            &mut delta,
            &mut bias,
            &mut bias_sigma,
            &mut rest,
            &mut mag_dist,
        );
        ref_norm = rn;
        ref_dip = rd;
        black_box((
            q6d[4 * frames - 4],
            q9d[4 * frames - 4],
            delta[frames - 1],
            rn,
            rd,
        ));
    }

    let mut times_ns = Vec::with_capacity(MEASURED_ROUNDS);
    for _ in 0..MEASURED_ROUNDS {
        let t0 = Instant::now();
        let (rn, rd) = run_vqf_batch(
            TS,
            black_box(gyr),
            black_box(acc),
            Some(black_box(mag)),
            frames,
            &mut q6d,
            &mut q9d,
            &mut delta,
            &mut bias,
            &mut bias_sigma,
            &mut rest,
            &mut mag_dist,
        );
        let dt = t0.elapsed().as_nanos();
        ref_norm = rn;
        ref_dip = rd;
        black_box((
            q6d[4 * frames - 4],
            q9d[4 * frames - 4],
            delta[frames - 1],
            rn,
            rd,
        ));
        times_ns.push(dt);
    }

    times_ns.sort_unstable();
    let min_ns = times_ns[0];
    let med_ns = percentile_ns(&times_ns, 50);
    let p99_ns = percentile_ns(&times_ns, 99);
    let ns_per_frame = med_ns as f64 / frames as f64;
    let mfps = frames as f64 / (med_ns as f64 * 1e-3);
    let checksum = q6d[4 * frames - 4]
        + q9d[4 * frames - 1]
        + delta[frames - 1]
        + bias[3 * frames - 1]
        + bias_sigma[frames - 1]
        + ref_norm
        + ref_dip;
    assert!(checksum.is_finite());

    println!(
        "BENCH kernel=vqf       suite={:<17} frames={:<5} rounds={} min_us={:.2} median_us={:.2} p99_us={:.2} ns_per_frame={:.2} Mframes_s={:.3} checksum={:.12}",
        label,
        frames,
        MEASURED_ROUNDS,
        min_ns as f64 * 1e-3,
        med_ns as f64 * 1e-3,
        p99_ns as f64 * 1e-3,
        ns_per_frame,
        mfps,
        checksum
    );
}

fn main() {
    let suites = [
        ("motion_6d_9d", 4096usize),
        ("long_horizon_50k", 50000usize),
    ];
    println!(
        "vqf_gedk pinned baseline (warmup={WARMUP_ROUNDS}, rounds={MEASURED_ROUNDS}, preallocated buffers)"
    );
    for (name, frames) in suites {
        let (gyr, acc, mag) = load_suite_inputs(name, frames);
        bench_basic(name, frames, &gyr, &acc, &mag);
        bench_vqf(name, frames, &gyr, &acc, &mag);
    }
}

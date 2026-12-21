# Rattle DSP Flow Ledger — `vqf`

- **Upstream:** `dlaidig/vqf` (commit `86ba56bdd3158b9b05f9f9fe5596866ba326438c`), MIT
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B** (`0 ULP` Rattle vs pure-Rust; frozen `f64` `BasicVQF` and full `VQF` baselines across 4 suites / 56,144 frames).

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: vqf](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A24b1141a-c748-413f-bc86-cb2223b41ca0))
- **Build:** `g++ -std=c++17 -O2 -fno-fast-math -Wall -Wextra -Wpedantic` (`VQF_SINGLE_PRECISION=OFF`, `VQF_NO_MOTION_BIAS_ESTIMATION=OFF`).
- **Fixtures:** 4 inputs + 8 goldens (`basic_*` + `vqf_*`), 14/14 SHA-256 verified under `dsp_flow/vqf/oracle/` (`manifest.json`, `sha256sums.txt`).
- **Sanity:** `0` NaN/Inf across all 56,144 frames; `max | ||q|| - 1 | = 6.66e-16` over 50k frames; streaming `update()` vs `updateBatch()` `0` mismatches.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: vqf](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A1c927b6e-70da-4dc1-b827-b00a552f1f54))
- **Parity:** `9/9` tests passed; **`0 ULP` (`0.000e0`, `0` bit mismatches)** across all 8/8 frozen golden files (56,144 frames total, `BasicVqf` & full `Vqf`, `0` NaN/Inf, `0` stream vs batch mismatches).
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, 35 rounds):** `basic_vqf long_50k = 109.46 ns/frame` (`5472.9 us`), `vqf long_50k = 195.43 ns/frame` (`9771.3 us`).

## Stage 3 — Proved Rattle Baseline
- **Status:** `done`
- **Crates (`prototypes/vqf/`):** `//vqf/base:vqf_base` (`#![total]`, `proved = True`, **0 axioms / 0 postulates / 0 sorry / 0 admit / 0 unproved**), `//vqf:libvqf_rattle.so` (`o3 = True`, `whole_program = True`, `-fuse-ld=bfd`).
- **Kernels & Theorems:** `filter_vec_steady_base`, `kalman_bias_step_base`; mechanized `ℚ` algebraic proofs in `VqfTheorems.antt` (`ring (reify atom)` for quaternion product associativity, Euler/norm preservation, and Butterworth DF2T steady-state gain).
- **Planted-bug check:** Semantic assertion mutation in `vqf_base` rejected by `bazel test //vqf/base:vqf_base_test --nocache_test_results` and restored.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Crate (`prototypes/vqf/opt/`):** `//vqf/opt:vqf_opt` (`#![total]`, `proved = True`, **0 axioms**), lane-exact IEEE-754 `f64x4` SIMD specs/proofs (`filter_step_f64x4` in `specs/Lib.antt` + `proofs/Lib.antt`), `filter_vec9_steady_opt` (`2×f64x4` + scalar), `kalman_bias_step_opt` (register-resident `f64x4` 3×3 Kalman bias update), and 4-IMU SoA `vqf_bank4_acc_step_opt`.
- **Planted-bug check:** `let y = m0 + s0;` → `let y = m0 - s0;` in `filter_step_f64x4` rejected at proof-check time by `bazel test //vqf/opt:vqf_opt_test --nocache_test_results` and restored.
- **Disassembly audit (`objdump -d libvqf_rattle.so`):** `384` `ymm` + `1,399` `xmm` SIMD instructions, **`0` `ud2` in hot kernels** (only the 2 runtime `_overflow`/`_panic` stubs).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Parity:** `9/9` tests (`8/8` frozen goldens, 56,144 frames, **`0 ULP`**, `0` NaN/Inf) across default zero-Rattle pure Rust and all 4 `VQF_RATTLE` modes (`rust`, `base`, `opt`, `all`).
- **3-way pinned benchmark (`taskset -c 0`, 15 interleaved rounds, `dsp_flow/vqf/bench/{timings.csv,run.json}`):**
  - `basic_vqf_long_horizon_50k`: `5960.08 → 5722.69 → 5676.41 us` (**`1.04×`** / **`1.05×`**, `119.5%` cap)
  - `basic_vqf_motion_6d_9d`: `492.58 → 464.53 → 464.80 us` (**`1.06×`** / **`1.06×`**, `99.0%` cap)
  - `vqf_long_horizon_50k`: `10302.24 → 11153.05 → 10192.71 us` (`0.92×` per-frame FFI / `1.01×` backport)
  - `vqf_motion_6d_9d`: `835.58 → 912.69 → 821.30 us` (`0.92×` / `1.02×` backport)
  - Attribution: `BasicVqf` benefits cleanly from both Rattle and Bucket-A backport (`1.04×–1.06×`), while full `Vqf` is dominated by per-frame transcendentals (`sin`/`cos`/`atan2`/`sqrt`) plus per-frame FFI boundary overhead on 9-element matrix updates (captured cleanly by the zero-FFI Bucket A backport).

## Stage 6 — Final Check
- **Status:** `done`
- **Gate:** `./dsp_flow/vqf/check` exited `0` (0 axioms, `bazel test //vqf/... --nocache_test_results`, default zero-Rattle `--offline` tests, Rattle parity across all 4 modes, `orig_snapshot/dsp.rs` intact).

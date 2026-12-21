use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RATTLE");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/BUILD.bazel");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/src/lib.rt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/proofs/Lib.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/base/src/lib.rt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/base/proofs/Lib.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/base/proofs/VqfTheorems.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/base/proofs/Invariants.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/opt/src/lib.rt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/opt/specs/Spec.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/opt/proofs/Lib.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/vqf/opt/proofs/Invariants.antt");

    if env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("expected dsp_flow/vqf/gedk_app under repo root");
    let prototypes_dir = repo_root.join("prototypes");

    let status = Command::new("bazel")
        .current_dir(&prototypes_dir)
        .args(["build", "//vqf:vqf_bridge", "//vqf:libvqf_rattle.so"])
        .status()
        .expect("failed to invoke bazel");
    assert!(
        status.success(),
        "bazel build //vqf:vqf_bridge //vqf:libvqf_rattle.so failed"
    );

    let built_so = prototypes_dir.join("bazel-bin/vqf/libvqf_rattle.so");
    assert!(
        built_so.exists(),
        "expected built shared library at {}",
        built_so.display()
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let staged_so = out_dir.join("libvqf_rattle.so");
    let _ = fs::remove_file(&staged_so);
    fs::copy(&built_so, &staged_so).expect("failed to copy libvqf_rattle.so to OUT_DIR");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=vqf_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}

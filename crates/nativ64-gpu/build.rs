//! Stamps the build with a hash of the sources that decide what a console shader translates to
//! (everything under `src` but the Vulkan backend and the binaries), so that the persistent
//! translation cache (`backend/vk/tcache.rs`) never serves a module made by other code.

use std::path::Path;

fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

fn main() {
    let root = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).to_path_buf();
    let src = root.join("src");
    let mut files = Vec::new();
    walk(&src, &mut files);
    files.retain(|p| {
        let rel = p.strip_prefix(&src).unwrap();
        !(rel.starts_with("backend") || rel.starts_with("bin"))
    });
    files.sort();
    let mut h = [0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4u64];
    let mut feed = |bytes: &[u8]| {
        for b in bytes {
            h[0] = (h[0] ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
            h[1] = (h[1].rotate_left(5) ^ u64::from(*b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    };
    for f in &files {
        feed(f.strip_prefix(&src).unwrap().to_string_lossy().as_bytes());
        feed(&[0]);
        feed(&std::fs::read(f).unwrap_or_default());
        feed(&[0xff]);
    }
    // the crates the translation links against
    for extra in [root.join("../../Cargo.lock"), root.join("Cargo.toml")] {
        feed(&std::fs::read(extra).unwrap_or_default());
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    println!(
        "cargo:rustc-env=NATIV64_TRANSLATOR_HASH={:016x}{:016x}",
        h[0], h[1]
    );
    // The short git revision, when the build runs in a checkout (the overlay shows it).
    if let Ok(out) = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(&root)
        .output()
    {
        let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if out.status.success() && !sha.is_empty() {
            println!("cargo:rustc-env=NATIV64_GIT_REVISION={sha}");
        }
    }
}

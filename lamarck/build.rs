//! Exposes the `neat-core` release tag pinned in `Cargo.toml` as the
//! `NEAT_CORE_TAG` compile-time environment variable, so `Cargo.toml` is the
//! single owner of the pin. `scripts/family-pins.sh` moves only that line;
//! a second copy of the tag in source would go stale on every pin move.

use std::{env, fs, path::PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR for build scripts"),
    );
    let manifest = manifest_dir.join("Cargo.toml");
    println!("cargo:rerun-if-changed={}", manifest.display());
    let text = fs::read_to_string(&manifest)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", manifest.display()));
    let tag = neat_core_tag(&text).unwrap_or_else(|| {
        panic!(
            "{} has no `neat-core = {{ ..., tag = \"v<semver>\" }}` line",
            manifest.display()
        )
    });
    println!("cargo:rustc-env=NEAT_CORE_TAG={tag}");
}

/// The `tag = "..."` value of the one-line `neat-core` dependency.
fn neat_core_tag(manifest: &str) -> Option<&str> {
    let line = manifest.lines().find(|l| l.starts_with("neat-core"))?;
    let rest = line.split("tag = \"").nth(1)?;
    rest.split('"').next().filter(|t| !t.is_empty())
}

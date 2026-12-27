use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub fn archive_basename(file: &str) -> &str {
    file.rsplit('/').next().unwrap_or(file)
}

/// Omits the git hash: per-entry keys are content-addressed, so shader changes miss per entry;
/// only a Slang upgrade or version bump invalidates all entries.
pub fn emit_ngpu_cache_version(slang_semver_label: Option<&str>) {
    let pkg = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".into());

    let sl = slang_semver_label.unwrap_or("noslang");
    println!("cargo:rustc-env=NGPU_CACHE_VERSION=v{pkg}-slang{sl}");
}

/// Mirrors `shader_cache.rs`; dependency-free for the build script.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 14_695_981_039_346_656_037;
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Must stay in sync with `hash_ngpu_std_sources` in `shader_cache.rs` (test-verified).
/// Each source registers `cargo:rerun-if-changed`.
pub fn emit_ngpu_std_hash(manifest_dir: &Path) {
    let lib_dir = manifest_dir.join("shaders").join("ngpu_std");

    let mut files: Vec<PathBuf> = fs::read_dir(&lib_dir).map_or_else(
        |_| Vec::new(),
        |entries| {
            entries
                .filter_map(std::result::Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("slang"))
                .collect()
        },
    );
    files.sort();

    let mut combined: u64 = fnv1a_64(b"ngpu_std_v1");
    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());

        let contents = match fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                println!(
                    "cargo:warning=ngpu_std hash: cannot read {}: {e}",
                    path.display()
                );
                continue;
            }
        };
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        combined = fnv1a_64_mix(combined, name.as_bytes());
        combined = fnv1a_64_mix(combined, &contents);
    }

    println!("cargo:rustc-env=NGPU_STD_HASH={combined:016x}");
}

fn fnv1a_64_mix(mut h: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

pub const ALLOW_MISSING_SLANG_ENV: &str = "NGPU_ALLOW_MISSING_SLANG";

pub fn allow_missing_slang() -> bool {
    env::var(ALLOW_MISSING_SLANG_ENV).is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

pub fn invalid_data(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

pub fn unique_temp_path(parent: &Path, stem: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    parent.join(format!(".{stem}-{}-{nanos}", std::process::id()))
}

/// Distinguishes a normal checkout from `cargo publish` verification, which rejects writes under the manifest dir.
pub fn dir_is_writable(dir: &Path) -> bool {
    if fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(".ngpu_write_probe");
    match fs::write(&probe, b"") {
        Ok(()) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

pub fn write_if_changed(path: &Path, content: impl AsRef<[u8]>) -> io::Result<()> {
    let content = content.as_ref();
    if fs::read(path).ok().as_deref() == Some(content) {
        return Ok(());
    }
    fs::write(path, content)
}

//! Build script for Ngpu.
//!
//! Embeds Slang compiler binaries into the library using `include_bytes`!.
//! Downloads Slang if vendored binaries are not present.
//! Reads from slang/manifest.json for version and file lists.

#![allow(clippy::uninlined_format_args)]

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Slang manifest structure (subset we need)
#[derive(Debug)]
struct SlangManifest {
    version: String,
    platforms: std::collections::HashMap<String, PlatformInfo>,
}

#[derive(Debug)]
struct PlatformInfo {
    files: Vec<String>,
    primary: String,
}

/// Cargo-provided directory named by `name`, as an I/O error when the variable is unset.
fn cargo_dir(name: &str) -> io::Result<PathBuf> {
    env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{name} is not set")))
}

/// `NGPU_CACHE_VERSION` for on-disk shader bytecode cache invalidation.
///
/// Intentionally omits the git hash: per-entry cache keys are already content-addressed
/// (shader source + defines + target + optimization level), so a real shader change produces
/// a per-entry miss without wiping the whole file. Only a Slang upgrade or a package version
/// bump should invalidate all entries.
fn emit_ngpu_cache_version(slang_semver_label: Option<&str>) {
    let pkg = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".into());

    let sl = slang_semver_label.unwrap_or("noslang");
    println!("cargo:rustc-env=NGPU_CACHE_VERSION=v{pkg}-slang{sl}");
}

/// FNV-1a 64-bit hash (mirrors the implementation in `shader_cache.rs`).
///
/// Kept as a free function in build.rs so it has no external dependencies.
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

/// Hash all `*.slang` files under `shaders/ngpu_std/` (sorted by path for stability)
/// and emit `NGPU_STD_HASH` as a 16-character lowercase hex string.
///
/// Algorithm must stay in sync with [`hash_ngpu_std_sources`] in `shader_cache.rs`
/// (verified by `ngpu_std_hash_matches_built_constant`).
///
/// Each file path is also registered with `cargo:rerun-if-changed` so that any
/// edit to a `ngpu_std` source triggers a rebuild and a new hash.
fn emit_ngpu_std_hash(manifest_dir: &Path) {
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

/// Mix additional bytes into an existing FNV-1a state (chain hash).
fn fnv1a_64_mix(mut h: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-env-changed=NGPU_SLANG_PATH");
    println!("cargo:rerun-if-changed=slang/manifest.json");

    let manifest_dir = cargo_dir("CARGO_MANIFEST_DIR")?;

    emit_ngpu_std_hash(&manifest_dir);

    let manifest_path = manifest_dir.join("slang").join("manifest.json");

    let manifest = match load_manifest(&manifest_path) {
        Ok(m) => m,
        Err(e) => {
            println!("cargo:warning=Failed to load slang/manifest.json: {}", e);
            generate_empty_embedded_module("unknown")?;
            emit_ngpu_cache_version(None);
            return Ok(());
        }
    };

    let platform_dir = get_platform_dir()?;
    println!("cargo:warning=Ngpu Slang embed platform: {}", platform_dir);
    let Some(platform_info) = manifest.platforms.get(&platform_dir) else {
        println!("cargo:warning=Platform {} not in manifest", platform_dir);
        generate_empty_embedded_module(&platform_dir)?;
        emit_ngpu_cache_version(Some(manifest.version.as_str()));
        return Ok(());
    };

    let Some(slang_bin_dir) =
        resolve_slang_bin_dir(&manifest_dir, &platform_dir, &manifest, platform_info)?
    else {
        generate_empty_embedded_module(&platform_dir)?;
        emit_ngpu_cache_version(Some(manifest.version.as_str()));
        return Ok(());
    };

    generate_embedded_module(
        &manifest.version,
        &slang_bin_dir,
        platform_info,
        &platform_dir,
    )?;
    emit_ngpu_cache_version(Some(manifest.version.as_str()));
    Ok(())
}

/// Locate Slang libraries, downloading once into the local gitignored cache when possible.
fn resolve_slang_bin_dir(
    manifest_dir: &Path,
    platform_dir: &str,
    manifest: &SlangManifest,
    platform_info: &PlatformInfo,
) -> io::Result<Option<PathBuf>> {
    let vendored_dir = manifest_dir.join("slang").join("bin").join(platform_dir);
    let out_bin_dir = cargo_dir("OUT_DIR")?.join("slang_bin").join(platform_dir);

    if slang_binaries_present(&vendored_dir, platform_info) {
        emit_rerun_if_changed_existing(&vendored_dir, &platform_info.files);
        return Ok(Some(vendored_dir));
    }

    if dir_is_writable(&vendored_dir) {
        println!(
            "cargo:warning=Downloading Slang v{} for {} into {}",
            manifest.version,
            platform_dir,
            vendored_dir.display()
        );
        if let Err(e) = download_slang_to_vendored(
            &vendored_dir,
            platform_dir,
            &manifest.version,
            &platform_info.files,
        ) {
            println!("cargo:warning=Failed to download Slang: {}", e);
            println!("cargo:warning=Run: cd slang && ./download.sh");
            println!(
                "cargo:rerun-if-changed={}",
                vendored_dir.join(&platform_info.primary).display()
            );
            return Ok(None);
        }
        emit_rerun_if_changed_existing(&vendored_dir, &platform_info.files);
        return Ok(Some(vendored_dir));
    }

    if slang_binaries_present(&out_bin_dir, platform_info) {
        emit_rerun_if_changed_existing(&out_bin_dir, &platform_info.files);
        return Ok(Some(out_bin_dir));
    }

    println!(
        "cargo:warning=Cannot write {} (publish verification?); downloading Slang v{} into OUT_DIR",
        vendored_dir.display(),
        manifest.version
    );
    if let Err(e) = download_slang_to_vendored(
        &out_bin_dir,
        platform_dir,
        &manifest.version,
        &platform_info.files,
    ) {
        println!("cargo:warning=Failed to download Slang: {}", e);
        println!("cargo:warning=Run: cd slang && ./download.sh");
        println!(
            "cargo:rerun-if-changed={}",
            out_bin_dir.join(&platform_info.primary).display()
        );
        return Ok(None);
    }
    emit_rerun_if_changed_existing(&out_bin_dir, &platform_info.files);
    Ok(Some(out_bin_dir))
}

fn slang_binaries_present(dir: &Path, platform_info: &PlatformInfo) -> bool {
    dir.join(&platform_info.primary).exists()
}

fn emit_rerun_if_changed_existing(dir: &Path, files: &[String]) {
    for file in files {
        let path = dir.join(file);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

/// True when we can create `dir` and write a file into it.
///
/// Used to distinguish a normal checkout (`slang/bin` is the lazy cache) from
/// `cargo publish` verification, which rejects writes under `CARGO_MANIFEST_DIR`.
fn dir_is_writable(dir: &Path) -> bool {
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

/// Generate an empty embedded module (for unsupported platforms or missing binaries)
fn generate_empty_embedded_module(platform_dir: &str) -> io::Result<()> {
    let out_dir = cargo_dir("OUT_DIR")?;
    let embedded_path = out_dir.join("slang_embedded.rs");

    let content = format!(
        r#"// Auto-generated: Slang binaries not available for this platform.

/// Slang version (empty - not available)
pub const SLANG_VERSION: &str = "";

/// Cargo target platform this crate was built for (not the build-host).
pub const SLANG_EMBED_PLATFORM: &str = "{platform_dir}";

/// Embedded Slang library files (empty - not available)
pub const SLANG_FILES: &[(&str, &[u8])] = &[];

/// Primary library name (empty - not available)
pub const SLANG_PRIMARY: &str = "";
"#
    );

    write_if_changed(&embedded_path, content)
}

/// Generate the embedded module with `include_bytes`! for all Slang files
fn generate_embedded_module(
    version: &str,
    vendored_dir: &Path,
    platform_info: &PlatformInfo,
    platform_dir: &str,
) -> io::Result<()> {
    let embedded_path = cargo_dir("OUT_DIR")?.join("slang_embedded.rs");

    let mut parts = vec![
        "// Auto-generated: Embedded Slang compiler binaries.\n// Do not edit manually - regenerated by build.rs\n\n"
            .to_owned(),
        format!("/// Slang version embedded in this build\npub const SLANG_VERSION: &str = \"{version}\";\n\n"),
        format!(
            "/// Cargo target platform this crate was built for (not the build-host).\npub const SLANG_EMBED_PLATFORM: &str = \"{platform_dir}\";\n\n"
        ),
        format!(
            "/// Primary Slang library filename\npub const SLANG_PRIMARY: &str = \"{}\";\n\n",
            platform_info.primary
        ),
        "/// Embedded Slang library files (filename, bytes)\npub const SLANG_FILES: &[(&str, &[u8])] = &[\n".to_owned(),
    ];

    for file in &platform_info.files {
        let file_path = vendored_dir.join(file);
        if file_path.exists() {
            let abs_path = file_path
                .canonicalize()
                .unwrap_or_else(|_| file_path.clone());

            let path_str = abs_path.display().to_string();
            let path_str = path_str.strip_prefix(r"\\?\").unwrap_or(&path_str);

            let escaped_path = path_str.replace('\\', "/");

            parts.push(format!(
                "    (\"{file}\", include_bytes!(\"{escaped_path}\")),\n"
            ));
        } else {
            println!(
                "cargo:warning=Slang file not found: {}",
                file_path.display()
            );
        }
    }

    parts.push("];\n".to_owned());

    write_if_changed(&embedded_path, parts.concat())
}

fn write_if_changed(path: &Path, content: impl AsRef<[u8]>) -> io::Result<()> {
    let content = content.as_ref();
    if fs::read(path).ok().as_deref() == Some(content) {
        return Ok(());
    }
    fs::write(path, content)
}

fn load_manifest(path: &Path) -> io::Result<SlangManifest> {
    let content = fs::read_to_string(path)?;

    let version = extract_json_string(&content, "version")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing version"))?;

    let mut platforms = std::collections::HashMap::new();

    for platform in &[
        "windows-x86_64",
        "linux-x86_64",
        "linux-aarch64",
        "macos-x86_64",
        "macos-aarch64",
        "android-aarch64",
    ] {
        if let Some(info) = extract_platform_info(&content, platform) {
            platforms.insert((*platform).to_owned(), info);
        }
    }

    Ok(SlangManifest { version, platforms })
}

fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let (_, after_key) = json.split_once(&format!("\"{key}\""))?;
    let (_, after_colon) = after_key.split_once(':')?;
    let (_, value_start) = after_colon.split_once('"')?;
    let (value, _) = value_start.split_once('"')?;
    Some(value.to_owned())
}

fn extract_platform_info(json: &str, platform: &str) -> Option<PlatformInfo> {
    let (_, section) = json.split_once(&format!("\"{platform}\""))?;
    let (_, after_files) = section.split_once("\"files\"")?;
    let (_, after_open) = after_files.split_once('[')?;
    let (array_content, _) = after_open.split_once(']')?;

    let files: Vec<String> = array_content
        .split(',')
        .filter_map(|s| {
            s.trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .map(str::to_owned)
        })
        .collect();

    let primary = extract_json_string(section, "primary")?;

    Some(PlatformInfo { files, primary })
}

/// Slang zip/platform folder for the **cargo target**, not the machine running build.rs.
/// Cross-compiling linux-aarch64 on an `x86_64` runner must embed linux-aarch64 libraries.
fn get_platform_dir() -> io::Result<String> {
    if let Ok(explicit) = env::var("NGPU_SLANG_PLATFORM")
        && !explicit.is_empty()
    {
        return Ok(explicit);
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| env::consts::OS.to_owned());
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| env::consts::ARCH.to_owned());
    let dir = match (os.as_str(), arch.as_str()) {
        ("windows", "x86_64") => "windows-x86_64",
        ("windows", "aarch64") => "windows-aarch64",
        ("linux", "x86_64") => "linux-x86_64",
        ("linux", "aarch64") => "linux-aarch64",
        ("macos", "x86_64") => "macos-x86_64",
        ("macos" | "ios", "aarch64") => "macos-aarch64",
        ("android", "aarch64") => "android-aarch64",
        (os, arch) => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "Unsupported Slang target {os}-{arch} (set NGPU_SLANG_PLATFORM to override)"
                ),
            ));
        }
    };
    Ok(dir.to_owned())
}

fn slang_download_url(platform_dir: &str, version: &str) -> (String, String) {
    if platform_dir == "android-aarch64" {
        let zip_name = format!("slang-android-v{version}.zip");
        let url = format!(
            "https://github.com/zeozeozeo/slang-android/releases/download/v{version}/{zip_name}"
        );
        return (zip_name, url);
    }
    let zip_name = format!("slang-{version}-{platform_dir}.zip");
    let url =
        format!("https://github.com/shader-slang/slang/releases/download/v{version}/{zip_name}");
    (zip_name, url)
}

/// Download Slang binaries directly to the vendored directory
fn download_slang_to_vendored(
    vendored_dir: &Path,
    platform_dir: &str,
    version: &str,
    required_files: &[String],
) -> io::Result<()> {
    fs::create_dir_all(vendored_dir)?;

    let out_dir = cargo_dir("OUT_DIR")?;
    let (zip_name, url) = slang_download_url(platform_dir, version);

    let zip_path = out_dir.join(&zip_name);

    let status = std::process::Command::new("curl")
        .args(["-fsSL", "-o"])
        .arg(&zip_path)
        .arg(&url)
        .status()?;

    if !status.success() {
        return Err(io::Error::other(format!(
            "curl download failed for {}",
            url
        )));
    }

    let extract_dir = out_dir.join("slang_extract");
    let _ = fs::remove_dir_all(&extract_dir);
    fs::create_dir_all(&extract_dir)?;

    #[cfg(target_os = "windows")]
    {
        let system_tar = std::env::var_os("SystemRoot").map(|root| {
            let mut path = PathBuf::from(root);
            path.push("System32");
            path.push("tar.exe");
            path
        });
        let tar = system_tar
            .filter(|path| path.is_file())
            .unwrap_or_else(|| PathBuf::from("tar.exe"));
        let status = std::process::Command::new(&tar)
            .args(["-xf"])
            .arg(&zip_path)
            .arg("-C")
            .arg(&extract_dir)
            .status()?;

        if !status.success() {
            return Err(io::Error::other("tar extract failed"));
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        let status = std::process::Command::new("unzip")
            .args(["-o", "-q"])
            .arg(&zip_path)
            .arg("-d")
            .arg(&extract_dir)
            .status()?;

        if !status.success() {
            return Err(io::Error::other("unzip failed"));
        }
    }

    let mut copied = 0;
    for file_name in required_files {
        if let Some(src_path) = find_file_recursive(&extract_dir, file_name) {
            let dest = vendored_dir.join(file_name);
            fs::copy(&src_path, &dest)?;
            copied += 1;
        } else {
            println!(
                "cargo:warning=Slang file not found in archive: {}",
                file_name
            );
        }
    }

    if copied == 0 {
        warn_extract_listing(&extract_dir);
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "No Slang libraries found in downloaded archive",
        ));
    }

    println!(
        "cargo:warning=Downloaded {}/{} Slang libraries to {}",
        copied,
        required_files.len(),
        vendored_dir.display()
    );

    let _ = fs::remove_file(&zip_path);
    let _ = fs::remove_dir_all(&extract_dir);

    Ok(())
}

fn walk_extract_listing(dir: &Path, shown: &mut i32) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(std::result::Result::ok) {
        if *shown >= 12 {
            return;
        }
        let path = entry.path();
        println!("cargo:warning=extracted {}", path.display());
        *shown += 1;
        if path.is_dir() {
            walk_extract_listing(&path, shown);
        }
    }
}

fn warn_extract_listing(dir: &Path) {
    let mut shown = 0;
    walk_extract_listing(dir, &mut shown);
    if shown == 0 {
        println!(
            "cargo:warning=Slang extract directory is empty: {}",
            dir.display()
        );
    }
}

fn find_file_recursive(dir: &Path, name: &str) -> Option<PathBuf> {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.filter_map(std::result::Result::ok) {
            let path = entry.path();
            if path.is_file() {
                if let Some(file_name) = path.file_name()
                    && file_name.to_string_lossy() == name
                {
                    return Some(path);
                }
            } else if path.is_dir()
                && let Some(found) = find_file_recursive(&path, name)
            {
                return Some(found);
            }
        }
    }
    None
}

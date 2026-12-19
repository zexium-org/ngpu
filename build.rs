//! Build script for Ngpu.
//!
//! Embeds Slang compiler binaries into the library using `include_bytes`!.
//! Downloads Slang if vendored binaries are not present.
//! Reads from slang/manifest.json for version, file lists, and pinned SHA-256 hashes.
//!
//! Missing, incomplete, or mismatched Slang binaries fail the build. Set
//! `NGPU_ALLOW_MISSING_SLANG=1` only for builds that intentionally embed no
//! Slang compiler (for example, documentation or unsupported-platform checks).

#![allow(clippy::uninlined_format_args)]

use std::env;
use std::fs;
use std::io::{self, Read};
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
    archive_sha256: String,
    file_sha256: std::collections::HashMap<String, String>,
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

const ALLOW_MISSING_SLANG_ENV: &str = "NGPU_ALLOW_MISSING_SLANG";

fn allow_missing_slang() -> bool {
    env::var(ALLOW_MISSING_SLANG_ENV).is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

fn invalid_data(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Minimal SHA-256 implementation for build-script verification.
///
/// Keeping this dependency-free avoids adding a build dependency solely to
/// verify the pinned Slang archives. Correctness is exercised against every
/// archive and library hash in `slang/manifest.json` during normal builds.
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buffer: [0; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        self.total_len = self.total_len.wrapping_add(input.len() as u64);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(input.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&input[..take]);
            self.buffer_len += take;
            input = &input[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while input.len() >= 64 {
            let mut block = [0; 64];
            block.copy_from_slice(&input[..64]);
            self.compress(&block);
            input = &input[64..];
        }
        if !input.is_empty() {
            self.buffer[..input.len()].copy_from_slice(input);
            self.buffer_len = input.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (k, word) in Self::K.into_iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (state, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *state = state.wrapping_add(value);
        }
    }

    fn finalize(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0]);
        }
        // Append length without counting it in total_len.
        let len_bytes = bit_len.to_be_bytes();
        self.buffer[56..64].copy_from_slice(&len_bytes);
        let block = self.buffer;
        self.compress(&block);
        self.state
            .iter()
            .map(|word| format!("{word:08x}"))
            .collect()
    }
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize())
}

fn verify_sha256(path: &Path, expected: &str, description: &str) -> io::Result<()> {
    let actual = sha256_file(path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("cannot read {description} {}: {e}", path.display()),
        )
    })?;
    if actual != expected {
        return Err(invalid_data(format!(
            "SHA-256 mismatch for {description} {}: expected {expected}, got {actual}",
            path.display()
        )));
    }
    Ok(())
}

fn verify_slang_dir(dir: &Path, platform_info: &PlatformInfo) -> io::Result<()> {
    for file in &platform_info.files {
        let expected = platform_info.file_sha256.get(file).ok_or_else(|| {
            invalid_data(format!("slang/manifest.json has no SHA-256 for {file}"))
        })?;
        verify_sha256(&dir.join(file), expected, "Slang library")?;
    }
    Ok(())
}

fn unique_temp_path(parent: &Path, stem: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    parent.join(format!(".{stem}-{}-{nanos}", std::process::id()))
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-env-changed=NGPU_SLANG_PATH");
    println!("cargo:rerun-if-env-changed=NGPU_SLANG_PLATFORM");
    println!("cargo:rerun-if-env-changed={ALLOW_MISSING_SLANG_ENV}");
    println!("cargo:rerun-if-changed=slang/manifest.json");

    let manifest_dir = cargo_dir("CARGO_MANIFEST_DIR")?;
    emit_ngpu_std_hash(&manifest_dir);

    match embed_slang(&manifest_dir) {
        Ok(version) => {
            emit_ngpu_cache_version(Some(version.as_str()));
            Ok(())
        }
        Err(error) if allow_missing_slang() => {
            println!(
                "cargo:warning=Embedding no Slang compiler because {ALLOW_MISSING_SLANG_ENV} is set: {error}"
            );
            let platform_dir = get_platform_dir().unwrap_or_else(|_| "unknown".to_owned());
            generate_empty_embedded_module(&platform_dir)?;
            emit_ngpu_cache_version(None);
            Ok(())
        }
        Err(error) => Err(invalid_data(format!(
            "{error}\nSet {ALLOW_MISSING_SLANG_ENV}=1 only if this build intentionally embeds no Slang compiler."
        ))),
    }
}

fn embed_slang(manifest_dir: &Path) -> io::Result<String> {
    let manifest_path = manifest_dir.join("slang").join("manifest.json");
    let manifest = load_manifest(&manifest_path)
        .map_err(|e| invalid_data(format!("failed to load {}: {e}", manifest_path.display())))?;

    let platform_dir = get_platform_dir()?;
    println!("cargo:warning=Ngpu Slang embed platform: {}", platform_dir);
    let platform_info = manifest.platforms.get(&platform_dir).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!("Slang platform {platform_dir} is not in slang/manifest.json"),
        )
    })?;

    let slang_bin_dir =
        resolve_slang_bin_dir(manifest_dir, &platform_dir, &manifest, platform_info)?;
    generate_embedded_module(
        &manifest.version,
        &slang_bin_dir,
        platform_info,
        &platform_dir,
    )?;
    Ok(manifest.version)
}

/// Locate verified Slang libraries, downloading once into the local gitignored
/// cache when possible and falling back to `OUT_DIR` for read-only checkouts.
fn resolve_slang_bin_dir(
    manifest_dir: &Path,
    platform_dir: &str,
    manifest: &SlangManifest,
    platform_info: &PlatformInfo,
) -> io::Result<PathBuf> {
    let vendored_dir = manifest_dir.join("slang").join("bin").join(platform_dir);
    let out_bin_dir = cargo_dir("OUT_DIR")?.join("slang_bin").join(platform_dir);
    emit_rerun_if_changed(&vendored_dir, &platform_info.files);
    emit_rerun_if_changed(&out_bin_dir, &platform_info.files);

    if verify_slang_dir(&vendored_dir, platform_info).is_ok() {
        return Ok(vendored_dir);
    }
    if verify_slang_dir(&out_bin_dir, platform_info).is_ok() {
        return Ok(out_bin_dir);
    }

    let destination = if dir_is_writable(&vendored_dir) {
        vendored_dir
    } else {
        println!(
            "cargo:warning=Cannot write {}; downloading Slang v{} into OUT_DIR",
            vendored_dir.display(),
            manifest.version
        );
        out_bin_dir
    };
    println!(
        "cargo:warning=Downloading verified Slang v{} for {} into {}",
        manifest.version,
        platform_dir,
        destination.display()
    );
    download_slang(&destination, platform_dir, &manifest.version, platform_info)?;
    verify_slang_dir(&destination, platform_info)?;
    Ok(destination)
}

fn emit_rerun_if_changed(dir: &Path, files: &[String]) {
    for file in files {
        println!("cargo:rerun-if-changed={}", dir.join(file).display());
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
    verify_slang_dir(vendored_dir, platform_info)?;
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
        let abs_path = file_path.canonicalize().map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("cannot resolve Slang library {}: {e}", file_path.display()),
            )
        })?;
        let path_str = abs_path.display().to_string();
        let path_str = path_str.strip_prefix(r"\\?\").unwrap_or(&path_str);
        let escaped_path = path_str.replace('\\', "/");
        parts.push(format!(
            "    (\"{file}\", include_bytes!(\"{escaped_path}\")),\n"
        ));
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
        let info = extract_platform_info(&content, platform).ok_or_else(|| {
            invalid_data(format!(
                "slang/manifest.json is missing complete pinned data for {platform}"
            ))
        })?;
        platforms.insert((*platform).to_owned(), info);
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
    if files.is_empty() || files.iter().any(|file| file.contains(['/', '\\'])) {
        return None;
    }

    let primary = extract_json_string(section, "primary")?;
    if !files.contains(&primary) {
        return None;
    }
    let archive_sha256 = extract_json_string(section, "archive_sha256")?;
    if !is_sha256(&archive_sha256) {
        return None;
    }
    let (_, hashes_section) = section.split_once("\"file_sha256\"")?;
    let mut file_sha256 = std::collections::HashMap::new();
    for file in &files {
        let hash = extract_json_string(hashes_section, file)?;
        if !is_sha256(&hash) {
            return None;
        }
        file_sha256.insert(file.clone(), hash);
    }

    Some(PlatformInfo {
        files,
        primary,
        archive_sha256,
        file_sha256,
    })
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

/// Download, verify, and atomically install the pinned Slang archive.
///
/// The archive hash is checked before extraction. Every required library is
/// then checked against its own pinned hash in a staging directory before any
/// file is renamed into `destination`; a partial or tampered download can
/// therefore never be embedded.
fn download_slang(
    destination: &Path,
    platform_dir: &str,
    version: &str,
    platform_info: &PlatformInfo,
) -> io::Result<()> {
    fs::create_dir_all(destination)?;
    let out_dir = cargo_dir("OUT_DIR")?;
    fs::create_dir_all(&out_dir)?;
    let (zip_name, url) = slang_download_url(platform_dir, version);
    let zip_part = unique_temp_path(&out_dir, &format!("{zip_name}.part"));
    let extract_dir = unique_temp_path(&out_dir, "slang-extract");
    let destination_parent = destination.parent().ok_or_else(|| {
        invalid_data(format!(
            "Slang destination has no parent directory: {}",
            destination.display()
        ))
    })?;
    let stage_dir = unique_temp_path(destination_parent, "ngpu-slang-stage");

    let result = (|| {
        let status = std::process::Command::new("curl")
            .args(["-fsSL", "--retry", "3", "-o"])
            .arg(&zip_part)
            .arg(&url)
            .status()
            .map_err(|e| io::Error::new(e.kind(), format!("failed to run curl for {url}: {e}")))?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "curl download failed for {url} with status {status}"
            )));
        }
        verify_sha256(&zip_part, &platform_info.archive_sha256, "Slang archive")?;

        fs::create_dir_all(&extract_dir)?;
        extract_archive(&zip_part, &extract_dir)?;
        fs::create_dir_all(&stage_dir)?;

        for file_name in &platform_info.files {
            let src_path = find_file_recursive(&extract_dir, file_name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("required Slang library {file_name} not found in {zip_name}"),
                )
            })?;
            let expected = platform_info.file_sha256.get(file_name).ok_or_else(|| {
                invalid_data(format!(
                    "slang/manifest.json has no SHA-256 for {file_name}"
                ))
            })?;
            verify_sha256(&src_path, expected, "extracted Slang library")?;
            let staged = stage_dir.join(file_name);
            fs::copy(&src_path, &staged)?;
            verify_sha256(&staged, expected, "staged Slang library")?;
        }

        for file_name in &platform_info.files {
            fs::rename(stage_dir.join(file_name), destination.join(file_name))?;
        }
        verify_slang_dir(destination, platform_info)?;
        println!(
            "cargo:warning=Downloaded and verified {}/{} Slang libraries to {}",
            platform_info.files.len(),
            platform_info.files.len(),
            destination.display()
        );
        Ok(())
    })();

    let _ = fs::remove_file(&zip_part);
    let _ = fs::remove_dir_all(&extract_dir);
    let _ = fs::remove_dir_all(&stage_dir);
    result
}

fn extract_archive(zip_path: &Path, extract_dir: &Path) -> io::Result<()> {
    #[cfg(target_os = "windows")]
    let status = {
        let system_tar = std::env::var_os("SystemRoot").map(|root| {
            let mut path = PathBuf::from(root);
            path.push("System32");
            path.push("tar.exe");
            path
        });
        let tar = system_tar
            .filter(|path| path.is_file())
            .unwrap_or_else(|| PathBuf::from("tar.exe"));
        std::process::Command::new(&tar)
            .args(["-xf"])
            .arg(zip_path)
            .arg("-C")
            .arg(extract_dir)
            .status()
    };
    #[cfg(not(target_os = "windows"))]
    let status = std::process::Command::new("unzip")
        .args(["-o", "-q"])
        .arg(zip_path)
        .arg("-d")
        .arg(extract_dir)
        .status();

    let status = status.map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "failed to extract Slang archive {}: {e}",
                zip_path.display()
            ),
        )
    })?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "failed to extract Slang archive {} with status {status}",
            zip_path.display()
        )))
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

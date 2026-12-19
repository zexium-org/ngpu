//! Build script for Ngpu.
//!
//! Embeds Slang compiler binaries into the library using `include_bytes`!.
//! Every build queries the latest GitHub release and downloads it when the
//! verified cache does not already match that release. The archive SHA-256 is
//! verified against the digest returned by the GitHub Releases API; no Slang
//! version or hash is pinned in this repository.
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
    platforms: std::collections::HashMap<String, PlatformInfo>,
}

#[derive(Debug)]
struct PlatformInfo {
    repository: String,
    asset_template: String,
    file_templates: Vec<String>,
    primary_template: String,
}

#[derive(Debug, Clone)]
struct ResolvedPlatform {
    files: Vec<String>,
    primary: String,
}

#[derive(Debug, Clone)]
struct ReleaseAsset {
    tag: String,
    version: String,
    name: String,
    url: String,
    digest: String,
}

#[derive(Debug, Clone)]
struct CacheMetadata {
    tag: String,
    asset: String,
    digest: String,
    file_sha256: std::collections::HashMap<String, String>,
}

const CACHE_METADATA_FILE: &str = ".ngpu-slang-cache.json";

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
/// verify downloaded Slang archives against the GitHub API digest and cached
/// libraries against hashes recorded when they were downloaded.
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

fn verify_slang_dir(
    dir: &Path,
    files: &[String],
    file_sha256: &std::collections::HashMap<String, String>,
) -> io::Result<()> {
    for file in files {
        let expected = file_sha256.get(file).ok_or_else(|| {
            invalid_data(format!("Slang cache metadata has no SHA-256 for {file}"))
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
    println!("cargo:rerun-if-env-changed=NGPU_SLANG_GITHUB_API_URL");
    println!("cargo:rerun-if-env-changed=GITHUB_TOKEN");
    println!("cargo:rerun-if-env-changed=GH_TOKEN");
    println!("cargo:rerun-if-env-changed={ALLOW_MISSING_SLANG_ENV}");
    println!("cargo:rerun-if-changed=slang/manifest.json");
    force_rerun_every_build()?;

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

fn force_rerun_every_build() -> io::Result<()> {
    // Updating a declared rerun-if-changed file on every run makes Cargo rerun
    // this script on the next invocation, so the latest-release check below
    // really happens on every build rather than only after source changes.
    let stamp = cargo_dir("OUT_DIR")?.join("ngpu-slang-latest-check.stamp");
    println!("cargo:rerun-if-changed={}", stamp.display());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    fs::write(&stamp, format!("{nanos}\n"))
}

fn expand_template(template: &str, platform: &str, tag: &str, version: &str) -> String {
    template
        .replace("{platform}", platform)
        .replace("{tag}", tag)
        .replace("{version}", version)
}

fn resolve_platform(
    info: &PlatformInfo,
    platform: &str,
    tag: &str,
    version: &str,
) -> ResolvedPlatform {
    ResolvedPlatform {
        files: info
            .file_templates
            .iter()
            .map(|file| expand_template(file, platform, tag, version))
            .collect(),
        primary: expand_template(&info.primary_template, platform, tag, version),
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

    match query_latest_release(platform_info, &platform_dir) {
        Ok(release) => {
            let resolved =
                resolve_platform(platform_info, &platform_dir, &release.tag, &release.version);
            if !resolved.files.contains(&resolved.primary) {
                return Err(invalid_data(format!(
                    "primary Slang library {} is not in the file list for {platform_dir}",
                    resolved.primary
                )));
            }
            let (slang_bin_dir, metadata) =
                resolve_slang_bin_dir(manifest_dir, &platform_dir, &release, &resolved)?;
            generate_embedded_module(
                &release.version,
                &slang_bin_dir,
                &resolved,
                &metadata.file_sha256,
                &platform_dir,
            )?;
            Ok(release.version)
        }
        Err(error) => {
            // Offline / rate-limited builds may reuse a previously verified
            // cache, but never an unverified vendored directory.
            if let Some((dir, metadata)) = find_verified_cache(manifest_dir, &platform_dir) {
                let version = metadata
                    .tag
                    .strip_prefix('v')
                    .unwrap_or(&metadata.tag)
                    .to_owned();
                let resolved =
                    resolve_platform(platform_info, &platform_dir, &metadata.tag, &version);
                println!(
                    "cargo:warning=Could not query latest Slang release ({error}); using previously verified cached Slang {} from {}",
                    metadata.tag,
                    dir.display()
                );
                generate_embedded_module(
                    &version,
                    &dir,
                    &resolved,
                    &metadata.file_sha256,
                    &platform_dir,
                )?;
                Ok(version)
            } else {
                Err(error)
            }
        }
    }
}

fn cache_candidates(manifest_dir: &Path, platform_dir: &str) -> io::Result<Vec<PathBuf>> {
    Ok(vec![
        manifest_dir.join("slang").join("bin").join(platform_dir),
        cargo_dir("OUT_DIR")?.join("slang_bin").join(platform_dir),
    ])
}

fn find_verified_cache(
    manifest_dir: &Path,
    platform_dir: &str,
) -> Option<(PathBuf, CacheMetadata)> {
    for dir in cache_candidates(manifest_dir, platform_dir).ok()? {
        if let Ok(metadata) = read_cache_metadata(&dir) {
            let files: Vec<String> = metadata.file_sha256.keys().cloned().collect();
            if !files.is_empty() && verify_slang_dir(&dir, &files, &metadata.file_sha256).is_ok() {
                return Some((dir, metadata));
            }
        }
    }
    None
}

/// Locate libraries matching the latest release, downloading into the local
/// gitignored cache when possible and falling back to `OUT_DIR` for read-only
/// checkouts.
fn resolve_slang_bin_dir(
    manifest_dir: &Path,
    platform_dir: &str,
    release: &ReleaseAsset,
    resolved: &ResolvedPlatform,
) -> io::Result<(PathBuf, CacheMetadata)> {
    let candidates = cache_candidates(manifest_dir, platform_dir)?;
    for dir in &candidates {
        if let Ok(metadata) = read_cache_metadata(dir)
            && metadata.tag == release.tag
            && metadata.asset == release.name
            && metadata.digest == release.digest
            && verify_slang_dir(dir, &resolved.files, &metadata.file_sha256).is_ok()
        {
            println!(
                "cargo:warning=Using cached latest Slang {} ({}) from {}",
                release.tag,
                release.name,
                dir.display()
            );
            return Ok((dir.clone(), metadata));
        }
    }

    let vendored_dir = candidates[0].clone();
    let destination = if dir_is_writable(&vendored_dir) {
        vendored_dir
    } else {
        println!(
            "cargo:warning=Cannot write {}; downloading latest Slang {} into OUT_DIR",
            vendored_dir.display(),
            release.tag
        );
        candidates[1].clone()
    };
    println!(
        "cargo:warning=Downloading latest Slang {} ({}) for {} into {}",
        release.tag,
        release.name,
        platform_dir,
        destination.display()
    );
    let metadata = download_slang(&destination, release, resolved)?;
    Ok((destination, metadata))
}

fn read_cache_metadata(dir: &Path) -> io::Result<CacheMetadata> {
    let path = dir.join(CACHE_METADATA_FILE);
    let content = fs::read_to_string(&path)?;
    let tag = extract_json_string(&content, "tag")
        .ok_or_else(|| invalid_data(format!("{} has no tag", path.display())))?;
    let asset = extract_json_string(&content, "asset")
        .ok_or_else(|| invalid_data(format!("{} has no asset", path.display())))?;
    let digest = extract_json_string(&content, "digest")
        .ok_or_else(|| invalid_data(format!("{} has no digest", path.display())))?;
    if !is_sha256(&digest) {
        return Err(invalid_data(format!(
            "{} has an invalid digest",
            path.display()
        )));
    }
    let (_, files_section) = content
        .split_once("\"files\"")
        .ok_or_else(|| invalid_data(format!("{} has no files", path.display())))?;
    // Limit parsing to the files object itself; metadata written by
    // download.sh sorts keys, so other fields may follow it.
    let files_section = extract_json_object(files_section)
        .ok_or_else(|| invalid_data(format!("{} has a malformed files object", path.display())))?;
    let mut file_sha256 = std::collections::HashMap::new();
    for (file, hash) in extract_json_string_pairs(files_section) {
        if file.contains(['/', '\\']) || !is_sha256(&hash) {
            return Err(invalid_data(format!(
                "{} has an invalid file entry {file}",
                path.display()
            )));
        }
        file_sha256.insert(file, hash);
    }
    if file_sha256.is_empty() {
        return Err(invalid_data(format!("{} lists no files", path.display())));
    }
    Ok(CacheMetadata {
        tag,
        asset,
        digest,
        file_sha256,
    })
}

fn write_cache_metadata(dir: &Path, metadata: &CacheMetadata) -> io::Result<()> {
    let mut files: Vec<(&String, &String)> = metadata.file_sha256.iter().collect();
    files.sort();
    let files_json = files
        .iter()
        .map(|(file, hash)| format!("    \"{file}\": \"{hash}\""))
        .collect::<Vec<_>>()
        .join(",\n");
    let content = format!(
        "{{\n  \"tag\": \"{}\",\n  \"asset\": \"{}\",\n  \"digest\": \"{}\",\n  \"files\": {{\n{}\n  }}\n}}\n",
        metadata.tag, metadata.asset, metadata.digest, files_json
    );
    let path = dir.join(CACHE_METADATA_FILE);
    let temp = unique_temp_path(dir, "ngpu-slang-cache");
    fs::write(&temp, content)?;
    fs::rename(&temp, &path)
}

fn extract_json_object(input: &str) -> Option<&str> {
    let start = input.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, ch) in input[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&input[start..start + offset + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_json_string_pairs(json: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut rest = json;
    while let Some((key, after_key)) = take_json_string(rest) {
        let Some(after_colon) = after_key.trim_start().strip_prefix(':') else {
            break;
        };
        let Some((value, after_value)) = take_json_string(after_colon) else {
            break;
        };
        pairs.push((key, value));
        rest = after_value;
    }
    pairs
}

fn take_json_string(input: &str) -> Option<(String, &str)> {
    let start = input.find('"')? + 1;
    let mut value = String::new();
    let mut chars = input[start..].char_indices();
    while let Some((offset, ch)) = chars.next() {
        match ch {
            '"' => return Some((value, &input[start + offset + 1..])),
            '\\' => {
                let (_, escaped) = chars.next()?;
                value.push(match escaped {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                });
            }
            other => value.push(other),
        }
    }
    None
}

fn query_latest_release(info: &PlatformInfo, platform_dir: &str) -> io::Result<ReleaseAsset> {
    let api_base = env::var("NGPU_SLANG_GITHUB_API_URL")
        .unwrap_or_else(|_| "https://api.github.com".to_owned());
    let url = format!(
        "{}/repos/{}/releases/latest",
        api_base.trim_end_matches('/'),
        info.repository
    );
    let mut command = std::process::Command::new("curl");
    command.args([
        "-fsSL",
        "--retry",
        "3",
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        "User-Agent: ngpu-build",
    ]);
    if let Ok(token) = env::var("GITHUB_TOKEN").or_else(|_| env::var("GH_TOKEN"))
        && !token.trim().is_empty()
    {
        command
            .arg("-H")
            .arg(format!("Authorization: Bearer {}", token.trim()));
    }
    let output = command
        .arg(&url)
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("failed to run curl for {url}: {e}")))?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "GitHub latest-release query failed for {} with status {}: {}",
            info.repository,
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let json = String::from_utf8(output.stdout)
        .map_err(|e| invalid_data(format!("GitHub API returned non-UTF-8 JSON: {e}")))?;
    parse_latest_release(&json, info, platform_dir)
}

fn parse_latest_release(
    json: &str,
    info: &PlatformInfo,
    platform_dir: &str,
) -> io::Result<ReleaseAsset> {
    let tag = extract_json_string(json, "tag_name").ok_or_else(|| {
        invalid_data(format!(
            "GitHub latest release for {} has no tag_name",
            info.repository
        ))
    })?;
    let version = tag.strip_prefix('v').unwrap_or(&tag).to_owned();
    let asset_name = expand_template(&info.asset_template, platform_dir, &tag, &version);

    // Exact asset-name match: similarly named debug-info/glibc assets must not
    // be selected. Fields for this asset follow its name in the API response.
    let name_marker = format!("\"name\": \"{asset_name}\"");
    let name_marker_compact = format!("\"name\":\"{asset_name}\"");
    let asset_start = json
        .find(&name_marker)
        .or_else(|| json.find(&name_marker_compact))
        .ok_or_else(|| {
            invalid_data(format!(
                "latest {} release {tag} has no asset {asset_name}",
                info.repository
            ))
        })?;
    let asset_section = &json[asset_start..];
    let asset_section = match asset_section[1..].find("\"name\":") {
        Some(next) => &asset_section[..next + 1],
        None => asset_section,
    };
    let url = extract_json_string(asset_section, "browser_download_url").ok_or_else(|| {
        invalid_data(format!(
            "GitHub asset {asset_name} has no browser_download_url"
        ))
    })?;
    let digest_field = extract_json_string(asset_section, "digest").ok_or_else(|| {
        invalid_data(format!(
            "GitHub asset {asset_name} has no digest; refusing unverified download"
        ))
    })?;
    let digest = digest_field
        .strip_prefix("sha256:")
        .ok_or_else(|| {
            invalid_data(format!(
                "GitHub asset {asset_name} digest is not SHA-256: {digest_field}"
            ))
        })?
        .to_ascii_lowercase();
    if !is_sha256(&digest) {
        return Err(invalid_data(format!(
            "GitHub asset {asset_name} has an invalid SHA-256 digest"
        )));
    }
    Ok(ReleaseAsset {
        tag,
        version,
        name: asset_name,
        url,
        digest,
    })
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
    resolved: &ResolvedPlatform,
    file_sha256: &std::collections::HashMap<String, String>,
    platform_dir: &str,
) -> io::Result<()> {
    verify_slang_dir(vendored_dir, &resolved.files, file_sha256)?;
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
            resolved.primary
        ),
        "/// Embedded Slang library files (filename, bytes)\npub const SLANG_FILES: &[(&str, &[u8])] = &[\n".to_owned(),
    ];

    for file in &resolved.files {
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
                "slang/manifest.json is missing complete platform data for {platform}"
            ))
        })?;
        platforms.insert((*platform).to_owned(), info);
    }
    Ok(SlangManifest { platforms })
}

fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let (_, after_key) = json.split_once(&format!("\"{key}\""))?;
    let (_, after_colon) = after_key.split_once(':')?;
    let (value, _) = take_json_string(after_colon)?;
    Some(value)
}

fn extract_platform_info(json: &str, platform: &str) -> Option<PlatformInfo> {
    let (_, section) = json.split_once(&format!("\"{platform}\""))?;
    // Fields are read by first occurrence after the platform key, so later
    // platforms in the manifest cannot leak into this platform.
    let repository = extract_json_string(section, "repository")?;
    let asset_template = extract_json_string(section, "asset")?;
    let (_, after_files) = section.split_once("\"files\"")?;
    let (_, after_open) = after_files.split_once('[')?;
    let (array_content, _) = after_open.split_once(']')?;
    let mut file_templates = Vec::new();
    let mut rest = array_content;
    while let Some((file, after)) = take_json_string(rest) {
        if file.contains(['/', '\\']) {
            return None;
        }
        file_templates.push(file);
        rest = after;
    }
    if file_templates.is_empty() {
        return None;
    }
    let primary_template = extract_json_string(section, "primary")?;
    Some(PlatformInfo {
        repository,
        asset_template,
        file_templates,
        primary_template,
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

/// Download, verify, and install the latest Slang archive.
///
/// The archive hash is checked against the GitHub API digest before
/// extraction. Required libraries are staged, hashed, renamed into
/// `destination`, and recorded in cache metadata; a partial or tampered
/// download can therefore never be embedded or later trusted as cache.
fn download_slang(
    destination: &Path,
    release: &ReleaseAsset,
    resolved: &ResolvedPlatform,
) -> io::Result<CacheMetadata> {
    fs::create_dir_all(destination)?;
    let out_dir = cargo_dir("OUT_DIR")?;
    fs::create_dir_all(&out_dir)?;
    let zip_part = unique_temp_path(&out_dir, &format!("{}.part", release.name));
    let extract_dir = unique_temp_path(&out_dir, "slang-extract");
    let destination_parent = destination.parent().ok_or_else(|| {
        invalid_data(format!(
            "Slang destination has no parent directory: {}",
            destination.display()
        ))
    })?;
    let stage_dir = unique_temp_path(destination_parent, "ngpu-slang-stage");
    let previous_metadata = read_cache_metadata(destination).ok();

    let result = (|| {
        let status = std::process::Command::new("curl")
            .args([
                "-fsSL",
                "--retry",
                "3",
                "-H",
                "User-Agent: ngpu-build",
                "-o",
            ])
            .arg(&zip_part)
            .arg(&release.url)
            .status()
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("failed to run curl for {}: {e}", release.url),
                )
            })?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "curl download failed for {} with status {status}",
                release.url
            )));
        }
        verify_sha256(&zip_part, &release.digest, "Slang archive")?;

        fs::create_dir_all(&extract_dir)?;
        extract_archive(&zip_part, &extract_dir)?;
        fs::create_dir_all(&stage_dir)?;

        let mut file_sha256 = std::collections::HashMap::new();
        for file_name in &resolved.files {
            let src_path = find_file_recursive(&extract_dir, file_name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "required Slang library {file_name} not found in {}",
                        release.name
                    ),
                )
            })?;
            let staged = stage_dir.join(file_name);
            fs::copy(&src_path, &staged)?;
            file_sha256.insert(file_name.clone(), sha256_file(&staged)?);
        }
        verify_slang_dir(&stage_dir, &resolved.files, &file_sha256)?;

        for file_name in &resolved.files {
            fs::rename(stage_dir.join(file_name), destination.join(file_name))?;
        }
        verify_slang_dir(destination, &resolved.files, &file_sha256)?;

        let metadata = CacheMetadata {
            tag: release.tag.clone(),
            asset: release.name.clone(),
            digest: release.digest.clone(),
            file_sha256,
        };
        write_cache_metadata(destination, &metadata)?;

        // Remove versioned libraries from a previous release that are no
        // longer part of the current file list.
        if let Some(previous) = &previous_metadata {
            for old_file in previous.file_sha256.keys() {
                if !resolved.files.contains(old_file) {
                    let _ = fs::remove_file(destination.join(old_file));
                }
            }
        }
        println!(
            "cargo:warning=Downloaded and verified {}/{} Slang {} libraries to {}",
            resolved.files.len(),
            resolved.files.len(),
            release.tag,
            destination.display()
        );
        Ok(metadata)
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

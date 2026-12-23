//! Embeds Slang compiler binaries via `include_bytes!`. Each run queries the latest GitHub
//! release and downloads it if the cache does not match; the archive SHA-256 is verified
//! against the GitHub API digest (no version or hash pinned). On Windows the latest DXC
//! release (`dxcompiler.dll`/`dxil.dll`, Slang's DXIL pass-through compiler) is fetched the
//! same way and embedded next to the Slang libraries, so DXIL compilation does not depend
//! on a Windows SDK install being on `PATH`. Reruns only when an input
//! changes (env, `slang/manifest.json`, `ngpu_std` sources); touch the manifest to recheck.
//! Cache hits verify library SHA-256 hashes, so a truncated cache restored by CI is re-downloaded instead of embedded.
//! Missing/incomplete/mismatched binaries fail the build unless `NGPU_ALLOW_MISSING_SLANG=1`.

#![allow(clippy::uninlined_format_args)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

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
    dxc: Option<DxcInfo>,
}

/// DXC pass-through compiler fetched alongside Slang (Windows DXIL target).
/// `files` are archive paths (the DXC zip ships several architectures under
/// `bin/{arch}/`); libraries land in the cache under their basename.
#[derive(Debug)]
struct DxcInfo {
    repository: String,
    files: Vec<String>,
}

impl DxcInfo {
    fn basenames(&self) -> Vec<String> {
        self.files
            .iter()
            .map(|file| archive_basename(file).to_owned())
            .collect()
    }
}

fn archive_basename(file: &str) -> &str {
    file.rsplit('/').next().unwrap_or(file)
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
struct FileRecord {
    sha256: String,
    size: u64,
}

type FileRecords = std::collections::HashMap<String, FileRecord>;

#[derive(Debug, Clone)]
struct CacheMetadata {
    tag: String,
    asset: String,
    digest: String,
    dxc: Option<ReleaseAsset>,
    files: FileRecords,
}

const CACHE_METADATA_FILE: &str = ".ngpu-slang-cache.json";

fn cargo_dir(name: &str) -> io::Result<PathBuf> {
    env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{name} is not set")))
}

/// Omits the git hash: per-entry keys are content-addressed, so shader changes miss per entry;
/// only a Slang upgrade or version bump invalidates all entries.
fn emit_ngpu_cache_version(slang_semver_label: Option<&str>) {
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

/// Dependency-free, avoiding a build dependency just to verify Slang archives and cached libraries.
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

    const fn new() -> Self {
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
            let (head, rest) = input.split_at(take);
            for (dst, &src) in self.buffer.iter_mut().skip(self.buffer_len).zip(head) {
                *dst = src;
            }
            self.buffer_len += take;
            input = rest;
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while let Some((block, rest)) = input.split_first_chunk::<64>() {
            self.compress(block);
            input = rest;
        }
        if !input.is_empty() {
            for (dst, &src) in self.buffer.iter_mut().zip(input) {
                *dst = src;
            }
            self.buffer_len = input.len();
        }
    }

    const fn round(state: &mut [u32; 8], constant: u32, word: u32) {
        let sigma1 =
            state[4].rotate_right(6) ^ state[4].rotate_right(11) ^ state[4].rotate_right(25);
        let choose = (state[4] & state[5]) ^ ((!state[4]) & state[6]);
        let temp1 = state[7]
            .wrapping_add(sigma1)
            .wrapping_add(choose)
            .wrapping_add(constant)
            .wrapping_add(word);
        let sigma0 =
            state[0].rotate_right(2) ^ state[0].rotate_right(13) ^ state[0].rotate_right(22);
        let majority = (state[0] & state[1]) ^ (state[0] & state[2]) ^ (state[1] & state[2]);
        let temp2 = sigma0.wrapping_add(majority);
        state.rotate_right(1);
        state[0] = temp1.wrapping_add(temp2);
        state[4] = state[4].wrapping_add(temp1);
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut window = [0u32; 16];
        let (chunks, _) = block.as_chunks::<4>();
        for (word, &bytes) in window.iter_mut().zip(chunks) {
            *word = u32::from_be_bytes(bytes);
        }
        let mut state = self.state;
        for (&constant, &word) in Self::K.iter().zip(&window) {
            Self::round(&mut state, constant, word);
        }
        for &constant in Self::K.iter().skip(16) {
            let small0 = window[1].rotate_right(7) ^ window[1].rotate_right(18) ^ (window[1] >> 3);
            let small1 =
                window[14].rotate_right(17) ^ window[14].rotate_right(19) ^ (window[14] >> 10);
            let word = window[0]
                .wrapping_add(small0)
                .wrapping_add(window[9])
                .wrapping_add(small1);
            window.rotate_left(1);
            window[15] = word;
            Self::round(&mut state, constant, word);
        }
        for (target, value) in self.state.iter_mut().zip(state) {
            *target = target.wrapping_add(value);
        }
    }

    fn finalize(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0]);
        }
        let len_bytes = bit_len.to_be_bytes();
        self.buffer[56..64].copy_from_slice(&len_bytes);
        let block = self.buffer;
        self.compress(&block);
        self.state
            .iter()
            .fold(String::with_capacity(64), |mut out, word| {
                let _ = write!(out, "{word:08x}");
                out
            })
    }
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(buffer.as_mut_slice())?;
        if read == 0 {
            break;
        }
        let chunk = buffer
            .get(..read)
            .ok_or_else(|| io::Error::other("read returned more bytes than the buffer holds"))?;
        hasher.update(chunk);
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

fn verify_slang_dir(dir: &Path, files: &[String], records: &FileRecords) -> io::Result<()> {
    for file in files {
        let record = records.get(file).ok_or_else(|| {
            invalid_data(format!("Slang cache metadata has no SHA-256 for {file}"))
        })?;
        verify_sha256(&dir.join(file), &record.sha256, "Slang library")?;
        verify_library_magic(&dir.join(file))?;
    }
    Ok(())
}

/// Rejects extractor-mangled libraries whose hash was recorded after mangling,
/// so hash verification alone cannot catch them: `python3 -m zipfile` turns a
/// symlink entry (e.g. `libslang-compiler.so` -> `libslang-compiler.so.0.<ver>`)
/// into a regular file holding the link target text, and that 32-byte file was
/// hashed, cached, embedded, and only failed at dlopen with "file too short".
fn verify_library_magic(path: &Path) -> io::Result<()> {
    let mut file = fs::File::open(path)?;
    let mut magic = [0u8; 4];
    let read = file.read(&mut magic)?;
    let magic = magic.get(..read).unwrap_or_default();
    let known = magic.starts_with(b"\x7fELF")
        || magic.starts_with(b"MZ")
        || matches!(
            magic,
            b"\xfe\xed\xfa\xce"
                | b"\xfe\xed\xfa\xcf"
                | b"\xce\xfa\xed\xfe"
                | b"\xcf\xfa\xed\xfe"
                | b"\xca\xfe\xba\xbe"
        );
    if known {
        Ok(())
    } else {
        Err(invalid_data(format!(
            "Slang library {} is not an ELF/Mach-O/PE binary ({} bytes, starts {magic:02x?}); \
             the archive extractor likely mangled a symlink entry",
            path.display(),
            fs::metadata(path).map_or(0, |m| m.len())
        )))
    }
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

fn expand_template(template: &str, platform: &str, tag: &str, version: &str) -> String {
    template
        .replace(&placeholder("platform"), platform)
        .replace(&placeholder("tag"), tag)
        .replace(&placeholder("version"), version)
}

fn placeholder(name: &str) -> String {
    format!("{{{name}}}")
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

    let queried = query_latest_release(platform_info, &platform_dir).and_then(|release| {
        let dxc = match &platform_info.dxc {
            Some(dxc_info) => Some(query_latest_dxc(dxc_info)?),
            None => None,
        };
        Ok((release, dxc))
    });
    match queried {
        Ok((release, dxc)) => {
            let mut resolved =
                resolve_platform(platform_info, &platform_dir, &release.tag, &release.version);
            if let Some(dxc_info) = &platform_info.dxc {
                resolved.files.extend(dxc_info.basenames());
            }
            if !resolved.files.contains(&resolved.primary) {
                return Err(invalid_data(format!(
                    "primary Slang library {} is not in the file list for {platform_dir}",
                    resolved.primary
                )));
            }
            let slang_bin_dir = resolve_slang_bin_dir(
                manifest_dir,
                &platform_dir,
                &release,
                dxc.as_ref(),
                platform_info,
                &resolved,
            )?;
            generate_embedded_module(&release.version, &slang_bin_dir, &resolved, &platform_dir)?;
            Ok(release.version)
        }
        Err(error) => {
            if let Some((dir, metadata)) = find_verified_cache(manifest_dir, &platform_dir) {
                let version = metadata
                    .tag
                    .strip_prefix('v')
                    .unwrap_or(&metadata.tag)
                    .to_owned();
                let mut resolved =
                    resolve_platform(platform_info, &platform_dir, &metadata.tag, &version);
                if let Some(dxc_info) = &platform_info.dxc {
                    resolved.files.extend(dxc_info.basenames());
                }
                // An older cache may predate a required file (e.g. DXC); embed
                // only what the verified cache actually holds.
                resolved
                    .files
                    .retain(|file| metadata.files.contains_key(file));
                println!(
                    "cargo:warning=Could not query latest Slang release ({error}); using previously verified cached Slang {} from {}",
                    metadata.tag,
                    dir.display()
                );
                generate_embedded_module(&version, &dir, &resolved, &platform_dir)?;
                Ok(version)
            } else {
                Err(error)
            }
        }
    }
}

fn cache_candidates(manifest_dir: &Path, platform_dir: &str) -> io::Result<[PathBuf; 2]> {
    Ok([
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
            let files: Vec<String> = metadata.files.keys().cloned().collect();
            if !files.is_empty() && verify_slang_dir(&dir, &files, &metadata.files).is_ok() {
                return Some((dir, metadata));
            }
        }
    }
    None
}

/// Downloads into the gitignored cache, falling back to `OUT_DIR` for read-only checkouts.
fn cache_matches(
    dir: &Path,
    release: &ReleaseAsset,
    dxc: Option<&ReleaseAsset>,
    resolved: &ResolvedPlatform,
) -> bool {
    let Ok(metadata) = read_cache_metadata(dir) else {
        return false;
    };
    let dxc_matches = match (&metadata.dxc, dxc) {
        (None, None) => true,
        (Some(cached), Some(latest)) => {
            (&cached.tag, &cached.name, &cached.digest)
                == (&latest.tag, &latest.name, &latest.digest)
        }
        _ => false,
    };
    dxc_matches
        && (&metadata.tag, &metadata.asset, &metadata.digest)
            == (&release.tag, &release.name, &release.digest)
        && verify_slang_dir(dir, &resolved.files, &metadata.files).is_ok()
}

fn resolve_slang_bin_dir(
    manifest_dir: &Path,
    platform_dir: &str,
    release: &ReleaseAsset,
    dxc: Option<&ReleaseAsset>,
    platform_info: &PlatformInfo,
    resolved: &ResolvedPlatform,
) -> io::Result<PathBuf> {
    let [vendored_dir, fallback_dir] = cache_candidates(manifest_dir, platform_dir)?;
    for dir in [&vendored_dir, &fallback_dir] {
        if cache_matches(dir, release, dxc, resolved) {
            println!(
                "cargo:warning=Using cached latest Slang {} ({}) from {}",
                release.tag,
                release.name,
                dir.display()
            );
            return Ok(dir.clone());
        }
    }

    let destination = if dir_is_writable(&vendored_dir) {
        vendored_dir
    } else {
        println!(
            "cargo:warning=Cannot write {}; downloading latest Slang {} into OUT_DIR",
            vendored_dir.display(),
            release.tag
        );
        fallback_dir
    };
    // Parallel cargo builds share the vendored cache directory; serialize the
    // download so renames and metadata writes cannot interleave, then recheck
    // the cache in case another build populated it while we waited.
    let _lock = DownloadLock::acquire(&destination);
    if cache_matches(&destination, release, dxc, resolved) {
        return Ok(destination);
    }
    println!(
        "cargo:warning=Downloading latest Slang {} ({}) for {} into {}",
        release.tag,
        release.name,
        platform_dir,
        destination.display()
    );
    let slang_files: Vec<String> = resolved
        .files
        .iter()
        .filter(|file| {
            platform_info
                .dxc
                .as_ref()
                .is_none_or(|dxc_info| !dxc_info.basenames().contains(file))
        })
        .cloned()
        .collect();
    let mut files = download_archive_files(&destination, release, &slang_files, "Slang")?;
    if let (Some(dxc_release), Some(dxc_info)) = (dxc, &platform_info.dxc) {
        println!(
            "cargo:warning=Downloading latest DXC {} ({}) for {} into {}",
            dxc_release.tag,
            dxc_release.name,
            platform_dir,
            destination.display()
        );
        files.extend(download_archive_files(
            &destination,
            dxc_release,
            &dxc_info.files,
            "DXC",
        )?);
    }
    let previous_metadata = read_cache_metadata(&destination).ok();
    let metadata = CacheMetadata {
        tag: release.tag.clone(),
        asset: release.name.clone(),
        digest: release.digest.clone(),
        dxc: dxc.cloned(),
        files,
    };
    write_cache_metadata(&destination, &metadata)?;
    if let Some(previous) = &previous_metadata {
        for old_file in previous.files.keys() {
            if !resolved.files.contains(old_file) {
                let _ = fs::remove_file(destination.join(old_file));
            }
        }
    }
    Ok(destination)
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
    let dxc = match (
        extract_json_string(&content, "dxc_tag"),
        extract_json_string(&content, "dxc_asset"),
        extract_json_string(&content, "dxc_digest"),
    ) {
        (Some(tag), Some(name), Some(digest)) if is_sha256(&digest) => Some(ReleaseAsset {
            version: tag.strip_prefix('v').unwrap_or(&tag).to_owned(),
            tag,
            name,
            url: String::new(),
            digest,
        }),
        (None, None, None) => None,
        _ => {
            return Err(invalid_data(format!(
                "{} has incomplete DXC cache metadata",
                path.display()
            )));
        }
    };
    let sizes = read_string_map(&content, "sizes", &path)?
        .into_iter()
        .map(|(file, size)| {
            size.parse::<u64>()
                .map(|size| (file.clone(), size))
                .map_err(|e| {
                    invalid_data(format!(
                        "{} has an invalid size for {file}: {e}",
                        path.display()
                    ))
                })
        })
        .collect::<io::Result<std::collections::HashMap<String, u64>>>()?;
    let mut files = FileRecords::new();
    for (file, sha256) in read_string_map(&content, "files", &path)? {
        if file.contains(['/', '\\']) || !is_sha256(&sha256) {
            return Err(invalid_data(format!(
                "{} has an invalid file entry {file}",
                path.display()
            )));
        }
        let size = sizes
            .get(&file)
            .copied()
            .ok_or_else(|| invalid_data(format!("{} has no size for {file}", path.display())))?;
        files.insert(file, FileRecord { sha256, size });
    }
    if files.is_empty() {
        return Err(invalid_data(format!("{} lists no files", path.display())));
    }
    Ok(CacheMetadata {
        tag,
        asset,
        digest,
        dxc,
        files,
    })
}

fn read_string_map(content: &str, key: &str, path: &Path) -> io::Result<Vec<(String, String)>> {
    let (_, section) = content
        .split_once(&format!("\"{key}\""))
        .ok_or_else(|| invalid_data(format!("{} has no {key}", path.display())))?;
    let object = extract_json_object(section)
        .ok_or_else(|| invalid_data(format!("{} has a malformed {key} object", path.display())))?;
    Ok(extract_json_string_pairs(object))
}

fn write_cache_metadata(dir: &Path, metadata: &CacheMetadata) -> io::Result<()> {
    let mut files: Vec<(&String, &FileRecord)> = metadata.files.iter().collect();
    files.sort_by_key(|&(file, _)| file);
    let object_body = |value: fn(&FileRecord) -> String| {
        files
            .iter()
            .map(|(file, record)| format!("    \"{file}\": \"{}\"", value(record)))
            .collect::<Vec<_>>()
            .join(",\n")
    };
    let hashes_json = object_body(|record| record.sha256.clone());
    let sizes_json = object_body(|record| record.size.to_string());
    let dxc_json = metadata.dxc.as_ref().map_or_else(String::new, |dxc| {
        format!(
            "  \"dxc_tag\": \"{}\",\n  \"dxc_asset\": \"{}\",\n  \"dxc_digest\": \"{}\",\n",
            dxc.tag, dxc.name, dxc.digest
        )
    });
    let content = format!(
        "{{\n  \"tag\": \"{}\",\n  \"asset\": \"{}\",\n  \"digest\": \"{}\",\n{}  \"files\": {{\n{}\n  }},\n  \"sizes\": {{\n{}\n  }}\n}}\n",
        metadata.tag, metadata.asset, metadata.digest, dxc_json, hashes_json, sizes_json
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
    for (offset, ch) in input.get(start..)?.char_indices() {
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
                    return input.get(start..=start + offset);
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
    let mut chars = input.get(start..)?.char_indices();
    while let Some((offset, ch)) = chars.next() {
        match ch {
            '"' => return input.get(start + offset + 1..).map(|rest| (value, rest)),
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
    let json = fetch_latest_release_json(&info.repository)?;
    parse_latest_release(&json, &info.repository, |name, tag, version| {
        name == expand_template(&info.asset_template, platform_dir, tag, version)
    })
}

/// DXC assets are date-named (`dxc_YYYY_MM_DD.zip`), so match by shape, not template.
fn query_latest_dxc(info: &DxcInfo) -> io::Result<ReleaseAsset> {
    let json = fetch_latest_release_json(&info.repository)?;
    parse_latest_release(&json, &info.repository, |name, _, _| {
        name.starts_with("dxc_")
            && Path::new(name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
    })
}

fn fetch_latest_release_json(repository: &str) -> io::Result<String> {
    let api_base = env::var("NGPU_SLANG_GITHUB_API_URL")
        .unwrap_or_else(|_| "https://api.github.com".to_owned());
    let url = format!(
        "{}/repos/{}/releases/latest",
        api_base.trim_end_matches('/'),
        repository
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
            repository,
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    String::from_utf8(output.stdout)
        .map_err(|e| invalid_data(format!("GitHub API returned non-UTF-8 JSON: {e}")))
}

fn parse_latest_release(
    json: &str,
    repository: &str,
    asset_matches: impl Fn(&str, &str, &str) -> bool,
) -> io::Result<ReleaseAsset> {
    let tag = extract_json_string(json, "tag_name").ok_or_else(|| {
        invalid_data(format!(
            "GitHub latest release for {repository} has no tag_name"
        ))
    })?;
    let version = tag.strip_prefix('v').unwrap_or(&tag).to_owned();

    let mut found: Option<(String, &str)> = None;
    let mut rest = json;
    while let Some(name_at) = rest.find("\"name\":") {
        let after = rest.get(name_at + 7..).unwrap_or_default();
        let Some((name, _)) = take_json_string(after) else {
            break;
        };
        let section = rest.get(name_at..).unwrap_or_default();
        let section = section
            .get(1..)
            .and_then(|tail| tail.find("\"name\":"))
            .map_or(section, |next| section.get(..=next).unwrap_or(section));
        if asset_matches(&name, &tag, &version) {
            if found.is_some() {
                return Err(invalid_data(format!(
                    "latest {repository} release {tag} has multiple matching assets"
                )));
            }
            found = Some((name, section));
        }
        rest = after;
    }
    let (asset_name, asset_section) = found.ok_or_else(|| {
        invalid_data(format!(
            "latest {repository} release {tag} has no matching asset"
        ))
    })?;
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

/// Distinguishes a normal checkout from `cargo publish` verification, which rejects writes under the manifest dir.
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

fn generate_embedded_module(
    version: &str,
    vendored_dir: &Path,
    resolved: &ResolvedPlatform,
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

fn parse_file_array(section: &str) -> Option<Vec<String>> {
    let (_, after_files) = section.split_once("\"files\"")?;
    let (_, after_open) = after_files.split_once('[')?;
    let (array_content, _) = after_open.split_once(']')?;
    let mut files = Vec::new();
    let mut rest = array_content;
    while let Some((file, after)) = take_json_string(rest) {
        if file.contains('\\') || file.split('/').any(|part| part == ".." || part.is_empty()) {
            return None;
        }
        files.push(file);
        rest = after;
    }
    if files.is_empty() {
        return None;
    }
    Some(files)
}

fn extract_platform_info(json: &str, platform: &str) -> Option<PlatformInfo> {
    let (_, section) = json.split_once(&format!("\"{platform}\""))?;
    // Bound the section at the next platform so nested blocks (e.g. "dxc")
    // cannot leak into a following platform's parse.
    let section_end = [
        "windows-x86_64",
        "linux-x86_64",
        "linux-aarch64",
        "macos-x86_64",
        "macos-aarch64",
        "android-aarch64",
    ]
    .iter()
    .filter(|&&other| other != platform)
    .filter_map(|other| section.find(&format!("\"{other}\"")))
    .min()
    .unwrap_or(section.len());
    let section = section.get(..section_end)?;
    let repository = extract_json_string(section, "repository")?;
    let asset_template = extract_json_string(section, "asset")?;
    let file_templates = parse_file_array(section)?;
    let primary_template = extract_json_string(section, "primary")?;
    let dxc = match section.split_once("\"dxc\"") {
        Some((_, dxc_section)) => Some(DxcInfo {
            repository: extract_json_string(dxc_section, "repository")?,
            files: parse_file_array(dxc_section)?,
        }),
        None => None,
    };
    Some(PlatformInfo {
        repository,
        asset_template,
        file_templates,
        primary_template,
        dxc,
    })
}

/// Cargo target, not build host: cross-compiling must embed the target's libraries.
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

/// Archive hash checked before extraction; libraries are staged, hashed, renamed, and recorded,
/// so a partial or tampered download is never embedded or trusted as cache.
fn download_archive_files(
    destination: &Path,
    release: &ReleaseAsset,
    file_names: &[String],
    label: &str,
) -> io::Result<FileRecords> {
    fs::create_dir_all(destination)?;
    let out_dir = cargo_dir("OUT_DIR")?;
    fs::create_dir_all(&out_dir)?;
    let zip_part = unique_temp_path(&out_dir, &format!("{}.part", release.name));
    let extract_dir = unique_temp_path(&out_dir, "slang-extract");
    let destination_parent = destination.parent().ok_or_else(|| {
        invalid_data(format!(
            "{label} destination has no parent directory: {}",
            destination.display()
        ))
    })?;
    let stage_dir = unique_temp_path(destination_parent, "ngpu-slang-stage");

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
        verify_sha256(&zip_part, &release.digest, &format!("{label} archive"))?;

        fs::create_dir_all(&extract_dir)?;
        extract_archive(&zip_part, &extract_dir, label)?;
        fs::create_dir_all(&stage_dir)?;

        let mut files = FileRecords::new();
        for file_name in file_names {
            let src_path = find_file_recursive(&extract_dir, file_name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "required {label} library {file_name} not found in {}",
                        release.name
                    ),
                )
            })?;
            let staged = stage_dir.join(archive_basename(file_name));
            fs::copy(&src_path, &staged)?;
            files.insert(
                archive_basename(file_name).to_owned(),
                FileRecord {
                    sha256: sha256_file(&staged)?,
                    size: fs::metadata(&staged)?.len(),
                },
            );
        }
        let basenames: Vec<String> = file_names
            .iter()
            .map(|file| archive_basename(file).to_owned())
            .collect();
        verify_slang_dir(&stage_dir, &basenames, &files)?;

        for basename in &basenames {
            fs::rename(stage_dir.join(basename), destination.join(basename))?;
        }
        verify_slang_dir(destination, &basenames, &files)?;

        println!(
            "cargo:warning=Downloaded and verified {}/{} {label} {} libraries to {}",
            file_names.len(),
            file_names.len(),
            release.tag,
            destination.display()
        );
        Ok(files)
    })();

    let _ = fs::remove_file(&zip_part);
    let _ = fs::remove_dir_all(&extract_dir);
    let _ = fs::remove_dir_all(&stage_dir);
    result
}

/// Directory-creation lock serializing Slang downloads into a shared cache.
/// Best effort: after a timeout the lock is treated as stale and removed, so a
/// crashed build cannot wedge later builds forever.
struct DownloadLock {
    path: PathBuf,
}

impl DownloadLock {
    fn acquire(destination: &Path) -> Self {
        let parent = destination.parent().unwrap_or(destination);
        let _ = fs::create_dir_all(parent);
        let path = parent.join(".ngpu-slang-download.lock");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(180);
        loop {
            match fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
                Err(_) => {
                    let _ = fs::remove_dir_all(&path);
                    let _ = fs::create_dir(&path);
                    return Self { path };
                }
            }
        }
    }
}

impl Drop for DownloadLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Extracts a zip recreating symlink entries (`S_IFLNK` in the unix mode) as
/// symlinks. Args: archive path, destination directory.
#[cfg(not(target_os = "windows"))]
const EXTRACT_WITH_SYMLINKS: &str = r"
import os, stat, sys, zipfile
archive, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(archive) as z:
    z.extractall(dest)
    for info in z.infolist():
        if stat.S_ISLNK(info.external_attr >> 16):
            target = z.read(info).decode()
            path = os.path.join(dest, info.filename)
            if os.path.lexists(path):
                os.remove(path)
            os.symlink(target, path)
";

fn extract_archive(zip_path: &Path, extract_dir: &Path, label: &str) -> io::Result<()> {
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
    // Minimal containers (e.g. lavapipe CI) may lack unzip, and unzip rejects
    // archives with backslash path separators (the DXC zip); fall back to
    // python3, then tar, when a tool is missing or fails. The python path must
    // recreate symlink entries as symlinks: plain `zipfile -e` writes the link
    // target as file content, embedding a 32-byte text file as the library.
    #[cfg(not(target_os = "windows"))]
    let status = {
        let attempt = |program: &str, args: &[&str]| {
            std::process::Command::new(program)
                .args(args)
                .arg(zip_path)
                .arg(extract_dir)
                .status()
        };
        let unzip = std::process::Command::new("unzip")
            .args(["-o", "-q"])
            .arg(zip_path)
            .arg("-d")
            .arg(extract_dir)
            .status();
        match unzip {
            Ok(status) if status.success() => Ok(status),
            _ => match attempt("python3", &["-c", EXTRACT_WITH_SYMLINKS]) {
                Ok(status) if status.success() => Ok(status),
                _ => std::process::Command::new("tar")
                    .arg("-xf")
                    .arg(zip_path)
                    .arg("-C")
                    .arg(extract_dir)
                    .status(),
            },
        }
    };

    let status = status.map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "failed to extract {label} archive {}: {e}",
                zip_path.display()
            ),
        )
    })?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "failed to extract {label} archive {} with status {status}",
            zip_path.display()
        )))
    }
}

fn find_file_recursive(dir: &Path, name: &str) -> Option<PathBuf> {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.filter_map(std::result::Result::ok) {
            let path = entry.path();
            if path.is_file() {
                // Archive entries may use backslash separators (DXC zip) or
                // nest the library under an architecture directory; match the
                // normalized path suffix so `bin/x64/dxcompiler.dll` does not
                // resolve to the arm64 or x86 build.
                let normalized = path.to_string_lossy().replace('\\', "/");
                if normalized == name
                    || normalized.ends_with(&format!("/{name}"))
                    || (!name.contains('/')
                        && normalized
                            .rsplit('/')
                            .next()
                            .is_some_and(|base| base == name))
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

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

#[path = "build/cache.rs"]
mod cache;
#[path = "build/download.rs"]
mod download;
#[path = "build/embedded.rs"]
mod embedded;
#[path = "build/json.rs"]
mod json;
#[path = "build/manifest.rs"]
mod manifest;
#[path = "build/release.rs"]
mod release;
#[path = "build/sha256.rs"]
mod sha256;
#[path = "build/util.rs"]
mod util;

use std::env;
use std::io;
use std::path::{Path, PathBuf};

use cache::{find_verified_cache, resolve_slang_bin_dir};
use embedded::{generate_embedded_module, generate_empty_embedded_module};
use manifest::{get_platform_dir, load_manifest};
use release::{query_latest_dxc, query_latest_release};
use util::{
    ALLOW_MISSING_SLANG_ENV, allow_missing_slang, archive_basename, emit_ngpu_cache_version,
    emit_ngpu_std_hash, invalid_data,
};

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

fn cargo_dir(name: &str) -> io::Result<PathBuf> {
    env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{name} is not set")))
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-env-changed=NGPU_SLANG_PATH");
    println!("cargo:rerun-if-env-changed=NGPU_SLANG_PLATFORM");
    println!("cargo:rerun-if-env-changed=NGPU_SLANG_GITHUB_API_URL");
    println!("cargo:rerun-if-env-changed=GITHUB_TOKEN");
    println!("cargo:rerun-if-env-changed=GH_TOKEN");
    println!("cargo:rerun-if-env-changed={ALLOW_MISSING_SLANG_ENV}");
    println!("cargo:rerun-if-changed=slang/manifest.json");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/cache.rs");
    println!("cargo:rerun-if-changed=build/download.rs");
    println!("cargo:rerun-if-changed=build/embedded.rs");
    println!("cargo:rerun-if-changed=build/json.rs");
    println!("cargo:rerun-if-changed=build/manifest.rs");
    println!("cargo:rerun-if-changed=build/release.rs");
    println!("cargo:rerun-if-changed=build/sha256.rs");
    println!("cargo:rerun-if-changed=build/util.rs");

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

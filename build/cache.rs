use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::download::{DownloadLock, download_archive_files};
use crate::json::{extract_json_object, extract_json_string, extract_json_string_pairs};
use crate::sha256::verify_slang_dir;
use crate::util::{dir_is_writable, invalid_data, is_sha256, unique_temp_path};
use crate::{
    CacheMetadata, FileRecord, FileRecords, PlatformInfo, ReleaseAsset, ResolvedPlatform, cargo_dir,
};

const CACHE_METADATA_FILE: &str = ".ngpu-slang-cache.json";

fn cache_candidates(manifest_dir: &Path, platform_dir: &str) -> io::Result<[PathBuf; 2]> {
    Ok([
        manifest_dir.join("slang").join("bin").join(platform_dir),
        cargo_dir("OUT_DIR")?.join("slang_bin").join(platform_dir),
    ])
}

pub fn find_verified_cache(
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

pub fn resolve_slang_bin_dir(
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

pub fn read_cache_metadata(dir: &Path) -> io::Result<CacheMetadata> {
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

pub fn write_cache_metadata(dir: &Path, metadata: &CacheMetadata) -> io::Result<()> {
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

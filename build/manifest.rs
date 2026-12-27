use std::env;
use std::fs;
use std::io;
use std::path::Path;

use crate::json::{extract_json_string, take_json_string};
use crate::util::invalid_data;
use crate::{DxcInfo, PlatformInfo, SlangManifest};

pub fn load_manifest(path: &Path) -> io::Result<SlangManifest> {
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
pub fn get_platform_dir() -> io::Result<String> {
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

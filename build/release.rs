use std::env;
use std::io;
use std::path::Path;

use crate::json::{extract_json_string, take_json_string};
use crate::util::{invalid_data, is_sha256};
use crate::{DxcInfo, PlatformInfo, ReleaseAsset, expand_template};

pub fn query_latest_release(info: &PlatformInfo, platform_dir: &str) -> io::Result<ReleaseAsset> {
    let json = fetch_latest_release_json(&info.repository)?;
    parse_latest_release(&json, &info.repository, |name, tag, version| {
        name == expand_template(&info.asset_template, platform_dir, tag, version)
    })
}

/// DXC assets are date-named (`dxc_YYYY_MM_DD.zip`), so match by shape, not template.
pub fn query_latest_dxc(info: &DxcInfo) -> io::Result<ReleaseAsset> {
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

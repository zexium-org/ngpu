#!/bin/bash
# Downloads and verifies the latest Slang binaries for every platform. Usage: ./download.sh
# No version or SHA-256 pinned; archives verify against the GitHub API digest.

set -euo pipefail

if [ "$#" -ne 0 ]; then
    echo "error: download.sh always fetches the latest Slang release; version arguments are not supported" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

for command in python3 curl unzip find; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "error: ${command} is required" >&2
        exit 1
    fi
done

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "error: sha256sum or shasum is required" >&2
        return 1
    fi
}

verify_sha256() {
    local path="$1"
    local expected="$2"
    local description="$3"
    local actual
    actual="$(sha256_file "$path")"
    if [ "$actual" != "$expected" ]; then
        echo "error: SHA-256 mismatch for ${description} ${path}" >&2
        echo "  expected: ${expected}" >&2
        echo "  actual:   ${actual}" >&2
        return 1
    fi
}

# One row per required file: platform<TAB>tag<TAB>asset<TAB>url<TAB>digest<TAB>filename
# Latest-release metadata is queried once per repository.
MANIFEST_ROWS="$(python3 - <<'PY'
import json
import os
import sys
import urllib.request

manifest = json.load(open("manifest.json"))
api_base = os.environ.get("NGPU_SLANG_GITHUB_API_URL", "https://api.github.com").rstrip("/")
token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
releases = {}

def latest(repository):
    if repository not in releases:
        request = urllib.request.Request(
            f"{api_base}/repos/{repository}/releases/latest",
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "ngpu-download",
                **({"Authorization": f"Bearer {token}"} if token else {}),
            },
        )
        with urllib.request.urlopen(request) as response:
            releases[repository] = json.load(response)
    return releases[repository]

for platform, info in manifest["platforms"].items():
    release = latest(info["repository"])
    tag = release["tag_name"]
    version = tag[1:] if tag.startswith("v") else tag
    asset_name = info["asset"].format(platform=platform, tag=tag, version=version)
    assets = [asset for asset in release.get("assets", []) if asset.get("name") == asset_name]
    if len(assets) != 1:
        sys.exit(f"error: latest {info['repository']} release {tag} has no exact asset {asset_name}")
    asset = assets[0]
    digest = asset.get("digest") or ""
    if not digest.startswith("sha256:") or len(digest) != len("sha256:") + 64:
        sys.exit(f"error: GitHub asset {asset_name} has no SHA-256 digest; refusing unverified download")
    for template in info["files"]:
        filename = template.format(platform=platform, tag=tag, version=version)
        print("\t".join([
            platform,
            tag,
            asset_name,
            asset["browser_download_url"],
            digest.removeprefix("sha256:").lower(),
            filename,
        ]))
PY
)"

WORK_DIR="$(mktemp -d "$SCRIPT_DIR/.ngpu-slang-download.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "Downloading and verifying latest Slang binaries..."

current_platform=""
current_tag=""
current_asset=""
current_digest=""
archive_path=""
extract_dir=""
stage_dir=""
destination_dir=""
metadata_rows=""

install_staged_platform() {
    if [ -z "$current_platform" ]; then
        return
    fi
    mkdir -p "$destination_dir"
    # Remove versioned libraries from a previous cache that are no longer required.
    if [ -f "$destination_dir/.ngpu-slang-cache.json" ]; then
        python3 - "$destination_dir/.ngpu-slang-cache.json" "$stage_dir" "$destination_dir" <<'PY'
import json
import os
import sys

metadata_path, stage_dir, destination_dir = sys.argv[1:]
try:
    old_files = json.load(open(metadata_path)).get("files", {})
except Exception:
    old_files = {}
for filename in old_files:
    if "/" not in filename and "\\" not in filename and not os.path.exists(os.path.join(stage_dir, filename)):
        try:
            os.remove(os.path.join(destination_dir, filename))
        except FileNotFoundError:
            pass
PY
    fi
    for staged in "$stage_dir"/*; do
        mv -f "$staged" "$destination_dir/$(basename "$staged")"
    done
    # Cache metadata lives in gitignored slang/bin/ and records download-time hashes.
    printf '%s' "$metadata_rows" | python3 -c '
import json
import sys

tag, asset, digest = sys.argv[1:4]
files = {}
sizes = {}
for line in sys.stdin:
    filename, file_hash, size = line.rstrip("\n").split("\t")
    files[filename] = file_hash
    sizes[filename] = size
json.dump({"tag": tag, "asset": asset, "digest": digest, "files": files, "sizes": sizes}, open(sys.argv[4], "w"), indent=2, sort_keys=True)
open(sys.argv[4], "a").write("\n")
' "$current_tag" "$current_asset" "$current_digest" "$destination_dir/.ngpu-slang-cache.json"
    echo "  ✓ ${current_platform} (${current_tag})"
}

while IFS=$'\t' read -r platform tag asset url digest filename; do
    if [ "$platform" != "$current_platform" ]; then
        install_staged_platform
        current_platform="$platform"
        current_tag="$tag"
        current_asset="$asset"
        current_digest="$digest"
        metadata_rows=""
        destination_dir="bin/${platform}"
        archive_path="${WORK_DIR}/${platform}.zip"
        extract_dir="${WORK_DIR}/${platform}-extract"
        stage_dir="${WORK_DIR}/${platform}-stage"
        mkdir -p "$extract_dir" "$stage_dir"

        echo "  Downloading ${platform} ${tag}..."
        curl -fsSL --retry 3 -H "User-Agent: ngpu-download" -o "${archive_path}.part" "$url"
        verify_sha256 "${archive_path}.part" "$digest" "Slang archive"
        mv -f "${archive_path}.part" "$archive_path"
        unzip -q -o "$archive_path" -d "$extract_dir"
    fi

    source_path="$(find "$extract_dir" -type f -name "$filename" -print -quit)"
    if [ -z "$source_path" ]; then
        # Required libraries may be symlinks to versioned files in the archive.
        source_path="$(find "$extract_dir" -type l -name "$filename" -print -quit)"
    fi
    if [ -z "$source_path" ]; then
        echo "error: required Slang library ${filename} not found in ${platform} archive" >&2
        exit 1
    fi

    # Dereference so bin/ holds the exact bytes build.rs embeds.
    cp -L "$source_path" "${stage_dir}/${filename}"
    metadata_rows+="${filename}"$'\t'"$(sha256_file "${stage_dir}/${filename}")"$'\t'"$(wc -c < "${stage_dir}/${filename}" | tr -d ' ')"$'\n'
done <<EOF
$MANIFEST_ROWS
EOF

install_staged_platform

# DXC is Slang's DXIL pass-through compiler on Windows; fetch the latest
# release (date-named dxc_*.zip asset) into the windows-x86_64 cache and
# record it in that platform's cache metadata, mirroring build.rs.
echo "  Downloading DXC (windows-x86_64)..."
DXC_ROW="$(python3 - <<'PY'
import json
import os
import sys
import urllib.request

manifest = json.load(open("manifest.json"))
dxc = manifest["platforms"]["windows-x86_64"]["dxc"]
api_base = os.environ.get("NGPU_SLANG_GITHUB_API_URL", "https://api.github.com").rstrip("/")
token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
request = urllib.request.Request(
    f"{api_base}/repos/{dxc['repository']}/releases/latest",
    headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "ngpu-download",
        **({"Authorization": f"Bearer {token}"} if token else {}),
    },
)
with urllib.request.urlopen(request) as response:
    release = json.load(response)
assets = [
    asset for asset in release.get("assets", [])
    if asset.get("name", "").startswith("dxc_") and asset["name"].endswith(".zip")
]
if len(assets) != 1:
    sys.exit(f"error: latest {dxc['repository']} release {release['tag_name']} has no unique dxc_*.zip asset")
asset = assets[0]
digest = asset.get("digest") or ""
if not digest.startswith("sha256:") or len(digest) != len("sha256:") + 64:
    sys.exit(f"error: GitHub asset {asset['name']} has no SHA-256 digest; refusing unverified download")
print("\t".join([
    release["tag_name"],
    asset["name"],
    asset["browser_download_url"],
    digest.removeprefix("sha256:").lower(),
    ",".join(dxc["files"]),
]))
PY
)"
IFS=$'\t' read -r dxc_tag dxc_asset dxc_url dxc_digest dxc_files <<< "$DXC_ROW"
curl -fsSL --retry 3 -H "User-Agent: ngpu-download" -o "${WORK_DIR}/dxc.zip.part" "$dxc_url"
verify_sha256 "${WORK_DIR}/dxc.zip.part" "$dxc_digest" "DXC archive"
mv -f "${WORK_DIR}/dxc.zip.part" "${WORK_DIR}/dxc.zip"
# DXC zip entries use backslash separators; extract by basename via python3.
python3 - "${WORK_DIR}/dxc.zip" "bin/windows-x86_64" "$dxc_files" <<'PY'
import os
import sys
import zipfile

archive, destination, files = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
os.makedirs(destination, exist_ok=True)
with zipfile.ZipFile(archive) as zf:
    # Manifest entries are archive paths (bin/x64/...): the zip also ships
    # arm64/x86 builds under the same basenames.
    by_path = {name.replace("\\", "/"): name for name in zf.namelist()}
    for filename in files:
        if filename not in by_path:
            sys.exit(f"error: required DXC library {filename} not found in archive")
        basename = filename.rsplit("/", 1)[-1]
        with zf.open(by_path[filename]) as src, open(os.path.join(destination, basename), "wb") as dst:
            dst.write(src.read())
PY
python3 - "bin/windows-x86_64/.ngpu-slang-cache.json" "bin/windows-x86_64" "$dxc_tag" "$dxc_asset" "$dxc_digest" "$dxc_files" <<'PY'
import hashlib
import json
import os
import sys

metadata_path, destination, tag, asset, digest, files = sys.argv[1:7]
metadata = json.load(open(metadata_path))
metadata["dxc_tag"] = tag
metadata["dxc_asset"] = asset
metadata["dxc_digest"] = digest
for filename in files.split(","):
    basename = filename.rsplit("/", 1)[-1]
    path = os.path.join(destination, basename)
    metadata["files"][basename] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    metadata.setdefault("sizes", {})[basename] = str(os.path.getsize(path))
json.dump(metadata, open(metadata_path, "w"), indent=2, sort_keys=True)
open(metadata_path, "a").write("\n")
PY
echo "  ✓ dxc (${dxc_tag})"

echo ""
echo "Done! Latest verified libraries downloaded to bin/"
ls -la bin/*/

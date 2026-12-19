#!/bin/bash
# Downloads and verifies the pinned Slang binaries for every supported platform.
# Usage: ./download.sh [version]
#
# The version and SHA-256 hashes come from manifest.json. An explicit version
# is accepted only when it matches the manifest; bump the manifest hashes in
# the same change as a version bump.

set -euo pipefail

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

MANIFEST_VERSION="$(python3 -c 'import json; print(json.load(open("manifest.json"))["version"])')"
VERSION="${1:-$MANIFEST_VERSION}"
if [ "$VERSION" != "$MANIFEST_VERSION" ]; then
    echo "error: requested Slang ${VERSION}, but manifest.json pins ${MANIFEST_VERSION}" >&2
    echo "Update manifest.json version and every archive/file SHA-256 together." >&2
    exit 1
fi

# Emit: platform<TAB>archive-url<TAB>archive-sha256<TAB>file<TAB>file-sha256
# one row per required file. The manifest is the single source of truth.
MANIFEST_ROWS="$(python3 - <<'PY'
import json

manifest = json.load(open("manifest.json"))
version = manifest["version"]
for platform, info in manifest["platforms"].items():
    if platform == "android-aarch64":
        url = info["download_url"].format(version=version)
    else:
        url = manifest["download_url_template"].format(version=version, platform=platform)
    for filename in info["files"]:
        print("\t".join([
            platform,
            url,
            info["archive_sha256"],
            filename,
            info["file_sha256"][filename],
        ]))
PY
)"

WORK_DIR="$(mktemp -d "$SCRIPT_DIR/.ngpu-slang-download.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "Downloading and verifying Slang v${VERSION} binaries..."

current_platform=""
archive_path=""
extract_dir=""
stage_dir=""
destination_dir=""

install_staged_platform() {
    if [ -z "$current_platform" ]; then
        return
    fi
    mkdir -p "$destination_dir"
    for staged in "$stage_dir"/*; do
        mv -f "$staged" "$destination_dir/$(basename "$staged")"
    done
    echo "  ✓ ${current_platform}"
}

while IFS=$'\t' read -r platform url archive_sha256 filename file_sha256; do
    if [ "$platform" != "$current_platform" ]; then
        install_staged_platform
        current_platform="$platform"
        destination_dir="bin/${platform}"
        archive_path="${WORK_DIR}/${platform}.zip"
        extract_dir="${WORK_DIR}/${platform}-extract"
        stage_dir="${WORK_DIR}/${platform}-stage"
        mkdir -p "$extract_dir" "$stage_dir"

        echo "  Downloading ${platform}..."
        curl -fsSL --retry 3 -o "${archive_path}.part" "$url"
        verify_sha256 "${archive_path}.part" "$archive_sha256" "Slang archive"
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

    # Dereference symlinks so bin/ contains the exact verified bytes that
    # build.rs embeds.
    cp -L "$source_path" "${stage_dir}/${filename}"
    verify_sha256 "${stage_dir}/${filename}" "$file_sha256" "Slang library"
done <<EOF
$MANIFEST_ROWS
EOF

install_staged_platform

echo ""
echo "Done! Verified libraries downloaded to bin/"
ls -la bin/*/

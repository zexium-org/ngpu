use anyhow::Context;
use std::fs;
use std::io::Write as _;
use std::path::Path;

/// Whether the cache at `cache_dir` holds exactly `files`.
///
/// The sentinel must match the embedded version and file set, so adding a
/// library (e.g. DXC on Windows) re-extracts instead of reusing a cache that
/// lacks it. Every file's size must also match the embedded bytes: a cache
/// restored from CI artifacts can contain a truncated library that exists
/// and carries a valid sentinel yet fails dlopen with "file too short".
pub(super) fn cache_is_valid(cache_dir: &Path, files: &[(&str, &[u8])], sentinel: &str) -> bool {
    let sentinel_matches =
        fs::read_to_string(cache_dir.join("version.txt")).is_ok_and(|v| v.trim() == sentinel);
    sentinel_matches
        && files.iter().all(|(filename, bytes)| {
            fs::metadata(cache_dir.join(filename))
                .is_ok_and(|m| m.len() == u64::try_from(bytes.len()).unwrap_or(u64::MAX))
        })
}

/// Extract `files` into `cache_dir`, writing the sentinel last so a partial
/// extraction never leaves a valid marker.
pub(super) fn extract_files(
    cache_dir: &Path,
    files: &[(&str, &[u8])],
    sentinel: &str,
) -> anyhow::Result<()> {
    fs::create_dir_all(cache_dir)
        .with_context(|| format!("Failed to create cache directory: {}", cache_dir.display()))?;

    // PID-scoped temp names avoid conflicts when multiple processes extract
    // concurrently (e.g. cargo-nextest parallel workers).
    let pid = std::process::id();
    for (filename, bytes) in files {
        let dest_path = cache_dir.join(filename);
        let temp_path = cache_dir.join(format!("{filename}.{pid}.tmp"));

        write_synced(&temp_path, bytes)
            .with_context(|| format!("Failed to write Slang library: {}", temp_path.display()))?;

        // rename is atomic on POSIX; on Windows it replaces the target.
        if let Err(first_error) = fs::rename(&temp_path, &dest_path) {
            let dest_size_ok = fs::metadata(&dest_path)
                .is_ok_and(|m| m.len() == u64::try_from(bytes.len()).unwrap_or(u64::MAX));
            if dest_size_ok {
                // Another process already placed the same file.
                let _ = fs::remove_file(&temp_path);
                tracing::debug!("Extracted by another process: {filename}");
                continue;
            }
            // The destination is corrupt (e.g. truncated by a cache restore)
            // or locked. Remove it and retry once instead of keeping it.
            let _ = fs::remove_file(&dest_path);
            fs::rename(&temp_path, &dest_path).with_context(|| {
                format!(
                    "Failed to rename {} to {} (first attempt: {first_error})",
                    temp_path.display(),
                    dest_path.display()
                )
            })?;
        }
        tracing::debug!("Extracted: {filename} ({} bytes)", bytes.len());
    }

    let sentinel_tmp = cache_dir.join(format!("version.{pid}.txt"));
    write_synced(&sentinel_tmp, sentinel.as_bytes())
        .context("Failed to write Slang version sentinel")?;
    let sentinel_path = cache_dir.join("version.txt");
    if fs::rename(&sentinel_tmp, &sentinel_path).is_err() {
        let _ = fs::remove_file(&sentinel_path);
        fs::rename(&sentinel_tmp, &sentinel_path)
            .context("Failed to place Slang version sentinel")?;
    }

    Ok(())
}

/// Write `bytes` to `path` and fsync before returning, so a rename never
/// publishes a file whose contents are still only in flight.
fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

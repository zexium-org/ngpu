use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::sha256::{sha256_file, verify_sha256, verify_slang_dir};
use crate::util::{archive_basename, invalid_data, unique_temp_path};
use crate::{FileRecord, FileRecords, ReleaseAsset, cargo_dir};

/// Archive hash checked before extraction; libraries are staged, hashed, renamed, and recorded,
/// so a partial or tampered download is never embedded or trusted as cache.
pub fn download_archive_files(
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
pub struct DownloadLock {
    path: PathBuf,
}

impl DownloadLock {
    pub fn acquire(destination: &Path) -> Self {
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

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::Result;
use rkyv::rancor::Error as ArchiveError;
use rkyv::util::AlignedVec;

use super::{NGPU_CACHE_VERSION, NGPU_SHADER_CACHE_MAGIC};
use crate::checked::CheckedSpan;
use crate::slang::CompiledShaderWithReflection;

/// Archived shader; [`AlignedVec`] guarantees `rkyv` root alignment.
pub(super) type ArchiveBlob = AlignedVec;

fn encode_cached(value: &CompiledShaderWithReflection) -> Result<ArchiveBlob> {
    rkyv::to_bytes::<ArchiveError>(value).map_err(anyhow::Error::from)
}

fn decode_cached(blob: &ArchiveBlob) -> Result<CompiledShaderWithReflection> {
    rkyv::from_bytes::<CompiledShaderWithReflection, ArchiveError>(blob)
        .map_err(anyhow::Error::from)
}

#[inline]
fn empty_shader_cache_shell(disk_path: Option<PathBuf>) -> ShaderBytecodeDiskCache {
    ShaderBytecodeDiskCache {
        map: HashMap::new(),
        dirty: false,
        disk_path,
        version_ok_on_disk: false,
    }
}

/// On-disk cache of compiled shader bytecode.
pub struct ShaderBytecodeDiskCache {
    pub(super) map: HashMap<u64, ArchiveBlob>,
    pub(super) dirty: bool,
    disk_path: Option<PathBuf>,
    /// `true` iff the disk file envelope matches [`NGPU_CACHE_VERSION`].
    version_ok_on_disk: bool,
}

static DISK_WRITE_LOCK: Mutex<()> = Mutex::new(());
static DISK_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl ShaderBytecodeDiskCache {
    #[must_use]
    /// Cache rooted at `path`.
    pub fn new_at_path(path: PathBuf) -> Self {
        let Ok(bytes) = std::fs::read(&path) else {
            return empty_shader_cache_shell(Some(path));
        };

        let decompressed =
            match zstd::decode_all(std::io::Cursor::new(&bytes)).map_err(|e| anyhow::anyhow!(e)) {
                Ok(d) => d,
                Err(e) => {
                    tracing::warn!(?e, "failed ZSTD-decompress shader cache; ignoring");
                    return empty_shader_cache_shell(Some(path));
                }
            };

        let magic = NGPU_SHADER_CACHE_MAGIC.as_slice();
        let Some(body) = decompressed.strip_prefix(magic) else {
            tracing::warn!("shader cache magic mismatch — ignoring cached file");
            return empty_shader_cache_shell(Some(path));
        };

        let mut parts = body.splitn(2, |&b| b == b'\n');
        let (Some(header), Some(rest)) = (parts.next(), parts.next()) else {
            tracing::warn!("shader cache malformed (no version nl) — ignoring");
            return empty_shader_cache_shell(Some(path));
        };

        let ver = if let Ok(v) = std::str::from_utf8(header) {
            v.to_string()
        } else {
            tracing::warn!("shader cache version not utf-8 — ignoring");
            return empty_shader_cache_shell(Some(path));
        };

        if ver != NGPU_CACHE_VERSION {
            tracing::debug!(
                disk = %ver,
                build = NGPU_CACHE_VERSION,
                "shader cache version mismatch — starting cold"
            );
            return empty_shader_cache_shell(Some(path));
        }

        match parse_flat_map(rest) {
            Ok(map) => Self {
                map,
                dirty: false,
                disk_path: Some(path),
                version_ok_on_disk: true,
            },
            Err(e) => {
                tracing::warn!(?e, "failed to parse shader cache body — ignoring");
                empty_shader_cache_shell(Some(path))
            }
        }
    }

    #[must_use]
    pub(crate) fn new_load_or_empty() -> Self {
        let Some(cache_root) = dirs::cache_dir() else {
            return empty_shader_cache_shell(None);
        };

        Self::new_at_path(cache_root.join("ngpu").join("shader_cache.bin.zst"))
    }

    #[must_use]
    pub(crate) fn get(&self, key: u64) -> Option<Result<CompiledShaderWithReflection>> {
        self.map.get(&key).map(decode_cached)
    }

    pub(crate) fn insert(&mut self, key: u64, value: &CompiledShaderWithReflection) -> Result<()> {
        let blob = encode_cached(value)?;
        match self.map.get(&key) {
            Some(prev) if prev.as_slice() == blob.as_slice() => return Ok(()),
            _ => {
                self.map.insert(key, blob);
                self.dirty = true;
            }
        }
        Ok(())
    }

    /// Write through to disk when dirty. Safe to skip if unavailable.
    pub(crate) fn flush_to_disk_best_effort(&mut self) {
        if !self.dirty {
            return;
        }

        let Some(path) = self.disk_path.clone() else {
            tracing::trace!("shader cache dirty but no dirs::cache_dir() — skipping write");
            return;
        };

        let _guard = DISK_WRITE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut existing = Self::new_at_path(path.clone());
        if existing.version_ok_on_disk {
            for (k, v) in std::mem::take(&mut existing.map) {
                self.map.entry(k).or_insert(v);
            }
        }

        let mut uncompressed = Vec::new();
        uncompressed.extend_from_slice(NGPU_SHADER_CACHE_MAGIC.as_slice());
        uncompressed.extend_from_slice(NGPU_CACHE_VERSION.as_bytes());
        uncompressed.push(b'\n');
        if flatten_map_to_disk(&mut uncompressed, &self.map).is_ok() {
            match zstd::encode_all(uncompressed.as_slice(), 10) {
                Ok(z) => {
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let seq = DISK_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let tmp_name = format!(
                        "{}.tmp.{}.{}",
                        path.file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("shader_cache"),
                        std::process::id(),
                        seq
                    );
                    let tmp_path = path.with_file_name(tmp_name);
                    let wrote = if std::fs::write(&tmp_path, &z).is_ok() {
                        if std::fs::rename(&tmp_path, &path).is_ok() {
                            true
                        } else {
                            let _ = std::fs::remove_file(&path);
                            if std::fs::rename(&tmp_path, &path).is_ok() {
                                true
                            } else {
                                let _ = std::fs::remove_file(&tmp_path);
                                std::fs::write(&path, &z).is_ok()
                            }
                        }
                    } else {
                        std::fs::write(&path, &z).is_ok()
                    };
                    if wrote {
                        self.dirty = false;
                        self.version_ok_on_disk = true;
                    }
                }
                Err(e) => tracing::warn!(?e, "zstd shader cache encode failed"),
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn should_skip_save_on_drop(&self) -> bool {
        !self.dirty
    }

    /// `true` when the backing file decoded with a version matching this build ([`NGPU_CACHE_VERSION`]).
    #[must_use]
    pub const fn version_ok_on_disk(&self) -> bool {
        self.version_ok_on_disk
    }

    #[must_use]
    /// Number of cached entries.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[must_use]
    /// Whether the cache holds no entries.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

impl Drop for ShaderBytecodeDiskCache {
    fn drop(&mut self) {
        self.flush_to_disk_best_effort();
    }
}

fn parse_flat_map(body: &[u8]) -> Result<HashMap<u64, ArchiveBlob>> {
    let mut cursor = 0usize;
    if cursor + 8 > body.len() {
        anyhow::bail!("shader cache truncate (count)");
    }
    let n = usize::try_from(u64::from_le_bytes(
        body.span(cursor..cursor + 8)?.try_into()?,
    ))?;
    cursor += 8;
    let mut out = HashMap::with_capacity(n);
    for _ in 0..n {
        if cursor + 8 + 4 > body.len() {
            anyhow::bail!("shader cache truncate (entry hdr)");
        }
        let key = u64::from_le_bytes(body.span(cursor..cursor + 8)?.try_into()?);
        cursor += 8;
        let len = usize::try_from(u32::from_le_bytes(
            body.span(cursor..cursor + 4)?.try_into()?,
        ))?;
        cursor += 4;
        if cursor + len > body.len() {
            anyhow::bail!("shader cache truncate (blob)");
        }
        let mut blob = ArchiveBlob::with_capacity(len);
        blob.extend_from_slice(body.span(cursor..cursor + len)?);
        out.insert(key, blob);
        cursor += len;
    }
    Ok(out)
}

fn flatten_map_to_disk(dest: &mut Vec<u8>, map: &HashMap<u64, ArchiveBlob>) -> Result<()> {
    let n_u64 = u64::try_from(map.len())?;
    dest.write_all(&n_u64.to_le_bytes())?;
    let mut entries: Vec<_> = map.iter().collect();
    entries.sort_unstable_by_key(|&(&k, _)| k);
    for (k, blob) in entries {
        dest.write_all(&k.to_le_bytes())?;
        let len_u32 = u32::try_from(blob.len())
            .map_err(|_| anyhow::anyhow!("shader cache blob too large"))?;
        dest.write_all(&len_u32.to_le_bytes())?;
        dest.write_all(blob.as_slice())?;
    }
    Ok(())
}

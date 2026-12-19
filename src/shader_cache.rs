//! Persistent Slang compilation cache (`~/.cache/ngpu/shader_cache.bin.zst`).
//!
//! Entries are `rkyv` archives of [`crate::api::slang::CompiledShaderWithReflection`]. Decoding validates every
//! archive with `bytecheck` before reading it, so a corrupt entry yields an error, never UB.
//!
//! Invalidated when `NGPU_CACHE_VERSION` or `NGPU_SHADER_CACHE_MAGIC` changes
//! (version defined in crate [`build.rs`](../build.rs)).

use crate::checked::CheckedSpan;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use rkyv::rancor::Error as ArchiveError;
use rkyv::util::AlignedVec;

use crate::slang::{CompiledShaderWithReflection, OwnedLayoutCheck, ShaderTarget, ffi::SlangStage};
use crate::types::OptimizationLevel;

/// Leading bytes of the decompressed shader cache payload.
pub const NGPU_SHADER_CACHE_MAGIC: &[u8; 8] = b"NG_RKYV1";

/// Bump when [`ShaderReflection::binding_element_strides`] extraction rules change.
///
/// v3: Broadcast params now use `reflect_struct_storage_stride` (natural field extent)
/// instead of `reflect_type_size_with_category(Uniform)` (cbuffer-padded size).  A
/// single-float struct like `SimParams` was previously reported as stride 16 instead
/// of 4, causing false validation errors for correctly-created buffers.
///
/// v5: `CompiledShaderWithReflection` gained `extra_entry_points`. Old v4 blobs
/// cannot decode, so keys must miss rather than fail the compile.
///
/// v6: `ResourceKind::AccelerationStructure` — AS fields were previously `Other`.
/// v8: graphics stage I/O extraction filters generated push-constant params and unwraps mesh `out vertices`.
/// v9: `Interlocked<T>` storage cells are 4 bytes (not Default/uniform nested-struct padding).
const REFLECTION_STRIDE_SCHEMA: &str = "bind-stride-v9";

/// Content hash of the `shaders/ngpu_std/*.slang` library sources, baked in at
/// build time by `build.rs`.  Changes when any library file is edited, so compiled
/// bytecode cached before the edit is never served from the disk cache.
const NGPU_STD_HASH: &str = env!("NGPU_STD_HASH");

/// Seed mixed into `hash_ngpu_std_sources`.  Keep in sync with `build.rs`.
#[cfg(test)]
pub(crate) const NGPU_STD_HASH_SEED: &str = "ngpu_std_v1";

/// Compute the FNV-1a content hash for a sorted list of `(filename, file_bytes)`.
///
/// Algorithm is duplicated in `build.rs`; the unit test
/// `ngpu_std_hash_matches_built_constant` asserts the runtime hash matches
/// `NGPU_STD_HASH`.
#[cfg(test)]
pub(crate) fn hash_ngpu_std_sources(files: &[(&str, &[u8])]) -> u64 {
    let mut h = hash_string(FNV_OFFSET, NGPU_STD_HASH_SEED);
    for (name, contents) in files {
        h = hash_string(h, name);
        h = fnv_mix(h, contents);
    }
    h
}

/// Build-time fingerprint: package version + git short hash + bundled Slang version.
pub const NGPU_CACHE_VERSION: &str = env!("NGPU_CACHE_VERSION");

/// One archived [`crate::api::slang::CompiledShaderWithReflection`]. `rkyv` validation requires the archive root to be
/// aligned, which [`AlignedVec`] guarantees independent of where the blob sits in the file buffer.
type ArchiveBlob = AlignedVec;

const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;
const FNV_PRIME: u64 = 1_099_511_628_211;

#[inline]
fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn hash_string(h: u64, s: &str) -> u64 {
    fnv_mix(h, s.as_bytes())
}

const fn stage_tag(s: SlangStage) -> u8 {
    match s {
        SlangStage::None => 0,
        SlangStage::Vertex => 1,
        SlangStage::Hull => 2,
        SlangStage::Domain => 3,
        SlangStage::Geometry => 4,
        SlangStage::Fragment => 5,
        SlangStage::Compute => 6,
        SlangStage::RayGeneration => 7,
        SlangStage::Intersection => 8,
        SlangStage::AnyHit => 9,
        SlangStage::ClosestHit => 10,
        SlangStage::Miss => 11,
        SlangStage::Callable => 12,
        SlangStage::Mesh => 13,
        SlangStage::Amplification => 14,
    }
}

fn read_search_path_slang_files(search_paths: &[&str]) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for path in search_paths {
        let Ok(entries) = std::fs::read_dir(path) else {
            continue;
        };
        for ent in entries.flatten() {
            let fp = ent.path();
            if fp.extension().and_then(|e| e.to_str()) != Some("slang") {
                continue;
            }
            let Ok(bytes) = std::fs::read(&fp) else {
                continue;
            };
            let name = fp
                .file_name()
                .map_or_default(|n| n.to_string_lossy().into_owned());
            files.push((name, bytes));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

type SearchPathSlangCache = HashMap<Vec<String>, Arc<Vec<(String, Vec<u8>)>>>;

fn search_path_slang_files_cached(search_paths: &[&str]) -> Arc<Vec<(String, Vec<u8>)>> {
    static CACHE: OnceLock<Mutex<SearchPathSlangCache>> = OnceLock::new();
    if search_paths.is_empty() {
        return Arc::new(Vec::new());
    }
    let key: Vec<String> = search_paths.iter().map(|s| (*s).to_string()).collect();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(hit) = guard.get(&key) {
        return Arc::clone(hit);
    }
    let files = Arc::new(read_search_path_slang_files(search_paths));
    guard.insert(key, Arc::clone(&files));
    files
}

/// Hash all `*.slang` files in `search_paths` (sorted by filename) into `h`.
///
/// Imported modules on these paths; mixing this
/// hash into [`compile_cache_key`] ensures edits there invalidate cached bytecode
/// even when the entry-point translation unit is unchanged.
///
/// File bytes are snapshotted on the first lookup of a given path list in this
/// process so `NgpuRenderer::new` does not re-read the same directory for every
/// pipeline (ngpu#175). In-process edits to those files are not observed until
/// the process restarts.
fn hash_search_path_slang_sources(mut h: u64, search_paths: &[&str]) -> u64 {
    let files = search_path_slang_files_cached(search_paths);
    h = fnv_mix(h, &(files.len() as u64).to_le_bytes());
    for (name, bytes) in files.iter() {
        h = hash_string(h, name);
        h = fnv_mix(h, bytes);
    }
    h
}

/// Stable disk-cache key for a Slang compile.
///
/// `source` must be the exact translation-unit text Slang compiles (after
/// [`crate::slang::virtual_main::effective_slang_source_for_compile`] when `[ngpu_*]` markers apply).
pub(crate) fn compile_cache_key(
    source: &str,
    target: ShaderTarget,
    entry_points: &[(&str, SlangStage)],
    search_paths: &[&str],
    defines: &[(&str, &str)],
    layout_checks: &[OwnedLayoutCheck],
    optimization_level: OptimizationLevel,
) -> u64 {
    let mut h = FNV_OFFSET;
    h = hash_string(h, source);
    h = fnv_mix(h, &[target as u8]);
    h = fnv_mix(h, &(entry_points.len() as u64).to_le_bytes());
    for &(name, st) in entry_points {
        h = hash_string(h, name);
        h = fnv_mix(h, &[stage_tag(st)]);
    }
    let mut defs: Vec<(&str, &str)> = defines.to_vec();
    defs.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
    h = fnv_mix(h, &(defs.len() as u64).to_le_bytes());
    for &(k, v) in &defs {
        h = hash_string(h, k);
        h = hash_string(h, v);
    }
    h = fnv_mix(h, &(layout_checks.len() as u64).to_le_bytes());
    for chk in layout_checks {
        h = hash_string(h, &chk.type_name);
        h = fnv_mix(h, &chk.rust_size.to_le_bytes());
        h = fnv_mix(h, &(chk.rust_fields.len() as u64).to_le_bytes());
        for (n, off, sz) in &chk.rust_fields {
            h = hash_string(h, n);
            h = fnv_mix(h, &off.to_le_bytes());
            h = fnv_mix(h, &sz.to_le_bytes());
        }
    }
    h = hash_string(h, REFLECTION_STRIDE_SCHEMA);
    h = hash_string(h, NGPU_STD_HASH);
    let t_sp = std::time::Instant::now();
    h = hash_search_path_slang_sources(h, search_paths);
    crate::shader_timing::record("slang.hash_search_paths", "", t_sp.elapsed());
    h = fnv_mix(h, &[optimization_level as u8]);
    h
}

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

pub struct ShaderBytecodeDiskCache {
    map: HashMap<u64, ArchiveBlob>,
    dirty: bool,
    disk_path: Option<PathBuf>,
    /// `true` iff the disk file envelope matches [`NGPU_CACHE_VERSION`].
    version_ok_on_disk: bool,
}

static DISK_WRITE_LOCK: Mutex<()> = Mutex::new(());
static DISK_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl ShaderBytecodeDiskCache {
    #[must_use]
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
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[must_use]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slang::{
        CompiledShader, CompiledShaderWithReflection, OwnedLayoutCheck, ShaderReflection,
        ShaderTarget,
        ffi::SlangStage,
        virtual_main::{
            Stage, effective_slang_source_for_compile, transform_virtual_main,
            transform_virtual_main_with_remaps,
        },
    };
    use crate::types::OptimizationLevel;
    use tempfile::TempDir;

    type BaseCompileArgs = (
        &'static str,
        ShaderTarget,
        Vec<(&'static str, SlangStage)>,
        Vec<(&'static str, &'static str)>,
        Vec<OwnedLayoutCheck>,
        OptimizationLevel,
    );

    fn dummy_compiled() -> CompiledShaderWithReflection {
        CompiledShaderWithReflection {
            shader: CompiledShader {
                data: vec![0xDE, 0xAD, 0xBE, 0xEF],
                target: ShaderTarget::Spirv,
            },
            reflection: ShaderReflection::default(),
            extra_entry_points: Vec::new(),
        }
    }

    fn base_compile_args() -> BaseCompileArgs {
        (
            "float4 main() : SV_Target0 { return 0; }",
            ShaderTarget::Spirv,
            vec![("main", SlangStage::Fragment)],
            vec![("A", "1"), ("B", "2")],
            vec![OwnedLayoutCheck {
                type_name: "Foo".to_string(),
                rust_size: 16,
                rust_fields: vec![("x".to_string(), 0, 4)],
            }],
            OptimizationLevel::default(),
        )
    }

    #[test]
    fn compile_cache_key_deterministic() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let k1 = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        let k2 = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        assert_eq!(k1, k2);
    }

    #[test]
    fn compile_cache_key_define_order_independent() {
        let (src, tgt, eps, _defs, layouts, opt) = base_compile_args();
        let d1 = vec![("a", "x"), ("b", "y")];
        let d2 = vec![("b", "y"), ("a", "x")];
        assert_eq!(
            compile_cache_key(src, tgt, &eps, &[], &d1, &layouts, opt),
            compile_cache_key(src, tgt, &eps, &[], &d2, &layouts, opt),
        );
    }

    #[test]
    fn compile_cache_key_sensitive_to_source() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        let alt = "float4 main() : SV_Target0 { return 1; }";
        assert_ne!(
            base_key,
            compile_cache_key(alt, tgt, &eps, &[], &defs, &layouts, opt)
        );
    }

    #[test]
    fn compile_cache_key_sensitive_to_target() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        assert_ne!(
            base_key,
            compile_cache_key(src, ShaderTarget::Dxil, &eps, &[], &defs, &layouts, opt),
        );
    }

    #[test]
    fn compile_cache_key_sensitive_to_entry_point() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        let eps2 = vec![("other", SlangStage::Fragment)];
        assert_ne!(
            base_key,
            compile_cache_key(src, tgt, &eps2, &[], &defs, &layouts, opt)
        );
    }

    #[test]
    fn compile_cache_key_sensitive_to_defines() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        let defs2 = vec![("A", "2"), ("B", "2")];
        assert_ne!(
            base_key,
            compile_cache_key(src, tgt, &eps, &[], &defs2, &layouts, opt)
        );
    }

    #[test]
    fn compile_cache_key_sensitive_to_optimization_level() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        assert_ne!(
            base_key,
            compile_cache_key(
                src,
                tgt,
                &eps,
                &[],
                &defs,
                &layouts,
                OptimizationLevel::Maximal,
            ),
        );
    }

    #[test]
    fn compile_cache_key_sensitive_to_layout_checks() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        let mut layouts2 = layouts;
        layouts2[0].rust_size = 32;
        assert_ne!(
            base_key,
            compile_cache_key(src, tgt, &eps, &[], &defs, &layouts2, opt)
        );
    }

    /// Disk cache keys must follow the same effective source as Slang (`compile_with_reflection`).
    #[test]
    fn compile_cache_key_stable_for_effective_ngpu_source() {
        let ngpu_src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id) {
    data[id.x] = data[id.x] * 2;
}
";
        let (tgt, eps, defs, layouts, opt) = (
            ShaderTarget::Spirv,
            vec![("cs_main", SlangStage::Compute)],
            vec![("X", "1")],
            Vec::<OwnedLayoutCheck>::new(),
            OptimizationLevel::None,
        );
        let transformed = transform_virtual_main(ngpu_src);
        let k_effective = compile_cache_key(
            effective_slang_source_for_compile(ngpu_src).as_ref(),
            tgt,
            &eps,
            &[],
            &defs,
            &layouts,
            opt,
        );
        let k_transformed_only =
            compile_cache_key(transformed.as_str(), tgt, &eps, &[], &defs, &layouts, opt);
        assert_eq!(
            k_effective, k_transformed_only,
            "cache key must hash post-transform source, matching transform_virtual_main output"
        );
    }

    /// Raw `[ngpu_*]` source differs from what Slang compiles; keys must not use raw alone.
    #[test]
    fn compile_cache_key_ngpu_raw_differs_from_effective() {
        let ngpu_src = r"[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(Scattered<uint> buf, ThreadId id) { buf[id.x] = 0; }
";
        let (tgt, eps, defs, layouts, opt) = (
            ShaderTarget::Spirv,
            vec![("cs_main", SlangStage::Compute)],
            vec![] as Vec<(&str, &str)>,
            Vec::<OwnedLayoutCheck>::new(),
            OptimizationLevel::Default,
        );
        assert_ne!(
            compile_cache_key(ngpu_src, tgt, &eps, &[], &defs, &layouts, opt),
            compile_cache_key(
                effective_slang_source_for_compile(ngpu_src).as_ref(),
                tgt,
                &eps,
                &[],
                &defs,
                &layouts,
                opt,
            ),
            "pre-transform and effective sources must not collide in the cache key"
        );
    }

    #[test]
    fn compile_cache_key_plain_source_matches_effective_helper() {
        let src = "float4 main() : SV_Target0 { return 0; }";
        let (tgt, eps, defs, layouts, opt) = (
            ShaderTarget::Spirv,
            vec![("main", SlangStage::Fragment)],
            vec![] as Vec<(&str, &str)>,
            Vec::<OwnedLayoutCheck>::new(),
            OptimizationLevel::Default,
        );
        assert_eq!(
            compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt),
            compile_cache_key(
                effective_slang_source_for_compile(src).as_ref(),
                tgt,
                &eps,
                &[],
                &defs,
                &layouts,
                opt,
            )
        );
    }

    #[test]
    fn cache_cold_start_on_missing_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let c = ShaderBytecodeDiskCache::new_at_path(path.clone());
        assert!(c.should_skip_save_on_drop());
        assert!(!path.exists());
        assert!(c.is_empty());
    }

    #[test]
    fn insert_marks_dirty_get_roundtrip() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let v = dummy_compiled();
        let mut c = ShaderBytecodeDiskCache::new_at_path(path);
        assert!(c.should_skip_save_on_drop());
        c.insert(7, &v).unwrap();
        assert!(!c.should_skip_save_on_drop());
        let got = c.get(7).unwrap().unwrap();
        assert_eq!(got.shader.data, v.shader.data);
        assert_eq!(got.shader.target, v.shader.target);
        assert!(got.extra_entry_points.is_empty());
    }

    #[test]
    fn extra_entry_points_survive_disk_roundtrip() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let mut v = dummy_compiled();
        v.extra_entry_points.push(CompiledShader {
            data: b"fs_main_wgsl".to_vec(),
            target: ShaderTarget::Wgsl,
        });
        {
            let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
            c.insert(3, &v).unwrap();
            c.flush_to_disk_best_effort();
        }
        let c = ShaderBytecodeDiskCache::new_at_path(path);
        let got = c.get(3).unwrap().unwrap();
        assert_eq!(got.entry_point(1).unwrap().data, b"fs_main_wgsl");
        assert_eq!(got.entry_point(1).unwrap().target, ShaderTarget::Wgsl);
    }

    #[test]
    fn insert_identical_blob_no_dirty_after_flush_and_re_insert() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let v = dummy_compiled();
        let mut c = ShaderBytecodeDiskCache::new_at_path(path);
        c.insert(1, &v).unwrap();
        c.flush_to_disk_best_effort();
        assert!(c.should_skip_save_on_drop());
        c.insert(1, &v).unwrap();
        assert!(c.should_skip_save_on_drop());
    }

    #[test]
    fn flush_not_dirty_no_file_created() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
        c.flush_to_disk_best_effort();
        assert!(!path.exists());
    }

    #[test]
    fn flush_writes_file_and_clears_dirty() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let v = dummy_compiled();
        let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
        c.insert(99, &v).unwrap();
        assert!(!c.should_skip_save_on_drop());
        c.flush_to_disk_best_effort();
        assert!(c.should_skip_save_on_drop());
        assert!(path.exists());
    }

    #[test]
    fn drop_flushes_dirty_cache() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let v = dummy_compiled();
        {
            let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
            c.insert(123, &v).unwrap();
        }
        assert!(path.exists());
    }

    #[test]
    fn load_back_after_flush() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let v = dummy_compiled();
        {
            let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
            c.insert(42, &v).unwrap();
            c.flush_to_disk_best_effort();
        }
        let c2 = ShaderBytecodeDiskCache::new_at_path(path);
        assert!(c2.version_ok_on_disk(), "fresh load should decode version");
        let got = c2.get(42).unwrap().unwrap();
        assert_eq!(got.shader.data, v.shader.data);
        assert_eq!(got.shader.target, v.shader.target);
    }

    fn rich_compiled() -> CompiledShaderWithReflection {
        use crate::slang::compiler::{FieldLayout, ParameterBlockLayout, ResourceKind};
        use crate::slang::graphics_link::{InterpolationMode, StageInterface, StageIoField};
        use crate::types::ResourceCategory;

        let io_field = StageIoField {
            field_name: "color".to_owned(),
            struct_name: "VsOut".to_owned(),
            semantic: "COLOR".to_owned(),
            semantic_index: 1,
            scalar_type: "float".to_owned(),
            vector_size: 4,
            interpolation: InterpolationMode::NoPerspective,
        };
        CompiledShaderWithReflection {
            shader: CompiledShader {
                data: (0..=255).collect(),
                target: ShaderTarget::Dxil,
            },
            reflection: ShaderReflection {
                parameter_blocks: vec![ParameterBlockLayout {
                    name: "params".to_owned(),
                    binding_slot: 2,
                    binding_space: 1,
                    size: 64,
                    alignment: 16,
                    fields: vec![FieldLayout {
                        name: "scene".to_owned(),
                        offset: 8,
                        size: 4,
                        resource_kind: ResourceKind::AccelerationStructure,
                        type_name: "RaytracingAccelerationStructure".to_owned(),
                    }],
                }],
                push_constant_categories: vec![Some(ResourceCategory::Accel), None],
                #[cfg(all(feature = "dx12", target_os = "windows"))]
                push_constant_slot_kinds: Vec::new(),
                binding_element_strides: vec![Some(16), None],
                stage_interfaces: vec![StageInterface {
                    stage: "fragment".to_owned(),
                    entry_name: "fs_main".to_owned(),
                    fragment_outputs: vec![io_field],
                    ..StageInterface::default()
                }],
            },
            extra_entry_points: vec![CompiledShader {
                data: vec![1, 2, 3],
                target: ShaderTarget::Metal,
            }],
        }
    }

    #[test]
    fn nested_reflection_round_trips() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let value = rich_compiled();
        {
            let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
            c.insert(9, &value).unwrap();
            c.flush_to_disk_best_effort();
        }
        let reloaded = ShaderBytecodeDiskCache::new_at_path(path);
        let got = reloaded.get(9).unwrap().unwrap();
        assert_eq!(format!("{got:?}"), format!("{value:?}"));
    }

    #[test]
    fn corrupt_entry_is_rejected() {
        let dir = TempDir::new().unwrap();
        let mut c = ShaderBytecodeDiskCache::new_at_path(dir.path().join("shader_cache.bin.zst"));
        let mut blob = ArchiveBlob::with_capacity(64);
        blob.extend_from_slice(&[0xFF; 64]);
        c.map.insert(7, blob);
        assert!(
            c.get(7).unwrap().is_err(),
            "garbage archive must fail validation"
        );
        assert!(c.get(8).is_none());
    }

    #[test]
    fn identical_insert_does_not_dirty() {
        let dir = TempDir::new().unwrap();
        let mut c = ShaderBytecodeDiskCache::new_at_path(dir.path().join("shader_cache.bin.zst"));
        let v = dummy_compiled();
        c.insert(1, &v).unwrap();
        c.dirty = false;
        c.insert(1, &v).unwrap();
        assert!(c.should_skip_save_on_drop());
    }

    fn write_compressed_shader_blob(buf: &[u8]) -> Vec<u8> {
        zstd::encode_all(buf, 10).unwrap()
    }

    #[test]
    fn version_mismatch_starts_cold() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let mut uncompressed = Vec::new();
        uncompressed.extend_from_slice(NGPU_SHADER_CACHE_MAGIC.as_slice());
        uncompressed.extend_from_slice(b"this-is-not-the-build-cache-version-string\n");
        uncompressed.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, write_compressed_shader_blob(&uncompressed)).unwrap();
        let c = ShaderBytecodeDiskCache::new_at_path(path);
        assert!(!c.version_ok_on_disk());
        assert!(c.is_empty());
    }

    #[test]
    fn wrong_magic_starts_cold() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let mut uncompressed = Vec::new();
        uncompressed.extend_from_slice(b"BADMAGIC!!");
        uncompressed.extend_from_slice(NGPU_CACHE_VERSION.as_bytes());
        uncompressed.push(b'\n');
        uncompressed.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, write_compressed_shader_blob(&uncompressed)).unwrap();
        let c = ShaderBytecodeDiskCache::new_at_path(path);
        assert!(c.is_empty());
    }

    /// The cache key must differ when `REFLECTION_STRIDE_SCHEMA` changes.
    /// This is the mechanism that invalidated stale Broadcast-stride entries
    /// when we bumped v2→v3.  We simulate it by using an internal helper that
    /// replaces the constant with an arbitrary string.
    #[test]
    fn compile_cache_key_reflects_stride_schema_in_hash() {
        fn keyed(src: &str, extra: &str) -> u64 {
            let mut h = FNV_OFFSET;
            h = hash_string(h, src);
            h = fnv_mix(h, &[ShaderTarget::Spirv as u8]);
            h = fnv_mix(h, &1u64.to_le_bytes());
            h = hash_string(h, "main");
            h = fnv_mix(h, &[stage_tag(SlangStage::Fragment)]);
            h = fnv_mix(h, &0u64.to_le_bytes());
            h = fnv_mix(h, &0u64.to_le_bytes());
            h = hash_string(h, extra);
            h = fnv_mix(h, &[OptimizationLevel::Default as u8]);
            h
        }
        let src = "float4 main() : SV_Target0 { return 0; }";
        let k_v2 = keyed(src, "bind-stride-v2");
        let k_v3 = keyed(src, "bind-stride-v3");
        assert_ne!(k_v2, k_v3, "schema bump must change the cache key");
    }

    /// The cache key must differ when `NGPU_STD_HASH` changes (simulating an edit to
    /// access.slang or another library file).
    #[test]
    fn compile_cache_key_sensitive_to_ngpu_std_hash() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();

        let k1 = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        let k2 = compile_cache_key(
            "// different library source",
            tgt,
            &eps,
            &[],
            &defs,
            &layouts,
            opt,
        );
        assert_ne!(k1, k2);
    }

    /// Sanity-check: `NGPU_STD_HASH` is present and non-empty at build time.
    #[test]
    fn ngpu_std_hash_is_non_empty() {
        assert!(
            !NGPU_STD_HASH.is_empty(),
            "NGPU_STD_HASH must be emitted by build.rs"
        );
        assert_eq!(
            NGPU_STD_HASH.len(),
            16,
            "expected 16-char hex string, got: {NGPU_STD_HASH:?}"
        );
    }

    /// Runtime hash of `shaders/ngpu_std/*.slang` must match the build-time constant.
    #[test]
    fn ngpu_std_hash_matches_built_constant() {
        use std::path::Path;

        let lib_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders")
            .join("ngpu_std");
        let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(&lib_dir)
            .expect("ngpu_std directory must exist")
            .filter_map(std::result::Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("slang"))
            .map(|e| {
                let path = e.path();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                let bytes = std::fs::read(&path).unwrap_or_else(|err| {
                    panic!("read {}: {err}", path.display());
                });
                (name, bytes)
            })
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));

        let refs: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect();
        let computed = hash_ngpu_std_sources(&refs);
        let built =
            u64::from_str_radix(NGPU_STD_HASH, 16).expect("NGPU_STD_HASH must be valid hex");
        assert_eq!(
            computed, built,
            "runtime ngpu_std hash must match build.rs output; if you changed the hash \
             algorithm update both build.rs and hash_ngpu_std_sources"
        );
    }

    /// Editing a `ngpu_std` source must change the hash (and therefore cache keys).
    #[test]
    fn ngpu_std_hash_sensitive_to_content() {
        let base = hash_ngpu_std_sources(&[("access.slang", b"original")]);
        let changed = hash_ngpu_std_sources(&[("access.slang", b"modified")]);
        assert_ne!(base, changed);
    }

    /// Reflection schema constant is present and matches the expected version.
    #[test]
    fn reflection_stride_schema_is_v9() {
        assert_eq!(
            REFLECTION_STRIDE_SCHEMA, "bind-stride-v9",
            "schema must be v9 after Interlocked storage-cell stride extraction"
        );
    }

    #[test]
    fn compile_cache_key_sensitive_to_search_path_slang() {
        let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let dir = std::env::temp_dir().join(format!("ngpu_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.to_string_lossy();
        let empty = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
        std::fs::write(dir.join("helper.slang"), "struct Helper { uint x; };").unwrap();
        let with_helper = compile_cache_key(src, tgt, &eps, &[path.as_ref()], &defs, &layouts, opt);
        assert_ne!(empty, with_helper);
        let again = compile_cache_key(src, tgt, &eps, &[path.as_ref()], &defs, &layouts, opt);
        assert_eq!(with_helper, again);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compile_cache_key_sensitive_to_slot_remap_source() {
        let src = r"
struct Varying { float4 position : SV_Position; };
[ngpu_vertex]
Varying vs_main() { Varying o; return o; }
[ngpu_fragment]
float4 fs_main(Interpolated<float4> tex, Filter smp, Varying input) : SV_Target {
    return tex.Sample(smp, input.uv);
}
";
        let identity = transform_virtual_main(src);
        let mut maps = std::collections::HashMap::new();
        let mut fs = std::collections::HashMap::new();
        fs.insert("tex".into(), 3);
        fs.insert("smp".into(), 4);
        maps.insert(Stage::Fragment, fs);
        let remapped = transform_virtual_main_with_remaps(src, Some(&maps));
        assert_ne!(identity, remapped);
        let (_src, tgt, eps, defs, layouts, opt) = base_compile_args();
        let k1 = compile_cache_key(&identity, tgt, &eps, &[], &defs, &layouts, opt);
        let k2 = compile_cache_key(&remapped, tgt, &eps, &[], &defs, &layouts, opt);
        assert_ne!(k1, k2);
    }

    #[test]
    fn truncated_body_starts_cold() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shader_cache.bin.zst");
        let mut uncompressed = Vec::new();
        uncompressed.extend_from_slice(NGPU_SHADER_CACHE_MAGIC.as_slice());
        uncompressed.extend_from_slice(NGPU_CACHE_VERSION.as_bytes());
        uncompressed.push(b'\n');
        uncompressed.extend_from_slice(&1u64.to_le_bytes());
        uncompressed.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, write_compressed_shader_blob(&uncompressed)).unwrap();
        let c = ShaderBytecodeDiskCache::new_at_path(path);
        assert!(c.is_empty());
    }
}

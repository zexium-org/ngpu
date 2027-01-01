use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::slang::{OwnedLayoutCheck, ShaderTarget, ffi::SlangStage};
use crate::types::OptimizationLevel;

/// Bump when binding-stride extraction changes; old blobs must miss.
pub(super) const REFLECTION_STRIDE_SCHEMA: &str = "bind-stride-v10";

/// Build-time `ngpu_std` content hash; edits invalidate cached bytecode.
pub(super) const NGPU_STD_HASH: &str = env!("NGPU_STD_HASH");

/// Seed mixed into `hash_ngpu_std_sources`.  Keep in sync with `build.rs`.
#[cfg(test)]
pub const NGPU_STD_HASH_SEED: &str = "ngpu_std_v1";

/// FNV-1a hash of sorted files; duplicated in `build.rs`, test-asserted.
#[cfg(test)]
pub fn hash_ngpu_std_sources(files: &[(&str, &[u8])]) -> u64 {
    let mut h = hash_string(FNV_OFFSET, NGPU_STD_HASH_SEED);
    for (name, contents) in files {
        h = hash_string(h, name);
        h = fnv_mix(h, contents);
    }
    h
}

pub(super) const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;
const FNV_PRIME: u64 = 1_099_511_628_211;

#[inline]
pub(super) fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
pub(super) fn hash_string(h: u64, s: &str) -> u64 {
    fnv_mix(h, s.as_bytes())
}

pub(super) const fn stage_tag(s: SlangStage) -> u8 {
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

/// Hash `*.slang` in `search_paths` so imported-module edits invalidate
/// cache. Bytes snapshot per path list per process; in-process edits
/// are unseen until restart.
fn hash_search_path_slang_sources(mut h: u64, search_paths: &[&str]) -> u64 {
    let files = search_path_slang_files_cached(search_paths);
    h = fnv_mix(h, &(files.len() as u64).to_le_bytes());
    for (name, bytes) in files.iter() {
        h = hash_string(h, name);
        h = fnv_mix(h, bytes);
    }
    h
}

/// Cache key; `source` must be the exact compiled translation unit.
pub fn compile_cache_key(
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

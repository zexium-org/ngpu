//! Persisted cached PSO blobs (`GetCachedBlob`). A blob is valid only for its
//! driver; blobs of one driver generation share a 24-byte prefix, so one
//! `D3D12_ERROR_DRIVER_VERSION_MISMATCH` rejection drops the whole generation.

mod file;
mod keys;
mod stamp;
#[cfg(all(test, target_os = "windows"))]
mod tests;

#[expect(unused_imports)]
pub(super) use file::PsoBlobMaps;
#[cfg(test)]
pub(super) use file::{FILE_MAGIC, FILE_VERSION, FILE_VERSION_LEGACY, parse_file};
pub(super) use file::{load_maps, save_maps};
#[cfg_attr(not(test), expect(unused_imports))]
pub(super) use keys::fnv1a64;
pub(super) use keys::{compute_pso_key, graphics_pso_key};
#[cfg_attr(not(test), expect(unused_imports))]
pub(super) use stamp::{DRIVER_STAMP_PREFIX, retain_live_driver_stamp};
pub(super) use stamp::{
    PsoCacheIdentity, d3d12_cached_pso, drop_matching_driver_stamp, id3dblob_to_vec,
    is_driver_cache_mismatch, record_compute_blob, record_graphics_blob,
};

use super::super::types::PsoCache;
use std::collections::HashMap;
use windows::Win32::Foundation::{
    D3D12_ERROR_ADAPTER_NOT_FOUND, D3D12_ERROR_DRIVER_VERSION_MISMATCH,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::D3D12_CACHED_PIPELINE_STATE;

pub(in crate::backend::dx12) const DRIVER_STAMP_PREFIX: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend::dx12) struct PsoCacheIdentity {
    pub driver_version: u64,
    pub vendor_id: u32,
    pub device_id: u32,
}

pub(in crate::backend::dx12) fn is_driver_cache_mismatch(err: &windows::core::Error) -> bool {
    let code = err.code();
    code == D3D12_ERROR_DRIVER_VERSION_MISMATCH || code == D3D12_ERROR_ADAPTER_NOT_FOUND
}

/// Drops blobs sharing `rejected`'s driver prefix; returns the removal count.
pub(in crate::backend::dx12) fn drop_matching_driver_stamp(
    cache: &mut PsoCache,
    rejected: &[u8],
) -> usize {
    let Some(stamp) = rejected.get(..DRIVER_STAMP_PREFIX) else {
        return 0;
    };
    let matches = |blob: &Vec<u8>| blob.starts_with(stamp);
    let graphics = cache
        .graphics_blobs
        .values()
        .filter(|blob| matches(blob))
        .count();
    let compute = cache
        .compute_blobs
        .values()
        .filter(|blob| matches(blob))
        .count();
    if graphics + compute == 0 {
        return 0;
    }
    cache.graphics_blobs.retain(|_, blob| !matches(blob));
    cache.compute_blobs.retain(|_, blob| !matches(blob));
    cache.dirty = true;
    graphics + compute
}

fn store_blob(table: &mut HashMap<u64, Vec<u8>>, key: u64, blob: &[u8]) -> bool {
    if table.get(&key).is_some_and(|prev| prev == blob) {
        return false;
    }
    table.insert(key, blob.to_vec());
    true
}

pub(in crate::backend::dx12) fn record_compute_blob(cache: &mut PsoCache, key: u64, blob: &[u8]) {
    cache.dirty |= store_blob(&mut cache.compute_blobs, key, blob);
    retain_live_driver_stamp(cache, blob);
}

pub(in crate::backend::dx12) fn record_graphics_blob(cache: &mut PsoCache, key: u64, blob: &[u8]) {
    cache.dirty |= store_blob(&mut cache.graphics_blobs, key, blob);
    retain_live_driver_stamp(cache, blob);
}

/// Once per device: a current hit clears older-driver leftovers unattempted.
pub(in crate::backend::dx12) fn retain_live_driver_stamp(cache: &mut PsoCache, live: &[u8]) {
    if cache.driver_stamp_aligned {
        return;
    }
    cache.driver_stamp_aligned = true;
    let Some(stamp) = live.get(..DRIVER_STAMP_PREFIX) else {
        return;
    };
    let foreign = |blob: &Vec<u8>| blob.len() >= DRIVER_STAMP_PREFIX && !blob.starts_with(stamp);
    let graphics = cache
        .graphics_blobs
        .values()
        .filter(|blob| foreign(blob))
        .count();
    let compute = cache
        .compute_blobs
        .values()
        .filter(|blob| foreign(blob))
        .count();
    if graphics + compute == 0 {
        return;
    }
    cache.graphics_blobs.retain(|_, blob| !foreign(blob));
    cache.compute_blobs.retain(|_, blob| !foreign(blob));
    cache.dirty = true;
    tracing::warn!(
        dropped_graphics = graphics,
        dropped_compute = compute,
        "dropping DX12 PSO cache entries built for a different driver"
    );
}

#[must_use]
pub(in crate::backend::dx12) const fn d3d12_cached_pso(blob: &[u8]) -> D3D12_CACHED_PIPELINE_STATE {
    D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: blob.as_ptr().cast::<std::ffi::c_void>(),
        CachedBlobSizeInBytes: blob.len(),
    }
}

pub(in crate::backend::dx12) unsafe fn id3dblob_to_vec(blob: &ID3DBlob) -> Vec<u8> {
    unsafe {
        let ptr = blob.GetBufferPointer() as *const u8;
        let len = blob.GetBufferSize();
        std::slice::from_raw_parts(ptr, len).to_vec()
    }
}

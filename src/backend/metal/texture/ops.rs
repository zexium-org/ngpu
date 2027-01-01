use super::super::super::{GpuCommand, TextureHandle};
use super::super::types::MetalState;
use super::allocate::submit_texture_upload_sync;
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use std::sync::Arc;

/// Synchronous subregion upload: staging buffer, blit, wait.
pub(in crate::backend::metal) fn write_region(
    state: &mut MetalState,
    texture_handle: TextureHandle,
    region: crate::backend::TextureRegion,
    data: &[u8],
) -> Result<()> {
    let crate::backend::TextureRegion {
        mip_level,
        x,
        y,
        width,
        height,
    } = region;
    let device_handle = state
        .resources
        .textures
        .get(&texture_handle)
        .context("Invalid texture handle")?
        .device_handle;
    let texture = state
        .resources
        .textures
        .get(&texture_handle)
        .context("Invalid texture handle")?;
    let bytes_per_pixel = texture.format.bytes_per_pixel();
    let expected = (width as usize) * (height as usize) * (bytes_per_pixel as usize);
    anyhow::ensure!(
        data.len() == expected,
        "WriteTextureRegion: expected {} bytes, got {}",
        expected,
        data.len()
    );
    let (level_width, level_height) = texture.level_extent(mip_level)?;
    anyhow::ensure!(
        x + width <= level_width && y + height <= level_height,
        "WriteTextureRegion: region out of bounds"
    );

    submit_texture_upload_sync(
        state,
        device_handle,
        GpuCommand::WriteTextureRegion {
            texture: texture_handle,
            region,
            data: Arc::from(data),
        },
    )?;

    tracing::debug!(
        "Wrote {}x{} region at ({},{}) mip {} ({} bytes, sync blit upload)",
        width,
        height,
        x,
        y,
        mip_level,
        data.len()
    );
    Ok(())
}

/// Externally owned slots (`slot_owned_externally`, e.g. drawable) are not
/// released here; reclaim is gated on `slot_last_seen` epochs.
pub(in crate::backend::metal) fn destroy(state: &mut MetalState, texture_handle: TextureHandle) {
    let gpu_idle = super::super::gpu_is_idle(state);
    if let Some(texture) = state.resources.textures.remove(&texture_handle) {
        let device_handle = texture.device_handle;
        let ctx_h = super::super::context::context_handle_for_thread(state, device_handle);
        let base_barrier =
            super::super::context::reclamation_barrier(state, device_handle, gpu_idle);
        let fallback =
            super::super::context::snapshot_context_submitted_values(state, device_handle);
        let barrier = if let Some(device) = state.devices.logical.get(&device_handle) {
            let mut registry = device.descriptors.lock_unpoisoned();
            let keys = registry.resource_registry.texture_slot_keys(texture_handle);
            registry.unregister_texture(texture_handle);
            let mut barrier = base_barrier;
            if !texture.slot_owned_externally {
                for key in keys {
                    if let Some(map) = registry.slot_last_seen.get(&key) {
                        barrier = barrier.max(map.values().copied().max().unwrap_or(0));
                    }
                    registry.reclaim_texture_slot(key, &fallback);
                }
            }
            barrier
        } else {
            base_barrier
        };
        let estimated_bytes = super::super::super::shared::estimated_texture_bytes(
            texture.width,
            texture.height,
            texture.format,
            texture.mip_levels,
        );
        let deletion = super::super::types::PendingDeletion::Texture {
            texture: texture.texture,
            views: texture.storage_views,
        };
        if let Some(h) = ctx_h
            && let Some(sc_arc) = state.contexts.map.get(&h)
        {
            sc_arc
                .lock_unpoisoned()
                .deletion_queue
                .queue_sized(barrier, deletion, estimated_bytes);
            return;
        }
        if let Some(device) = state.devices.logical.get(&device_handle) {
            device
                .deletion_queue
                .lock_unpoisoned()
                .queue_sized(barrier, deletion, estimated_bytes);
        }
    }
}

/// LOCAL index: storage slot of `mip_level`, else sampled slot at level 0.
pub(in crate::backend::metal) fn bindless_index(
    state: &MetalState,
    texture_handle: TextureHandle,
    mip_level: u32,
) -> Option<u32> {
    let texture = state.resources.textures.get(&texture_handle)?;
    let storage = usize::try_from(mip_level)
        .ok()
        .and_then(|level| texture.storage_arg_indices.get(level).copied());
    storage.or(if mip_level == 0 {
        texture.sampled_arg_buffer_index
    } else {
        None
    })
}

pub(in crate::backend::metal) fn bindless_sampled_index(
    state: &MetalState,
    texture_handle: TextureHandle,
) -> Option<u32> {
    state
        .resources
        .textures
        .get(&texture_handle)
        .and_then(|t| t.sampled_arg_buffer_index)
}

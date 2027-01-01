use super::{Dx12State, MutexExt, PendingDeletion, RwLockExt, TextureHandle};

/// Queues resource and descriptor slots for deferred deletion.
pub(in crate::backend::dx12) fn destroy(state: &Dx12State, texture_handle: TextureHandle) {
    if let Some(tex) = state
        .resources
        .textures
        .write_unpoisoned()
        .entries
        .remove(&texture_handle)
        && let Some(dev) = state.devices.logical.get(&tex.device_handle)
    {
        let ctx_h = super::super::context::destroy_attribution_context(state, tex.device_handle);
        let base = super::super::context::reclamation_requirements(state, tex.device_handle, ctx_h);
        if tex.transient_placed {
            dev.descriptors
                .lock_unpoisoned()
                .reclaim_texture_slots(texture_handle, &base);
            return;
        }
        let requirements = {
            let registry = dev.descriptors.lock_unpoisoned();
            registry.bindless_retirement_requirements_for_texture(texture_handle, base)
        };
        let estimated_bytes = super::super::super::shared::estimated_texture_bytes(
            tex.width,
            tex.height,
            tex.format,
            tex.mip_levels,
        );
        dev.deletion_queue.lock_unpoisoned().queue_sized(
            requirements,
            PendingDeletion::Texture {
                texture_handle,
                resource: tex.resource,
                heap_slot: tex.heap_slot,
            },
            estimated_bytes,
        );
    }
}

/// UAV of `mip_level`, or the SRV at mip 0 for sampled-only textures.
pub(in crate::backend::dx12) fn bindless_index(
    state: &Dx12State,
    texture_handle: TextureHandle,
    mip_level: u32,
) -> Option<u32> {
    let textures = state.resources.textures.read_unpoisoned();
    let texture = textures.entries.get(&texture_handle)?;
    let storage = usize::try_from(mip_level)
        .ok()
        .and_then(|level| texture.storage_offsets.get(level).copied());
    let owned = storage.or(if mip_level == 0 {
        texture.sampled_offset
    } else {
        None
    });
    drop(textures);
    owned
}

pub(in crate::backend::dx12) fn bindless_sampled_index(
    state: &Dx12State,
    texture_handle: TextureHandle,
) -> Option<u32> {
    state
        .resources
        .textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .and_then(|t| t.sampled_offset)
}

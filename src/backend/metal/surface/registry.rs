use super::super::super::{DeviceHandle, TextureHandle};
use super::super::mtl;
use super::super::types::{MetalState, TextureState};
use crate::types::TextureFormat;
use anyhow::{Context, Result};

/// Register the drawable texture at the surface's rotating slot; only the texture
/// object at that offset is rewritten per frame. Owned via an explicit retain
/// (never cast `&TextureRef` to `&Texture` and clone: UB / PAC faults).
pub(super) fn register_surface_texture(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    texture: &mtl::TextureRef,
    width: u32,
    height: u32,
    format: TextureFormat,
    bindless_slot: u32,
) -> Result<TextureHandle> {
    let handle = state.resources.next_texture_handle;
    state.resources.next_texture_handle += 1;

    let texture_owned = objc2::Message::retain(texture);

    let global_idx = {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Runtime no longer valid")?;

        logical_device
            .resource_registry
            .bind_storage_image_slot(handle, bindless_slot);
        let global = logical_device
            .resource_registry
            .storage_image_global_index(bindless_slot);

        let encoded_length =
            mtl::u64_from_ns(logical_device.storage_image_encoder.encoded_length());
        let offset = u64::from(global) * encoded_length;
        if offset + encoded_length <= logical_device.argument_buffer_size {
            logical_device.storage_image_encoder.encode_texture(
                logical_device.argument_buffer.as_ref(),
                offset,
                &texture_owned,
            );
            logical_device.mark_argument_dirty(offset, encoded_length);
        } else {
            tracing::error!(
                "register_surface_texture: argument buffer overflow — \
                 offset {offset} + encoded_length {encoded_length} exceeds \
                 argument buffer size {}; \
                 drawable will not be encoded and compute shaders may see a stale binding",
                logical_device.argument_buffer_size
            );
        }

        global
    };

    state.resources.textures.insert(
        &handle,
        TextureState {
            device_handle,
            width,
            height,
            format,
            texture: texture_owned.into(),
            mip_levels: 1,
            storage_arg_indices: vec![bindless_slot],
            storage_views: Vec::new(),
            sampled_arg_buffer_index: None,
            is_storage_image: true,
            slot_owned_externally: true,
            is_heap_allocated: false,
        },
    );

    tracing::debug!(
        "Encoded surface drawable into texture {} ({}x{}, bindless storage local={}, global={})",
        handle,
        width,
        height,
        bindless_slot,
        global_idx,
    );

    Ok(handle)
}

/// Release the per-frame handle; the bindless slot stays reserved until destroy.
pub(super) fn unregister_surface_texture(state: &mut MetalState, tex_handle: TextureHandle) {
    if let Some(tex_state) = state.resources.textures.remove(&tex_handle) {
        if let Some(device) = state.devices.logical.get(&tex_state.device_handle) {
            device.resource_registry.unregister_texture(tex_handle);
        }
        tracing::debug!("Unregistered surface drawable texture {}", tex_handle);
    }
}

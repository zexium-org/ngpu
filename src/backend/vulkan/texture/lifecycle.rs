use super::super::types::{self, SharedTextureTable};
use super::super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};

use std::collections::HashMap;

pub(in crate::backend::vulkan) fn destroy(
    state: &super::super::types::VulkanState,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
) {
    let texture = {
        let mut textures = textures.write_unpoisoned();
        textures.entries.remove(&texture_handle)
    };
    if let Some(mut texture) = texture
        && let Some(logical_device) = devices.get(&texture.device_handle)
    {
        let ctx_h =
            super::super::context::destroy_attribution_context(state, texture.device_handle);
        let base =
            super::super::context::reclamation_requirements(state, texture.device_handle, ctx_h);
        let requirements = {
            let registry = logical_device.descriptors.lock_unpoisoned();
            registry.bindless_retirement_requirements_for_texture(texture_handle, base)
        };
        let deletion = match texture.external_owner.take() {
            // No release here: sibling planes still hold the owner, and
            // retirement releases once the last plane view is gone.
            Some(owner) => types::PendingDeletion::ExternalTexture {
                texture_handle,
                views: texture.views,
                owner,
            },
            None => types::PendingDeletion::Texture {
                texture_handle,
                image: texture.image,
                views: texture.views,
                memory: texture.memory,
                heap_slot: texture.heap_slot,
                staging_buffer: texture.staging_buffer,
                staging_memory: texture.staging_memory,
            },
        };
        let estimated_bytes = super::super::super::shared::estimated_texture_bytes(
            texture.width,
            texture.height,
            texture.format,
            texture.mip_levels,
        );
        logical_device.deletion_queue.lock_unpoisoned().queue_sized(
            requirements,
            deletion,
            estimated_bytes,
        );
    }
}

pub(in crate::backend::vulkan) fn bindless_index(
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
    mip_level: u32,
) -> Option<u32> {
    textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .and_then(|t| t.bindless_slot(mip_level))
}

pub(in crate::backend::vulkan) fn bindless_sampled_index(
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
) -> Option<u32> {
    textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .and_then(|t| t.sampled_bindless_index)
}

/// Caller guards with validation being active.
pub(in crate::backend::vulkan) fn set_debug_name(
    instance: &sys::Instance,
    devices: &HashMap<super::super::DeviceHandle, super::super::types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    handle: TextureHandle,
    name: &str,
) {
    let Some((device_handle, image)) = textures.read_unpoisoned().entries.get(&handle).map(|ts| {
        *ts.debug_name.lock_unpoisoned() = Some(name.to_owned());
        (ts.device_handle, ts.image)
    }) else {
        return;
    };
    let Some(ld) = devices.get(&device_handle) else {
        return;
    };
    let Ok(debug_utils) = sys::ext::DebugUtils::new(instance, Some(&ld.device)) else {
        return;
    };
    let Ok(name_cstr) = std::ffi::CString::new(name) else {
        return;
    };
    let name_info = sys::vk_struct!(sys::VkDebugUtilsObjectNameInfoEXT {
        objectType: sys::VkObjectType::OBJECT_TYPE_IMAGE,
        objectHandle: image.raw(),
        pObjectName: name_cstr.as_ptr()
    });
    unsafe {
        let _ = debug_utils.set_debug_utils_object_name(&name_info);
    }
}

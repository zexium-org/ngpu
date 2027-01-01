//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, SharedTextureTable, TextureState};
use super::super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::TextureFormat;
use anyhow::{Context, Result};

use std::collections::HashMap;

const SWAPCHAIN_MIP_LEVELS: u32 = 1;

/// Storage descriptor registered with `GENERAL` layout intent.
#[expect(clippy::too_many_arguments)]
pub(super) fn register_surface_texture(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    image: sys::Image,
    vk_format: sys::VkFormat,
    ngpu_format: TextureFormat,
    width: u32,
    height: u32,
) -> Result<TextureHandle> {
    let handle = textures.write_unpoisoned().alloc_handle();

    let logical_device = devices
        .get(&device_handle)
        .context("Runtime no longer valid")?;

    let views = super::super::texture::create_texture_views(
        &logical_device.device,
        image,
        vk_format,
        (SWAPCHAIN_MIP_LEVELS, true),
        "surface texture",
    )?;

    let Some(storage_view) = views.storage.first().copied() else {
        unsafe { views.destroy_all(&logical_device.device) };
        anyhow::bail!("surface texture has no storage view");
    };

    let bindless_index = match logical_device
        .resource_registry
        .register_storage_texture(handle)
    {
        Ok(index) => index,
        Err(error) => {
            unsafe { views.destroy_all(&logical_device.device) };
            return Err(error);
        }
    };

    if let Some(descriptor_set) = logical_device.bindless_descriptor_set {
        let image_info = sys::vk_plain!(sys::VkDescriptorImageInfo {
            imageView: storage_view.raw(),
            imageLayout: sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        });

        let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
            dstSet: descriptor_set.raw(),
            dstBinding: types::bindless_bindings::STORAGE_IMAGES,
            dstArrayElement: bindless_index,
            descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: sys::slice_len(std::slice::from_ref(&image_info)),
            pImageInfo: sys::slice_ptr(std::slice::from_ref(&image_info))
        });

        unsafe {
            logical_device
                .device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }

        tracing::trace!(
            "Registered surface texture {} at storage image bindless index {}",
            handle,
            bindless_index,
        );
    }

    textures.write_unpoisoned().entries.insert(
        handle,
        TextureState {
            device_handle,
            width,
            height,
            format: ngpu_format,
            image,
            memory: sys::DeviceMemory::NULL,
            views,
            mip_levels: SWAPCHAIN_MIP_LEVELS,
            staging_buffer: None,
            staging_memory: None,
            storage_indices: vec![bindless_index],
            sampled_bindless_index: None,
            current_layout: std::sync::Arc::new(std::sync::atomic::AtomicI32::new(
                sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED.to_raw(),
            )),
            aspect_mask: sys::ImageAspect::COLOR,
            is_storage_image: true,
            heap_slot: None,
            external_owner: None,
            debug_name: std::sync::Mutex::new(None),
            flags: crate::types::TextureFlags::empty(),
        },
    );

    tracing::debug!(
        "Registered surface texture {} ({}x{}, bindless={})",
        handle,
        width,
        height,
        bindless_index,
    );

    Ok(handle)
}

/// Does not destroy the `VkImage`; the swapchain owns it.
pub(super) fn unregister_swapchain_texture_with_device(
    logical_device: &types::LogicalDevice,
    textures: &SharedTextureTable,
    tex_handle: TextureHandle,
) {
    let value = textures.write_unpoisoned().entries.remove(&tex_handle);
    if let Some(tex_state) = value {
        logical_device
            .descriptors
            .lock_unpoisoned()
            .reclaim_texture_slots(tex_handle, &[]);
        unsafe {
            tex_state.views.destroy_all(&logical_device.device);
        }
        tracing::debug!("Unregistered swapchain texture {}", tex_handle);
    }
}

/// Does not destroy the `VkImage`; the swapchain owns it.
pub(super) fn unregister_swapchain_texture(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    tex_handle: TextureHandle,
) {
    let value = textures.write_unpoisoned().entries.remove(&tex_handle);
    if let Some(tex_state) = value {
        if let Some(device) = devices.get(&tex_state.device_handle) {
            device
                .descriptors
                .lock_unpoisoned()
                .reclaim_texture_slots(tex_handle, &[]);
            unsafe {
                tex_state.views.destroy_all(&device.device);
            }
        }
        tracing::debug!("Unregistered swapchain texture {}", tex_handle);
    }
}

/// Compatibility alias for the `destroy()` path.
#[inline]
pub(super) fn unregister_surface_texture(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    tex_handle: TextureHandle,
) {
    unregister_swapchain_texture(devices, textures, tex_handle);
}

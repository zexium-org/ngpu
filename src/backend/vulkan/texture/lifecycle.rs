use super::super::types::{self, SharedTextureTable, TextureState};
use super::super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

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
            Some(owner) => {
                if std::sync::Arc::strong_count(&owner) == 1 {
                    super::super::external::release_to_external(
                        logical_device,
                        texture.image,
                        owner.aspects(),
                    );
                }
                types::PendingDeletion::ExternalTexture {
                    texture_handle,
                    views: texture.views,
                    owner,
                }
            }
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
        logical_device
            .deletion_queue
            .lock_unpoisoned()
            .queue(requirements, deletion);
    }
}

pub(super) fn transition_image_layout(
    logical_device: &types::LogicalDevice,
    image: sys::Image,
    old_layout: sys::VkImageLayout,
    new_layout: sys::VkImageLayout,
) -> Result<()> {
    let cmd = logical_device.acquire_device_cmd_buffer()?;

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });

    let mut submit_attempted = false;
    let mut submit_succeeded = false;
    let result = (|| -> Result<()> {
        unsafe {
            logical_device
                .device
                .begin_command_buffer(cmd, &begin_info)
                .context("Failed to begin command buffer")?;

            let (src_stage, src_access) = match old_layout {
                sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED => (
                    sys::PipelineStageFlags2::TOP_OF_PIPE,
                    sys::AccessFlags2::empty(),
                ),
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL => (
                    sys::PipelineStageFlags2::COMPUTE_SHADER,
                    sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::SHADER_READ,
                ),
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (
                    sys::PipelineStageFlags2::TRANSFER,
                    sys::AccessFlags2::TRANSFER_READ,
                ),
                _ => (
                    sys::PipelineStageFlags2::ALL_COMMANDS,
                    sys::AccessFlags2::MEMORY_WRITE | sys::AccessFlags2::MEMORY_READ,
                ),
            };

            let (dst_stage, dst_access) = match new_layout {
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL => (
                    sys::PipelineStageFlags2::COMPUTE_SHADER,
                    sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::SHADER_READ,
                ),
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (
                    sys::PipelineStageFlags2::TRANSFER,
                    sys::AccessFlags2::TRANSFER_READ,
                ),
                _ => (
                    sys::PipelineStageFlags2::ALL_COMMANDS,
                    sys::AccessFlags2::MEMORY_WRITE | sys::AccessFlags2::MEMORY_READ,
                ),
            };

            let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
                srcStageMask: src_stage.bits(),
                srcAccessMask: src_access.bits(),
                dstStageMask: dst_stage.bits(),
                dstAccessMask: dst_access.bits(),
                oldLayout: old_layout,
                newLayout: new_layout,
                image: image.raw(),
                subresourceRange: TextureState::full_range()
            });

            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
                pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
            });
            logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);

            logical_device
                .device
                .end_command_buffer(cmd)
                .context("Failed to end command buffer")?;

            let cmd_buffers_arr = [cmd];
            let submit_info = sys::vk_struct!(sys::VkSubmitInfo {
                commandBufferCount: sys::slice_len(&cmd_buffers_arr),
                pCommandBuffers: sys::slice_ptr(&cmd_buffers_arr).cast()
            });
            submit_attempted = true;
            logical_device
                .synchronized_queue_submit(&[submit_info], sys::Fence::NULL)
                .context("Failed to submit layout transition")?;
            submit_succeeded = true;
            logical_device
                .synchronized_queue_wait_idle()
                .context("Failed to wait for layout transition")?;
        }
        Ok(())
    })();
    // Recycle only when unsubmitted, or when a failed submit is followed by a
    // confirmed idle queue; a failed wait leaves the buffer possibly pending.
    let recycle = match &result {
        Ok(()) => true,
        Err(_) if !submit_attempted => true,
        Err(_) if !submit_succeeded => logical_device.synchronized_queue_wait_idle().is_ok(),
        Err(_) => false,
    };
    if recycle {
        logical_device.recycle_device_cmd_buffer(cmd);
    }
    result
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

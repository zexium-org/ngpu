//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, LogicalDevice};
use super::super::utils::{find_memory_type, with_image_sharing};
use super::super::{DeviceHandle, SurfaceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::handle_map::HandleMapExt;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

use super::registry::{register_surface_texture, unregister_surface_texture};

pub(super) fn reusable_scratch_handle(
    state: &super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    frame_slot: usize,
    width: u32,
    height: u32,
) -> Option<TextureHandle> {
    let slot = state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| s.scratch_texture_slots.get(frame_slot))?
        .as_ref()?;
    let textures = state.resources.textures.read_unpoisoned();
    let texture = textures.entries.get(&slot.texture_handle)?;
    let size_matches = texture.width == width && texture.height == height;
    drop(textures);
    size_matches.then_some(slot.texture_handle)
}

pub(super) fn release_scratch_slot(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    frame_slot: usize,
) -> Result<()> {
    let Some(old) = state
        .resources
        .surfaces
        .get_mut(&surface_handle)
        .and_then(|s| s.scratch_texture_slots.get_mut(frame_slot))
        .and_then(std::option::Option::take)
    else {
        return Ok(());
    };
    unregister_surface_texture(
        &state.devices.logical,
        &state.resources.textures,
        old.texture_handle,
    );
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Runtime invalid")?;
    unsafe {
        ld.device.destroy_image(old.image);
        ld.device.free_memory(old.memory);
    }
    Ok(())
}

pub(super) fn create_scratch_image(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    format: sys::VkFormat,
    width: u32,
    height: u32,
) -> Result<(sys::Image, sys::DeviceMemory)> {
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        sys::vk_struct!(sys::VkImageCreateInfo {
            imageType: sys::VkImageType::IMAGE_TYPE_2D,
            format: format,
            extent: sys::vk_plain!(sys::VkExtent3D {
                width: width,
                height: height,
                depth: 1
            }),
            mipLevels: 1,
            arrayLayers: 1,
            samples: sys::SampleCount::TYPE_1.bits(),
            tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
            usage: (sys::ImageUsage::STORAGE
                | sys::ImageUsage::TRANSFER_SRC
                | sys::ImageUsage::TRANSFER_DST)
                .bits(),
            initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        }),
        qf.as_ref(),
    );

    let image = unsafe { ld.device.create_image(&image_info) }
        .context("Failed to create scratch texture image")?;

    let mem_reqs = unsafe { ld.device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_reqs.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .context("Failed to find memory type for scratch texture")?;

    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_reqs.size,
        memoryTypeIndex: mem_type
    });
    let memory = unsafe { ld.device.allocate_memory(&alloc_info) }
        .context("Failed to allocate scratch texture memory")?;

    unsafe { ld.device.bind_image_memory(image, memory, 0) }
        .context("Failed to bind scratch texture memory")?;

    Ok((image, memory))
}

pub(super) fn transition_scratch_image_to_general(
    ld: &LogicalDevice,
    image: sys::Image,
) -> Result<()> {
    let cb = ld.acquire_device_cmd_buffer()?;
    unsafe {
        let begin = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
            flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
        });
        ld.device
            .begin_command_buffer(cb, &begin)
            .context("begin scratch init CB")?;

        let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::TOP_OF_PIPE.bits(),
            srcAccessMask: sys::AccessFlags2::NONE.bits(),
            dstStageMask: sys::PipelineStageFlags2::COMPUTE_SHADER.bits(),
            dstAccessMask: (sys::AccessFlags2::SHADER_READ | sys::AccessFlags2::SHADER_WRITE)
                .bits(),
            oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
            newLayout: sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
            image: image.raw(),
            subresourceRange: sys::VkImageSubresourceRange {
                aspectMask: sys::ImageAspect::COLOR.bits(),
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1
            }
        });
        let dep = sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
        });
        ld.device.cmd_pipeline_barrier2(cb, &dep)?;

        ld.device
            .end_command_buffer(cb)
            .context("end scratch init CB")?;

        let cb_info = sys::vk_struct!(sys::VkCommandBufferSubmitInfo {
            commandBuffer: cb.raw()
        });
        let submit = sys::vk_struct!(sys::VkSubmitInfo2 {
            commandBufferInfoCount: sys::slice_len(std::slice::from_ref(&cb_info)),
            pCommandBufferInfos: sys::slice_ptr(std::slice::from_ref(&cb_info))
        });
        ld.synchronized_queue_submit2(std::slice::from_ref(&submit), sys::Fence::NULL)
            .context("Failed to submit scratch texture init")?;
        ld.synchronized_queue_wait_idle()
            .context("queue_wait_idle after scratch init")?;
        ld.recycle_device_cmd_buffer(cb);
    }
    Ok(())
}

pub(super) fn ensure_scratch_texture_slot(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    frame_slot: usize,
) -> Result<super::super::TextureHandle> {
    let (width, height, format) = {
        let s = state.resources.surfaces.require(&surface_handle)?;
        (s.width, s.height, s.format)
    };

    if let Some(handle) = reusable_scratch_handle(state, surface_handle, frame_slot, width, height)
    {
        return Ok(handle);
    }

    release_scratch_slot(state, surface_handle, device_handle, frame_slot)?;

    let (image, memory) = {
        let ld = state
            .devices
            .logical
            .get(&device_handle)
            .context("Runtime invalid")?;
        let (image, memory) = create_scratch_image(&state.instance, ld, format, width, height)?;
        transition_scratch_image_to_general(ld, image)?;
        (image, memory)
    };

    let texture_handle = register_surface_texture(
        &state.devices.logical,
        &state.resources.textures,
        device_handle,
        image,
        format,
        super::super::utils::vk_to_format(format)
            .unwrap_or(crate::types::TextureFormat::Bgra8UnormSrgb),
        width,
        height,
    )?;

    let slot = types::ScratchTextureSlot {
        image,
        memory,
        texture_handle,
    };

    let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
    if let Some(s) = surface_state.scratch_texture_slots.get_mut(frame_slot) {
        *s = Some(slot);
    }

    tracing::debug!(
        "Created scratch texture slot {frame_slot} ({}x{}, handle={texture_handle})",
        width,
        height,
    );

    Ok(texture_handle)
}

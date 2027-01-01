//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::LogicalDevice;
use crate::backend::vulkan::sys;
use crate::checked::sat_u32;
use anyhow::{Context, Result};

/// `UNDEFINED` old layout lets the driver discard stale contents (every frame
/// overwrites fully); submitted first, waiting on the acquire semaphore, so
/// images are touched only after WSI release.
pub(super) fn alloc_and_record_prep_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<Vec<sys::CommandBuffer>> {
    alloc_and_record_present_cbs(
        logical_device,
        swapchain_images,
        sys::PipelineStageFlags2::TOP_OF_PIPE,
        sys::AccessFlags2::NONE,
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
        sys::PipelineStageFlags2::ALL_COMMANDS,
        sys::AccessFlags2::SHADER_WRITE
            | sys::AccessFlags2::SHADER_READ
            | sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
            | sys::AccessFlags2::TRANSFER_WRITE,
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
    )
}

/// Pre-recorded `GENERAL -> PRESENT_SRC_KHR` barriers, one per image.
pub(super) fn alloc_and_record_compute_present_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<Vec<sys::CommandBuffer>> {
    alloc_and_record_present_cbs(
        logical_device,
        swapchain_images,
        sys::PipelineStageFlags2::COMPUTE_SHADER | sys::PipelineStageFlags2::TRANSFER,
        sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::TRANSFER_WRITE,
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
        sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
        sys::AccessFlags2::NONE,
        sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR,
    )
}

/// Pre-recorded `COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR` barriers.
pub(super) fn alloc_and_record_render_present_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<Vec<sys::CommandBuffer>> {
    alloc_and_record_present_cbs(
        logical_device,
        swapchain_images,
        sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        sys::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
        sys::AccessFlags2::NONE,
        sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR,
    )
}

#[expect(clippy::too_many_arguments)]
pub(super) fn alloc_and_record_present_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
    src_stage: sys::PipelineStageFlags2,
    src_access: sys::AccessFlags2,
    old_layout: sys::VkImageLayout,
    dst_stage: sys::PipelineStageFlags2,
    dst_access: sys::AccessFlags2,
    new_layout: sys::VkImageLayout,
) -> Result<Vec<sys::CommandBuffer>> {
    let count = sat_u32(swapchain_images.len());
    let cbs = logical_device
        .allocate_device_cmd_buffers(count)
        .context("Failed to allocate barrier command buffers")?;

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {});
    // Begin/end failure frees the whole set: none of it was submitted, so
    // immediate free is safe even for the buffers already recorded.
    let recorded = (|| -> Result<()> {
        for (&cb, &image) in cbs.iter().zip(swapchain_images.iter()) {
            unsafe { logical_device.device.begin_command_buffer(cb, &begin_info) }
                .context("Failed to begin barrier command buffer")?;

            let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
                srcStageMask: src_stage.bits(),
                srcAccessMask: src_access.bits(),
                dstStageMask: dst_stage.bits(),
                dstAccessMask: dst_access.bits(),
                oldLayout: old_layout,
                newLayout: new_layout,
                image: image.raw(),
                subresourceRange: sys::VkImageSubresourceRange {
                    aspectMask: sys::ImageAspect::COLOR.bits(),
                    baseMipLevel: 0,
                    levelCount: 1,
                    baseArrayLayer: 0,
                    layerCount: 1
                }
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
                pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
            });
            unsafe { logical_device.device.cmd_pipeline_barrier2(cb, &dep_info) };

            unsafe { logical_device.device.end_command_buffer(cb) }
                .context("Failed to end barrier command buffer")?;
        }
        Ok(())
    })();
    if let Err(error) = recorded {
        logical_device.free_device_cmd_buffers_now(&cbs);
        return Err(error);
    }

    Ok(cbs)
}

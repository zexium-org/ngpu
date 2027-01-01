use crate::backend::vulkan::{sys, types};
use anyhow::{Context, Result};

fn submit_ownership_barrier(
    ld: &types::LogicalDevice,
    barriers: &[sys::VkImageMemoryBarrier2],
) -> Result<()> {
    let cmd = ld.acquire_device_cmd_buffer()?;
    let dependency = sys::vk_struct!(sys::VkDependencyInfo {
        imageMemoryBarrierCount: sys::slice_len(barriers),
        pImageMemoryBarriers: sys::slice_ptr(barriers)
    });
    let begin = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });
    let mut submit_attempted = false;
    let mut submit_succeeded = false;
    let result = (|| -> Result<()> {
        unsafe {
            ld.device.begin_command_buffer(cmd, &begin)?;
            ld.device.cmd_pipeline_barrier2(cmd, &dependency);
            ld.device.end_command_buffer(cmd)?;
            let buffers = [cmd];
            let submit = sys::vk_struct!(sys::VkSubmitInfo {
                commandBufferCount: sys::slice_len(&buffers),
                pCommandBuffers: sys::slice_ptr(&buffers).cast()
            });
            submit_attempted = true;
            ld.synchronized_queue_submit(&[submit], sys::Fence::NULL)
                .context("Failed to submit external ownership barrier")?;
            submit_succeeded = true;
            ld.synchronized_queue_wait_idle()
                .context("Failed to wait for external ownership barrier")?;
        }
        Ok(())
    })();
    // Recycle only when unsubmitted, or when a failed submit is followed by a
    // confirmed idle queue; a failed wait leaves the buffer possibly pending.
    let recycle = match &result {
        Ok(()) => true,
        Err(_) if !submit_attempted => true,
        Err(_) if !submit_succeeded => ld.synchronized_queue_wait_idle().is_ok(),
        Err(_) => false,
    };
    if recycle {
        ld.recycle_device_cmd_buffer(cmd);
    }
    result
}

const fn full_range(aspect_mask: sys::ImageAspect) -> sys::VkImageSubresourceRange {
    sys::VkImageSubresourceRange {
        aspectMask: aspect_mask.bits(),
        baseMipLevel: 0,
        levelCount: 1,
        baseArrayLayer: 0,
        layerCount: 1,
    }
}

/// Acquires ownership from the external queue family into `SHADER_READ_ONLY_OPTIMAL`.
#[cfg(unix)]
pub(super) fn acquire_from_external(
    ld: &types::LogicalDevice,
    image: sys::Image,
    aspect_mask: sys::ImageAspect,
) -> Result<()> {
    let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::TOP_OF_PIPE.bits(),
        dstStageMask: (sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::FRAGMENT_SHADER)
            .bits(),
        dstAccessMask: sys::AccessFlags2::SHADER_SAMPLED_READ.bits(),
        oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
        newLayout: sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        srcQueueFamilyIndex: sys::VK_QUEUE_FAMILY_EXTERNAL,
        dstQueueFamilyIndex: ld.queue_family,
        image: image.raw(),
        subresourceRange: full_range(aspect_mask)
    });
    submit_ownership_barrier(ld, std::slice::from_ref(&barrier))
}

/// Returns ownership to the external queue family; failures only warn
/// (destroy path). Each plane releases from its tracked layout.
pub(in crate::backend::vulkan) fn release_to_external(
    ld: &types::LogicalDevice,
    owner: &types::ExternalImageOwner,
) {
    let barriers: Vec<sys::VkImageMemoryBarrier2> = owner
        .plane_layouts()
        .iter()
        .map(|(aspect, cell)| {
            let old_layout =
                sys::VkImageLayout::from_raw(cell.load(std::sync::atomic::Ordering::Relaxed))
                    .unwrap_or(sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED);
            sys::vk_struct!(sys::VkImageMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_SAMPLED_READ
                    | sys::AccessFlags2::MEMORY_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::BOTTOM_OF_PIPE.bits(),
                oldLayout: old_layout,
                newLayout: sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
                srcQueueFamilyIndex: ld.queue_family,
                dstQueueFamilyIndex: sys::VK_QUEUE_FAMILY_EXTERNAL,
                image: owner.image().raw(),
                subresourceRange: full_range(*aspect)
            })
        })
        .collect();
    if let Err(error) = submit_ownership_barrier(ld, &barriers) {
        tracing::warn!("external release barrier failed: {error:#}");
    }
}

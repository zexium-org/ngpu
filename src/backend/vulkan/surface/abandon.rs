//! Returning an acquired swapchain image without presenting its contents.

use super::super::types::{SharedLogicalDevice, VulkanState};
use super::super::{ContextHandle, SurfaceHandle};
use crate::backend::vulkan::sys;
use crate::checked::CheckedAt;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

struct DiscardPresent {
    logical_device: SharedLogicalDevice,
    swapchain: sys::Swapchain,
    image: sys::Image,
    image_index: u32,
    image_available_semaphore: sys::Semaphore,
    render_finished_semaphore: sys::Semaphore,
}

/// Discard-present: transition the image `UNDEFINED -> PRESENT_SRC_KHR`
/// (contents discarded, nothing copied), waiting on the acquire semaphore,
/// then queue-present waiting on the transition. The submit is the
/// synchronized one-shot form, so the command buffer is complete before it
/// is recycled; abandon happens on resize/drop/failure paths that already
/// drain the GPU.
/// What the discard-present reported about the swapchain's health.
#[derive(Default)]
struct DiscardOutcome {
    suboptimal: bool,
    outdated: bool,
}

fn discard_present(discard: &DiscardPresent) -> Result<DiscardOutcome> {
    let ld = &discard.logical_device;
    let cb = ld.acquire_device_cmd_buffer()?;
    let submitted = (|| -> Result<()> {
        let begin = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
            flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
        });
        unsafe { ld.device.begin_command_buffer(cb, &begin) }
            .context("begin discard-present command buffer")?;
        let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::TOP_OF_PIPE.bits(),
            srcAccessMask: sys::AccessFlags2::NONE.bits(),
            dstStageMask: sys::PipelineStageFlags2::BOTTOM_OF_PIPE.bits(),
            dstAccessMask: sys::AccessFlags2::NONE.bits(),
            oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
            newLayout: sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR,
            image: discard.image.raw(),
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
        unsafe { ld.device.cmd_pipeline_barrier2(cb, &dep) };
        unsafe { ld.device.end_command_buffer(cb) }
            .context("end discard-present command buffer")?;

        let wait_info = sys::vk_struct!(sys::VkSemaphoreSubmitInfo {
            semaphore: discard.image_available_semaphore.raw(),
            stageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits()
        });
        let signal_info = sys::vk_struct!(sys::VkSemaphoreSubmitInfo {
            semaphore: discard.render_finished_semaphore.raw(),
            stageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits()
        });
        let cb_info = sys::vk_struct!(sys::VkCommandBufferSubmitInfo {
            commandBuffer: cb.raw()
        });
        let submit = sys::vk_struct!(sys::VkSubmitInfo2 {
            waitSemaphoreInfoCount: sys::slice_len(std::slice::from_ref(&wait_info)),
            pWaitSemaphoreInfos: sys::slice_ptr(std::slice::from_ref(&wait_info)),
            commandBufferInfoCount: sys::slice_len(std::slice::from_ref(&cb_info)),
            pCommandBufferInfos: sys::slice_ptr(std::slice::from_ref(&cb_info)),
            signalSemaphoreInfoCount: sys::slice_len(std::slice::from_ref(&signal_info)),
            pSignalSemaphoreInfos: sys::slice_ptr(std::slice::from_ref(&signal_info))
        });
        ld.synchronized_queue_submit2(std::slice::from_ref(&submit), sys::Fence::NULL)
            .context("submit discard-present barrier")
    })();
    match submitted {
        Ok(()) => ld.recycle_device_cmd_buffer(cb),
        Err(error) => {
            // The submit may have been attempted; drain before freeing.
            let _ = ld.synchronized_device_wait_idle();
            ld.free_device_cmd_buffers_now(&[cb]);
            return Err(error);
        }
    }

    let swapchains = [discard.swapchain];
    let image_indices = [discard.image_index];
    let wait_semaphores = [discard.render_finished_semaphore];
    let present_info = sys::vk_struct!(sys::VkPresentInfoKHR {
        waitSemaphoreCount: sys::slice_len(&wait_semaphores),
        pWaitSemaphores: sys::slice_ptr(&wait_semaphores).cast(),
        swapchainCount: sys::slice_len(&swapchains),
        pSwapchains: sys::slice_ptr(&swapchains).cast(),
        pImageIndices: sys::slice_ptr(&image_indices)
    });
    let _queue_guard = ld.queue_lock.lock_unpoisoned();
    // Out-of-date/suboptimal still retire the image, which is all abandon
    // needs; other errors are reported but bookkeeping is already settled.
    // The outcome travels back so the surface recreates its swapchain.
    match unsafe { ld.device.queue_present(ld.queue, &present_info) } {
        Ok(suboptimal) => Ok(DiscardOutcome {
            suboptimal,
            outdated: false,
        }),
        Err(sys::Error::ERROR_OUT_OF_DATE_KHR) => Ok(DiscardOutcome {
            suboptimal: false,
            outdated: true,
        }),
        Err(sys::Error::SUBOPTIMAL_KHR) => Ok(DiscardOutcome {
            suboptimal: true,
            outdated: false,
        }),
        Err(error) => {
            ld.note_sys_result(&Err::<(), _>(error));
            Err(error).context("discard-present queue_present")
        }
    }
}

/// Returns the acquired image, if any, and settles its bookkeeping exactly
/// once (`pending_acquire_count`, `SwapchainReturned`). Idempotent: with no
/// acquired image it is a no-op. When the present path already took the
/// image (`present_attempted`), WSI owns its return and only bookkeeping
/// is settled here; re-presenting would double-wait the acquire semaphore.
pub(in crate::backend::vulkan) fn abandon_frame(
    state: &mut VulkanState,
    surface_handle: SurfaceHandle,
    ctx: ContextHandle,
) -> Result<()> {
    let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle) else {
        return Ok(());
    };
    let Some(image_index) = surface_state.current_image_index.take() else {
        return Ok(());
    };
    let frame_slot = surface_state.acquired_frame_slot.take();
    let present_attempted = std::mem::take(&mut surface_state.present_attempted);
    surface_state.current_texture_handle = None;
    surface_state.frame_pending_gpu_commands.clear();
    surface_state.pending_acquire_count = surface_state.pending_acquire_count.saturating_sub(1);
    let device_handle = surface_state.device_handle;
    let discard = if present_attempted {
        None
    } else {
        let frame_slot = frame_slot.context("acquired image has no frame slot")?;
        let frame = surface_state.frame_sync.at(frame_slot)?;
        Some(DiscardPresent {
            logical_device: state
                .devices
                .logical
                .get(&device_handle)
                .context("Surface's device is invalid")?
                .clone(),
            swapchain: surface_state.swapchain,
            image: *surface_state.swapchain_images.at(image_index as usize)?,
            image_index,
            image_available_semaphore: frame.image_available_semaphore,
            render_finished_semaphore: frame.render_finished_semaphore,
        })
    };
    if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainReturned { image_index });
    }
    let outcome = discard.map_or_else(
        || Ok(DiscardOutcome::default()),
        |discard| discard_present(&discard),
    )?;
    if (outcome.suboptimal || outcome.outdated)
        && let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle)
    {
        surface_state.needs_recreate = true;
        if outcome.suboptimal {
            surface_state.suboptimal = true;
        }
    }
    Ok(())
}

//! Present without the global backend lock: copy submit, then WSI present.

use super::SurfaceHandle;
use super::pending_submit::SemaphoreSignal;
use super::types::{SharedLogicalDevice, VulkanState};
use crate::backend::vulkan::sys;
use crate::checked::CheckedAt;
use crate::handle_map::HandleMapExt;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

pub(super) fn prepare_present_work(
    state: &mut VulkanState,
    frame: crate::backend::FrameToken,
    frame_compute_timeline_value: u64,
) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
    let surface_handle = frame.surface;
    let image_index = u32::try_from(frame.image.raw() - 1)?;
    let present_slot = frame.present_slot as usize;

    let s = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let render_pass_submitted = s.frame_sync.at(present_slot)?.render_pass_submitted;
    let device_handle = s.device_handle;
    let render_finished_sem = s.frame_sync.at(present_slot)?.render_finished_semaphore;
    let image_available_sem = s.frame_sync.at(present_slot)?.image_available_semaphore;
    let swapchain = s.swapchain;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Surface's device is invalid")?
        .clone();

    let compute_timeline_sem = state
        .contexts
        .map
        .read_unpoisoned()
        .get(&frame.context)
        .context("Invalid context handle")?
        .lock_unpoisoned()
        .timeline_semaphore;

    let owner_timeline_sem = super::context::owner_timeline_semaphore(state, device_handle)
        .context("device-owner context missing for present")?;

    let (copy_cb, scratch_image, swapchain_image, width, height) = if render_pass_submitted {
        (
            sys::CommandBuffer::NULL,
            sys::Image::NULL,
            sys::Image::NULL,
            0,
            0,
        )
    } else {
        let s = state.resources.surfaces.require(&surface_handle)?;
        let scratch = s
            .scratch_texture_slots
            .at(present_slot)?
            .as_ref()
            .context("scratch texture slot not initialized before present")?;
        (
            s.frame_sync.at(present_slot)?.copy_command_buffer,
            scratch.image,
            *s.swapchain_images.at(image_index as usize)?,
            s.width,
            s.height,
        )
    };

    // From here the present path owns returning the image; abandon after
    // a failure in `run`/`finish_present` only settles bookkeeping.
    if let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle) {
        surface_state.present_attempted = true;
    }
    Ok(Box::new(VulkanPresentGpuWork {
        frame,
        surface_handle,
        image_index,
        present_slot,
        frame_compute_timeline_value,
        render_pass_submitted,
        logical_device,
        render_finished_sem,
        image_available_sem,
        swapchain,
        compute_timeline_sem,
        owner_timeline_sem,
        copy_cb,
        scratch_image,
        swapchain_image,
        width,
        height,
    }))
}

/// The image is returned (or its return is queued on the copy timeline);
/// clear the acquired record so a later abandon is a no-op instead of a
/// second present.
fn clear_acquired_record(state: &mut VulkanState, surface_handle: SurfaceHandle, image_index: u32) {
    if let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle)
        && surface_state.current_image_index == Some(image_index)
    {
        surface_state.current_image_index = None;
        surface_state.acquired_frame_slot = None;
        surface_state.present_attempted = false;
        surface_state.current_texture_handle = None;
    }
}

/// A suboptimal/out-of-date present leaves the swapchain stale; the next
/// resize recreates it even at an unchanged extent.
fn note_present_outcome(
    state: &mut VulkanState,
    surface_handle: SurfaceHandle,
    finish: &crate::backend::PresentFinishState,
) {
    if (finish.suboptimal || finish.outdated)
        && let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle)
    {
        surface_state.needs_recreate = true;
        if finish.suboptimal {
            surface_state.suboptimal = true;
        }
    }
}

pub(super) fn finish_present(
    state: &mut VulkanState,
    finish: &crate::backend::PresentFinishState,
) -> Result<u64> {
    let surface_handle = finish.frame.surface;
    let present_slot = finish.frame.present_slot as usize;
    let ctx = finish.frame.context;
    let image_index = u32::try_from(finish.frame.image.raw() - 1)?;

    if let Some(signal_timeline) = finish.signal_timeline {
        let device_handle = state
            .resources
            .surfaces
            .get(&surface_handle)
            .map(|s| s.device_handle)
            .context("Invalid surface handle")?;
        if let Some(owner) = state.devices.owners.get(&device_handle)
            && let Some(owner_arc) = state.contexts.map.read_unpoisoned().get(owner)
        {
            owner_arc.lock_unpoisoned().last_submitted_seq = signal_timeline;
        }
    }

    if let Some(frame_compute) = finish.frame_compute_timeline
        && let Some(surface_state_mut) = state.resources.surfaces.get_mut(&surface_handle)
    {
        surface_state_mut
            .frame_sync
            .at_mut(present_slot)?
            .frame_timeline_value = Some(frame_compute);
        surface_state_mut
            .frame_sync
            .at_mut(present_slot)?
            .last_compute_timeline_value = frame_compute;
    }

    if let Some(copy_timeline) = finish.copy_timeline {
        if let Some(surface_state_mut) = state.resources.surfaces.get_mut(&surface_handle) {
            surface_state_mut
                .frame_sync
                .at_mut(present_slot)?
                .copy_timeline_value = Some(copy_timeline);
        }
        if !finish.render_pass_submitted
            && let Some(scratch) = state
                .resources
                .surfaces
                .get(&surface_handle)
                .and_then(|s| s.scratch_texture_slots.get(present_slot))
                .and_then(|slot| slot.as_ref())
            && let Some(tex) = state
                .resources
                .textures
                .read_unpoisoned()
                .entries
                .get(&scratch.texture_handle)
        {
            tex.set_image_layout(sys::VkImageLayout::IMAGE_LAYOUT_GENERAL);
        }
    }

    let copy_tv = finish.copy_timeline.or_else(|| {
        state
            .resources
            .surfaces
            .get(&surface_handle)
            .and_then(|s| s.frame_sync.at(present_slot).ok()?.copy_timeline_value)
    });

    note_present_outcome(state, surface_handle, finish);

    clear_acquired_record(state, surface_handle, image_index);
    if let Some(tv) = copy_tv {
        if let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle) {
            surface_state
                .pending_swapchain_returns
                .push((image_index, tv));
        }
    } else if let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle) {
        surface_state.pending_acquire_count = surface_state.pending_acquire_count.saturating_sub(1);
        if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
            sc_arc
                .lock_unpoisoned()
                .signal_queue
                .push(crate::signal::Signal::SwapchainReturned { image_index });
        }
    }

    if finish.present_ok {
        let easement_tv = finish.copy_timeline.or_else(|| {
            state
                .resources
                .surfaces
                .get_mut(&surface_handle)
                .and_then(|s| {
                    s.frame_sync
                        .at_mut(present_slot)
                        .ok()?
                        .frame_timeline_value
                        .take()
                })
        });
        easement_tv.context("present: easement timeline value missing (internal error)")
    } else {
        Err(anyhow::anyhow!("Failed to present"))
    }
}

struct VulkanPresentGpuWork {
    frame: crate::backend::FrameToken,
    surface_handle: SurfaceHandle,
    image_index: u32,
    present_slot: usize,
    frame_compute_timeline_value: u64,
    render_pass_submitted: bool,
    logical_device: SharedLogicalDevice,
    render_finished_sem: sys::Semaphore,
    image_available_sem: sys::Semaphore,
    swapchain: sys::Swapchain,
    compute_timeline_sem: sys::Semaphore,
    owner_timeline_sem: sys::Semaphore,
    copy_cb: sys::CommandBuffer,
    scratch_image: sys::Image,
    swapchain_image: sys::Image,
    width: u32,
    height: u32,
}

const COLOR_SUBRESOURCE_RANGE: sys::VkImageSubresourceRange = sys::VkImageSubresourceRange {
    aspectMask: sys::ImageAspect::COLOR.bits(),
    baseMipLevel: 0,
    levelCount: 1,
    baseArrayLayer: 0,
    layerCount: 1,
};

const COLOR_SUBRESOURCE_LAYERS: sys::VkImageSubresourceLayers = sys::VkImageSubresourceLayers {
    aspectMask: sys::ImageAspect::COLOR.bits(),
    mipLevel: 0,
    baseArrayLayer: 0,
    layerCount: 1,
};

fn color_layout_barrier(
    image: sys::Image,
    src: (sys::PipelineStageFlags2, sys::AccessFlags2),
    dst: (sys::PipelineStageFlags2, sys::AccessFlags2),
    layouts: (sys::VkImageLayout, sys::VkImageLayout),
) -> sys::VkImageMemoryBarrier2 {
    sys::vk_struct!(sys::VkImageMemoryBarrier2 {
        srcStageMask: src.0.bits(),
        srcAccessMask: src.1.bits(),
        dstStageMask: dst.0.bits(),
        dstAccessMask: dst.1.bits(),
        oldLayout: layouts.0,
        newLayout: layouts.1,
        image: image.raw(),
        subresourceRange: COLOR_SUBRESOURCE_RANGE
    })
}

impl VulkanPresentGpuWork {
    #[expect(clippy::too_many_lines)]
    fn record_copy_command_buffer(&self) -> Result<()> {
        let _rcz = crate::tracy_zone!("vk.present.record_copy_cb");
        let device = &self.logical_device.device;

        let pre_barriers = [
            color_layout_barrier(
                self.scratch_image,
                (
                    sys::PipelineStageFlags2::COMPUTE_SHADER,
                    sys::AccessFlags2::SHADER_WRITE,
                ),
                (
                    sys::PipelineStageFlags2::TRANSFER,
                    sys::AccessFlags2::TRANSFER_READ,
                ),
                (
                    sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
                    sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                ),
            ),
            color_layout_barrier(
                self.swapchain_image,
                (
                    sys::PipelineStageFlags2::TOP_OF_PIPE,
                    sys::AccessFlags2::NONE,
                ),
                (
                    sys::PipelineStageFlags2::TRANSFER,
                    sys::AccessFlags2::TRANSFER_WRITE,
                ),
                (
                    sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
                    sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                ),
            ),
        ];
        let post_barriers = [
            color_layout_barrier(
                self.scratch_image,
                (
                    sys::PipelineStageFlags2::TRANSFER,
                    sys::AccessFlags2::TRANSFER_READ,
                ),
                (
                    sys::PipelineStageFlags2::COMPUTE_SHADER,
                    sys::AccessFlags2::SHADER_READ | sys::AccessFlags2::SHADER_WRITE,
                ),
                (
                    sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
                ),
            ),
            color_layout_barrier(
                self.swapchain_image,
                (
                    sys::PipelineStageFlags2::TRANSFER,
                    sys::AccessFlags2::TRANSFER_WRITE,
                ),
                (
                    sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    sys::AccessFlags2::NONE,
                ),
                (
                    sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR,
                ),
            ),
        ];
        let region = sys::vk_plain!(sys::VkImageCopy {
            srcSubresource: COLOR_SUBRESOURCE_LAYERS,
            srcOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: COLOR_SUBRESOURCE_LAYERS,
            dstOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            extent: sys::vk_plain!(sys::VkExtent3D {
                width: self.width,
                height: self.height,
                depth: 1
            })
        });

        unsafe {
            device
                .reset_command_buffer(self.copy_cb, sys::CommandBufferReset::empty())
                .context("Failed to reset copy command buffer")?;
            let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
                flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
            });
            device
                .begin_command_buffer(self.copy_cb, &begin_info)
                .context("Failed to begin copy command buffer")?;

            let dep_pre = sys::vk_struct!(sys::VkDependencyInfo {
                imageMemoryBarrierCount: sys::slice_len(&pre_barriers),
                pImageMemoryBarriers: sys::slice_ptr(&pre_barriers)
            });
            device.cmd_pipeline_barrier2(self.copy_cb, &dep_pre);
            device.cmd_copy_image(
                self.copy_cb,
                self.scratch_image,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                self.swapchain_image,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&region),
            );
            let dep_post = sys::vk_struct!(sys::VkDependencyInfo {
                imageMemoryBarrierCount: sys::slice_len(&post_barriers),
                pImageMemoryBarriers: sys::slice_ptr(&post_barriers)
            });
            device.cmd_pipeline_barrier2(self.copy_cb, &dep_post);

            device
                .end_command_buffer(self.copy_cb)
                .context("Failed to end copy command buffer")?;
        }
        Ok(())
    }

    /// Returns the owner timeline value signalled by the copy.
    fn submit_copy(&self) -> Result<u64> {
        let queue_lock = std::sync::Arc::clone(&self.logical_device.queue_lock);
        // Allocation through enqueue is atomic with every other submit.
        let copy_signal_timeline = {
            let _order = self.logical_device.submit_order_lock.lock_unpoisoned();
            let copy_signal_timeline =
                super::context::reserve_device_owner_timeline_locked(&self.logical_device);
            let signals = vec![
                SemaphoreSignal {
                    semaphore: self.render_finished_sem,
                    value: 0,
                },
                SemaphoreSignal {
                    semaphore: self.owner_timeline_sem,
                    value: copy_signal_timeline,
                },
            ];
            super::pending_submit::enqueue_vulkan_present_copy(
                &self.logical_device,
                self.logical_device.queue,
                queue_lock,
                self.copy_cb,
                self.compute_timeline_sem,
                self.frame_compute_timeline_value,
                self.image_available_sem,
                self.render_finished_sem,
                copy_signal_timeline,
                signals,
            )?;
            copy_signal_timeline
        };
        self.logical_device
            .submission_worker
            .wait_submitted(copy_signal_timeline)?;
        self.logical_device.submission_worker.check_error()?;
        Ok(copy_signal_timeline)
    }

    fn queue_present(&self) -> std::result::Result<bool, sys::Error> {
        let swapchain_loader = self.logical_device.device.clone();
        let swapchains = [self.swapchain];
        let image_indices = [self.image_index];
        let wait_semaphores = [self.render_finished_sem];
        let present_info = sys::vk_struct!(sys::VkPresentInfoKHR {
            waitSemaphoreCount: sys::slice_len(&wait_semaphores),
            pWaitSemaphores: sys::slice_ptr(&wait_semaphores).cast(),
            swapchainCount: sys::slice_len(&swapchains),
            pSwapchains: sys::slice_ptr(&swapchains).cast(),
            pImageIndices: sys::slice_ptr(&image_indices)
        });

        let _queue_guard = self.logical_device.queue_lock.lock_unpoisoned();
        let _pz = crate::tracy_zone!("vk.present.queue_present");
        let result =
            unsafe { swapchain_loader.queue_present(self.logical_device.queue, &present_info) };
        if let Err(e) = &result {
            self.logical_device.note_sys_result(&Err::<(), _>(*e));
        }
        result
    }

    fn log_present_failure(&self, result: sys::Error) {
        let expected_during_resize = matches!(
            result,
            sys::Error::ERROR_OUT_OF_DATE_KHR | sys::Error::SUBOPTIMAL_KHR
        );
        if expected_during_resize {
            tracing::debug!(
                surface_handle = %self.surface_handle,
                present_slot = self.present_slot,
                image_index = self.image_index,
                result = ?result,
                "queue_present: swapchain out of date (will rebuild)"
            );
        } else {
            tracing::warn!(
                surface_handle = %self.surface_handle,
                present_slot = self.present_slot,
                image_index = self.image_index,
                result = ?result,
                "queue_present failed"
            );
        }
    }
}

impl crate::backend::PresentGpuWork for VulkanPresentGpuWork {
    fn run(self: Box<Self>) -> Result<crate::backend::PresentFinishState> {
        let _tz = crate::tracy_zone!("vk.surface.present");

        let copy_timeline = if self.render_pass_submitted {
            None
        } else {
            self.record_copy_command_buffer()?;
            Some(self.submit_copy()?)
        };

        let result = self.queue_present();
        // Present success handling is unchanged (out-of-date still counts
        // as presented); suboptimal/outdated additionally travel to
        // `finish_present` so the surface recreates its swapchain.
        let present_ok = matches!(result, Ok(_) | Err(sys::Error::ERROR_OUT_OF_DATE_KHR));
        let suboptimal = matches!(result, Ok(true) | Err(sys::Error::SUBOPTIMAL_KHR));
        let outdated = matches!(result, Err(sys::Error::ERROR_OUT_OF_DATE_KHR));
        if let Err(e) = result {
            self.log_present_failure(e);
        }

        Ok(crate::backend::PresentFinishState {
            frame: self.frame,
            return_fence: copy_timeline.unwrap_or(0),
            scratch_texture: None,
            scratch_layout_updated: !self.render_pass_submitted,
            present_timeline: copy_timeline.unwrap_or(self.frame_compute_timeline_value),
            copy_timeline,
            frame_compute_timeline: (!self.render_pass_submitted)
                .then_some(self.frame_compute_timeline_value),
            signal_timeline: copy_timeline,
            render_pass_submitted: self.render_pass_submitted,
            present_ok,
            suboptimal,
            outdated,
        })
    }
}

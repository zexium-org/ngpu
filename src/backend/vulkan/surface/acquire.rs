//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::{DeviceHandle, SurfaceHandle, SwapchainImageHandle};
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use crate::error::SurfaceError;
use crate::handle_map::HandleMapExt;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

use super::scratch::ensure_scratch_texture_slot;

pub(super) struct AcquireFrame {
    pub(super) device_handle: DeviceHandle,
    pub(super) current_frame: usize,
    pub(super) swapchain: sys::Swapchain,
    pub(super) image_available_semaphore: sys::Semaphore,
}

pub(super) fn read_acquire_frame(
    state: &super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
) -> Result<AcquireFrame> {
    let _fz = crate::tracy_zone!("vk.surface.acquire.frame_state");
    let surface_state = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let frame = surface_state.frame_sync.at(surface_state.current_frame)?;
    Ok(AcquireFrame {
        device_handle: surface_state.device_handle,
        current_frame: surface_state.current_frame,
        swapchain: surface_state.swapchain,
        image_available_semaphore: frame.image_available_semaphore,
    })
}

pub(super) fn wait_frame_slot_timelines(
    state: &super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    current_frame: usize,
) -> Result<()> {
    let _wz = crate::tracy_zone!("vk.surface.wait_compute");
    let timeline_checks = state
        .validation
        .contains(crate::validation_env::Validation::TIMELINE);
    let surface_state = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let slot_copy = surface_state
        .frame_sync
        .at(current_frame)?
        .copy_timeline_value
        .unwrap_or(0);
    let frames = usize::try_from(surface_state.frames_in_flight.get())
        .context("frames_in_flight does not fit usize")?;
    let next_slot = (current_frame + 1) % frames;
    let next_compute = surface_state
        .frame_sync
        .at(next_slot)?
        .last_compute_timeline_value;
    if slot_copy > 0 {
        super::super::context::wait_until_owner_seq_at_least(state, device_handle, slot_copy)?;
    }
    if next_compute > 0 {
        super::super::context::wait_until_device_seq_at_least(state, device_handle, next_compute)?;
    }
    let slot_timeline = slot_copy.max(next_compute);
    if slot_timeline > 0 && timeline_checks {
        let completed = super::super::context::device_retired(state, device_handle);
        assert!(
            completed >= slot_timeline,
            "vk.acquire: post-wait semaphore counter {completed} < \
             slot_timeline {slot_timeline} \
             (frame={current_frame} next_slot={next_slot} \
             slot_copy={slot_copy} next_compute={next_compute})"
        );
    }
    if timeline_checks
        && next_compute == 0
        && surface_state
            .frame_sync
            .at(next_slot)?
            .copy_timeline_value
            .is_some()
    {
        tracing::warn!(
            current_frame,
            next_slot,
            "vk.acquire: next_slot has no last_compute_timeline_value \
             — RT cache guard will be 0"
        );
    }
    tracing::debug!(
        current_frame,
        next_slot,
        slot_copy,
        next_compute,
        slot_timeline,
        "vk.acquire: waited on timeline"
    );
    Ok(())
}

pub(super) fn wait_frame_fence(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    current_frame: usize,
) -> Result<()> {
    let frame = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?
        .frame_sync
        .at(current_frame)?;
    if !frame.fence_pending {
        return Ok(());
    }
    let in_flight_fence = frame.in_flight_fence;

    let _fz = crate::tracy_zone!("vk.surface.acquire.fence_wait");
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Surface's device is invalid")?;
    logical_device
        .wait_fences_sliced(&[in_flight_fence])
        .context("Failed to wait on in-flight fence")?;
    unsafe {
        logical_device
            .device
            .reset_fences(&[in_flight_fence])
            .context("Failed to reset in-flight fence")?;
    }
    state
        .resources
        .surfaces
        .require_mut(&surface_handle)?
        .frame_sync
        .at_mut(current_frame)?
        .fence_pending = false;
    Ok(())
}

pub(super) fn reap_completed_timelines(
    state: &super::super::types::VulkanState,
    device_handle: DeviceHandle,
) -> Result<()> {
    let completed_by_ctx = super::super::types::snapshot_context_completed_values(
        &state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?
            .device,
        &state.contexts.map,
        device_handle,
    );

    let _tz = crate::tracy_zone!("vk.surface.acquire.reap_timeline");
    for (ctx, ctx_completed) in completed_by_ctx {
        super::super::compute::reap_timeline_cmd_buffers_up_to(state, ctx, ctx_completed);
    }
    Ok(())
}

pub(super) fn reset_frame_slot(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
) -> Result<()> {
    let _tz = crate::tracy_zone!("vk.surface.acquire.frame_slot_reset");
    let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
    let cf = surface_state.current_frame;
    surface_state.frame_sync.at_mut(cf)?.render_pass_submitted = false;
    surface_state.frame_sync.at_mut(cf)?.frame_timeline_value = None;
    surface_state
        .frame_sync
        .at_mut(cf)?
        .last_compute_timeline_value = 0;
    surface_state.frame_pending_gpu_commands.clear();
    Ok(())
}

pub(super) fn commit_acquired_image(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    ctx: super::super::ContextHandle,
    frame: &AcquireFrame,
    image_index: u32,
    scratch_handle: super::super::TextureHandle,
) -> Result<()> {
    let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
    surface_state.current_image_index = Some(image_index);
    surface_state.acquired_frame_slot = Some(frame.current_frame);
    surface_state.present_attempted = false;
    surface_state.current_texture_handle = Some(scratch_handle);
    surface_state.pending_acquire_count = surface_state.pending_acquire_count.saturating_add(1);

    if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainAcquired { image_index });
    }

    let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
    let frames = usize::try_from(surface_state.frames_in_flight.get())
        .context("frames_in_flight does not fit usize")?;
    surface_state.current_frame = (frame.current_frame + 1) % frames;
    Ok(())
}

/// Commits the acquired image; on failure returns it via abandon instead
/// of leaking it, then surfaces the original failure.
fn commit_or_abandon(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    ctx: super::super::ContextHandle,
    frame: &AcquireFrame,
    image_index: u32,
    scratch_handle: super::super::TextureHandle,
) -> Result<()> {
    if let Err(error) = commit_acquired_image(
        state,
        surface_handle,
        ctx,
        frame,
        image_index,
        scratch_handle,
    ) {
        if let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle) {
            surface_state.current_image_index = Some(image_index);
            surface_state.acquired_frame_slot = Some(frame.current_frame);
            surface_state.present_attempted = false;
        }
        if let Err(abandon_error) = super::abandon::abandon_frame(state, surface_handle, ctx) {
            tracing::warn!(?abandon_error, "abandon after failed acquire commit failed");
        }
        return Err(error);
    }
    Ok(())
}

/// Sliced acquire: a lost device surfaces instead of blocking in the WSI
/// call forever; a merely busy swapchain keeps waiting.
fn acquire_next_image_sliced(
    logical_device: &super::super::types::LogicalDevice,
    frame: &AcquireFrame,
) -> sys::Result<(u32, bool)> {
    loop {
        let result = unsafe {
            logical_device.device.acquire_next_image(
                frame.swapchain,
                5_000_000_000,
                frame.image_available_semaphore,
                sys::Fence::NULL,
            )
        };
        match result {
            Err(sys::Error::TIMEOUT) if !logical_device.is_device_lost() => {}
            other => {
                if let Err(e) = &other {
                    logical_device.note_sys_result(&Err::<(), _>(*e));
                }
                return other;
            }
        }
    }
}

/// Semaphore-only acquire (no CPU fence); the caller writes the returned
/// per-slot scratch texture, copied to the swapchain at present.
pub(in crate::backend::vulkan) fn acquire(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    ctx: super::super::ContextHandle,
) -> Result<(SwapchainImageHandle, u32)> {
    let _tz = crate::tracy_zone!("vk.surface.acquire");
    // An acquired image must be presented or abandoned before the next
    // acquire; the API lease normally guarantees this, and the backend
    // refuses rather than stranding the previous image/semaphore.
    anyhow::ensure!(
        state
            .resources
            .surfaces
            .get(&surface_handle)
            .is_none_or(|s| s.current_image_index.is_none()),
        "surface already has an acquired image; present or abandon it first"
    );
    let frame = read_acquire_frame(state, surface_handle)?;
    // Zero-extent surfaces publish no swapchain; acquire is occluded
    // until a non-zero resize creates one.
    if frame.swapchain.is_null() {
        anyhow::bail!(SurfaceError::Occluded);
    }
    let device_handle = frame.device_handle;
    let current_frame = frame.current_frame;

    let _pending_deferred_len = {
        let _dz = crate::tracy_zone!("vk.surface.acquire.deferred_query");
        state
            .devices
            .logical
            .get(&device_handle)
            .map_or(0, |d| d.deletion_queue.lock_unpoisoned().pending_len())
    };

    wait_frame_slot_timelines(state, surface_handle, device_handle, current_frame)?;
    wait_frame_fence(state, surface_handle, device_handle, current_frame)?;
    reap_completed_timelines(state, device_handle)?;
    reset_frame_slot(state, surface_handle)?;

    // Scratch allocation (which can fail and submits an init barrier) runs
    // before acquiring, so a failure here cannot strand an acquired image
    // or its signaled semaphore.
    let scratch_handle =
        ensure_scratch_texture_slot(state, surface_handle, device_handle, current_frame)?;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Surface's device is invalid")?;
    {
        let _dz = crate::tracy_zone!("vk.surface.deferred_deletions");
        logical_device.process_deletion_queue_for_device(&state.contexts.map, device_handle);
    }
    let acquire_result = acquire_next_image_sliced(logical_device, &frame);

    match acquire_result {
        Ok((image_index, suboptimal)) => {
            if suboptimal {
                tracing::debug!("Swapchain suboptimal - consider resizing");
            }
            commit_or_abandon(
                state,
                surface_handle,
                ctx,
                &frame,
                image_index,
                scratch_handle,
            )?;
            let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
            surface_state.suboptimal = suboptimal;
            if suboptimal {
                surface_state.needs_recreate = true;
            }
            Ok((
                SwapchainImageHandle::from_raw(u64::from(image_index) + 1),
                sat_u32(current_frame),
            ))
        }
        Err(sys::Error::ERROR_OUT_OF_DATE_KHR) => {
            tracing::info!("Swapchain out of date - resize required");
            if let Some(surface_state) = state.resources.surfaces.get_mut(&surface_handle) {
                surface_state.needs_recreate = true;
            }
            anyhow::bail!(SurfaceError::Outdated)
        }
        Err(sys::Error::ERROR_SURFACE_LOST_KHR) => {
            tracing::error!("Surface lost");
            anyhow::bail!(SurfaceError::Lost)
        }
        Err(e) => {
            tracing::warn!(
                surface_handle = %surface_handle,
                %device_handle,
                current_frame,
                result = ?e,
                "acquire_next_image failed"
            );
            anyhow::bail!("Failed to acquire swapchain image: {e:?}")
        }
    }
}

use super::super::super::{FrameToken, SurfaceHandle, TextureHandle};
use super::super::compute;
use super::super::mtl;
use super::super::types::{
    MAX_FRAMES_IN_FLIGHT, MetalState, SharedLogicalDevice, SharedMetalSubmissionContext,
    TimelineWaiter,
};
use crate::backend::{PresentFinishState, PresentGpuWork};
use crate::checked::CheckedAt;
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use anyhow::{Context, Result};
use mtl::{MTLCommandQueue as _, MTLSharedEvent as _};
use objc2::rc::autoreleasepool;
use std::sync::Arc;

pub(in crate::backend::metal) fn prepare_present_work(
    state: &mut MetalState,
    frame: crate::backend::FrameToken,
    _submit_tv: TimelineValue,
) -> Result<Box<dyn PresentGpuWork>> {
    let surface = frame.surface;
    let present_slot = frame.present_slot as usize;
    let ctx = frame.context;

    // Validate before taking the drawable out of its slot, so a bad slot
    // cannot strand its retain.
    anyhow::ensure!(
        present_slot < MAX_FRAMES_IN_FLIGHT,
        "present slot {present_slot} out of range"
    );
    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;
    let device_handle = surface_state.device_handle;
    let return_image = surface_state.last_acquired_image_index;
    let drawable_ptr = surface_state.drawable_slots.at_mut(present_slot)?.take();
    let tex_handle = surface_state
        .drawable_texture_handles
        .at_mut(present_slot)?
        .take();
    if surface_state.current_texture_handle == tex_handle {
        surface_state.current_texture_handle = None;
    }
    surface_state.last_acquired_image_index = None;

    let Some(drawable_ptr) = drawable_ptr else {
        let present_timeline = if state.devices.logical.contains_key(&device_handle) {
            state.contexts.map.get(&ctx).map_or_else(
                || super::super::context::device_retired(state, device_handle),
                super::super::drain_context_deletion_queue_to_signaled,
            )
        } else {
            super::super::context::device_retired(state, device_handle)
        };
        let retired = super::super::context::device_retired(state, device_handle);
        if let Some(ld) = state.devices.logical.get(&device_handle) {
            ld.process_deletion_queue_up_to(
                retired,
                Some(&super::super::context::snapshot_context_completed_values(
                    state,
                    device_handle,
                )),
            );
        }
        return Ok(Box::new(MetalSkipPresentGpuWork {
            frame,
            present_timeline,
        }));
    };

    // The drawable retain and texture registration are ours from the take
    // above; any failure here must release both instead of leaking them.
    let release_taken = |state: &mut MetalState| {
        if let Some(th) = tex_handle {
            super::registry::unregister_surface_texture(state, th);
        }
        unsafe {
            let (): () = objc2::msg_send![drawable_ptr as super::super::objc_id::id, release];
        }
    };
    let Some(logical_device) = state.devices.logical.get(&device_handle).cloned() else {
        release_taken(state);
        anyhow::bail!("Runtime no longer valid");
    };
    let Some(sc_arc) = state.contexts.map.get(&ctx).cloned() else {
        release_taken(state);
        anyhow::bail!("Invalid context handle");
    };
    let (timeline_event, waiter, signal_queue_present, return_pending) = {
        let sc = sc_arc.lock_unpoisoned();
        (
            sc.timeline_event.clone(),
            sc.timeline_waiter.clone(),
            Arc::clone(&sc.signal_queue),
            sc.pending_swapchain_returns.clone(),
        )
    };

    Ok(Box::new(MetalPresentGpuWork {
        frame,
        surface,
        drawable_ptr: drawable_ptr as usize,
        tex_handle,
        logical_device,
        sc_arc,
        timeline_event,
        waiter,
        signal_queue_present,
        return_pending,
        return_image,
    }))
}

pub(in crate::backend::metal) fn finish_present(
    state: &mut MetalState,
    finish: &PresentFinishState,
    _submit_tv: TimelineValue,
) -> Result<TimelineValue> {
    let surface = finish.frame.surface;
    let present_slot = finish.frame.present_slot as usize;
    let ctx = finish.frame.context;
    let device_handle = state
        .resources
        .surfaces
        .get(&surface)
        .map(|s| s.device_handle)
        .context("Invalid surface handle")?;

    if finish.present_ok {
        if let Some(th) = finish.scratch_texture {
            super::registry::unregister_surface_texture(state, th);
        }
        if let Some(surface_state) = state.resources.surfaces.get_mut(&surface) {
            *surface_state.drawable_slots.at_mut(present_slot)? = None;
            *surface_state
                .drawable_texture_handles
                .at_mut(present_slot)? = None;
            let last_use = surface_state.bindless_slot_last_use.at_mut(present_slot)?;
            *last_use = (*last_use).max(finish.present_timeline);
        }
    }

    if let Some(signal_timeline) = finish.signal_timeline
        && let Some(sc_arc) = state.contexts.map.get(&ctx)
    {
        let sc = &mut *sc_arc.lock_unpoisoned();
        sc.last_submitted_seq = signal_timeline;
        super::super::drain_completed_cbs(sc);
    }

    if let Some(ld) = state.devices.logical.get(&device_handle) {
        if let Some(sc_arc) = state.contexts.map.get(&ctx) {
            super::super::drain_context_deletion_queue_to_signaled(sc_arc);
        }
        let retired = super::super::context::device_retired(state, device_handle);
        ld.process_deletion_queue_up_to(
            retired,
            Some(&super::super::context::snapshot_context_completed_values(
                state,
                device_handle,
            )),
        );
    }

    Ok(finish.present_timeline)
}

pub(in crate::backend::metal) fn submit_frame(
    state: &mut MetalState,
    frame: &FrameToken,
) -> Result<TimelineValue> {
    let pending = {
        let surf = state
            .resources
            .surfaces
            .get_mut(&frame.surface)
            .context("Invalid surface handle")?;
        std::mem::take(&mut surf.frame_pending_gpu_commands)
    };

    if !pending.is_empty() {
        return compute::submit(state, frame.context, &pending, None);
    }

    let sc_arc = state
        .contexts
        .map
        .get(&frame.context)
        .context("Invalid context handle")?;
    let sc = sc_arc.lock_unpoisoned();
    Ok(sc
        .timeline_event
        .signaledValue()
        .max(sc.last_committed_timeline.unwrap_or(0)))
}

struct MetalSkipPresentGpuWork {
    frame: crate::backend::FrameToken,
    present_timeline: TimelineValue,
}

impl PresentGpuWork for MetalSkipPresentGpuWork {
    fn run(self: Box<Self>) -> Result<PresentFinishState> {
        Ok(PresentFinishState {
            frame: self.frame,
            return_fence: 0,
            scratch_texture: None,
            scratch_layout_updated: false,
            present_timeline: self.present_timeline,
            copy_timeline: None,
            frame_compute_timeline: None,
            signal_timeline: None,
            render_pass_submitted: false,
            present_ok: false,
            suboptimal: false,
            outdated: false,
        })
    }
}

struct MetalPresentGpuWork {
    frame: crate::backend::FrameToken,
    surface: SurfaceHandle,
    /// Retained drawable as `usize` for `Send`.
    drawable_ptr: usize,
    tex_handle: Option<TextureHandle>,
    logical_device: SharedLogicalDevice,
    sc_arc: SharedMetalSubmissionContext,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    signal_queue_present: Arc<crate::signal::SignalQueue>,
    return_pending: Arc<std::sync::Mutex<Vec<(SurfaceHandle, u32)>>>,
    return_image: Option<u32>,
}

impl PresentGpuWork for MetalPresentGpuWork {
    fn run(self: Box<Self>) -> Result<PresentFinishState> {
        let _tz = crate::tracy_zone!("mtl.present.gpu");
        let owned_command_buffer = autoreleasepool(|_| {
            self.logical_device
                .command_queue
                .commandBuffer()
                .map(mtl::CommandBuffer::from)
        });
        let Some(owned_command_buffer) = owned_command_buffer else {
            // Return the drawable instead of leaking its retain and the
            // swapchain return, ordered after earlier queued work that
            // may still write its texture.
            let signal_value =
                super::super::pending_submit::preallocate_device_timeline(&self.logical_device);
            let surface = self.surface;
            let return_image = self.return_image;
            let drawable_ptr = self.drawable_ptr;
            let signal_queue_present = Arc::clone(&self.signal_queue_present);
            let return_pending = Arc::clone(&self.return_pending);
            super::super::pending_submit::retire_after_worker_drain(
                &self.logical_device,
                &self.timeline_event,
                self.waiter.clone(),
                signal_value,
                Some(Box::new(move || {
                    if let Some(idx) = return_image {
                        signal_queue_present
                            .push(crate::signal::Signal::SwapchainReturned { image_index: idx });
                        if let Ok(mut pending) = return_pending.lock() {
                            pending.push((surface, idx));
                        }
                    }
                    unsafe {
                        let (): () =
                            objc2::msg_send![drawable_ptr as super::super::objc_id::id, release];
                    }
                })),
            );
            anyhow::bail!("commandBuffer returned nil");
        };
        // Present must not signal ahead of an earlier-allocated submission still
        // enqueueing; see `LogicalDevice::commit_order_lock`.
        let _commit_order = self.logical_device.commit_order_lock.lock_unpoisoned();
        let signal_value =
            super::super::pending_submit::preallocate_device_timeline(&self.logical_device);
        super::super::pending_submit::enqueue_metal_present(
            &self.logical_device,
            owned_command_buffer,
            signal_value,
            self.timeline_event,
            self.waiter,
            &self.sc_arc,
            self.surface,
            self.drawable_ptr,
            self.return_image,
            self.signal_queue_present,
            self.return_pending,
        )?;

        Ok(PresentFinishState {
            frame: self.frame,
            return_fence: 0,
            scratch_texture: self.tex_handle,
            scratch_layout_updated: false,
            present_timeline: signal_value,
            copy_timeline: None,
            frame_compute_timeline: None,
            signal_timeline: Some(signal_value),
            render_pass_submitted: false,
            present_ok: true,
            suboptimal: false,
            outdated: false,
        })
    }
}

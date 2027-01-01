//! Metal backend: Metal 3.0+ on macOS 13+, Slang compiled to MSL.

mod accel;
pub(super) mod api_log;
mod backend_impl;
mod buffer;
mod compute;
mod context;
mod device;
mod dispatch_timing;
mod frame_table;
pub(super) mod metal_capture;
mod mtl;
use mtl::MTLSharedEvent as _;
mod objc_catch;
mod objc_id;
mod pending_submit;
mod pipeline;
mod render_commands;
mod render_target;
mod residency;
mod sampler;
mod shader;
pub(super) mod staging;
mod submit_session;
mod surface;
mod texture;
mod texture_class_heap;
mod types;
mod utils;

use super::{
    AccelerationStructureHandle, AdapterInfo, BackendType, BufferHandle, BufferKind,
    ComputePipelineHandle, ContextHandle, DeviceHandle, FrameToken, GpuBackendGraphicsMut,
    GpuBackendMut, GpuCommand, GraphCommand, PipelineHandle, RenderCommand, RenderTargetHandle,
    SamplerDesc, SamplerHandle, ShaderHandle, SubmitSync, SurfaceHandle, TextureFlags,
    TextureFormat, TextureHandle, TextureKind,
};
use crate::sync::MutexExt;
use crate::{ngpu_event, ngpu_span};
use anyhow::{Context, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use types::MetalState;

/// All visible devices; iOS exposes only the system default.
fn all_devices() -> Vec<Retained<ProtocolObject<dyn mtl::MTLDevice>>> {
    #[cfg(target_os = "macos")]
    {
        mtl::MTLCopyAllDevices().iter().collect()
    }
    #[cfg(not(target_os = "macos"))]
    {
        mtl::MTLCreateSystemDefaultDevice().into_iter().collect()
    }
}

pub(in crate::backend::metal) fn gpu_is_idle(state: &MetalState) -> bool {
    state.devices.logical.iter().all(|(device, ld)| {
        ld.timeline_scheduled_max
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
            || context::device_retired(state, *device)
                >= ld
                    .timeline_scheduled_max
                    .load(std::sync::atomic::Ordering::Relaxed)
    })
}

pub(in crate::backend::metal) fn drain_context_deletion_queue_up_to(
    sc: &mut types::MetalSubmissionContext,
    signaled: crate::timeline::TimelineValue,
) {
    sc.deletion_queue.process_up_to(signaled);
}

pub(in crate::backend::metal) fn process_device_deletions_up_to(
    state: &MetalState,
    device: DeviceHandle,
    completed: crate::timeline::TimelineValue,
) {
    let completed_by_context = context::snapshot_context_completed_values(state, device);
    if let Some(ld) = state.devices.logical.get(&device) {
        ld.process_deletion_queue_up_to(completed, Some(&completed_by_context));
    }
}

/// Promote retired pending slots before allocating new ones, so
/// create/destroy churn without submits reuses slots instead of exhausting
/// a category. Requirements are checked against per-context completion;
/// slots with no referencing context drain immediately.
pub(in crate::backend::metal) fn drain_slot_reclamations(state: &MetalState, device: DeviceHandle) {
    let retired = context::device_retired(state, device);
    process_device_deletions_up_to(state, device, retired);
}

/// Drain the context deletion queue to its signaled value; returns that value.
pub(in crate::backend::metal) fn drain_context_deletion_queue_to_signaled(
    sc_arc: &types::SharedMetalSubmissionContext,
) -> u64 {
    let sc = &mut *sc_arc.lock_unpoisoned();
    let signaled = sc.timeline_event.signaledValue();
    drain_context_deletion_queue_up_to(sc, signaled);
    signaled
}

/// Promote all pending slots; only safe once device-wide GPU idle is confirmed.
/// Per-context waits must use `LogicalDevice::process_deletion_queue_up_to`.
pub(in crate::backend::metal) fn drain_all_pending_slots(state: &MetalState) {
    for device in state.devices.logical.values() {
        device.descriptors.lock_unpoisoned().drain_pending_slots();
    }
}

pub(in crate::backend::metal) fn drain_completed_cbs(sc: &mut types::MetalSubmissionContext) {
    let progress = context::context_gpu_progress(sc);
    while sc
        .in_flight_command_buffers
        .front()
        .is_some_and(|(tv, _)| *tv <= progress)
    {
        sc.in_flight_command_buffers.pop_front();
    }
}

/// Wait until every scheduled submission on `device` retires.
///
/// No total timeout and no device-lost marking on slow work: a legitimate
/// long kernel is not a lost device (the old 5s cap permanently poisoned
/// every device). Waiting proceeds in slices only so a command-buffer
/// error latched meanwhile surfaces promptly; that error, not elapsed
/// time, is what marks the device lost.
pub(in crate::backend::metal) fn wait_device_idle(
    state: &MetalState,
    device: DeviceHandle,
) -> Result<()> {
    const WAIT_SLICE: std::time::Duration = std::time::Duration::from_millis(5000);

    let ld = state
        .devices
        .logical
        .get(&device)
        .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
    let target = ld
        .timeline_scheduled_max
        .load(std::sync::atomic::Ordering::Relaxed);
    if target != 0 {
        ld.submission_worker
            .wait_submitted_if_scheduled(target, target)?;
        ld.submission_worker.check_error()?;
        while !context::wait_until_device_seq_at_least(state, device, target, WAIT_SLICE) {
            if ld.is_device_lost() {
                break;
            }
        }
    }
    if let Some(error) = ld.take_cb_error() {
        return Err(error);
    }
    anyhow::ensure!(
        !ld.is_device_lost(),
        "Metal device is lost (earlier command buffer error)"
    );
    Ok(())
}

pub(in crate::backend::metal) fn wait_all_in_flight(state: &MetalState) -> Result<()> {
    for device in state.devices.logical.keys().copied() {
        wait_device_idle(state, device)?;
    }
    Ok(())
}

static METAL_VALIDATION_INIT: std::sync::Once = std::sync::Once::new();

fn gpu_progress_of(state: &MetalState, ctx: ContextHandle) -> crate::timeline::TimelineValue {
    state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
        context::context_gpu_progress(&sc_arc.lock_unpoisoned())
    })
}

/// Tables live in [`types::MetalShared`]: sessions record under the read guard,
/// mutation takes the write guard. Never call another `MetalBackend` method
/// while holding a guard (not re-entrant); use the `&MetalState` helpers.
pub struct MetalBackend {
    shared: types::MetalShared,
}

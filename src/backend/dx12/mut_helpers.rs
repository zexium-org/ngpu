use super::instance::Dx12Backend;
use super::{compute, rt_pipeline};
use crate::backend::{
    ComputePipelineHandle, ContextHandle, DeviceHandle, GpuBackendMut, RayTracingPipelineHandle,
    ShaderHandle,
};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::Result;

pub(super) fn destroy_device(backend: &mut Dx12Backend, device_handle: DeviceHandle) {
    let ctxs: Vec<ContextHandle> = backend
        .state
        .contexts
        .map
        .read_unpoisoned()
        .iter()
        .filter(|(_, sc_arc)| sc_arc.lock_unpoisoned().device == device_handle)
        .map(|(k, _)| *k)
        .collect();
    super::teardown_diag(format_args!(
        "device contexts destroy start device={device_handle} contexts={}",
        ctxs.len()
    ));
    for ctx in ctxs {
        crate::backend::destroy_context_mut(backend, ctx);
    }
    super::teardown_diag(format_args!(
        "device contexts destroyed device={device_handle}"
    ));
    backend.state.slang_compiler.flush_disk_cache();
    backend.destroy_device_inner(device_handle);
}

pub(super) fn query_video_memory(
    backend: &Dx12Backend,
    device: DeviceHandle,
) -> Option<crate::backend::VideoMemoryInfo> {
    use windows::Win32::Graphics::Dxgi::{
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
        DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3,
    };
    use windows::core::Interface;

    let ld = backend.state.devices.logical.get(&device)?;
    let adapter = backend
        .state
        .adapters
        .iter()
        .find(|a| a.adapter_id == ld.adapter_id)
        .map(|a| &a.adapter)?;
    let adapter3: IDXGIAdapter3 = adapter.cast().ok()?;

    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    unsafe {
        adapter3
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &raw mut local)
            .ok()?;
    }
    let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let non_local_ok = unsafe {
        adapter3
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &raw mut non_local)
            .is_ok()
    };

    Some(crate::backend::VideoMemoryInfo {
        local_current_bytes: local.CurrentUsage,
        local_budget_bytes: local.Budget,
        non_local_current_bytes: if non_local_ok {
            non_local.CurrentUsage
        } else {
            0
        },
        non_local_budget_bytes: if non_local_ok { non_local.Budget } else { 0 },
    })
}

pub(super) fn poll_signals(
    backend: &mut Dx12Backend,
    ctx: ContextHandle,
    progress: crate::timeline::TimelineValue,
) -> Vec<crate::signal::QueuedSignal> {
    let Ok(device_handle) = backend.context_device(ctx) else {
        return Vec::new();
    };
    let signal_queue = backend
        .state
        .contexts
        .map
        .read_unpoisoned()
        .get(&ctx)
        .map(|sc_arc| std::sync::Arc::clone(&sc_arc.lock_unpoisoned().signal_queue));
    let Some(signal_queue) = signal_queue else {
        return Vec::new();
    };
    for surface in backend.state.resources.surfaces.values_mut() {
        if surface.device_handle != device_handle {
            continue;
        }
        surface.pending_swapchain_returns.retain(|&(idx, tv)| {
            if progress >= tv {
                signal_queue.push(crate::signal::Signal::SwapchainReturned { image_index: idx });
                surface.pending_acquire_count = surface.pending_acquire_count.saturating_sub(1);
                false
            } else {
                true
            }
        });
    }
    crate::signal::drain_all_queued_signals(&signal_queue)
}

pub(super) fn create_compute_pipeline(
    backend: &Dx12Backend,
    device_handle: DeviceHandle,
    compute_shader: ShaderHandle,
    debug_name: Option<&str>,
) -> Result<ComputePipelineHandle> {
    let handle = compute::create(&backend.state, device_handle, compute_shader, debug_name)?;

    let (cats, slot_kinds, strides) = backend
        .state
        .resources
        .shaders
        .read_unpoisoned()
        .entries
        .get(&compute_shader)
        .and_then(|s| s.reflection.as_ref())
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.push_constant_slot_kinds.clone(),
                r.binding_element_strides.clone(),
            )
        });

    {
        let mut compute_pipelines_write =
            backend.state.resources.compute_pipelines.write_unpoisoned();
        if let Some(ps) = compute_pipelines_write.entries.get_mut(&handle) {
            ps.push_constant_categories = cats.into();
            ps.push_constant_slot_kinds = slot_kinds;
            ps.binding_element_strides = strides;
        }
    }
    Ok(handle)
}

pub(super) fn create_ray_tracing_pipeline(
    backend: &Dx12Backend,
    device_handle: DeviceHandle,
    desc: crate::backend::GpuRayTracingPipelineDesc,
    debug_name: Option<&str>,
) -> Result<RayTracingPipelineHandle> {
    let handle = rt_pipeline::create(
        &backend.state,
        device_handle,
        desc.raygen,
        desc.miss,
        desc.closest_hit,
        debug_name,
    )?;
    let (cats, slot_kinds, strides) = backend
        .state
        .resources
        .shaders
        .read_unpoisoned()
        .entries
        .get(&desc.raygen)
        .and_then(|s| s.reflection.as_ref())
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.push_constant_slot_kinds.clone(),
                r.binding_element_strides.clone(),
            )
        });
    {
        let mut rt_write = backend.state.resources.rt_pipelines.write_unpoisoned();
        if let Some(ps) = rt_write.entries.get_mut(&handle) {
            ps.push_constant_categories = cats.into();
            ps.push_constant_slot_kinds = slot_kinds;
            ps.binding_element_strides = strides;
        }
    }
    Ok(handle)
}

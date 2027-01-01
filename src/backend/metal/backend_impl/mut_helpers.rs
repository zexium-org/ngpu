//! Large `GpuBackendMut` method bodies extracted from `mut_trait`.

use super::super::{
    ContextHandle, DeviceHandle, MetalBackend, MutexExt, SurfaceHandle, context, device,
    drain_all_pending_slots, wait_all_in_flight,
};

pub(super) fn destroy_device(backend: &MetalBackend, device: DeviceHandle) {
    // Detach under the guard, wait for GPU work without it.
    let destroy_work: Vec<_> = {
        let mut state = backend.shared.write();
        let ctxs: Vec<_> = state
            .contexts
            .map
            .iter()
            .filter(|(_, sc_arc)| sc_arc.lock_unpoisoned().device == device)
            .map(|(id, _)| *id)
            .collect();
        let mut work = Vec::new();
        for ctx in ctxs {
            if let Some(detached) = context::detach_for_destroy(&mut state, ctx) {
                work.push(detached);
            }
        }
        drop(state);
        work
    };
    for work in destroy_work {
        crate::backend::run_context_destroy(Box::new(work));
    }
    let mut state = backend.shared.write();
    if let Some(slang) = state.slang_compiler.as_ref() {
        slang.flush_disk_cache();
    }
    device::destroy(&mut state, device);
    drop(state);
}

pub(super) fn poll_signals(
    backend: &MetalBackend,
    ctx: ContextHandle,
    _progress: crate::timeline::TimelineValue,
) -> Vec<crate::signal::QueuedSignal> {
    let mut state = backend.shared.write();
    let Ok(device) = context::context_device(&state, ctx) else {
        return Vec::new();
    };
    let sc_arc = match state.contexts.map.get(&ctx) {
        Some(sc) => sc.clone(),
        None => return Vec::new(),
    };
    let sc = sc_arc.lock_unpoisoned();
    let returns: Vec<(SurfaceHandle, u32)> =
        std::mem::take(&mut *sc.pending_swapchain_returns.lock_unpoisoned());
    drop(sc);
    for (surface_handle, _image_index) in returns {
        if let Some(surf) = state.resources.surfaces.get_mut(&surface_handle)
            && surf.device_handle == device
        {
            surf.pending_acquire_count = surf.pending_acquire_count.saturating_sub(1);
        }
    }
    let sc2 = sc_arc.lock_unpoisoned();
    crate::signal::drain_all_queued_signals(&sc2.signal_queue)
}

pub(super) fn reset_buffer_heaps(backend: &MetalBackend, device: DeviceHandle) {
    let state = backend.shared.write();
    if let Err(e) = wait_all_in_flight(&state) {
        tracing::warn!("reset_buffer_heaps skipped: could not confirm GPU idle ({e})");
        return;
    }
    drain_all_pending_slots(&state);
    if let Some(logical_device) = state.devices.logical.get(&device) {
        logical_device
            .heap_allocator
            .lock_unpoisoned()
            .reset_for_frame();
    }
    // Same staging trim as the other backends (GPU is idle here).
    for sc_arc in state.contexts.map.values() {
        let mut sc = sc_arc.lock_unpoisoned();
        if sc.device == device {
            sc.staging_belt.trim();
            sc.texture_staging_pool.trim();
        }
    }
}

pub(super) fn ensure_buffer_heap_capacity(
    backend: &MetalBackend,
    device: DeviceHandle,
    min_capacity: u64,
) {
    let state = backend.shared.write();
    if let Some(logical_device) = state.devices.logical.get(&device) {
        logical_device
            .heap_allocator
            .lock_unpoisoned()
            .ensure_primary_capacity(min_capacity);
    }
}

pub(super) fn compact_overflow_heaps(backend: &MetalBackend, device: DeviceHandle) {
    let state = backend.shared.write();
    if let Some(logical_device) = state.devices.logical.get(&device) {
        logical_device
            .heap_allocator
            .lock_unpoisoned()
            .compact_overflow();
        logical_device
            .texture_heap
            .lock_unpoisoned()
            .compact_overflow();
    }
}

pub(super) fn buffer_heap_stats(
    backend: &MetalBackend,
    device: DeviceHandle,
) -> Option<crate::backend::BufferHeapStats> {
    let state = backend.shared.read();
    state.devices.logical.get(&device).map(|ld| {
        let ha = ld.heap_allocator.lock_unpoisoned();
        crate::backend::BufferHeapStats {
            buffer_count: ha.buffer_count(),
            overflow_count: ha.overflow_count(),
            high_water_bytes: ha.high_water_mark(),
            primary_heap_bytes: ha.primary_size(),
        }
    })
}

pub(super) fn texture_heap_stats(
    backend: &MetalBackend,
    device: DeviceHandle,
) -> Option<crate::backend::TextureHeapStats> {
    let state = backend.shared.read();
    state.devices.logical.get(&device).map(|ld| {
        let th = ld.texture_heap.lock_unpoisoned();
        crate::backend::TextureHeapStats {
            texture_count: th.texture_count(),
            overflow_count: th.overflow_count(),
        }
    })
}

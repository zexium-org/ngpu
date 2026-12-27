use super::{
    Access, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_INDEX_BUFFER,
    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_VERTEX_BUFFER, D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
    D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
    D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_BARRIER_SYNC_RAYTRACING, D3D12_BARRIER_SYNC_RENDER_TARGET,
    D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_GLOBAL_BARRIER, DeferredSlot, DeviceHandle,
    GpuCommand, GraphCommand, RenderCommand, ResourceBarrier, ResourceCategory, Stage, Usage,
    types,
};

pub(in crate::backend::dx12) const fn compute_submit_tail_barrier(
    on_direct_queue: bool,
) -> D3D12_GLOBAL_BARRIER {
    let mut sync_before = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0;
    if on_direct_queue {
        sync_before |= D3D12_BARRIER_SYNC_RAYTRACING.0;
    }
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(sync_before),
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0,
        ),
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    }
}

pub(in crate::backend::dx12) fn buffer_stride_for_bindless_index(
    buffers: &std::collections::HashMap<super::super::BufferHandle, types::BufferState>,
    device_handle: DeviceHandle,
    index: u32,
    cat: ResourceCategory,
) -> Option<u32> {
    for b in buffers.values() {
        if b.device_handle != device_handle {
            continue;
        }
        match cat {
            ResourceCategory::Scattered
                if b.is_storage()
                    && (b.bindless_offset == Some(index)
                        || b.bindless_srv_offset == Some(index)) =>
            {
                return b.element_stride;
            }
            ResourceCategory::Broadcast if !b.is_storage() && b.bindless_offset == Some(index) => {
                return b.element_stride;
            }
            _ => {}
        }
    }
    None
}

pub(in crate::backend::dx12) fn collect_bindless_slots_from_gpu_commands(
    commands: &[GpuCommand],
    _buffers: &std::collections::HashMap<super::super::BufferHandle, types::BufferState>,
) -> Vec<DeferredSlot> {
    let mut slots = Vec::new();
    for cmd in commands {
        if let GpuCommand::BindResourcesRaw { indices, .. } = cmd {
            slots.extend(indices.iter().copied().map(DeferredSlot::CbvSrvUav));
        }
    }
    slots
}

pub(in crate::backend::dx12) fn collect_bindless_slots_from_graph_commands(
    commands: &[GraphCommand],
    buffers: &std::collections::HashMap<super::super::BufferHandle, types::BufferState>,
) -> Vec<DeferredSlot> {
    let mut slots = Vec::new();
    for gc in commands {
        match gc {
            GraphCommand::Compute(cmd) => {
                slots.extend(collect_bindless_slots_from_gpu_commands(
                    std::slice::from_ref(cmd),
                    buffers,
                ));
            }
            GraphCommand::Render {
                commands: render_cmds,
                ..
            } => {
                for rc in render_cmds {
                    match rc {
                        RenderCommand::BindResources {
                            buffers: buf_handles,
                        } => {
                            for h in buf_handles {
                                if let Some(offset) = buffers.get(h).and_then(|b| b.bindless_offset)
                                {
                                    slots.push(DeferredSlot::CbvSrvUav(offset));
                                }
                            }
                        }
                        RenderCommand::BindResourcesRaw { indices, .. } => {
                            slots.extend(indices.iter().copied().map(DeferredSlot::CbvSrvUav));
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            slots
                                .extend(handles.iter().map(|h| DeferredSlot::CbvSrvUav(h.index())));
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    slots
}

/// Merges same-resource entries (union of both sides), preserving first-seen order.
pub(in crate::backend::dx12) fn dedupe_resource_barriers(
    barriers: &[ResourceBarrier],
) -> Vec<ResourceBarrier> {
    let mut merged: Vec<ResourceBarrier> = Vec::with_capacity(barriers.len());
    for barrier in barriers {
        if let Some(held) = merged
            .iter_mut()
            .find(|held| held.resource == barrier.resource)
        {
            held.before = held.before.union(barrier.before);
            held.after = held.after.union(barrier.after);
        } else {
            merged.push(*barrier);
        }
    }
    merged
}

/// COMPUTE lists reject vertex/pixel sync (debug layer 1333): graphics stages
/// drop out with a compute fallback. Mesh/amplification use vertex+pixel.
pub(in crate::backend::dx12) const fn shader_sync(
    usage: Usage,
    on_direct_queue: bool,
) -> D3D12_BARRIER_SYNC {
    let mut sync = 0;
    if usage.stage.contains(Stage::COMPUTE) {
        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0;
    }
    if usage.stage.contains(Stage::VERTEX) {
        sync |= D3D12_BARRIER_SYNC_VERTEX_SHADING.0;
    }
    if usage.stage.contains(Stage::FRAGMENT) {
        sync |= D3D12_BARRIER_SYNC_PIXEL_SHADING.0;
    }
    if usage.stage.contains(Stage::MESH) {
        sync |= D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_PIXEL_SHADING.0;
    }
    if usage.stage.contains(Stage::RAY_TRACING) {
        sync |= D3D12_BARRIER_SYNC_RAYTRACING.0;
    }
    if !on_direct_queue {
        sync &= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0;
    }
    if sync == 0 {
        sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0;
    }
    D3D12_BARRIER_SYNC(sync)
}

/// Buffer barrier sync. The present (initial/resting) side is
/// `SYNC_ALL`/`ACCESS_COMMON`: `SYNC_NONE` must pair with `NO_ACCESS`, which
/// would discard the COMMON resting state. Graphics scopes drop out on
/// COMPUTE lists with a compute-shading fallback.
pub(in crate::backend::dx12) fn usage_to_dx12_sync(
    usage: Usage,
    on_direct_queue: bool,
) -> D3D12_BARRIER_SYNC {
    // Resolve so filled-in kinds imply their scopes.
    let usage = usage.resolved(false);
    if usage.stage == Stage::PRESENT {
        return D3D12_BARRIER_SYNC_ALL;
    }
    let mut sync = 0;
    if usage.stage.intersects(Stage::SHADER) {
        sync |= shader_sync(usage, on_direct_queue).0;
    }
    if usage.stage.contains(Stage::TRANSFER) || usage.access.contains(Access::COPY) {
        sync |= D3D12_BARRIER_SYNC_COPY.0;
    }
    if usage.stage.contains(Stage::INDIRECT) || usage.access.contains(Access::INDIRECT) {
        sync |= D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0;
    }
    if usage.stage.contains(Stage::VERTEX_INPUT) {
        sync |= D3D12_BARRIER_SYNC_INDEX_INPUT.0 | D3D12_BARRIER_SYNC_VERTEX_SHADING.0;
    }
    if usage.access.contains(Access::VERTEX_FETCH) {
        sync |= D3D12_BARRIER_SYNC_VERTEX_SHADING.0;
    }
    if usage.access.contains(Access::INDEX_FETCH) {
        sync |= D3D12_BARRIER_SYNC_INDEX_INPUT.0;
    }
    if usage.stage.contains(Stage::COLOR_OUTPUT) {
        sync |= D3D12_BARRIER_SYNC_RENDER_TARGET.0;
    }
    if usage.stage.contains(Stage::DEPTH_STENCIL) {
        sync |= D3D12_BARRIER_SYNC_DEPTH_STENCIL.0;
    }
    if usage.access.contains(Access::ATTACHMENT) {
        sync |= D3D12_BARRIER_SYNC_RENDER_TARGET.0 | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0;
    }
    if usage.stage.contains(Stage::ACCEL_BUILD) {
        // Geometry buffers are plain buffers: `SYNC_BUILD_...` requires
        // `AS_WRITE` access, which only AS resources may carry (1332).
        return D3D12_BARRIER_SYNC_ALL;
    }
    if usage
        .access
        .intersects(Access::SAMPLED | Access::STORAGE | Access::UNIFORM)
        && !usage.stage.intersects(Stage::SHADER)
    {
        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0;
    }
    if !on_direct_queue {
        sync &= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
            | D3D12_BARRIER_SYNC_COPY.0
            | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0;
    }
    if sync == 0 {
        sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0;
    }
    D3D12_BARRIER_SYNC(sync)
}

/// Debug layer 1332 rejects `UNORDERED_ACCESS`/`COPY_DEST` on non-storage
/// buffers, so those degrade to shader-resource access. Storage keeps SRV with
/// UAV (either view may bind); uniform reads use SRV (no CB access is emitted).
pub(in crate::backend::dx12) fn usage_to_dx12_access_for_buffer(
    usage: Usage,
    is_storage: bool,
) -> D3D12_BARRIER_ACCESS {
    // Initial-state side of a derived first-write barrier: buffers rest in
    // COMMON, not shader-resource.
    if usage.stage == Stage::PRESENT {
        return D3D12_BARRIER_ACCESS_COMMON;
    }
    let resolved = usage.resolved(false);
    let access = resolved.access;
    let mut out = 0;
    if access.intersects(Access::SAMPLED | Access::STORAGE | Access::UNIFORM) {
        out |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
        if access.contains(Access::STORAGE) && resolved.writes() && is_storage {
            out |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0;
        }
    }
    if access.contains(Access::COPY) {
        // A copy destination is written, not read.
        out |= if resolved.writes() {
            if is_storage {
                D3D12_BARRIER_ACCESS_COPY_DEST.0
            } else {
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            }
        } else {
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0
        };
    }
    if access.contains(Access::INDIRECT) {
        out |= D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0;
    }
    if access.contains(Access::VERTEX_FETCH) {
        out |= D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0;
    }
    if access.contains(Access::INDEX_FETCH) {
        out |= D3D12_BARRIER_ACCESS_INDEX_BUFFER.0;
    }
    if access.contains(Access::ATTACHMENT) {
        out |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
    }
    if resolved.stage.contains(Stage::ACCEL_BUILD) {
        // Build inputs are read as shader resources; AS access bits on a
        // plain buffer are INCOMPATIBLE_BARRIER_ACCESS (1332).
        out |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
        if resolved.writes() && is_storage {
            out |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0;
        }
    }
    if out == 0 {
        out = D3D12_BARRIER_ACCESS_COMMON.0;
    }
    D3D12_BARRIER_ACCESS(out)
}

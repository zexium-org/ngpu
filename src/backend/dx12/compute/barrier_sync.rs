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
use crate::sync::RwLockExt as _;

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

fn deferred_slot(category: Option<ResourceCategory>, index: u32, slots: &mut Vec<DeferredSlot>) {
    match category {
        Some(ResourceCategory::Sampler) => slots.push(DeferredSlot::Sampler(index)),
        Some(_) => slots.push(DeferredSlot::CbvSrvUav(index)),
        // Category unknown (no pipeline bound, or reflection has no entry):
        // record both heaps. Over-approximating only delays reclamation;
        // recording a sampler index as CBV/SRV/UAV left the sampler slot
        // with no recorded usage, so it never recycled.
        None => {
            slots.push(DeferredSlot::CbvSrvUav(index));
            slots.push(DeferredSlot::Sampler(index));
        }
    }
}

fn collect_raw_bind(
    indices: &[u32],
    categories: Option<&[Option<ResourceCategory>]>,
    slots: &mut Vec<DeferredSlot>,
) {
    for (position, &index) in indices.iter().enumerate() {
        let category = categories.and_then(|cats| cats.get(position).copied().flatten());
        deferred_slot(category, index, slots);
    }
}

/// Frame-table selector/table descriptors are read by every submission's
/// prologue but appear in no bind command; record them explicitly or their
/// slots queue with no usage and never recycle under context churn.
fn collect_frame_table_slots(scope: &super::Dx12SubmitScope<'_>, slots: &mut Vec<DeferredSlot>) {
    let frame_table = scope.frame_table();
    slots.push(DeferredSlot::CbvSrvUav(frame_table.selector_slot));
    slots.push(DeferredSlot::CbvSrvUav(frame_table.table_slot));
}

type PipelineCategories =
    std::collections::HashMap<u64, std::sync::Arc<[Option<ResourceCategory>]>>;

/// Categories of only the pipelines `handles` names, Arc-cloned out of the
/// pipeline table so its lock is not held while walking commands. Cloning
/// every pipeline's categories per submit was O(all pipelines); this is
/// O(pipelines used by the submission).
fn pipeline_categories<T>(
    entries: &std::collections::HashMap<u64, T>,
    handles: &mut Vec<u64>,
    categories: impl Fn(&T) -> &std::sync::Arc<[Option<ResourceCategory>]>,
) -> PipelineCategories {
    handles.sort_unstable();
    handles.dedup();
    handles
        .iter()
        .filter_map(|handle| {
            entries
                .get(handle)
                .map(|pipeline| (*handle, std::sync::Arc::clone(categories(pipeline))))
        })
        .collect()
}

fn dedupe_slots(mut slots: Vec<DeferredSlot>) -> Vec<DeferredSlot> {
    // A slot bound by many dispatches was recorded once per bind; downstream
    // slot-usage recording is per distinct slot.
    slots.sort_unstable();
    slots.dedup();
    slots
}

pub(in crate::backend::dx12) fn collect_bindless_slots_from_gpu_commands(
    scope: &super::Dx12SubmitScope<'_>,
    commands: &[GpuCommand],
) -> Vec<DeferredSlot> {
    let mut slots = Vec::new();
    collect_frame_table_slots(scope, &mut slots);
    let (mut compute_handles, mut rt_handles) = (Vec::new(), Vec::new());
    for cmd in commands {
        match cmd {
            GpuCommand::SetPipeline(handle) => compute_handles.push(*handle),
            GpuCommand::SetRayTracingPipeline(handle) => rt_handles.push(*handle),
            _ => {}
        }
    }
    let compute = pipeline_categories(
        &scope.compute_pipelines().read_unpoisoned().entries,
        &mut compute_handles,
        |pipeline| &pipeline.push_constant_categories,
    );
    let rt = pipeline_categories(
        &scope.rt_pipelines().read_unpoisoned().entries,
        &mut rt_handles,
        |pipeline| &pipeline.push_constant_categories,
    );
    let mut categories: Option<&[Option<ResourceCategory>]> = None;
    for cmd in commands {
        match cmd {
            GpuCommand::SetPipeline(handle) => {
                categories = compute.get(handle).map(|cats| &**cats);
            }
            GpuCommand::SetRayTracingPipeline(handle) => {
                categories = rt.get(handle).map(|cats| &**cats);
            }
            GpuCommand::BindResourcesRaw { indices, .. } => {
                collect_raw_bind(indices, categories, &mut slots);
            }
            _ => {}
        }
    }
    dedupe_slots(slots)
}

pub(in crate::backend::dx12) fn collect_bindless_slots_from_graph_commands(
    scope: &super::Dx12SubmitScope<'_>,
    commands: &[GraphCommand],
    buffers: &std::collections::HashMap<super::super::BufferHandle, types::BufferState>,
) -> Vec<DeferredSlot> {
    let mut slots = Vec::new();
    collect_frame_table_slots(scope, &mut slots);
    let (mut compute_handles, mut rt_handles, mut render_handles) =
        (Vec::new(), Vec::new(), Vec::new());
    for gc in commands {
        match gc {
            GraphCommand::Compute(GpuCommand::SetPipeline(handle)) => {
                compute_handles.push(*handle);
            }
            GraphCommand::Compute(GpuCommand::SetRayTracingPipeline(handle)) => {
                rt_handles.push(*handle);
            }
            GraphCommand::Render {
                commands: render_cmds,
                ..
            } => {
                for rc in render_cmds {
                    if let RenderCommand::SetPipeline(handle)
                    | RenderCommand::SetMeshPipeline(handle) = rc
                    {
                        render_handles.push(*handle);
                    }
                }
            }
            GraphCommand::Compute(_) => {}
        }
    }
    let compute = pipeline_categories(
        &scope.compute_pipelines().read_unpoisoned().entries,
        &mut compute_handles,
        |pipeline| &pipeline.push_constant_categories,
    );
    let rt = pipeline_categories(
        &scope.rt_pipelines().read_unpoisoned().entries,
        &mut rt_handles,
        |pipeline| &pipeline.push_constant_categories,
    );
    let render = pipeline_categories(
        &scope.pipelines().read_unpoisoned().entries,
        &mut render_handles,
        |pipeline| &pipeline.push_constant_categories,
    );
    let mut compute_categories: Option<&[Option<ResourceCategory>]> = None;
    let mut render_categories: Option<&[Option<ResourceCategory>]> = None;
    for gc in commands {
        match gc {
            GraphCommand::Compute(cmd) => match cmd {
                GpuCommand::SetPipeline(handle) => {
                    compute_categories = compute.get(handle).map(|cats| &**cats);
                }
                GpuCommand::SetRayTracingPipeline(handle) => {
                    compute_categories = rt.get(handle).map(|cats| &**cats);
                }
                GpuCommand::BindResourcesRaw { indices, .. } => {
                    collect_raw_bind(indices, compute_categories, &mut slots);
                }
                _ => {}
            },
            GraphCommand::Render {
                commands: render_cmds,
                ..
            } => {
                for rc in render_cmds {
                    match rc {
                        RenderCommand::SetPipeline(handle)
                        | RenderCommand::SetMeshPipeline(handle) => {
                            render_categories = render.get(handle).map(|cats| &**cats);
                        }
                        RenderCommand::BindResources {
                            buffers: buf_handles,
                        } => {
                            for handle in buf_handles {
                                if let Some(offset) =
                                    buffers.get(handle).and_then(|b| b.bindless_offset)
                                {
                                    slots.push(DeferredSlot::CbvSrvUav(offset));
                                }
                            }
                        }
                        RenderCommand::BindResourcesRaw { indices, .. } => {
                            collect_raw_bind(indices, render_categories, &mut slots);
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for handle in handles {
                                deferred_slot(Some(handle.category()), handle.index(), &mut slots);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    dedupe_slots(slots)
}

/// Merges same-resource entries (union of both sides). Sort + linear merge:
/// O(B log B) instead of O(B^2); output is in resource order.
pub(in crate::backend::dx12) fn dedupe_resource_barriers(
    barriers: &[ResourceBarrier],
) -> Vec<ResourceBarrier> {
    let mut merged: Vec<ResourceBarrier> = barriers.to_vec();
    merged.sort_by_key(|barrier| barrier.resource.sort_key());
    merged.dedup_by(|next, kept| {
        if next.resource == kept.resource {
            kept.before = kept.before.union(next.before);
            kept.after = kept.after.union(next.after);
            true
        } else {
            false
        }
    });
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
/// Vertex/index fetch access only exists on the direct queue: on a compute
/// list the matching sync scopes are masked out in `usage_to_dx12_sync`, and
/// pairing the access bits with compute sync is 1332/1333.
pub(in crate::backend::dx12) fn usage_to_dx12_access_for_buffer(
    usage: Usage,
    is_storage: bool,
    on_direct_queue: bool,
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
    if on_direct_queue && access.contains(Access::VERTEX_FETCH) {
        out |= D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0;
    }
    if on_direct_queue && access.contains(Access::INDEX_FETCH) {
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

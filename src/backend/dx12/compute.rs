//! Compute pipeline and dispatch logic.

use super::super::shared;
use super::barriers;
use super::cast::saturating_u32;
use super::pso_cache;
use super::shader;
use super::submit_session::{Dx12SubmitScope, record_state_from_backend};
use super::types::{self, ComputeAllocatorSlot, ComputePipelineState, DeferredSlot, Dx12State};
use super::{
    ComputePipelineHandle, ContextHandle, DeviceHandle, RayTracingPipelineHandle, ShaderHandle,
};
use crate::backend::submission_worker::allocate_timeline_value;
use crate::backend::{GpuCommand, GraphCommand, RenderCommand, SubmitSync};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::TimelineValue;
use crate::tracy_zone;
use anyhow::{Context, Result};
use std::fmt::Write as _;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_INDEX_BUFFER,
    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
    D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_PRESENT,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
    D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
    D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_BARRIER_SYNC_RAYTRACING, D3D12_BARRIER_SYNC_RENDER_TARGET,
    D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BOX, D3D12_BUFFER_BARRIER,
    D3D12_CACHED_PIPELINE_STATE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_GLOBAL_BARRIER, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_MESSAGE,
    D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_INFO,
    D3D12_MESSAGE_SEVERITY_MESSAGE, D3D12_MESSAGE_SEVERITY_WARNING, D3D12_PIPELINE_STATE_FLAG_NONE,
    D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP,
    D3D12_RANGE, D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_BARRIER,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device10, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList4, ID3D12GraphicsCommandList7,
    ID3D12InfoQueue, ID3D12PipelineState, ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::backend::{BarrierResource, ResourceBarrier};
use crate::barrier::{Access, Stage, Usage};
use crate::types::ResourceCategory;

/// Post-record tail barrier: make UAV and copy writes visible to subsequent operations.
const fn compute_submit_tail_barrier(on_direct_queue: bool) -> D3D12_GLOBAL_BARRIER {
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

fn buffer_stride_for_bindless_index(
    buffers: &std::collections::HashMap<super::BufferHandle, types::BufferState>,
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

/// Collect bindless heap indices referenced by a flat GPU command stream.
fn collect_bindless_slots_from_gpu_commands(
    commands: &[GpuCommand],
    _buffers: &std::collections::HashMap<super::BufferHandle, types::BufferState>,
) -> Vec<DeferredSlot> {
    let mut slots = Vec::new();
    for cmd in commands {
        if let GpuCommand::BindResourcesRaw { indices, .. } = cmd {
            slots.extend(indices.iter().copied().map(DeferredSlot::CbvSrvUav));
        }
    }
    slots
}

/// Collect bindless heap indices from a mixed compute/render graph submission.
fn collect_bindless_slots_from_graph_commands(
    commands: &[GraphCommand],
    buffers: &std::collections::HashMap<super::BufferHandle, types::BufferState>,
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

/// Merge same-resource entries of one barrier vec: `before` and `after` both
/// become the union, so the single recorded barrier synchronizes the widest
/// declared scope. First-occurrence order is preserved.
fn dedupe_resource_barriers(barriers: &[ResourceBarrier]) -> Vec<ResourceBarrier> {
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

/// Shader sync scopes of the declared stage bits.
///
/// COMPUTE command lists (`on_direct_queue == false`) reject vertex/pixel
/// sync (debug layer ID 1333), so graphics shader stages drop out there and
/// an otherwise-empty scope falls back to compute shading. Mesh/amplification
/// have no dedicated sync scope; vertex + pixel shading is the conservative
/// pre-raster / post-raster pair.
const fn shader_sync(usage: Usage, on_direct_queue: bool) -> D3D12_BARRIER_SYNC {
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

/// Sync scope of one barrier side, OR-ed bit by bit from the declared
/// [`Stage`] bits plus the scopes the declared access kinds imply.
///
/// A present-only side has no sync scope (`SYNC_NONE`, paired with
/// `NO_ACCESS` and the present layout, as in the surface present path).
/// Graphics scopes drop out on COMPUTE lists, with a compute-shading
/// fallback when nothing remains (the old `Stage::Render` behaviour there).
fn usage_to_dx12_sync(usage: Usage, on_direct_queue: bool) -> D3D12_BARRIER_SYNC {
    // Buffer-side sync: resolve so filled-in kinds imply their scopes,
    // matching `usage_to_dx12_access_for_buffer`.
    let usage = usage.resolved(false);
    if usage.stage == Stage::PRESENT {
        return D3D12_BARRIER_SYNC_NONE;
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
        sync |= D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0;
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

/// Access mask of one buffer barrier side, OR-ed bit by bit over the
/// resolved usage.
///
/// `is_storage` mirrors `ALLOW_UNORDERED_ACCESS`; the debug layer rejects (ID
/// 1332) `UNORDERED_ACCESS` / `COPY_DEST` on buffers created without it, so
/// storage writes and copy destinations on non-storage buffers degrade to
/// shader-resource access. Storage access keeps SRV alongside UAV because
/// the shader may bind the buffer through either view. Uniform reads also
/// use SRV access, as before (no constant-buffer access is emitted anywhere
/// in this backend).
fn usage_to_dx12_access_for_buffer(usage: Usage, is_storage: bool) -> D3D12_BARRIER_ACCESS {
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
        // A copy destination is written, not read, even though the legacy
        // `Access::Write` direction includes READ.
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
        // Buffers have no attachment access; degrade to shader access.
        out |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
    }
    if resolved.stage.contains(Stage::ACCEL_BUILD) {
        out |= if resolved.writes() {
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0
        } else {
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
        };
    }
    if out == 0 {
        out = D3D12_BARRIER_ACCESS_COMMON.0;
    }
    D3D12_BARRIER_ACCESS(out)
}

/// Sync/access/layout triple implied by a tracked texture layout.
fn texture_barrier_state_for_layout(
    layout: D3D12_BARRIER_LAYOUT,
    on_direct_queue: bool,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_LAYOUT,
) {
    let target_uav = super::storage_uav_layout(on_direct_queue);
    let target_srv = super::shader_resource_layout(on_direct_queue);
    if layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE {
        (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_COPY_DEST {
        (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
        || layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        || layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
    {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            target_uav,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        || layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        || layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE
    {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            target_srv,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET {
        (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE {
        (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ {
        (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_PRESENT {
        (
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            layout,
        )
    } else {
        (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, layout)
    }
}

/// Sync/access/layout triple for one declared texture usage side.
///
/// Layout is chosen by kind priority — attachment write, then pure storage
/// (UAV), then copy, then sampled/storage-read (SRV) — and the access mask
/// is limited to what that layout supports. In particular a render-stage
/// read resolves to `SAMPLED` and rests in the SRV layout with vertex/pixel
/// sync, not the render-target layout. A mixed `SAMPLED | STORAGE` read
/// (legacy compute read) rests in SRV, as before; pure storage rests in UAV
/// so read-only UAV bindings stay valid.
fn texture_barrier_state_for_usage(
    usage: Usage,
    is_storage: bool,
    on_direct_queue: bool,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_LAYOUT,
) {
    let resolved = usage.resolved(true);
    if resolved.stage == Stage::PRESENT {
        return (
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_LAYOUT_PRESENT,
        );
    }
    let kind = resolved.kind();
    let depth_only = resolved.stage.contains(Stage::DEPTH_STENCIL)
        && !resolved.stage.contains(Stage::COLOR_OUTPUT);
    if kind.contains(Access::ATTACHMENT) && resolved.writes() && on_direct_queue {
        if depth_only {
            return (
                D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            );
        }
        return (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        );
    }
    if kind.contains(Access::ATTACHMENT) && depth_only && on_direct_queue {
        return (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        );
    }
    if kind == Access::STORAGE && is_storage {
        return (
            shader_sync(resolved, on_direct_queue),
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            super::storage_uav_layout(on_direct_queue),
        );
    }
    if kind.contains(Access::COPY) && !kind.contains(Access::SAMPLED) {
        return if resolved.writes() {
            (
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_LAYOUT_COPY_DEST,
            )
        } else {
            (
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            )
        };
    }
    if kind.contains(Access::STORAGE) && resolved.writes() && is_storage {
        // Mixed kinds with a storage write (e.g. deduped sampled-read +
        // storage-write): the write decides the resting layout.
        return (
            shader_sync(resolved, on_direct_queue),
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            super::storage_uav_layout(on_direct_queue),
        );
    }
    // Sampled read, mixed sampled/storage read, attachment read (color),
    // uniform, and any buffer-only kinds declared on a texture.
    (
        shader_sync(resolved, on_direct_queue),
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        super::shader_resource_layout(on_direct_queue),
    )
}

/// Access bits valid in `layout` as a barrier `AccessBefore`.
///
/// Enhanced barriers reject an `AccessBefore` that the `LayoutBefore` does
/// not support (e.g. `UNORDERED_ACCESS` with `COPY_DEST`), and the failure
/// only surfaces at command-list `Close()`. Restrictive layouts therefore
/// mask the union; `COMMON`/`UNDEFINED` accept anything.
const fn layout_allowed_access(layout: D3D12_BARRIER_LAYOUT) -> D3D12_BARRIER_ACCESS {
    if layout.0 == D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 {
        D3D12_BARRIER_ACCESS_COPY_SOURCE
    } else if layout.0 == D3D12_BARRIER_LAYOUT_COPY_DEST.0 {
        D3D12_BARRIER_ACCESS_COPY_DEST
    } else if layout.0 == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0
        || layout.0 == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0
        || layout.0 == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0
    {
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
    } else if layout.0 == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0
        || layout.0 == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE.0
        || layout.0 == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0
    {
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
    } else if layout.0 == D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 {
        D3D12_BARRIER_ACCESS_RENDER_TARGET
    } else if layout.0 == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 {
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0,
        )
    } else if layout.0 == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ.0 {
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
    } else {
        // COMMON (0) is also PRESENT: same value, accepts any access.
        // A present-only branch here would mask COMMON to NO_ACCESS.
        D3D12_BARRIER_ACCESS(!0)
    }
}

/// Union of the declared `before` state and the tracked-layout state.
///
/// Sync is OR-ed, so a declared fragment-sampled read still synchronizes
/// pixel shading even when the tracked layout only implies compute shading.
/// Access is OR-ed then masked to what `layout_before` supports: the
/// declared side describes the previous use the caller *expects*, but when
/// the tracked layout disagrees (e.g. declared storage-write after an
/// upload left the texture in `COPY_DEST`), emitting the declared access
/// would be an invalid barrier. The tracked access always survives the
/// mask. `NO_ACCESS` (present) contributes nothing; a fully empty union
/// stays `SYNC_NONE` / `NO_ACCESS`.
const fn union_before_state(
    declared: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    tracked: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    layout_before: D3D12_BARRIER_LAYOUT,
) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
    let sync = declared.0.0 | tracked.0.0;
    let access = ((declared.1.0 & !D3D12_BARRIER_ACCESS_NO_ACCESS.0)
        | (tracked.1.0 & !D3D12_BARRIER_ACCESS_NO_ACCESS.0))
        & layout_allowed_access(layout_before).0;
    if sync == D3D12_BARRIER_SYNC_NONE.0 {
        (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
    } else if access == 0 {
        (D3D12_BARRIER_SYNC(sync), D3D12_BARRIER_ACCESS_NO_ACCESS)
    } else {
        (D3D12_BARRIER_SYNC(sync), D3D12_BARRIER_ACCESS(access))
    }
}

/// Broad sync scope after an internal buffer copy/clear: the destination may
/// next be consumed by compute / vertex / pixel shaders, indirect argument
/// fetch, or vertex / index input.
const fn broad_buffer_after_sync(on_direct_queue: bool) -> D3D12_BARRIER_SYNC {
    let mut sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0;
    if on_direct_queue {
        sync |= D3D12_BARRIER_SYNC_VERTEX_SHADING.0
            | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
            | D3D12_BARRIER_SYNC_INDEX_INPUT.0;
    }
    D3D12_BARRIER_SYNC(sync)
}

/// Broad access mask matching [`broad_buffer_after_sync`].
const fn broad_buffer_after_access(
    is_storage: bool,
    on_direct_queue: bool,
) -> D3D12_BARRIER_ACCESS {
    let mut access =
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0;
    if is_storage {
        access |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0;
    }
    if on_direct_queue {
        access |= D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0;
    }
    D3D12_BARRIER_ACCESS(access)
}

/// Post-barrier for an internal copy/clear destination: copy writes become
/// visible to the broad set of subsequent uses. `access_before` is the copy
/// access the destination was in (`COPY_DEST`, or `COMMON` for non-storage
/// destinations whose pre-barrier could not declare `COPY_DEST`).
fn buffer_copy_post_barrier(
    resource: &ID3D12Resource,
    access_before: D3D12_BARRIER_ACCESS,
    is_storage: bool,
    on_direct_queue: bool,
) -> D3D12_BUFFER_BARRIER {
    barriers::buffer_barrier_full(
        resource,
        D3D12_BARRIER_SYNC_COPY,
        broad_buffer_after_sync(on_direct_queue),
        access_before,
        broad_buffer_after_access(is_storage, on_direct_queue),
    )
}

#[derive(Debug)]
pub(super) struct Dx12GpuProfileResources {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    query_count: u32,
    dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
}

fn dx12_collect_dispatch_labels(
    commands: &[GpuCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for c in commands {
        match c {
            GpuCommand::Dispatch { label, .. }
            | GpuCommand::DispatchIndirect { label, .. }
            | GpuCommand::DispatchBatch { label, .. }
            | GpuCommand::TraceRays { label, .. } => {
                labels.push(label.clone());
            }
            _ => {}
        }
    }
    let n = labels.len();
    (n, labels)
}

fn dx12_collect_dispatch_labels_graph(
    commands: &[GraphCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for gc in commands {
        if let GraphCommand::Compute(
            GpuCommand::Dispatch { label, .. }
            | GpuCommand::DispatchIndirect { label, .. }
            | GpuCommand::DispatchBatch { label, .. }
            | GpuCommand::TraceRays { label, .. },
        ) = gc
        {
            labels.push(label.clone());
        }
    }
    let n = labels.len();
    (n, labels)
}

fn dx12_try_create_gpu_profile(
    device: &ID3D12Device10,
    dispatch_count: usize,
    dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
) -> Result<Option<Dx12GpuProfileResources>> {
    if !crate::gpu_profiler::gpu_profile_enabled() {
        return Ok(None);
    }
    debug_assert_eq!(dispatch_labels.len(), dispatch_count);
    let query_count = 2u32.saturating_add(saturating_u32(dispatch_count).saturating_mul(2));

    let heap_desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        Count: query_count,
        NodeMask: 0,
    };
    let mut heap_opt: Option<ID3D12QueryHeap> = None;
    unsafe { device.CreateQueryHeap(&raw const heap_desc, &raw mut heap_opt) }
        .context("CreateQueryHeap for NGPU_GPU_PROFILE")?;
    let heap = heap_opt.context("CreateQueryHeap returned null")?;

    let data_bytes = u64::from(query_count).saturating_mul(8);
    let aligned_width = data_bytes.max(256).next_multiple_of(256);

    let buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: aligned_width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut readback_opt: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &raw const heap_props,
            D3D12_HEAP_FLAG_NONE,
            &raw const buffer_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut readback_opt,
        )
    }
    .context("CreateCommittedResource readback for NGPU_GPU_PROFILE")?;
    let readback = readback_opt.context("readback resource null")?;

    Ok(Some(Dx12GpuProfileResources {
        heap,
        readback,
        query_count,
        dispatch_labels,
    }))
}

fn dx12_decode_duration_ns(start: u64, end: u64, freq: u64) -> u64 {
    if freq == 0 {
        return 0;
    }
    let delta = end.wrapping_sub(start);
    u64::try_from(u128::from(delta) * 1_000_000_000 / u128::from(freq)).unwrap_or(u64::MAX)
}

pub(super) fn dx12_readback_gpu_profile(
    command_queue: &ID3D12CommandQueue,
    fence_value: u64,
    profile: &Dx12GpuProfileResources,
) -> Result<()> {
    use crate::gpu_profiler::{self, DispatchGpuNs};

    let freq = unsafe { command_queue.GetTimestampFrequency() }.context("GetTimestampFrequency")?;

    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe {
        profile
            .readback
            .Map(0, Some(&raw const no_read), Some(&raw mut mapped))
    }
    .context("Map gpu profile readback")?;

    let vals: Vec<u64> = unsafe {
        std::slice::from_raw_parts(mapped as *const u64, profile.query_count as usize).to_vec()
    };

    unsafe {
        profile.readback.Unmap(0, None);
    }

    let mut durations = vals
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[begin, end]| dx12_decode_duration_ns(begin, end, freq));
    let cb_ns = durations.next().unwrap_or(0);
    gpu_profiler::log_cb_timing(
        "dx12",
        fence_value,
        std::time::Duration::from_nanos(cb_ns).as_secs_f64() * 1_000.0,
    );

    let n = profile.dispatch_labels.len();
    if n > 0 {
        let mut dispatches = Vec::with_capacity(n);
        for (slot_label, ns) in profile.dispatch_labels.iter().zip(durations) {
            let label = slot_label
                .clone()
                .unwrap_or_else(|| std::sync::Arc::from("dispatch"));
            dispatches.push(DispatchGpuNs { label, gpu_ns: ns });
        }
        gpu_profiler::log_dispatch_timings("dx12", fence_value, &dispatches);
    }

    Ok(())
}

/// Drain any pending debug-layer messages for this device into a single
/// human-readable string. Returns `None` when the device has no
/// `ID3D12InfoQueue` (debug layer disabled) or no messages are queued.
///
/// Useful in error paths like a `Close()` failure, where the actual cause
/// is written to the info queue before the HRESULT bubbles up. Without
/// this drain the debug-layer text goes to `OutputDebugString` and is
/// invisible to anyone not attached with a debugger.
fn drain_info_queue(device: &ID3D12Device10) -> Option<String> {
    let info_queue: ID3D12InfoQueue = device.cast().ok()?;
    let count = unsafe { info_queue.GetNumStoredMessages() };
    if count == 0 {
        return None;
    }
    let mut out = String::new();
    for i in 0..count {
        let mut len: usize = 0;
        unsafe {
            if info_queue.GetMessage(i, None, &raw mut len).is_err() {
                continue;
            }
        }
        let mut buf = vec![0u64; len.div_ceil(std::mem::size_of::<u64>())];
        let msg_ptr = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
        unsafe {
            if info_queue
                .GetMessage(i, Some(msg_ptr), &raw mut len)
                .is_err()
            {
                continue;
            }
            let msg = &*msg_ptr;
            let desc = std::slice::from_raw_parts(
                msg.pDescription,
                msg.DescriptionByteLength.saturating_sub(1),
            );
            let text = std::str::from_utf8(desc).unwrap_or("<non-utf8 description>");
            let severity = match msg.Severity {
                D3D12_MESSAGE_SEVERITY_CORRUPTION => "CORRUPTION",
                D3D12_MESSAGE_SEVERITY_ERROR => "ERROR",
                D3D12_MESSAGE_SEVERITY_WARNING => "WARNING",
                D3D12_MESSAGE_SEVERITY_INFO => "INFO",
                D3D12_MESSAGE_SEVERITY_MESSAGE => "MSG",
                _ => "?",
            };
            let _ = writeln!(out, "  [D3D12 {}] id={} {}", severity, msg.ID.0, text);
        }
    }
    unsafe { info_queue.ClearStoredMessages() };
    if out.is_empty() { None } else { Some(out) }
}

/// Dump pending debug-layer messages + device-removed reason to stderr (RT trace only).
///
/// Break-on-error stays off: messages are drained, not raised, so the log
/// shows every violation up to the crash point instead of stopping at the first.
pub(super) fn dump_info_queue(device: &ID3D12Device10, stage: &str) {
    if !super::rt_trace_enabled() {
        return;
    }
    match drain_info_queue(device) {
        Some(messages) => eprintln!("[ngpu dx12 rt] info queue after {stage}:\n{messages}"),
        None => eprintln!("[ngpu dx12 rt] info queue after {stage}: (no messages)"),
    }
    let reason = unsafe { device.GetDeviceRemovedReason() };
    if reason.is_err() {
        eprintln!("[ngpu dx12 rt] device removed after {stage}: {reason:?}");
    }
}

/// Create the compute PSO; on failure with a disk-cached blob, drop the stale entry and retry
/// once without `CachedPSO`.
fn create_compute_pso(
    logical_device: &super::types::LogicalDevice,
    key: u64,
    cached_blob: Option<&[u8]>,
    mut pso_desc: D3D12_COMPUTE_PIPELINE_STATE_DESC,
    shader_debug_name: &str,
    device_handle: DeviceHandle,
) -> Result<ID3D12PipelineState> {
    let _tz = crate::tracy_zone!("ngpu.dx12.CreateComputePipelineState");
    let _st = crate::shader_timing::scope("dx12.CreateComputePipelineState", shader_debug_name);
    let mut try_drop_stale_cached_blob = cached_blob.is_some();
    loop {
        match unsafe {
            logical_device
                .device
                .CreateComputePipelineState(&raw const pso_desc)
        } {
            Ok(p) => return Ok(p),
            Err(e) if try_drop_stale_cached_blob => {
                let mut cache = logical_device.pso_cache.write_unpoisoned();
                cache.compute_blobs.remove(&key);
                let also_dropped = if pso_cache::is_driver_cache_mismatch(&e) {
                    pso_cache::drop_matching_driver_stamp(
                        &mut cache,
                        cached_blob.unwrap_or_default(),
                    )
                } else {
                    0
                };
                cache.dirty = true;
                drop(cache);
                tracing::warn!(
                    device = device_handle,
                    error = ?e,
                    also_dropped,
                    "discarding stale DX12 compute PSO blob; rebuilding without cache entry"
                );
                pso_desc.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
                try_drop_stale_cached_blob = false;
            }
            Err(e) => anyhow::bail!("Failed to create compute pipeline state: {e:?}"),
        }
    }
}

/// Record the driver-cached blob of `pipeline_state` under `key` in the PSO cache.
fn store_compute_pso_blob(
    logical_device: &super::types::LogicalDevice,
    key: u64,
    pipeline_state: &ID3D12PipelineState,
) -> Result<()> {
    let blob = unsafe {
        pipeline_state
            .GetCachedBlob()
            .context("GetCachedBlob (compute PSO)")?
    };
    let new_blob = unsafe { pso_cache::id3dblob_to_vec(&blob) };
    pso_cache::record_compute_blob(
        &mut logical_device.pso_cache.write_unpoisoned(),
        key,
        &new_blob,
    );
    Ok(())
}

/// Create a compute pipeline.
pub(super) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    compute_shader: ShaderHandle,
    debug_name: Option<&str>,
) -> Result<ComputePipelineHandle> {
    let cs_bytecode =
        shader::ensure_stage_compiled(state, compute_shader, crate::slang::SlangStage::Compute)?;

    let shader_debug_name =
        debug_name.map_or_else(|| format!("compute_shader#{compute_shader}"), str::to_owned);

    let key = pso_cache::compute_pso_key(&cs_bytecode);

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let root_signature = logical_device
        .bindless_root_signature
        .as_ref()
        .context("Bindless root signature not available")?
        .clone();

    tracing::debug!("Using shared bindless root signature for compute pipeline");

    let disk_blob_bytes: Option<Vec<u8>> = logical_device
        .pso_cache
        .read_unpoisoned()
        .compute_blobs
        .get(&key)
        .cloned();
    let cached_pso = disk_blob_bytes
        .as_ref()
        .map_or_default(|b| pso_cache::d3d12_cached_pso(b.as_slice()));

    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&root_signature) },
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: cs_bytecode.as_ptr().cast(),
            BytecodeLength: cs_bytecode.len(),
        },
        NodeMask: 0,
        CachedPSO: cached_pso,
        Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
    };

    let pipeline_state = create_compute_pso(
        logical_device,
        key,
        disk_blob_bytes.as_deref(),
        pso_desc,
        shader_debug_name.as_str(),
        device_handle,
    )?;
    store_compute_pso_blob(logical_device, key, &pipeline_state)?;

    let handle = state
        .resources
        .compute_pipelines
        .write_unpoisoned()
        .alloc_handle();

    let (cats, slot_kinds, strides) = state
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

    state
        .resources
        .compute_pipelines
        .write_unpoisoned()
        .entries
        .insert(
            handle,
            ComputePipelineState {
                device_handle,
                pipeline_state,
                root_signature,
                parameter_block_layouts: Vec::new(),
                push_constant_categories: cats,
                push_constant_slot_kinds: slot_kinds,
                binding_element_strides: strides,
                shader_debug_name,
            },
        );

    tracing::debug!("Created compute pipeline {}", handle);
    Ok(handle)
}

/// Destroy a compute pipeline.
pub(super) fn destroy(state: &Dx12State, pipeline_handle: ComputePipelineHandle) {
    state
        .resources
        .compute_pipelines
        .write_unpoisoned()
        .entries
        .remove(&pipeline_handle);
}

/// Resolve producer-context fences for a submission's cross-submit waits.
///
/// Returns `(producer_fence, value)` pairs so the caller can enqueue the GPU `Wait`s inside
/// the same `queue_lock` hold as `ExecuteCommandLists`/`Signal` (see
/// [`super::utils::execute_with_waits_and_signal_context`]). Enqueuing waits outside that lock
/// races the externally-synchronized command queue and can reorder sibling submits.
fn apply_cpu_epoch_waits(scope: &Dx12SubmitScope<'_>, sync: Option<&SubmitSync>) -> Result<()> {
    let Some(s) = sync else {
        return Ok(());
    };
    if s.cpu_waits.is_empty() {
        return Ok(());
    }
    let pending: Vec<(ID3D12Fence, u64, ContextHandle)> = {
        let fences = scope.context_fences.read_unpoisoned();
        let mut out = Vec::with_capacity(s.cpu_waits.len());
        for epoch in &s.cpu_waits {
            let (_, producer_fence, _) = fences.get(&epoch.context).with_context(|| {
                format!(
                    "cross-submit cpu wait: unknown producer context {:?}",
                    epoch.context
                )
            })?;
            out.push((producer_fence.clone(), epoch.value, epoch.context));
        }
        drop(fences);
        out
    };
    for (producer_fence, value, _) in pending {
        super::utils::wait_for_fence(&producer_fence, value)?;
    }
    Ok(())
}

/// Resolve GPU queue waits only (no CPU blocking). Used by async enqueue paths and by
/// callers that already applied [`apply_cpu_epoch_waits`] for sync device submits.
fn resolve_gpu_epoch_waits(
    scope: &Dx12SubmitScope<'_>,
    sync: Option<&SubmitSync>,
) -> Result<Vec<(ID3D12Fence, u64)>> {
    let Some(s) = sync else {
        return Ok(Vec::new());
    };
    if s.waits.is_empty() {
        return Ok(Vec::new());
    }
    let fences = scope.context_fences.read_unpoisoned();
    let mut resolved = Vec::with_capacity(s.waits.len());
    for epoch in &s.waits {
        let (_, producer_fence, _) = fences.get(&epoch.context).with_context(|| {
            format!(
                "cross-submit wait: unknown producer context {:?}",
                epoch.context
            )
        })?;
        resolved.push((producer_fence.clone(), epoch.value));
    }
    drop(fences);
    Ok(resolved)
}

fn resolve_epoch_waits(
    scope: &Dx12SubmitScope<'_>,
    sync: Option<&SubmitSync>,
) -> Result<Vec<(ID3D12Fence, u64)>> {
    apply_cpu_epoch_waits(scope, sync)?;
    resolve_gpu_epoch_waits(scope, sync)
}

/// Latest device-global seq retired on the scope's device.
fn device_retired_for_scope(scope: &Dx12SubmitScope<'_>) -> u64 {
    let device = scope.device_handle;
    let floor = scope
        .ld()
        .retired_floor
        .load(std::sync::atomic::Ordering::Relaxed);
    let fences = scope.context_fences.read_unpoisoned();
    let max_ctx = fences
        .values()
        .filter(|(dev, _, _)| *dev == device)
        .map(|(_, fence, _)| unsafe { fence.GetCompletedValue() })
        .max()
        .unwrap_or(0);
    drop(fences);
    let device_sync = unsafe { scope.ld().fence.GetCompletedValue() };
    floor.max(max_ctx).max(device_sync)
}

pub(super) fn scope_from_state(
    state: &Dx12State,
    ctx: ContextHandle,
) -> Result<Dx12SubmitScope<'_>> {
    let sc = std::sync::Arc::clone(
        state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .with_context(|| format!("Invalid context handle {ctx}"))?,
    );
    let device_handle = sc.lock_unpoisoned().device;
    let record = record_state_from_backend(state, ctx, device_handle)?;
    let device_owner = state.devices.owners.get(&device_handle).copied();
    let ctx_fence = state
        .contexts
        .fences
        .read_unpoisoned()
        .get(&ctx)
        .with_context(|| format!("Invalid context handle {ctx}"))?
        .1
        .clone();
    Ok(Dx12SubmitScope {
        ctx,
        device_handle,
        sc,
        record,
        context_fences: &state.contexts.fences,
        ctx_fence,
        device_owner,
    })
}

/// Acquire (or create) a compute allocator slot.
///
const fn texture_post_copy_layout(is_storage: bool, on_direct_queue: bool) -> D3D12_BARRIER_LAYOUT {
    if is_storage {
        super::storage_uav_layout(on_direct_queue)
    } else {
        super::shader_resource_layout(on_direct_queue)
    }
}

/// Returns `(command_list, slot_idx)`.  The slot is taken from the
/// pool when its fence has already signalled; otherwise a fresh one is created.
fn find_recyclable_allocator_slot(
    pool: &[ComputeAllocatorSlot],
    start: usize,
    completed: u64,
) -> Option<usize> {
    let len = pool.len();
    if len == 0 {
        return None;
    }
    (0..len).map(|offset| (start + offset) % len).find(|&idx| {
        pool.get(idx)
            .is_some_and(|slot| completed >= slot.fence_value && !slot.in_recording)
    })
}

fn reset_compute_allocator_slot(
    logical_device: &types::LogicalDevice,
    slot: &mut ComputeAllocatorSlot,
) -> Result<()> {
    let _tz = tracy_zone!("dx12.submit_worker.reset_compute_slot");
    unsafe { slot.allocator.Reset() }.context("Failed to reset command allocator")?;
    if let Some(ref existing) = slot.command_list {
        unsafe { existing.Reset(&slot.allocator, None) }.context("Failed to reset command list")?;
    } else {
        let new_list: ID3D12GraphicsCommandList = unsafe {
            logical_device.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &slot.allocator,
                None,
            )
        }
        .context("Failed to create command list")?;
        slot.command_list = Some(new_list);
    }
    slot.pre_reset = true;
    Ok(())
}

/// Clear the recording guard and reset any retired pool slots on the submission worker.
pub(super) fn finish_compute_slot_submit(
    logical_device: &types::LogicalDevice,
    sc: &mut types::Dx12SubmissionContext,
    ctx_fence: &ID3D12Fence,
    slot_idx: usize,
) -> Result<()> {
    if let Some(slot) = sc.compute_allocator_pool.get_mut(slot_idx) {
        slot.in_recording = false;
    }
    pre_reset_retired_compute_slots(logical_device, sc, ctx_fence)
}

/// Reset pool slots whose GPU work has retired so the render thread can skip `Reset` on acquire.
pub(super) fn pre_reset_retired_compute_slots(
    logical_device: &types::LogicalDevice,
    sc: &mut types::Dx12SubmissionContext,
    ctx_fence: &ID3D12Fence,
) -> Result<()> {
    let _tz = tracy_zone!("dx12.submit_worker.pre_reset_slots");
    let completed = unsafe { ctx_fence.GetCompletedValue() };
    for slot in &mut sc.compute_allocator_pool {
        if slot.pre_reset || slot.in_recording || slot.fence_value == 0 {
            continue;
        }
        if completed >= slot.fence_value {
            reset_compute_allocator_slot(logical_device, slot)?;
        }
    }
    Ok(())
}

fn acquire_allocator_slot(
    scope: &Dx12SubmitScope<'_>,
) -> Result<(ID3D12GraphicsCommandList, usize)> {
    let logical_device = scope.ld();

    let completed = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.completed");
        unsafe { scope.ctx_fence.GetCompletedValue() }
    };
    let list_type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    let mut sc = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.lock");
        scope.sc.lock_unpoisoned()
    };
    let start = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.hint");
        let pool_len = sc.compute_allocator_pool.len();
        if pool_len == 0 {
            0
        } else {
            sc.allocator_recycle_hint % pool_len
        }
    };
    let pool = &mut sc.compute_allocator_pool;
    let slot_idx = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.find");
        find_recyclable_allocator_slot(pool, start, completed)
    };
    let (cmd_list, slot_idx) = if let Some(idx) = slot_idx {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse");
        let slot = pool
            .get_mut(idx)
            .context("compute allocator slot index out of range")?;
        let list = if slot.pre_reset {
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.pre_reset");
            slot.pre_reset = false;
            slot.command_list
                .as_ref()
                .context("pre_reset slot missing command list")?
                .clone()
        } else if let Some(ref existing) = slot.command_list {
            {
                let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.reset_alloc");
                unsafe { slot.allocator.Reset() }.context("Failed to reset command allocator")?;
            }
            {
                let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.reset_list");
                unsafe { existing.Reset(&slot.allocator, None) }
                    .context("Failed to reset command list")?;
            }
            existing.clone()
        } else {
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.create_list");
            let new_list: ID3D12GraphicsCommandList = unsafe {
                logical_device
                    .device
                    .CreateCommandList(0, list_type, &slot.allocator, None)
            }
            .context("Failed to create command list")?;
            slot.command_list = Some(new_list.clone());
            new_list
        };
        slot.in_recording = true;
        sc.allocator_recycle_hint = (idx + 1) % pool.len();
        (list, idx)
    } else {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.grow");
        let new_allocator: ID3D12CommandAllocator = {
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.grow.create_alloc");
            unsafe { logical_device.device.CreateCommandAllocator(list_type) }
                .context("Failed to create command allocator")?
        };
        let new_list: ID3D12GraphicsCommandList = {
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.grow.create_list");
            unsafe {
                logical_device
                    .device
                    .CreateCommandList(0, list_type, &new_allocator, None)
            }
            .context("Failed to create command list")?
        };
        pool.push(ComputeAllocatorSlot {
            allocator: new_allocator,
            fence_value: 0,
            command_list: Some(new_list.clone()),
            pre_reset: false,
            in_recording: true,
        });
        let idx = pool.len() - 1;
        sc.allocator_recycle_hint = (idx + 1) % pool.len();
        drop(sc);
        (new_list, idx)
    };
    Ok((cmd_list, slot_idx))
}

/// Acquire (or create) a device DIRECT allocator slot for render partitions.
///
/// Returns `(command_list, slot_idx)`.
fn acquire_device_direct_slot(
    scope: &Dx12SubmitScope<'_>,
) -> Result<(ID3D12GraphicsCommandList, usize)> {
    let logical_device = scope.ld();
    let completed = unsafe { logical_device.fence.GetCompletedValue() };
    let list_type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let mut pool = logical_device.device_direct_pool.lock_unpoisoned();
    let slot_idx = pool.iter().position(|s| completed >= s.fence_value);
    let (cmd_list, slot_idx) = if let Some(idx) = slot_idx {
        let slot = pool
            .get_mut(idx)
            .context("device allocator slot index out of range")?;
        unsafe { slot.allocator.Reset() }.context("Failed to reset device render allocator")?;
        unsafe { slot.command_list.Reset(&slot.allocator, None) }
            .context("Failed to reset device render command list")?;
        (slot.command_list.clone(), idx)
    } else {
        let new_allocator: ID3D12CommandAllocator =
            unsafe { logical_device.device.CreateCommandAllocator(list_type) }
                .context("Failed to create device render command allocator")?;
        let new_list: ID3D12GraphicsCommandList = unsafe {
            logical_device
                .device
                .CreateCommandList(0, list_type, &new_allocator, None)
        }
        .context("Failed to create device render command list")?;
        pool.push(super::types::DeviceDirectSlot {
            allocator: new_allocator,
            command_list: new_list.clone(),
            fence_value: 0,
        });
        (new_list, pool.len() - 1)
    };
    Ok((cmd_list, slot_idx))
}

/// Mutable state threaded through the per-command recording loop.
struct CmdCtx<'a> {
    command_list: &'a ID3D12GraphicsCommandList,
    command_list7: &'a ID3D12GraphicsCommandList7,
    /// When true, texture barriers use DIRECT-queue layout tags (render partition on device queue).
    on_direct_queue: bool,
    belt_slices: &'a [(ID3D12Resource, u64)],
    belt_idx: usize,
    staged_texture_uploads: &'a [super::texture::StagedTextureUpload],
    texture_upload_idx: usize,
    gpu_profile: &'a mut Option<Dx12GpuProfileResources>,
    dispatch_idx: u32,
    current_compute_pipeline: Option<ComputePipelineHandle>,
    current_rt: Option<RayTracingPipelineHandle>,
    pending_deletions: Vec<super::types::PendingDeletion>,
    /// Frame table row chosen at prologue record time (stable under concurrent submits).
    frame_table_row: Option<u32>,
    /// CPU `pGeometryDescs` must remain valid until `Close()` (DXR spec).
    #[expect(clippy::vec_box)]
    rt_geom_descs: Vec<Box<D3D12_RAYTRACING_GEOMETRY_DESC>>,
}

impl<'a> CmdCtx<'a> {
    /// Fresh recording state positioned at the first belt slice and staged upload.
    fn new(
        command_list: &'a ID3D12GraphicsCommandList,
        command_list7: &'a ID3D12GraphicsCommandList7,
        on_direct_queue: bool,
        uploads: &'a UploadPrepass,
        gpu_profile: &'a mut Option<Dx12GpuProfileResources>,
    ) -> Self {
        Self {
            command_list,
            command_list7,
            on_direct_queue,
            belt_slices: &uploads.belt_slices,
            belt_idx: 0,
            staged_texture_uploads: &uploads.texture_uploads,
            texture_upload_idx: 0,
            gpu_profile,
            dispatch_idx: 0,
            current_compute_pipeline: None,
            current_rt: None,
            pending_deletions: Vec::new(),
            frame_table_row: None,
            rt_geom_descs: Vec::new(),
        }
    }
}

/// Emit one `GpuCommand` onto the open command list in `ctx`.
///
/// Some arms take `textures.write()` to update [`TextureState::last_layout`]. That is
/// safe without per-context layout tracking: resource exclusivity prevents two contexts
/// from recording against the same texture concurrently (see the field doc on
/// `last_layout`).
#[expect(clippy::too_many_lines)]
fn record_gpu_command(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    ctx_handle: super::ContextHandle,
    ctx: &mut CmdCtx<'_>,
    cmd: &GpuCommand,
) -> Result<()> {
    let cl = ctx.command_list;
    let cl7 = ctx.command_list7;
    match cmd {
        GpuCommand::FrameTableStaging { data } => {
            let row = super::frame_table::record_prologue(
                scope.contexts(),
                scope.ld(),
                ctx_handle,
                scope.frame_table(),
                &scope.buffers().read_unpoisoned().entries,
                cl7,
                data,
            )?;
            ctx.frame_table_row = Some(row);
        }
        GpuCommand::SetPipeline(handle) => {
            let _tz = tracy_zone!("dx12.set_pipeline");

            ctx.current_compute_pipeline = Some(*handle);
            ctx.current_rt = None;

            {
                let compute_pipelines_read = scope.compute_pipelines().read_unpoisoned();
                if let Some(pipeline_state) = compute_pipelines_read.entries.get(handle) {
                    unsafe {
                        cl.SetComputeRootSignature(&pipeline_state.root_signature);
                        cl.SetPipelineState(&pipeline_state.pipeline_state);
                    }
                }
            }
        }
        GpuCommand::BindResourcesRaw {
            indices: raw_indices,
            user: raw_user,
            frame_table_base,
        } => {
            let pipelines_read = scope.compute_pipelines().read_unpoisoned();
            let rt_read = scope.rt_pipelines().read_unpoisoned();
            if let Some(pipeline) = ctx
                .current_compute_pipeline
                .and_then(|h| pipelines_read.entries.get(&h))
            {
                crate::backend::with_layout_validation(scope.record.validation, || {
                    crate::backend::validate_raw_binding_strides(
                        raw_indices,
                        &pipeline.push_constant_categories,
                        &pipeline.binding_element_strides,
                        |idx, cat| {
                            buffer_stride_for_bindless_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                                cat,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )?;
                    crate::backend::validate_bindless_slot_kinds(
                        raw_indices,
                        &pipeline.push_constant_slot_kinds,
                        |idx| {
                            super::buffer::bindless_slot_kind_for_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )
                })?;
            } else if let Some(pipeline) = ctx.current_rt.and_then(|h| rt_read.entries.get(&h)) {
                crate::backend::with_layout_validation(scope.record.validation, || {
                    crate::backend::validate_raw_binding_strides(
                        raw_indices,
                        &pipeline.push_constant_categories,
                        &pipeline.binding_element_strides,
                        |idx, cat| {
                            buffer_stride_for_bindless_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                                cat,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )?;
                    crate::backend::validate_bindless_slot_kinds(
                        raw_indices,
                        &pipeline.push_constant_slot_kinds,
                        |idx| {
                            super::buffer::bindless_slot_kind_for_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )
                })?;
            }
            let mut layout = types::PushLayout::default();
            shared::fill_frame_table_dispatch(&mut layout, *frame_table_base, raw_user);
            {
                let ft = scope.frame_table();
                shared::set_frame_table_slots(&mut layout, ft.selector_slot, ft.table_slot);
            }
            unsafe {
                cl.SetComputeRoot32BitConstants(
                    0,
                    saturating_u32(types::TOTAL_PUSH_BYTES / 4),
                    (&raw const layout).cast::<std::ffi::c_void>(),
                    0,
                );
            }
        }
        GpuCommand::Dispatch {
            label: _,
            workgroups_x,
            workgroups_y,
            workgroups_z,
        } => {
            let _tz = tracy_zone!("dx12.dispatch");
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base) };
            }
            unsafe { cl.Dispatch(*workgroups_x, *workgroups_y, *workgroups_z) };
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1) };
            }
            ctx.dispatch_idx += 1;
        }
        GpuCommand::DispatchIndirect {
            buffer,
            offset,
            label: _,
        } => {
            let _tz = tracy_zone!("dx12.dispatch_indirect");
            let logical_device = scope
                .devices()
                .get(&device_handle)
                .context("DispatchIndirect: invalid device")?;
            let buffers_read = scope.buffers().read_unpoisoned();
            let buf_state = buffers_read
                .entries
                .get(buffer)
                .context("DispatchIndirect: invalid buffer handle")?;
            let signature = logical_device
                .compute_dispatch_indirect_signature
                .as_ref()
                .context("DispatchIndirect: compute indirect signature not available")?;

            let mut to_indirect = [barriers::buffer_barrier_full(
                &buf_state.resource,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            )];
            unsafe { barriers::barrier_buffers(cl7, &to_indirect) };
            unsafe { barriers::drop_buffer_barriers(&mut to_indirect) };

            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base) };
            }
            unsafe {
                cl.ExecuteIndirect(signature, 1, &buf_state.resource, *offset, None, 0);
            }
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1) };
            }
            ctx.dispatch_idx += 1;

            let mut to_uav = [barriers::buffer_barrier_full(
                &buf_state.resource,
                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            )];
            unsafe { barriers::barrier_buffers(cl7, &to_uav) };
            unsafe { barriers::drop_buffer_barriers(&mut to_uav) };
            drop(buffers_read);
        }
        GpuCommand::DispatchBatch {
            label: _,
            arg_data,
            count,
        } => {
            let _tz = tracy_zone!("dx12.dispatch_batch");
            let logical_device = scope
                .devices()
                .get(&device_handle)
                .context("DispatchBatch: invalid device")?;

            let arg_data = {
                let ft = scope.frame_table();
                let mut patched = arg_data.to_vec();
                crate::backend::shared::patch_dispatch_batch_frame_table_slots(
                    &mut patched,
                    *count as usize,
                    ft.selector_slot,
                    ft.table_slot,
                );
                patched
            };
            let arg_data = &arg_data;
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base) };
            }

            let batch_sig = logical_device.compute_batch_dispatch_signature.clone();
            if let Some(batch_sig) = batch_sig {
                let buf_size = arg_data.len() as u64;
                let arg_buf_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Alignment: 0,
                    Width: buf_size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                };
                let upload_heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                };
                let mut arg_resource: Option<ID3D12Resource> = None;
                unsafe {
                    logical_device.device.CreateCommittedResource(
                        &raw const upload_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &raw const arg_buf_desc,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &raw mut arg_resource,
                    )
                }
                .context("DispatchBatch: failed to create arg buffer")?;
                let arg_resource = arg_resource.context("DispatchBatch: arg_resource is None")?;

                let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
                let no_read = D3D12_RANGE { Begin: 0, End: 0 };
                unsafe {
                    arg_resource
                        .Map(0, Some(&raw const no_read), Some(&raw mut mapped))
                        .context("DispatchBatch: failed to map arg buffer")?;
                    std::ptr::copy_nonoverlapping(
                        arg_data.as_ptr(),
                        mapped.cast::<u8>(),
                        arg_data.len(),
                    );
                    let written = D3D12_RANGE {
                        Begin: 0,
                        End: arg_data.len(),
                    };
                    arg_resource.Unmap(0, Some(&raw const written));
                }
                unsafe {
                    cl.ExecuteIndirect(&batch_sig, *count, &arg_resource, 0, None, 0);
                }

                ctx.pending_deletions
                    .push(super::types::PendingDeletion::StandaloneResource(
                        arg_resource,
                    ));
            } else {
                use crate::backend::shared::{DISPATCH_BATCH_STRIDE, PushLayout};
                let stride = DISPATCH_BATCH_STRIDE;
                let push_size = std::mem::size_of::<PushLayout>();
                for i in 0..*count as usize {
                    let base = i * stride;
                    let layout_bytes = arg_data
                        .get(base..base + push_size)
                        .context("dispatch batch argument buffer truncated at push constants")?;
                    let wg_off = base + push_size;
                    let Some(&[x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3]) =
                        arg_data.get(wg_off..).and_then(<[u8]>::first_chunk::<12>)
                    else {
                        anyhow::bail!(
                            "dispatch batch argument buffer truncated at workgroup counts"
                        );
                    };
                    let wg_x = u32::from_ne_bytes([x0, x1, x2, x3]);
                    let wg_y = u32::from_ne_bytes([y0, y1, y2, y3]);
                    let wg_z = u32::from_ne_bytes([z0, z1, z2, z3]);
                    unsafe {
                        cl.SetComputeRoot32BitConstants(
                            0,
                            saturating_u32(push_size / 4),
                            layout_bytes.as_ptr().cast(),
                            0,
                        );
                        cl.Dispatch(wg_x, wg_y, wg_z);
                    }
                }
            }
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1) };
            }
            ctx.dispatch_idx += 1;
        }
        GpuCommand::ResourceBarrier(requested) => {
            let _tz = tracy_zone!("dx12.resource_barrier");

            // Dedupe same-resource entries (union of both sides), then emit
            // buffer + texture groups in a single Barrier() call.
            let merged = dedupe_resource_barriers(requested);
            let mut buf_barriers: Vec<D3D12_BUFFER_BARRIER> = Vec::new();
            let mut tex_barriers: Vec<D3D12_TEXTURE_BARRIER> = Vec::new();
            for barrier in &merged {
                match barrier.resource {
                    BarrierResource::Buffer(handle) => {
                        buf_barriers.extend(
                            scope
                                .buffers()
                                .read_unpoisoned()
                                .entries
                                .get(&handle)
                                .map(|bs| {
                                    barriers::buffer_barrier_full(
                                        &bs.resource,
                                        usage_to_dx12_sync(barrier.before, ctx.on_direct_queue),
                                        usage_to_dx12_sync(barrier.after, ctx.on_direct_queue),
                                        usage_to_dx12_access_for_buffer(
                                            barrier.before,
                                            bs.is_storage(),
                                        ),
                                        usage_to_dx12_access_for_buffer(
                                            barrier.after,
                                            bs.is_storage(),
                                        ),
                                    )
                                }),
                        );
                    }
                    BarrierResource::Texture(handle) => {
                        if let Some(ts) =
                            scope.textures().write_unpoisoned().entries.get_mut(&handle)
                        {
                            let (sync_after, access_after, layout_after) =
                                texture_barrier_state_for_usage(
                                    barrier.after,
                                    ts.is_storage,
                                    ctx.on_direct_queue,
                                );
                            // Before = union of the declared usage and the
                            // tracked layout state. LayoutBefore must be the
                            // actual tracked layout, and AccessBefore is
                            // masked to what that layout supports.
                            let declared_before = texture_barrier_state_for_usage(
                                barrier.before,
                                ts.is_storage,
                                ctx.on_direct_queue,
                            );
                            let tracked_before = texture_barrier_state_for_layout(
                                ts.last_layout,
                                ctx.on_direct_queue,
                            );
                            let (sync_before, access_before) = union_before_state(
                                (declared_before.0, declared_before.1),
                                (tracked_before.0, tracked_before.1),
                                tracked_before.2,
                            );
                            tex_barriers.push(barriers::texture_barrier_full(
                                &ts.resource,
                                sync_before,
                                sync_after,
                                access_before,
                                access_after,
                                tracked_before.2,
                                layout_after,
                            ));
                            ts.last_layout = layout_after;
                        }
                    }
                    // Depth attachments are not exposed as sampled
                    // textures, so no public-API stream can carry this
                    // barrier yet; the render pass itself transitions the
                    // depth resource. See `BarrierResource::DepthAttachment`.
                    BarrierResource::DepthAttachment(_) => {}
                }
            }

            unsafe { barriers::barrier_groups(cl7, &buf_barriers, &tex_barriers) };
            unsafe { barriers::drop_buffer_barriers(&mut buf_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut tex_barriers) };
        }
        // Declaration marker only; the queue inserts any needed explicit
        // barriers ahead of it, so there is nothing to record.
        GpuCommand::DeclaredUses(_) => {}
        GpuCommand::ClearBuffer {
            buffer,
            offset,
            size,
        } => {
            let _tz = tracy_zone!("dx12.clear_buffer");
            let buffers_read = scope.buffers().read_unpoisoned();
            let buf_state = buffers_read
                .entries
                .get(buffer)
                .context("ClearBuffer: invalid buffer handle")?;
            let clear_size = if *size == 0 {
                buf_state.size.saturating_sub(*offset)
            } else {
                *size
            };
            if clear_size > 0 {
                if buf_state.is_storage() {
                    let logical_device = scope
                        .devices()
                        .get(&device_handle)
                        .context("ClearBuffer: invalid device")?;
                    let zero = logical_device.zero_buffer.clone();
                    let buf_resource = buf_state.resource.clone();
                    let mut b_to_copy = [barriers::buffer_barrier_full(
                        &buf_resource,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COMMON,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                    )];
                    unsafe {
                        barriers::barrier_buffers(cl7, &b_to_copy);
                        barriers::drop_buffer_barriers(&mut b_to_copy);
                    }
                    let mut cleared = 0u64;
                    while cleared < clear_size {
                        let this_chunk =
                            (clear_size - cleared).min(super::buffer::ZERO_BUFFER_SIZE);
                        unsafe {
                            cl.CopyBufferRegion(
                                &buf_resource,
                                *offset + cleared,
                                &zero,
                                0,
                                this_chunk,
                            );
                        }
                        cleared += this_chunk;
                    }
                    // Post-barrier: cleared contents visible to broad
                    // subsequent use (previously only the pre-barrier was
                    // recorded, leaving visibility to the submit tail).
                    let mut b_post = [buffer_copy_post_barrier(
                        &buf_resource,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        true,
                        ctx.on_direct_queue,
                    )];
                    unsafe {
                        barriers::barrier_buffers(cl7, &b_post);
                        barriers::drop_buffer_barriers(&mut b_post);
                    }
                } else {
                    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
                    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
                    unsafe {
                        buf_state
                            .resource
                            .Map(0, Some(&raw const no_read), Some(&raw mut mapped))
                    }
                    .context("ClearBuffer: failed to map buffer")?;
                    unsafe {
                        std::ptr::write_bytes(
                            mapped.cast::<u8>().add(usize::try_from(*offset)?),
                            0,
                            usize::try_from(clear_size)?,
                        );
                    }
                    let written = D3D12_RANGE {
                        Begin: usize::try_from(*offset)?,
                        End: usize::try_from(*offset + clear_size)?,
                    };
                    unsafe { buf_state.resource.Unmap(0, Some(&raw const written)) };
                }
            }
            drop(buffers_read);
        }
        GpuCommand::WriteBuffer {
            buffer: buf_handle,
            offset,
            data,
        } => {
            let _tz = tracy_zone!("dx12.write_buffer");
            let (is_storage, resource) = {
                let buffers_read = scope.buffers().read_unpoisoned();
                let buf_state = buffers_read
                    .entries
                    .get(buf_handle)
                    .context("WriteBuffer: invalid buffer handle")?;
                let owned = (buf_state.is_storage(), buf_state.resource.clone());
                drop(buffers_read);
                owned
            };
            if is_storage {
                let belt_entry = ctx
                    .belt_slices
                    .get(ctx.belt_idx)
                    .context("WriteBuffer: belt slice missing (internal)")?;
                ctx.belt_idx += 1;
                let upload_src = belt_entry.0.clone();
                let upload_off = belt_entry.1;

                let mut b_to_copy = [barriers::buffer_barrier_full(
                    &resource,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                )];
                unsafe {
                    barriers::barrier_buffers(cl7, &b_to_copy);
                    barriers::drop_buffer_barriers(&mut b_to_copy);
                    cl.CopyBufferRegion(
                        &resource,
                        *offset,
                        &upload_src,
                        upload_off,
                        data.len() as u64,
                    );
                }
                // Post-barrier, as in ClearBuffer.
                let mut b_post = [buffer_copy_post_barrier(
                    &resource,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    true,
                    ctx.on_direct_queue,
                )];
                unsafe {
                    barriers::barrier_buffers(cl7, &b_post);
                    barriers::drop_buffer_barriers(&mut b_post);
                }
            } else {
                let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
                let no_read = D3D12_RANGE { Begin: 0, End: 0 };
                unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
                    .context("WriteBuffer: map failed")?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        mapped.cast::<u8>().add(usize::try_from(*offset)?),
                        data.len(),
                    );
                }
                let written_range = D3D12_RANGE {
                    Begin: usize::try_from(*offset)?,
                    End: usize::try_from(*offset)? + data.len(),
                };
                unsafe { resource.Unmap(0, Some(&raw const written_range)) };
            }
        }
        GpuCommand::WriteTexture { .. }
        | GpuCommand::WriteTextureRegion { .. }
        | GpuCommand::CopyBufferToTexture { .. } => {
            let _tz = tracy_zone!("dx12.write_texture");
            let upload = ctx
                .staged_texture_uploads
                .get(ctx.texture_upload_idx)
                .context("WriteTexture: staged upload missing (internal)")?;
            ctx.texture_upload_idx += 1;
            super::texture::record_staged_texture_upload(
                cl,
                cl7,
                &mut scope.textures().write_unpoisoned().entries,
                upload,
                ctx.on_direct_queue,
            )?;
        }
        GpuCommand::CopyTexture { src, dst } => {
            let _tz = tracy_zone!("dx12.copy_texture");
            let (src_res, src_layout, src_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(src)
                    .context("CopyTexture: src texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout, ts.is_storage);
                drop(textures_read);
                owned
            };
            let (dst_res, dst_layout, dst_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(dst)
                    .context("CopyTexture: dst texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout, ts.is_storage);
                drop(textures_read);
                owned
            };

            let (src_sync_before, src_access_before, src_layout_before) =
                texture_barrier_state_for_layout(src_layout, ctx.on_direct_queue);
            let (dst_sync_before, dst_access_before, dst_layout_before) =
                texture_barrier_state_for_layout(dst_layout, ctx.on_direct_queue);

            let mut pre_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    src_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    src_access_before,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    dst_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    dst_access_before,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &pre_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut pre_barriers) };

            unsafe { cl.CopyResource(&dst_res, &src_res) };

            let src_post_state = if src_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let dst_post_state = if dst_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let mut post_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    src_post_state.1,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                    dst_post_state.1,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &post_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut post_barriers) };

            {
                let mut textures_write = scope.textures().write_unpoisoned();
                if let Some(ts) = textures_write.entries.get_mut(src) {
                    ts.last_layout = src_post_state.1;
                }
                if let Some(ts) = textures_write.entries.get_mut(dst) {
                    ts.last_layout = dst_post_state.1;
                }
            }
        }
        GpuCommand::CopyTextureRegion {
            src,
            src_region,
            dst,
            dst_region,
        } => {
            let _tz = tracy_zone!("dx12.copy_texture_region");
            let (src_res, src_layout, src_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(src)
                    .context("CopyTextureRegion: src texture not found")?;
                anyhow::ensure!(
                    src_region.mip_level < ts.mip_levels,
                    "CopyTextureRegion: src mip_level {} out of range",
                    src_region.mip_level
                );
                let owned = (ts.resource.clone(), ts.last_layout, ts.is_storage);
                drop(textures_read);
                owned
            };
            let (dst_res, dst_layout, dst_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(dst)
                    .context("CopyTextureRegion: dst texture not found")?;
                anyhow::ensure!(
                    dst_region.mip_level < ts.mip_levels,
                    "CopyTextureRegion: dst mip_level {} out of range",
                    dst_region.mip_level
                );
                let owned = (ts.resource.clone(), ts.last_layout, ts.is_storage);
                drop(textures_read);
                owned
            };

            let (src_sync_before, src_access_before, src_layout_before) =
                texture_barrier_state_for_layout(src_layout, ctx.on_direct_queue);
            let (dst_sync_before, dst_access_before, dst_layout_before) =
                texture_barrier_state_for_layout(dst_layout, ctx.on_direct_queue);

            let mut pre_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    src_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    src_access_before,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    dst_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    dst_access_before,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &pre_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut pre_barriers) };

            let src_location = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&src_res) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: src_region.mip_level,
                },
            };
            let dst_location = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&dst_res) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: dst_region.mip_level,
                },
            };
            let src_box = D3D12_BOX {
                left: src_region.x,
                top: src_region.y,
                front: 0,
                right: src_region.x.saturating_add(src_region.width),
                bottom: src_region.y.saturating_add(src_region.height),
                back: 1,
            };
            unsafe {
                cl.CopyTextureRegion(
                    &raw const dst_location,
                    dst_region.x,
                    dst_region.y,
                    0,
                    &raw const src_location,
                    Some(&raw const src_box),
                );
            }

            let src_post_state = if src_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let dst_post_state = if dst_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let mut post_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    src_post_state.1,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                    dst_post_state.1,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &post_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut post_barriers) };

            {
                let mut textures_write = scope.textures().write_unpoisoned();
                if let Some(ts) = textures_write.entries.get_mut(src) {
                    ts.last_layout = src_post_state.1;
                }
                if let Some(ts) = textures_write.entries.get_mut(dst) {
                    ts.last_layout = dst_post_state.1;
                }
            }
        }
        GpuCommand::CopyBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size,
        } => {
            let _tz = tracy_zone!("dx12.copy_buffer");
            let (src_resource, dst_resource, src_off, dst_off, src_is_upload, dst_is_storage) = {
                let buffers_read = scope.buffers().read_unpoisoned();
                let src_buf = buffers_read
                    .entries
                    .get(src)
                    .context("CopyBuffer: invalid src")?;
                let dst_buf = buffers_read
                    .entries
                    .get(dst)
                    .context("CopyBuffer: invalid dst")?;
                if src_offset.saturating_add(*size) > src_buf.size
                    || dst_offset.saturating_add(*size) > dst_buf.size
                {
                    anyhow::bail!("CopyBuffer: size exceeds buffer bounds");
                }
                let src_is_upload = src_buf
                    .flags
                    .contains(crate::types::BufferFlags::CPU_WRITABLE);
                let src_resource = if src_is_upload {
                    src_buf
                        .upload_buffer
                        .clone()
                        .context("CopyBuffer: CPU_WRITABLE src missing upload buffer")?
                } else {
                    src_buf.resource.clone()
                };
                let owned = (
                    src_resource,
                    dst_buf.resource.clone(),
                    *src_offset,
                    *dst_offset,
                    src_is_upload,
                    dst_buf.is_storage(),
                );
                drop(buffers_read);
                owned
            };
            let src_access_before = if src_is_upload {
                D3D12_BARRIER_ACCESS_COPY_SOURCE
            } else {
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            };
            // Destination pre-barrier (previously missing): order prior
            // accesses to the destination before the copy writes it.
            // Non-storage destinations cannot declare COPY_DEST (debug layer
            // ID 1332), so they transition through COMMON access.
            let dst_copy_access = if dst_is_storage {
                D3D12_BARRIER_ACCESS_COPY_DEST
            } else {
                D3D12_BARRIER_ACCESS_COMMON
            };
            let dst_access_before = if dst_is_storage {
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            } else {
                D3D12_BARRIER_ACCESS_COMMON
            };
            let mut pre_barriers = if src == dst {
                // Same-resource copy: one barrier covering both sides.
                vec![barriers::buffer_barrier_full(
                    &dst_resource,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS(src_access_before.0 | dst_access_before.0),
                    D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_COPY_SOURCE.0 | dst_copy_access.0),
                )]
            } else {
                vec![
                    barriers::buffer_barrier_full(
                        &src_resource,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_COPY,
                        src_access_before,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    ),
                    barriers::buffer_barrier_full(
                        &dst_resource,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_COPY,
                        dst_access_before,
                        dst_copy_access,
                    ),
                ]
            };
            unsafe {
                barriers::barrier_buffers(cl7, &pre_barriers);
                barriers::drop_buffer_barriers(&mut pre_barriers);
            }
            unsafe { cl.CopyBufferRegion(&dst_resource, dst_off, &src_resource, src_off, *size) };
            // Destination post-barrier: copy writes visible to broad
            // subsequent use, matching texture-copy behaviour.
            let mut b_post = [buffer_copy_post_barrier(
                &dst_resource,
                dst_copy_access,
                dst_is_storage,
                ctx.on_direct_queue,
            )];
            unsafe {
                barriers::barrier_buffers(cl7, &b_post);
                barriers::drop_buffer_barriers(&mut b_post);
            }
        }
        GpuCommand::CopyToCpuReadableTwin {
            src,
            src_offset,
            size,
        } => {
            let _tz = tracy_zone!("dx12.copy_to_cpu_readable_twin");
            let (src_resource, dst_resource, src_off) = {
                let buffers_read = scope.buffers().read_unpoisoned();
                let src_buf = buffers_read
                    .entries
                    .get(src)
                    .context("CopyToCpuReadableTwin: invalid src")?;
                if src_offset.saturating_add(*size) > src_buf.size {
                    anyhow::bail!("CopyToCpuReadableTwin: size exceeds buffer bounds");
                }
                let dst = src_buf
                    .coherent_readback
                    .clone()
                    .context("CopyToCpuReadableTwin: buffer has no CPU_READABLE twin")?;
                let owned = (src_buf.resource.clone(), dst, *src_offset);
                drop(buffers_read);
                owned
            };
            let mut b_to_copy = [barriers::buffer_barrier_full(
                &src_resource,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
            )];
            unsafe {
                barriers::barrier_buffers(cl7, &b_to_copy);
                barriers::drop_buffer_barriers(&mut b_to_copy);
            }
            unsafe { cl.CopyBufferRegion(&dst_resource, src_off, &src_resource, src_off, *size) };
            // Post-barrier on the source: it returns to broad shader /
            // indirect / fetch use. The readback twin itself is CPU-read
            // after the submission fence and takes no GPU barrier.
            let mut b_post = [barriers::buffer_barrier_full(
                &src_resource,
                D3D12_BARRIER_SYNC_COPY,
                broad_buffer_after_sync(ctx.on_direct_queue),
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                broad_buffer_after_access(true, ctx.on_direct_queue),
            )];
            unsafe {
                barriers::barrier_buffers(cl7, &b_post);
                barriers::drop_buffer_barriers(&mut b_post);
            }
        }
        GpuCommand::CopyTextureToReadback { src, dst, layout } => {
            let _tz = tracy_zone!("dx12.copy_texture_to_readback");
            super::texture::record_copy_texture_to_readback(
                cl,
                cl7,
                &mut scope.textures().write_unpoisoned().entries,
                &scope.buffers().read_unpoisoned().entries,
                *src,
                *dst,
                *layout,
                ctx.on_direct_queue,
            )?;
        }
        GpuCommand::CopyRenderTarget { src, dst } => {
            let _tz = tracy_zone!("dx12.copy_render_target");
            let src_texture = {
                let render_targets_read = scope.render_targets().read_unpoisoned();
                let rt = render_targets_read
                    .entries
                    .get(src)
                    .context("CopyRenderTarget: src render target not found")?;
                let owned = *rt
                    .colors
                    .first()
                    .context("CopyRenderTarget: render target has no color attachment")?;
                drop(render_targets_read);
                owned
            };
            let (src_res, src_layout) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(&src_texture)
                    .context("CopyRenderTarget: src color texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout);
                drop(textures_read);
                owned
            };
            let (src_sync_before, src_access_before, src_layout_before) =
                texture_barrier_state_for_layout(src_layout, ctx.on_direct_queue);
            let (dst_res, dst_layout, dst_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(dst)
                    .context("CopyRenderTarget: dst texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout, ts.is_storage);
                drop(textures_read);
                owned
            };

            let (dst_sync_before, dst_access_before, dst_layout_before) =
                texture_barrier_state_for_layout(dst_layout, ctx.on_direct_queue);

            let mut pre_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    src_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    src_access_before,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    dst_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    dst_access_before,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &pre_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut pre_barriers) };

            unsafe { cl.CopyResource(&dst_res, &src_res) };

            let dst_post_state = if dst_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let mut post_barriers = Vec::with_capacity(2);
            post_barriers.push(barriers::texture_barrier_full(
                &src_res,
                D3D12_BARRIER_SYNC_COPY,
                src_sync_before,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                src_access_before,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                src_layout_before,
            ));
            post_barriers.push(barriers::texture_barrier_full(
                &dst_res,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                dst_post_state.0,
                D3D12_BARRIER_LAYOUT_COPY_DEST,
                dst_post_state.1,
            ));
            unsafe { barriers::barrier_textures(cl7, &post_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut post_barriers) };

            {
                let mut textures_write = scope.textures().write_unpoisoned();
                if let Some(ts) = textures_write.entries.get_mut(dst) {
                    ts.last_layout = dst_post_state.1;
                }
            }
        }
        GpuCommand::BuildAccelerationStructure(build) => {
            super::accel::record_build_list(
                scope,
                cl,
                cl7,
                build,
                &mut ctx.rt_geom_descs,
                &mut ctx.pending_deletions,
            )?;
        }
        GpuCommand::SetRayTracingPipeline(handle) => {
            ctx.current_compute_pipeline = None;
            ctx.current_rt = Some(*handle);
            let rt_read = scope.rt_pipelines().read_unpoisoned();
            if let Some(pipeline_state) = rt_read.entries.get(handle) {
                unsafe {
                    cl.SetComputeRootSignature(&pipeline_state.root_signature);
                }
            }
        }
        GpuCommand::TraceRays {
            width,
            height,
            depth,
            ..
        } => {
            let rt_read = scope.rt_pipelines().read_unpoisoned();
            if let Some(h) = ctx.current_rt
                && let Some(ps) = rt_read.entries.get(&h)
            {
                let cl4: ID3D12GraphicsCommandList4 = cl
                    .cast()
                    .context("DispatchRays requires ID3D12GraphicsCommandList4")?;
                super::rt_pipeline::dispatch_rays(&cl4, ps, *width, *height, *depth);
            }
        }
    }
    Ok(())
}

struct SubmitFinish {
    ctx: ContextHandle,
    device_handle: DeviceHandle,
    slot_idx: usize,
    used_slots: Vec<DeferredSlot>,
    frame_table_row: Option<u32>,
    pending_deletions: Vec<super::types::PendingDeletion>,
}

struct StagingFinish {
    texture_uploads: Vec<super::texture::StagedTextureUpload>,
    belt_slices_len: usize,
    belt_idx: usize,
}

/// Close the command list, execute, signal, update the pool slot, and finish staging.
fn execute_signal_and_finish(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    gpu_profile: Option<Dx12GpuProfileResources>,
    submit: SubmitFinish,
    staging_finish: StagingFinish,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let SubmitFinish {
        ctx,
        device_handle,
        slot_idx,
        used_slots,
        frame_table_row,
        pending_deletions,
    } = submit;
    let StagingFinish {
        texture_uploads: staged_texture_uploads,
        belt_slices_len,
        belt_idx,
    } = staging_finish;

    debug_assert_eq!(
        belt_idx, belt_slices_len,
        "WriteBuffer storage count mismatch vs belt prepass"
    );

    if let Err(e) = unsafe { command_list.Close() } {
        if let Some(slot) = scope
            .sc
            .lock_unpoisoned()
            .compute_allocator_pool
            .get_mut(slot_idx)
        {
            slot.in_recording = false;
            slot.command_list = None;
            slot.pre_reset = false;
        }
        return Err(close_failure_error(
            scope,
            device_handle,
            frame_table_row,
            "command list",
            &e,
        ));
    }

    dump_info_queue(&scope.ld().device, "command list close");
    let cmd_list: ID3D12CommandList = command_list.cast().context("Failed to cast command list")?;

    let logical_device = scope.ld();
    let ctx_fence = scope.ctx_fence.clone();
    let (queue, queue_lock) = {
        let sc = scope.sc.lock_unpoisoned();
        (
            sc.command_queue.clone(),
            std::sync::Arc::clone(&sc.queue_lock),
        )
    };
    let fence_value = allocate_timeline_value(&logical_device.timeline_next);
    if let Some(row) = frame_table_row {
        super::frame_table::record_submission(scope.frame_table(), row, fence_value);
    }

    register_submission(
        scope,
        ctx,
        fence_value,
        slot_idx,
        &used_slots,
        pending_deletions,
    );

    drain_completed_context_work(scope, logical_device, &ctx_fence);
    let staged_texture_entries = pooled_upload_entries(staged_texture_uploads);

    if let Err(err) = super::pending_submit::enqueue_compute_submit(
        logical_device,
        scope.context_fences,
        scope.buffers(),
        scope.sc.clone(),
        queue,
        queue_lock,
        ctx_fence,
        slot_idx,
        vec![Some(cmd_list)],
        sync,
        fence_value,
    ) {
        if let Some(slot) = scope
            .sc
            .lock_unpoisoned()
            .compute_allocator_pool
            .get_mut(slot_idx)
        {
            slot.in_recording = false;
        }
        return Err(err);
    }
    publish_submission(scope, fence_value, gpu_profile);

    finish_staging(scope, fence_value, staged_texture_entries);

    Ok(fence_value)
}

/// Stamp descriptor-slot usage, queue pending deletions and set the allocator slot fence.
fn register_submission(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    fence_value: TimelineValue,
    slot_idx: usize,
    used_slots: &[DeferredSlot],
    pending_deletions: Vec<super::types::PendingDeletion>,
) {
    scope.ld().descriptors.lock_unpoisoned().record_slot_usage(
        ctx,
        fence_value,
        used_slots.iter().copied(),
    );
    let mut sc = scope.sc.lock_unpoisoned();
    for resource in pending_deletions {
        sc.deletion_queue.queue(fence_value, resource);
    }
    if let Some(slot) = sc.compute_allocator_pool.get_mut(slot_idx) {
        slot.fence_value = fence_value;
    }
}

/// Publish the submitted sequence number and the pending GPU profile.
fn publish_submission(
    scope: &Dx12SubmitScope<'_>,
    fence_value: TimelineValue,
    gpu_profile: Option<Dx12GpuProfileResources>,
) {
    let mut sc = scope.sc.lock_unpoisoned();
    sc.last_submitted_seq
        .store(fence_value, std::sync::atomic::Ordering::Relaxed);
    if let Some(prof) = gpu_profile {
        sc.pending_gpu_profiles.push((fence_value, prof));
    }
}

/// Record the close-failure on the frame table and build the error with debug-layer messages.
fn close_failure_error(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    frame_table_row: Option<u32>,
    label: &str,
    error: &windows::core::Error,
) -> anyhow::Error {
    if let Some(row) = frame_table_row {
        super::frame_table::record_submission(scope.frame_table(), row, 0);
    }
    let diag = scope
        .devices()
        .get(&device_handle)
        .and_then(|dev| drain_info_queue(&dev.device))
        .unwrap_or_else(|| "  (no debug-layer messages; enable NGPU_DX12_DEBUG=1)\n".to_string());
    anyhow::anyhow!(
        "Failed to close {label}: {error} (HRESULT {:#010x})\nDebug layer messages:\n{diag}",
        error.code().0
    )
}

/// Drain context deletions and GPU profiles that `ctx_fence` has already completed.
fn drain_completed_context_work(
    scope: &Dx12SubmitScope<'_>,
    logical_device: &super::types::LogicalDevice,
    ctx_fence: &ID3D12Fence,
) {
    let _tz = crate::tracy_zone!("ngpu.submit.dx12.deletion_drain");
    let ctx_completed = unsafe { ctx_fence.GetCompletedValue() };
    let mut sc_guard = scope.sc.lock_unpoisoned();
    super::context::drain_context_deletion_queue_up_to(
        logical_device,
        &mut sc_guard,
        ctx_completed,
    );
    super::context::drain_pending_gpu_profiles_up_to(logical_device, &mut sc_guard, ctx_completed);
}

/// Staging-pool entries of `uploads` that must be released after submission.
fn pooled_upload_entries(
    uploads: Vec<super::texture::StagedTextureUpload>,
) -> Vec<super::staging::TextureStagingEntry> {
    uploads
        .into_iter()
        .filter_map(|u| match u.source {
            super::texture::TextureUploadSource::Pooled(entry) => Some(entry),
            super::texture::TextureUploadSource::Direct(_) => None,
        })
        .collect()
}

/// Retire staging-belt slices and release pooled texture staging at `fence_value`.
fn finish_staging(
    scope: &Dx12SubmitScope<'_>,
    fence_value: TimelineValue,
    staged_texture_entries: Vec<super::staging::TextureStagingEntry>,
) {
    let _tz = crate::tracy_zone!("ngpu.submit.dx12.staging_finish");
    let mut sc = scope.sc.lock_unpoisoned();
    sc.staging_belt.finish(fence_value);
    if !staged_texture_entries.is_empty() {
        sc.texture_staging_pool
            .release(fence_value, staged_texture_entries);
    }
}

/// Close, execute on the device DIRECT queue, and signal [`LogicalDevice::fence`].
///
#[expect(clippy::too_many_arguments)]
fn execute_signal_and_finish_device(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    device_handle: DeviceHandle,
    stamp_ctx: ContextHandle,
    slot_idx: usize,
    used_slots: &[super::types::DeferredSlot],
    frame_table_row: Option<u32>,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    if let Err(e) = unsafe { command_list.Close() } {
        return Err(close_failure_error(
            scope,
            device_handle,
            frame_table_row,
            "device render command list",
            &e,
        ));
    }

    dump_info_queue(&scope.ld().device, "device command list close");
    let cmd_list: ID3D12CommandList = command_list.cast().context("Failed to cast command list")?;
    let logical_device = scope.ld();
    let fence_value = {
        let _tz = tracy_zone!("dx12.execute_and_signal_device");
        let waits = resolve_epoch_waits(scope, sync)?;
        match super::utils::execute_with_waits_and_signal_device(
            logical_device,
            &waits,
            &[Some(cmd_list)],
        ) {
            Ok(v) => v,
            Err(e) => {
                if let Some(row) = frame_table_row {
                    super::frame_table::record_submission(scope.frame_table(), row, 0);
                }
                return Err(e);
            }
        }
    };
    if let Some(row) = frame_table_row {
        super::frame_table::record_submission(scope.frame_table(), row, fence_value);
    }

    let ctx_fence = &scope.ctx_fence;
    if super::api_log::com_identity(ctx_fence)
        != super::api_log::com_identity(&logical_device.fence)
    {
        super::utils::with_queue_lock(logical_device, || -> Result<()> {
            unsafe { logical_device.command_queue.Signal(ctx_fence, fence_value) }
                .context("Failed to signal submitting context fence after device render submit")?;
            Ok(())
        })?;
    }

    if let Some(slot) = logical_device
        .device_direct_pool
        .lock_unpoisoned()
        .get_mut(slot_idx)
    {
        slot.fence_value = fence_value;
    }
    scope
        .sc
        .lock_unpoisoned()
        .last_submitted_seq
        .store(fence_value, std::sync::atomic::Ordering::Relaxed);

    scope.ld().descriptors.lock_unpoisoned().record_slot_usage(
        stamp_ctx,
        fence_value,
        used_slots.iter().copied(),
    );

    {
        let fences = scope.context_fences.read_unpoisoned();
        let dev = scope.ld();
        let descriptors_arc = std::sync::Arc::clone(&dev.descriptors);
        let mut registry = descriptors_arc.lock_unpoisoned();
        registry.drain_ready_slot_reclamations(&fences);
    }

    logical_device
        .submission_worker
        .record_synchronous_submit(fence_value)?;

    Ok(fence_value)
}

/// Commands that must be recorded on the device DIRECT queue (DXR).
const fn is_device_queue_command(command: &GpuCommand) -> bool {
    matches!(
        command,
        GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::TraceRays { .. }
            | GpuCommand::BuildAccelerationStructure(_)
    )
}

/// Acquire a command list: device DIRECT queue slot when `route_device`, else a context slot.
///
/// Returns `(list, slot index, on_device_queue)`.
fn acquire_submit_slot(
    scope: &Dx12SubmitScope<'_>,
    route_device: bool,
) -> Result<(ID3D12GraphicsCommandList, usize, bool)> {
    let _tz = tracy_zone!("dx12.submit.acquire_allocator");
    let (list, slot_idx) = if route_device {
        acquire_device_direct_slot(scope)?
    } else {
        acquire_allocator_slot(scope)?
    };
    Ok((list, slot_idx, route_device))
}

/// Commands that carry CPU data to be staged before recording.
const fn is_upload_command(command: &GpuCommand) -> bool {
    matches!(
        command,
        GpuCommand::WriteBuffer { .. }
            | GpuCommand::WriteTexture { .. }
            | GpuCommand::WriteTextureRegion { .. }
            | GpuCommand::CopyBufferToTexture { .. }
    )
}

/// Reclaim completed staging-belt slices and pooled texture staging entries.
fn reclaim_staging(scope: &Dx12SubmitScope<'_>) {
    let completed = device_retired_for_scope(scope);
    let mut sc = scope.sc.lock_unpoisoned();
    sc.staging_belt.reclaim(&scope.ctx_fence);
    sc.texture_staging_pool.reclaim(completed);
}

/// Result of the upload pre-pass: belt slices and staged texture uploads, in command order.
#[derive(Default)]
struct UploadPrepass {
    belt_slices: Vec<(ID3D12Resource, u64)>,
    texture_uploads: Vec<super::texture::StagedTextureUpload>,
}

impl UploadPrepass {
    /// Stage the upload payload of one command; non-upload commands are ignored.
    fn stage(
        &mut self,
        scope: &Dx12SubmitScope<'_>,
        pool: &mut super::staging::TextureStagingPool,
        command: &GpuCommand,
    ) -> Result<()> {
        match command {
            GpuCommand::WriteBuffer {
                buffer: buf_handle,
                data,
                ..
            } => {
                let (is_storage, buf_dev) = {
                    let buffers_read = scope.buffers().read_unpoisoned();
                    let buf = buffers_read
                        .entries
                        .get(buf_handle)
                        .context("WriteBuffer pre-pass: invalid handle")?;
                    let owned = (buf.is_storage(), buf.device_handle);
                    drop(buffers_read);
                    owned
                };
                if is_storage {
                    let ld = scope
                        .devices()
                        .get(&buf_dev)
                        .context("WriteBuffer pre-pass: device missing")?;
                    let slice = scope.sc.lock_unpoisoned().staging_belt.write(ld, data)?;
                    self.belt_slices.push(slice);
                }
            }
            GpuCommand::WriteTexture {
                texture,
                data,
                width,
                height,
            } => {
                self.texture_uploads
                    .push(super::texture::stage_texture_upload_full(
                        scope.devices(),
                        &scope.textures().read_unpoisoned().entries,
                        pool,
                        *texture,
                        data.as_ref(),
                        *width,
                        *height,
                    )?);
            }
            GpuCommand::WriteTextureRegion {
                texture,
                region,
                data,
            } => {
                self.texture_uploads
                    .push(super::texture::stage_texture_upload_region(
                        scope.devices(),
                        &scope.textures().read_unpoisoned().entries,
                        pool,
                        super::texture::TextureUploadRegion {
                            texture_handle: *texture,
                            mip_level: region.mip_level,
                            x: region.x,
                            y: region.y,
                            width: region.width,
                            height: region.height,
                            data: data.as_ref(),
                        },
                    )?);
            }
            GpuCommand::CopyBufferToTexture {
                src,
                src_offset,
                src_row_pitch,
                dst,
                region,
            } => {
                self.texture_uploads
                    .push(super::texture::stage_copy_buffer_to_texture_upload(
                        scope.devices(),
                        &scope.textures().read_unpoisoned().entries,
                        &scope.buffers().read_unpoisoned().entries,
                        pool,
                        super::texture::BufferToTextureCopy {
                            src: *src,
                            src_offset: *src_offset,
                            src_row_pitch: *src_row_pitch,
                            dst: *dst,
                            region: *region,
                        },
                    )?);
            }
            _ => {}
        }
        Ok(())
    }
}

/// Stage every upload command of `commands` (staging belt + texture staging pool).
fn stage_uploads<'a>(
    scope: &Dx12SubmitScope<'_>,
    commands: impl Iterator<Item = &'a GpuCommand>,
) -> Result<UploadPrepass> {
    let mut pool = std::mem::replace(
        &mut scope.sc.lock_unpoisoned().texture_staging_pool,
        super::staging::TextureStagingPool::new(),
    );
    let _tz = tracy_zone!("dx12.submit.upload_prepass");
    let mut prepass = UploadPrepass::default();
    for command in commands {
        prepass.stage(scope, &mut pool, command)?;
    }
    scope.sc.lock_unpoisoned().texture_staging_pool = pool;
    Ok(prepass)
}

/// Create the optional timestamp profile, bind descriptor heaps and write the start timestamp.
fn begin_gpu_profile(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    (dispatch_count, dispatch_labels): (usize, Vec<Option<std::sync::Arc<str>>>),
) -> Option<Dx12GpuProfileResources> {
    let _tz = tracy_zone!("dx12.submit.gpu_profile_setup");
    let logical_device = scope.ld();
    let prof = dx12_try_create_gpu_profile(&logical_device.device, dispatch_count, dispatch_labels)
        .unwrap_or_else(|e| {
            tracing::warn!("NGPU_GPU_PROFILE: DX12 timestamp heap creation failed: {e}");
            None
        });
    unsafe {
        command_list.SetDescriptorHeaps(&[
            Some(logical_device.cbv_srv_uav_heap.clone()),
            Some(logical_device.sampler_heap.clone()),
        ]);
    }
    if let Some(p) = &prof {
        unsafe { command_list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0) };
    }
    prof
}

/// Write the end timestamp and resolve the profile queries into the readback buffer.
fn end_gpu_profile(
    command_list: &ID3D12GraphicsCommandList,
    profile: Option<&Dx12GpuProfileResources>,
) {
    let Some(prof) = profile else {
        return;
    };
    unsafe {
        command_list.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        command_list.ResolveQueryData(
            &prof.heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            prof.query_count,
            &prof.readback,
            0,
        );
    }
}

/// Execute on the device DIRECT queue when `device_owner_missing_msg` is [`Some`] (the message
/// is the error if the device owner handle is absent), otherwise on the context queue.
fn finish_submission(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    gpu_profile: Option<Dx12GpuProfileResources>,
    device_owner_missing_msg: Option<&'static str>,
    finish: SubmitFinish,
    staging: StagingFinish,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let Some(msg) = device_owner_missing_msg else {
        return execute_signal_and_finish(scope, command_list, gpu_profile, finish, staging, sync);
    };
    let stamp_ctx = scope.device_owner.context(msg)?;
    execute_signal_and_finish_device(
        scope,
        command_list,
        finish.device_handle,
        stamp_ctx,
        finish.slot_idx,
        &finish.used_slots,
        finish.frame_table_row,
        sync,
    )
}

/// Submit compute commands without blocking. Returns a fence token for polling/waiting.
pub(super) fn submit_with_scope(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let mut commands = commands.to_vec();
    crate::frame_table::lower_gpu_commands(&mut commands);
    let device_handle = scope.device_handle;
    let _tz = tracy_zone!("dx12.submit");
    let route_device = commands.iter().any(is_device_queue_command);
    let (command_list, slot_idx, on_device_queue) = acquire_submit_slot(scope, route_device)?;

    let has_upload = commands.iter().any(is_upload_command);
    if has_upload {
        let _tz_reclaim = tracy_zone!("dx12.submit.staging_reclaim");
        reclaim_staging(scope);
    }

    let command_list7: ID3D12GraphicsCommandList7 = command_list
        .cast()
        .context("ID3D12GraphicsCommandList7 required")?;

    let uploads = if has_upload {
        stage_uploads(scope, commands.iter())?
    } else {
        UploadPrepass::default()
    };

    let mut dx_gpu_profile = begin_gpu_profile(
        scope,
        &command_list,
        dx12_collect_dispatch_labels(&commands),
    );

    let mut row_guard = super::frame_table::RowReservation::new(scope.frame_table());
    let (belt_idx_final, pending_deletions, frame_table_row, _rt_geom_keep) = {
        let _tz_cmds = tracy_zone!("dx12.submit.record_commands");
        let mut cmd_ctx = CmdCtx::new(
            &command_list,
            &command_list7,
            on_device_queue,
            &uploads,
            &mut dx_gpu_profile,
        );
        for cmd in &commands {
            record_gpu_command(scope, device_handle, ctx, &mut cmd_ctx, cmd)?;
            if let Some(row) = cmd_ctx.frame_table_row {
                row_guard.set(row);
            }
        }
        debug_assert_eq!(
            cmd_ctx.texture_upload_idx,
            uploads.texture_uploads.len(),
            "WriteTexture command count mismatch vs staging pre-pass"
        );
        (
            cmd_ctx.belt_idx,
            cmd_ctx.pending_deletions,
            row_guard.take(),
            cmd_ctx.rt_geom_descs,
        )
    };

    let tail = compute_submit_tail_barrier(on_device_queue);
    unsafe { barriers::barrier_globals(&command_list7, &[tail]) };

    end_gpu_profile(&command_list, dx_gpu_profile.as_ref());

    let used_slots = collect_bindless_slots_from_gpu_commands(
        &commands,
        &scope.buffers().read_unpoisoned().entries,
    );
    let tv = finish_submission(
        scope,
        &command_list,
        dx_gpu_profile.take(),
        on_device_queue.then_some("device owner handle missing for DXR DispatchRays"),
        SubmitFinish {
            ctx,
            device_handle,
            slot_idx,
            used_slots,
            frame_table_row,
            pending_deletions,
        },
        StagingFinish {
            texture_uploads: uploads.texture_uploads,
            belt_slices_len: uploads.belt_slices.len(),
            belt_idx: belt_idx_final,
        },
        sync,
    )?;
    Ok(tv)
}

pub(super) fn submit(
    state: &Dx12State,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let scope = scope_from_state(state, ctx)?;
    submit_with_scope(&scope, ctx, commands, sync)
}

/// Global barrier ordering compute/copy writes before render-pass reads and writes.
const fn compute_to_render_barrier() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0,
        ),
        SyncAfter: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_RENDER_TARGET.0
                | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
                | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
                | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0,
        ),
        AccessBefore: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0,
        ),
        AccessAfter: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_RENDER_TARGET.0
                | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0,
        ),
    }
}

/// Record all graph segments in order, tracking whether the frame-table prologue is recorded.
fn record_graph_commands(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    ctx: ContextHandle,
    cmd_ctx: &mut CmdCtx<'_>,
    row_guard: &mut super::frame_table::RowReservation<'_>,
    commands: &[GraphCommand],
) -> Result<()> {
    let mut frame_table_prologue_in_cb = false;
    for graph_cmd in commands {
        record_graph_command(
            scope,
            device_handle,
            ctx,
            cmd_ctx,
            row_guard,
            &mut frame_table_prologue_in_cb,
            graph_cmd,
        )?;
    }
    Ok(())
}

/// Record one graph segment (compute command or offscreen render pass) into `cmd_ctx`.
fn record_graph_command(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    ctx: ContextHandle,
    cmd_ctx: &mut CmdCtx<'_>,
    row_guard: &mut super::frame_table::RowReservation<'_>,
    frame_table_prologue_in_cb: &mut bool,
    graph_cmd: &GraphCommand,
) -> Result<()> {
    let list7 = cmd_ctx.command_list7;
    match graph_cmd {
        GraphCommand::Compute(gpu_cmd) => {
            if matches!(gpu_cmd, GpuCommand::FrameTableStaging { .. }) {
                *frame_table_prologue_in_cb = true;
            }
            record_gpu_command(scope, device_handle, ctx, cmd_ctx, gpu_cmd)?;
            if let Some(row) = cmd_ctx.frame_table_row {
                row_guard.set(row);
            }
        }
        GraphCommand::Render {
            target,
            colors,
            commands: render_cmds,
            ..
        } => {
            let _tz = tracy_zone!("dx12.render_pass");
            let compute_to_render = compute_to_render_barrier();
            unsafe {
                barriers::barrier_globals(list7, &[compute_to_render]);
            };

            let (touched, prologue_row) =
                super::render_target::record_render_pass_to_list_with_record(
                    &scope.record,
                    device_handle,
                    Some(ctx),
                    *target,
                    colors,
                    render_cmds,
                    list7,
                    *frame_table_prologue_in_cb,
                    cmd_ctx.frame_table_row,
                )?;
            if let Some(row) = prologue_row {
                cmd_ctx.frame_table_row = Some(row);
                row_guard.set(row);
            }
            *frame_table_prologue_in_cb |= touched;
            {
                let render_targets_read = scope.render_targets().read_unpoisoned();
                if let Some(rt) = render_targets_read.entries.get(target)
                    && let Some(ref depth_res) = rt.depth_texture
                {
                    let depth_after = barriers::texture_barrier_full(
                        depth_res,
                        D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
                        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                    );
                    unsafe {
                        barriers::barrier_textures(list7, &[depth_after]);
                    }
                    // The next pass's depth barrier starts from here.
                    rt.set_depth_layout(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ);
                }
            }
        }
    }
    Ok(())
}

/// Submit mixed compute + render graph commands in a single command list.
///
/// Eliminates CPU waits between compute and render segments by recording
/// everything into one `ID3D12GraphicsCommandList7` and performing a single
/// `ExecuteCommandLists` + `Signal(fence)` at the end.
pub(super) fn submit_graph_with_scope(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let device_handle = scope.device_handle;
    let _tz = tracy_zone!("dx12.submit_graph");
    let route_device = commands.iter().any(|c| match c {
        GraphCommand::Compute(gpu_cmd) => is_device_queue_command(gpu_cmd),
        GraphCommand::Render { .. } => true,
    });
    let (command_list, slot_idx, on_device_queue) = acquire_submit_slot(scope, route_device)?;

    let has_upload = commands.iter().any(|c| match c {
        GraphCommand::Compute(gpu_cmd) => is_upload_command(gpu_cmd),
        GraphCommand::Render { .. } => false,
    });
    if has_upload {
        reclaim_staging(scope);
    }

    let command_list7: ID3D12GraphicsCommandList7 = command_list
        .cast()
        .context("ID3D12GraphicsCommandList7 required")?;

    let uploads = if has_upload {
        stage_uploads(
            scope,
            commands.iter().filter_map(|c| match c {
                GraphCommand::Compute(gpu_cmd) => Some(gpu_cmd),
                GraphCommand::Render { .. } => None,
            }),
        )?
    } else {
        UploadPrepass::default()
    };

    let mut dx_gpu_profile = begin_gpu_profile(
        scope,
        &command_list,
        dx12_collect_dispatch_labels_graph(commands),
    );

    let mut row_guard = super::frame_table::RowReservation::new(scope.frame_table());
    let (belt_idx_final, pending_deletions, frame_table_row, _rt_geom_keep);
    {
        let _tz_cmds = tracy_zone!("dx12.submit_graph.record_commands");
        let mut cmd_ctx = CmdCtx::new(
            &command_list,
            &command_list7,
            on_device_queue,
            &uploads,
            &mut dx_gpu_profile,
        );

        record_graph_commands(
            scope,
            device_handle,
            ctx,
            &mut cmd_ctx,
            &mut row_guard,
            commands,
        )?;

        debug_assert_eq!(
            cmd_ctx.texture_upload_idx,
            uploads.texture_uploads.len(),
            "WriteTexture command count mismatch vs staging pre-pass"
        );
        belt_idx_final = cmd_ctx.belt_idx;
        pending_deletions = cmd_ctx.pending_deletions;
        frame_table_row = row_guard.take();
        _rt_geom_keep = cmd_ctx.rt_geom_descs;
    }

    let tail = compute_submit_tail_barrier(on_device_queue);
    unsafe { barriers::barrier_globals(&command_list7, &[tail]) };

    end_gpu_profile(&command_list, dx_gpu_profile.as_ref());

    let used_slots = collect_bindless_slots_from_graph_commands(
        commands,
        &scope.buffers().read_unpoisoned().entries,
    );
    let result = finish_submission(
        scope,
        &command_list,
        dx_gpu_profile.take(),
        on_device_queue.then_some("device owner handle missing for device-queue render submit"),
        SubmitFinish {
            ctx,
            device_handle,
            slot_idx,
            used_slots,
            frame_table_row,
            pending_deletions,
        },
        StagingFinish {
            texture_uploads: uploads.texture_uploads,
            belt_slices_len: uploads.belt_slices.len(),
            belt_idx: belt_idx_final,
        },
        sync,
    )?;

    Ok(result)
}

pub(super) fn submit_graph(
    state: &Dx12State,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    submit_graph_with_scope(&scope_from_state(state, ctx)?, ctx, commands, sync)
}

/// Check if the fence for the given token has signaled.
#[expect(
    dead_code,
    reason = "retained for deprecated fence-based paths; timeline uses fence internally"
)]
pub(super) fn is_fence_complete(
    state: &Dx12State,
    device_handle: DeviceHandle,
    token: TimelineValue,
) -> bool {
    let Some(logical_device) = state.devices.logical.get(&device_handle) else {
        return false;
    };
    (unsafe { logical_device.fence.GetCompletedValue() }) >= token
}

/// Block until the fence signals.
#[expect(dead_code, reason = "retained for deprecated fence-based paths")]
pub(super) fn wait_fence(
    state: &Dx12State,
    device_handle: DeviceHandle,
    token: TimelineValue,
) -> Result<()> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    super::utils::wait_for_fence(&logical_device.fence, token)?;

    let completed = unsafe { logical_device.fence.GetCompletedValue() };
    if completed == u64::MAX {
        let reason = unsafe { logical_device.device.GetDeviceRemovedReason() };
        anyhow::bail!("GPU device removed (TDR) after fence wait: {reason:?}");
    }
    Ok(())
}

/// Wait with timeout. Returns Ok(true) if signaled, Ok(false) if timeout elapsed.
#[expect(dead_code, reason = "retained for deprecated fence-based paths")]
pub(super) fn wait_fence_timeout(
    state: &Dx12State,
    device_handle: DeviceHandle,
    token: TimelineValue,
    timeout_ms: u32,
) -> Result<bool> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    super::utils::wait_for_fence_timeout(&logical_device.fence, token, timeout_ms)
}

#[cfg(test)]
mod barrier_lowering_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMMON;

    const fn usage(access: Access, stage: Stage) -> Usage {
        Usage { access, stage }
    }

    #[test]
    fn non_storage_buffer_never_emits_uav_or_copy_dest() {
        for stage in [Stage::Compute, Stage::Transfer, Stage::Render] {
            let access = usage_to_dx12_access_for_buffer(usage(Access::Write, stage), false);
            let forbidden =
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0;
            assert_eq!(access.0 & forbidden, 0);
        }
    }

    #[test]
    fn storage_buffer_direction_selects_access() {
        let compute = usage_to_dx12_access_for_buffer(usage(Access::Write, Stage::Compute), true);
        assert_ne!(compute.0 & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, 0);
        let write = usage_to_dx12_access_for_buffer(usage(Access::Write, Stage::Transfer), true);
        assert_eq!(write.0, D3D12_BARRIER_ACCESS_COPY_DEST.0);
        let read = usage_to_dx12_access_for_buffer(usage(Access::Read, Stage::Transfer), true);
        assert_eq!(read.0, D3D12_BARRIER_ACCESS_COPY_SOURCE.0);
    }

    #[test]
    fn compute_queue_render_sync_excludes_graphics_stages() {
        let sync = usage_to_dx12_sync(usage(Access::Read, Stage::Render), false);
        assert_eq!(sync.0, D3D12_BARRIER_SYNC_COMPUTE_SHADING.0);
    }

    #[test]
    fn render_read_texture_rests_in_srv_layout_with_pixel_sync() {
        // Regression: render-stage texture reads used to lower to the
        // render-target layout with render-target sync.
        let (sync, access, layout) =
            texture_barrier_state_for_usage(usage(Access::Read, Stage::Render), true, true);
        assert_eq!(layout, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        assert_eq!(access, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        assert_ne!(sync.0 & D3D12_BARRIER_SYNC_PIXEL_SHADING.0, 0);
        assert_eq!(sync.0 & D3D12_BARRIER_SYNC_RENDER_TARGET.0, 0);
    }

    #[test]
    fn texture_layout_follows_usage_kind() {
        let (_, _, layout) =
            texture_barrier_state_for_usage(Usage::COLOR_ATTACHMENT_WRITE, true, true);
        assert_eq!(layout, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
        let (_, access, layout) =
            texture_barrier_state_for_usage(Usage::COMPUTE_STORAGE_WRITE, true, true);
        assert_eq!(layout, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        assert_eq!(access, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        let (_, _, layout) = texture_barrier_state_for_usage(Usage::COPY_READ, true, true);
        assert_eq!(layout, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
        let (sync, access, layout) =
            texture_barrier_state_for_usage(Usage::PRESENT_READ, true, true);
        assert_eq!(layout, D3D12_BARRIER_LAYOUT_PRESENT);
        assert_eq!(sync, D3D12_BARRIER_SYNC_NONE);
        assert_eq!(access, D3D12_BARRIER_ACCESS_NO_ACCESS);
    }

    #[test]
    fn fetch_and_indirect_buffer_access_bits() {
        let vertex = usage_to_dx12_access_for_buffer(Usage::VERTEX_FETCH, true);
        assert_ne!(vertex.0 & D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0, 0);
        let index = usage_to_dx12_access_for_buffer(Usage::INDEX_FETCH, true);
        assert_ne!(index.0 & D3D12_BARRIER_ACCESS_INDEX_BUFFER.0, 0);
        let indirect = usage_to_dx12_access_for_buffer(Usage::INDIRECT_READ, true);
        assert_ne!(indirect.0 & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0, 0);
        let sync = usage_to_dx12_sync(Usage::INDEX_FETCH, true);
        assert_ne!(sync.0 & D3D12_BARRIER_SYNC_INDEX_INPUT.0, 0);
    }

    #[test]
    fn before_state_unions_declared_and_tracked() {
        let (sync, access) = union_before_state(
            (
                D3D12_BARRIER_SYNC_PIXEL_SHADING,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            ),
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            ),
            D3D12_BARRIER_LAYOUT_COMMON,
        );
        assert_ne!(sync.0 & D3D12_BARRIER_SYNC_PIXEL_SHADING.0, 0);
        assert_ne!(sync.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, 0);
        assert_ne!(access.0 & D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0, 0);
        assert_ne!(access.0 & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, 0);
        // Present contributes nothing but does not pollute the union.
        let (sync, access) = union_before_state(
            (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            ),
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        );
        assert_eq!(sync, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(access, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    }

    #[test]
    fn before_access_masked_to_tracked_layout() {
        // generate_mipmaps after write_texture: declared storage-write,
        // tracked COPY_DEST. UAV access with COPY_DEST layout is an invalid
        // enhanced barrier and fails command-list Close() on WARP.
        let (sync, access) = union_before_state(
            (
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            ),
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
            D3D12_BARRIER_LAYOUT_COPY_DEST,
        );
        assert_eq!(access, D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_ne!(sync.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
        assert_ne!(sync.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, 0);
    }

    #[test]
    fn dedupe_unions_same_resource_entries() {
        let barriers = [
            ResourceBarrier {
                resource: BarrierResource::Buffer(1),
                before: Usage::COMPUTE_STORAGE_WRITE,
                after: Usage::FRAGMENT_SAMPLED_READ,
            },
            ResourceBarrier {
                resource: BarrierResource::Buffer(1),
                before: Usage::COPY_WRITE,
                after: Usage::INDIRECT_READ,
            },
        ];
        let merged = dedupe_resource_barriers(&barriers);
        assert_eq!(merged.len(), 1);
        assert_eq!(
            merged[0].before,
            Usage::COMPUTE_STORAGE_WRITE.union(Usage::COPY_WRITE)
        );
        assert_eq!(
            merged[0].after,
            Usage::FRAGMENT_SAMPLED_READ.union(Usage::INDIRECT_READ)
        );
    }
}

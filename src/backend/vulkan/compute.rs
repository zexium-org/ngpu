//! Compute pipeline and dispatch logic.

use super::super::shared;
use super::pending_submit::SemaphoreSignal;
use super::staging;
use super::submit_session::{VulkanSubmitScope, VulkanSubmitView};
use super::types::{
    BufferState, ComputePipelineState, LogicalDevice, PushLayout, SharedBufferTable,
    SharedComputePipelineTable, SharedPipelineTable, SlotKey, TimelineWaitTarget,
};
use super::{BufferHandle, ComputePipelineHandle, DeviceHandle};
use crate::backend::vulkan::sys;
use recorder::{GpuCommandRecorder, RecordedCommands};
use upload_staging::{StagedUploads, reclaim_upload_staging};

mod recorder;
mod upload_staging;
use crate::backend::submission_worker::allocate_timeline_value;
use crate::backend::{BarrierResource, ResourceBarrier};
use crate::backend::{GpuCommand, GraphCommand, RenderCommand, SubmitSync};
use crate::barrier::{Access, Stage, Usage};
use crate::checked::{
    CheckedAt, CheckedSpan, f64_from_u64, read_u32_ne, sat_u32, sat_u64_from_f64,
};
use crate::gpu_profiler::{self, DispatchGpuNs};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::TimelineValue;
use crate::tracy_zone;
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const fn slot_key_from_category(cat: crate::types::ResourceCategory, index: u32) -> SlotKey {
    use crate::types::ResourceCategory;
    match cat {
        ResourceCategory::Scattered => SlotKey::StorageBuffer(index),
        ResourceCategory::Broadcast => SlotKey::UniformBuffer(index),
        ResourceCategory::Texture => SlotKey::SampledTexture(index),
        ResourceCategory::StorageImage => SlotKey::StorageImage(index),
        ResourceCategory::Sampler => SlotKey::Sampler(index),
        ResourceCategory::Accel => SlotKey::Accel(index),
    }
}

fn buffer_stride_for_bindless_index(
    buffers: &HashMap<BufferHandle, BufferState>,
    device_handle: DeviceHandle,
    index: u32,
    cat: crate::types::ResourceCategory,
) -> Option<u32> {
    for b in buffers.values() {
        if b.device_handle != device_handle {
            continue;
        }
        match cat {
            crate::types::ResourceCategory::Scattered
                if b.state.contains(super::types::BufferStateFlags::STORAGE)
                    && b.bindless_index == Some(index) =>
            {
                return b.element_stride;
            }
            crate::types::ResourceCategory::Broadcast
                if !b.state.contains(super::types::BufferStateFlags::STORAGE)
                    && b.bindless_index == Some(index) =>
            {
                return b.element_stride;
            }
            _ => {}
        }
    }
    None
}

fn collect_slots_from_raw_bind(
    indices: &[u32],
    categories: &[Option<crate::types::ResourceCategory>],
) -> Vec<SlotKey> {
    let mut slots = Vec::new();
    for (i, &idx) in indices.iter().enumerate() {
        if let Some(Some(cat)) = categories.get(i) {
            slots.push(slot_key_from_category(*cat, idx));
        }
    }
    slots
}

fn collect_slot_keys_from_gpu_commands(
    commands: &[GpuCommand],
    compute_pipelines: &SharedComputePipelineTable,
    rt_pipelines: &super::types::SharedRayTracingPipelineTable,
    _buffers: &SharedBufferTable,
) -> Vec<SlotKey> {
    let mut current_pipeline = None;
    let mut current_rt = None;
    let mut slots = Vec::new();
    let compute_read = compute_pipelines.read_unpoisoned();
    let rt_read = rt_pipelines.read_unpoisoned();
    for cmd in commands {
        match cmd {
            GpuCommand::SetPipeline(p) => {
                current_pipeline = Some(*p);
                current_rt = None;
            }
            GpuCommand::SetRayTracingPipeline(p) => {
                current_rt = Some(*p);
                current_pipeline = None;
            }
            GpuCommand::BindResourcesRaw { indices, .. } => {
                if let Some(h) = current_pipeline {
                    if let Some(p) = compute_read.entries.get(&h) {
                        slots.extend(collect_slots_from_raw_bind(
                            indices,
                            &p.push_constant_categories,
                        ));
                    }
                } else if let Some(h) = current_rt
                    && let Some(p) = rt_read.entries.get(&h)
                {
                    slots.extend(collect_slots_from_raw_bind(
                        indices,
                        &p.push_constant_categories,
                    ));
                }
            }
            _ => {}
        }
    }
    drop(rt_read);
    slots
}

fn collect_slot_keys_from_graph_commands(
    commands: &[GraphCommand],
    compute_pipelines: &SharedComputePipelineTable,
    rt_pipelines: &super::types::SharedRayTracingPipelineTable,
    pipelines: &SharedPipelineTable,
    buffers: &SharedBufferTable,
) -> Vec<SlotKey> {
    let mut slots = Vec::new();
    let mut current_compute_pipeline = None;
    let mut current_rt_pipeline = None;
    let mut current_render_pipeline = None;
    let compute_read = compute_pipelines.read_unpoisoned();
    let rt_read = rt_pipelines.read_unpoisoned();
    let pipelines_read = pipelines.read_unpoisoned();
    let buffers_read = buffers.read_unpoisoned();
    for gc in commands {
        match gc {
            GraphCommand::Compute(cmd) => match cmd {
                GpuCommand::SetPipeline(p) => {
                    current_compute_pipeline = Some(*p);
                    current_rt_pipeline = None;
                }
                GpuCommand::SetRayTracingPipeline(p) => {
                    current_rt_pipeline = Some(*p);
                    current_compute_pipeline = None;
                }
                GpuCommand::BindResourcesRaw { indices, .. } => {
                    if let Some(h) = current_compute_pipeline {
                        if let Some(p) = compute_read.entries.get(&h) {
                            slots.extend(collect_slots_from_raw_bind(
                                indices,
                                &p.push_constant_categories,
                            ));
                        }
                    } else if let Some(h) = current_rt_pipeline
                        && let Some(p) = rt_read.entries.get(&h)
                    {
                        slots.extend(collect_slots_from_raw_bind(
                            indices,
                            &p.push_constant_categories,
                        ));
                    }
                }
                _ => {}
            },
            GraphCommand::Render {
                commands: render_cmds,
                ..
            } => {
                for rc in render_cmds {
                    match rc {
                        RenderCommand::SetPipeline(p) | RenderCommand::SetMeshPipeline(p) => {
                            current_render_pipeline = Some(*p);
                        }
                        RenderCommand::BindResources {
                            buffers: buf_handles,
                        } => {
                            for h in buf_handles {
                                if let Some(idx) =
                                    buffers_read.entries.get(h).and_then(|b| b.bindless_index)
                                {
                                    slots.push(SlotKey::StorageBuffer(idx));
                                }
                            }
                        }
                        RenderCommand::BindResourcesRaw { indices, .. } => {
                            if let Some(h) = current_render_pipeline
                                && let Some(p) = pipelines_read.entries.get(&h)
                            {
                                slots.extend(collect_slots_from_raw_bind(
                                    indices,
                                    &p.push_constant_categories,
                                ));
                            }
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for h in handles {
                                slots.push(slot_key_from_category(h.category(), h.index()));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    drop(rt_read);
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

/// Pipeline stages of one barrier side, OR-ed bit by bit from the declared
/// [`Stage`] bits plus the stages the declared access kinds imply (an access
/// bit is only valid with a supporting stage in the mask).
///
/// When `on_graphics_queue` is false (dedicated async-compute family), graphics
/// stages must not appear — VUID-vkCmdPipelineBarrier2-*-09673/09674 — so they
/// are masked out and an otherwise-empty mask falls back to `COMPUTE_SHADER`
/// (the old `Stage::Render` behaviour on a compute queue).
fn usage_to_vk_stage(usage: Usage, on_graphics_queue: bool) -> sys::PipelineStageFlags2 {
    use sys::PipelineStageFlags2 as VkStage;
    let stage = usage.stage;
    let access = usage.access;
    let mut out = VkStage::empty();
    if stage.contains(Stage::COMPUTE) {
        out |= VkStage::COMPUTE_SHADER;
    }
    if stage.contains(Stage::TRANSFER) {
        out |= VkStage::TRANSFER;
    }
    if stage.contains(Stage::VERTEX) {
        out |= VkStage::VERTEX_SHADER;
    }
    if stage.contains(Stage::FRAGMENT) {
        out |= VkStage::FRAGMENT_SHADER;
    }
    if stage.contains(Stage::MESH) {
        // No dedicated mesh/task stage constant in `sys::flags`; ALL_GRAPHICS
        // includes the mesh and task stages.
        out |= VkStage::ALL_GRAPHICS;
    }
    if stage.contains(Stage::RAY_TRACING) {
        out |= VkStage::RAY_TRACING_SHADER_KHR;
    }
    if stage.contains(Stage::INDIRECT) {
        out |= VkStage::DRAW_INDIRECT;
    }
    if stage.contains(Stage::VERTEX_INPUT) {
        out |= VkStage::VERTEX_INPUT;
    }
    if stage.contains(Stage::COLOR_OUTPUT) {
        out |= VkStage::COLOR_ATTACHMENT_OUTPUT;
    }
    if stage.contains(Stage::DEPTH_STENCIL) {
        out |= VkStage::EARLY_FRAGMENT_TESTS | VkStage::LATE_FRAGMENT_TESTS;
    }
    if stage.contains(Stage::PRESENT) {
        // Present has no pipeline stage; COLOR_ATTACHMENT_OUTPUT is the
        // conventional stage to synchronize against before presenting.
        out |= VkStage::COLOR_ATTACHMENT_OUTPUT;
    }
    if stage.contains(Stage::ACCEL_BUILD) {
        out |= VkStage::ACCELERATION_STRUCTURE_BUILD_KHR;
    }
    // Stages implied by access kinds, so every access bit emitted by
    // `usage_to_vk_access` has a supporting stage.
    if access.contains(Access::INDIRECT) {
        out |= VkStage::DRAW_INDIRECT;
    }
    if access.intersects(Access::VERTEX_FETCH | Access::INDEX_FETCH) {
        out |= VkStage::VERTEX_INPUT;
    }
    if access.contains(Access::COPY) {
        out |= VkStage::TRANSFER;
    }
    if access.contains(Access::ATTACHMENT) {
        out |= VkStage::COLOR_ATTACHMENT_OUTPUT
            | VkStage::EARLY_FRAGMENT_TESTS
            | VkStage::LATE_FRAGMENT_TESTS;
    }
    if access.intersects(Access::SAMPLED | Access::STORAGE | Access::UNIFORM)
        && !stage.intersects(Stage::SHADER | Stage::PRESENT)
    {
        // Shader access declared without a shader stage (e.g. kind-only
        // usage): assume compute, the queue family every submission has.
        out |= VkStage::COMPUTE_SHADER;
    }
    if !on_graphics_queue {
        out = out
            & (VkStage::COMPUTE_SHADER
                | VkStage::TRANSFER
                | VkStage::DRAW_INDIRECT
                | VkStage::RAY_TRACING_SHADER_KHR
                | VkStage::ACCELERATION_STRUCTURE_BUILD_KHR);
        if out.is_empty() {
            out = VkStage::COMPUTE_SHADER;
        }
    }
    out
}

fn record_legacy_acquire_barrier(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
) {
    let dst_graphics = if on_graphics_queue {
        sys::PipelineStageFlags2::VERTEX_SHADER
            | sys::PipelineStageFlags2::FRAGMENT_SHADER
            | sys::PipelineStageFlags2::VERTEX_INPUT
    } else {
        sys::PipelineStageFlags2::empty()
    };
    let dst_access = if on_graphics_queue {
        sys::AccessFlags2::SHADER_READ
            | sys::AccessFlags2::TRANSFER_READ
            | sys::AccessFlags2::INDIRECT_COMMAND_READ
            | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ
            | sys::AccessFlags2::INDEX_READ
    } else {
        sys::AccessFlags2::SHADER_READ
            | sys::AccessFlags2::TRANSFER_READ
            | sys::AccessFlags2::INDIRECT_COMMAND_READ
    };
    let acquire = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
        srcAccessMask: (sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::TRANSFER_WRITE).bits(),
        dstStageMask: (sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::TRANSFER
            | sys::PipelineStageFlags2::DRAW_INDIRECT
            | dst_graphics)
            .bits(),
        dstAccessMask: dst_access.bits()
    });
    let dep = sys::vk_struct!(sys::VkDependencyInfo {
        memoryBarrierCount: sys::slice_len(std::slice::from_ref(&acquire)),
        pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&acquire))
    });
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            device.cmd_pipeline_barrier2(cmd, &dep),
            "cmd_pipeline_barrier2",
        );
    }
}

fn record_legacy_release_barrier(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
) {
    let dst_graphics = if on_graphics_queue {
        sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
            | sys::PipelineStageFlags2::VERTEX_SHADER
            | sys::PipelineStageFlags2::FRAGMENT_SHADER
            | sys::PipelineStageFlags2::VERTEX_INPUT
    } else {
        sys::PipelineStageFlags2::empty()
    };
    let dst_access = if on_graphics_queue {
        sys::AccessFlags2::SHADER_READ
            | sys::AccessFlags2::SHADER_WRITE
            | sys::AccessFlags2::TRANSFER_READ
            | sys::AccessFlags2::INDIRECT_COMMAND_READ
            | sys::AccessFlags2::COLOR_ATTACHMENT_READ
            | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ
            | sys::AccessFlags2::INDEX_READ
    } else {
        sys::AccessFlags2::SHADER_READ
            | sys::AccessFlags2::SHADER_WRITE
            | sys::AccessFlags2::TRANSFER_READ
            | sys::AccessFlags2::INDIRECT_COMMAND_READ
    };
    let release = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
        srcAccessMask: (sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::TRANSFER_WRITE).bits(),
        dstStageMask: (sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::TRANSFER
            | sys::PipelineStageFlags2::DRAW_INDIRECT
            | dst_graphics)
            .bits(),
        dstAccessMask: dst_access.bits()
    });
    let dep = sys::vk_struct!(sys::VkDependencyInfo {
        memoryBarrierCount: sys::slice_len(std::slice::from_ref(&release)),
        pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&release))
    });
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            device.cmd_pipeline_barrier2(cmd, &dep),
            "cmd_pipeline_barrier2",
        );
    }
}

/// Access mask of one barrier side, OR-ed bit by bit over the resolved usage.
///
/// Every bit is gated on a supporting stage in [`usage_to_vk_stage`]'s mask,
/// so graphics-only access (attachment, vertex/index fetch) drops out on a
/// compute queue instead of producing an invalid mask
/// (VUID-VkImageMemoryBarrier2-srcAccessMask-03911/03913). A side whose bits
/// all gate out (e.g. present reads) falls back to `MEMORY_READ` /
/// `MEMORY_WRITE`, which are valid in any stage.
fn usage_to_vk_access(
    usage: Usage,
    for_buffer: bool,
    on_graphics_queue: bool,
) -> sys::AccessFlags2 {
    use sys::AccessFlags2 as VkAccess;
    use sys::PipelineStageFlags2 as VkStage;
    let resolved = usage.resolved(!for_buffer);
    let access = resolved.access;
    let vk_stage = usage_to_vk_stage(resolved, on_graphics_queue);
    let writes = resolved.writes();
    let shader_stage = vk_stage.intersects(
        VkStage::COMPUTE_SHADER
            | VkStage::VERTEX_SHADER
            | VkStage::FRAGMENT_SHADER
            | VkStage::ALL_GRAPHICS
            | VkStage::RAY_TRACING_SHADER_KHR,
    );
    let mut out = VkAccess::empty();
    if access.contains(Access::SAMPLED) && shader_stage {
        out |= VkAccess::SHADER_READ | VkAccess::SHADER_SAMPLED_READ;
    }
    if access.contains(Access::STORAGE) && shader_stage {
        out |= VkAccess::SHADER_READ;
        if writes {
            out |= VkAccess::SHADER_WRITE;
        }
    }
    if access.contains(Access::UNIFORM) && shader_stage {
        out |= VkAccess::UNIFORM_READ;
    }
    if access.contains(Access::COPY) && vk_stage.contains(VkStage::TRANSFER) {
        // A copy destination is written, not read, even though the legacy
        // `Access::Write` direction includes READ.
        out |= if writes {
            VkAccess::TRANSFER_WRITE
        } else {
            VkAccess::TRANSFER_READ
        };
    }
    if access.contains(Access::ATTACHMENT) && !for_buffer {
        // Color unless depth-only was declared, depth unless color-only was
        // declared; neither or both declared means both.
        let color = !resolved.stage.contains(Stage::DEPTH_STENCIL)
            || resolved.stage.contains(Stage::COLOR_OUTPUT);
        let depth = !resolved.stage.contains(Stage::COLOR_OUTPUT)
            || resolved.stage.contains(Stage::DEPTH_STENCIL);
        if color && vk_stage.contains(VkStage::COLOR_ATTACHMENT_OUTPUT) {
            if access.contains(Access::READ) {
                out |= VkAccess::COLOR_ATTACHMENT_READ;
            }
            if writes {
                out |= VkAccess::COLOR_ATTACHMENT_WRITE;
            }
        }
        if depth
            && vk_stage.intersects(VkStage::EARLY_FRAGMENT_TESTS | VkStage::LATE_FRAGMENT_TESTS)
        {
            if access.contains(Access::READ) {
                out |= VkAccess::DEPTH_STENCIL_ATTACHMENT_READ;
            }
            if writes {
                out |= VkAccess::DEPTH_STENCIL_ATTACHMENT_WRITE;
            }
        }
    }
    if access.contains(Access::INDIRECT) && vk_stage.contains(VkStage::DRAW_INDIRECT) {
        out |= VkAccess::INDIRECT_COMMAND_READ;
    }
    if access.contains(Access::VERTEX_FETCH) && vk_stage.contains(VkStage::VERTEX_INPUT) {
        out |= VkAccess::VERTEX_ATTRIBUTE_READ;
    }
    if access.contains(Access::INDEX_FETCH) && vk_stage.contains(VkStage::VERTEX_INPUT) {
        out |= VkAccess::INDEX_READ;
    }
    if resolved.stage.contains(Stage::ACCEL_BUILD)
        && vk_stage.contains(VkStage::ACCELERATION_STRUCTURE_BUILD_KHR)
    {
        out |= if writes {
            VkAccess::ACCELERATION_STRUCTURE_WRITE_KHR
        } else {
            VkAccess::ACCELERATION_STRUCTURE_READ_KHR
        };
    }
    // No AS-read bit for the RAY_TRACING stage alone: the legacy Compute
    // composite includes RAY_TRACING, and acceleration-structure access on a
    // plain buffer is a validation error. Declared ACCEL_BUILD usage above
    // covers acceleration-structure buffers.
    if access.contains(Access::READ) && shader_stage {
        // Legacy render/compute reads may reach the resource through a shader
        // even when the resolved kind is fetch/indirect; the old lowering
        // always included SHADER_READ for shader-stage reads (its absence for
        // render-stage texture reads was a bug).
        out |= VkAccess::SHADER_READ;
    }
    if out.is_empty() {
        out = VkAccess::MEMORY_READ;
        if writes {
            out |= VkAccess::MEMORY_WRITE;
        }
    }
    out
}

/// Image layout a texture rests in for the `after` side of a barrier.
///
/// A single declared kind gets its optimal layout; mixed kinds (e.g. the
/// legacy compute read resolving to `SAMPLED | STORAGE`) rest in `GENERAL`,
/// the only layout supporting all of them. `settled_read_layout` is the
/// texture's sampled-read layout: `SHADER_READ_ONLY_OPTIMAL` for sampled-only
/// images, `GENERAL` for storage / dual-access images whose sampled
/// descriptor is registered as `GENERAL` (see
/// `TextureState::settled_shader_read_layout`).
fn usage_to_vk_layout(usage: Usage, settled_read_layout: sys::VkImageLayout) -> sys::VkImageLayout {
    let resolved = usage.resolved(true);
    if resolved.stage.contains(Stage::PRESENT) {
        return sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
    let kind = resolved.kind();
    let layout_kinds = [
        Access::SAMPLED,
        Access::STORAGE,
        Access::ATTACHMENT,
        Access::COPY,
    ]
    .into_iter()
    .filter(|bit| kind.contains(*bit))
    .count();
    if layout_kinds != 1 {
        return sys::VkImageLayout::IMAGE_LAYOUT_GENERAL;
    }
    if kind.contains(Access::STORAGE) {
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
    } else if kind.contains(Access::SAMPLED) {
        settled_read_layout
    } else if kind.contains(Access::ATTACHMENT) {
        if resolved.stage.contains(Stage::DEPTH_STENCIL)
            && !resolved.stage.contains(Stage::COLOR_OUTPUT)
        {
            sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        }
    } else if resolved.writes() {
        sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
    } else {
        sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
    }
}

/// Global barrier making prior transfer writes visible to the broad set of
/// subsequent uses (compute / vertex / fragment shader, indirect arguments,
/// vertex / index fetch, and — for textures — attachment access).
///
/// This is the post-barrier for internal copies and clears, whose destination
/// may next be consumed by any of those paths; it matches the texture-copy
/// post-barrier scope without using `ALL_COMMANDS`, which is invalid on an
/// async-compute queue.
pub(super) fn record_transfer_write_visible_barrier(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
    include_attachment: bool,
) {
    use sys::AccessFlags2 as VkAccess;
    use sys::PipelineStageFlags2 as VkStage;
    let mut dst_stage = VkStage::COMPUTE_SHADER | VkStage::DRAW_INDIRECT;
    let mut dst_access =
        VkAccess::SHADER_READ | VkAccess::SHADER_WRITE | VkAccess::INDIRECT_COMMAND_READ;
    if on_graphics_queue {
        dst_stage |= VkStage::VERTEX_SHADER | VkStage::FRAGMENT_SHADER | VkStage::VERTEX_INPUT;
        dst_access |= VkAccess::VERTEX_ATTRIBUTE_READ | VkAccess::INDEX_READ;
        if include_attachment {
            dst_stage |= VkStage::COLOR_ATTACHMENT_OUTPUT
                | VkStage::EARLY_FRAGMENT_TESTS
                | VkStage::LATE_FRAGMENT_TESTS;
            dst_access |= VkAccess::COLOR_ATTACHMENT_READ
                | VkAccess::COLOR_ATTACHMENT_WRITE
                | VkAccess::DEPTH_STENCIL_ATTACHMENT_READ
                | VkAccess::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
    }
    let barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: VkStage::TRANSFER.bits(),
        srcAccessMask: VkAccess::TRANSFER_WRITE.bits(),
        dstStageMask: dst_stage.bits(),
        dstAccessMask: dst_access.bits()
    });
    let dep = sys::vk_struct!(sys::VkDependencyInfo {
        memoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
        pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
    });
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            device.cmd_pipeline_barrier2(cmd, &dep),
            "cmd_pipeline_barrier2",
        );
    }
}

/// Record explicit barriers as one `vkCmdPipelineBarrier2`.
///
/// Same-resource entries are deduped first (union of both sides), so each
/// resource appears at most once in the single batched call. Texture barriers
/// transition from the tracked layout to the layout the `after` usage rests
/// in ([`usage_to_vk_layout`]) and update the tracked layout to match.
fn record_resource_barriers(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    view: &VulkanSubmitView<'_>,
    barriers: &[ResourceBarrier],
    on_graphics_queue: bool,
) {
    let merged = dedupe_resource_barriers(barriers);
    if merged.is_empty() {
        return;
    }
    let buffers = view.buffers.read_unpoisoned();
    let textures = view.textures.read_unpoisoned();
    let mut buffer_barriers = Vec::new();
    let mut image_barriers = Vec::new();
    for barrier in &merged {
        // Resolve first so the stage mask includes stages implied by the
        // filled-in access kinds, matching `usage_to_vk_access`.
        let is_texture = barrier.resource.is_texture();
        let src_stage = usage_to_vk_stage(barrier.before.resolved(is_texture), on_graphics_queue);
        let dst_stage = usage_to_vk_stage(barrier.after.resolved(is_texture), on_graphics_queue);
        match barrier.resource {
            BarrierResource::Buffer(handle) => {
                buffer_barriers.extend(buffers.entries.get(&handle).map(|state| {
                    sys::vk_struct!(sys::VkBufferMemoryBarrier2 {
                        srcStageMask: src_stage.bits(),
                        srcAccessMask: (usage_to_vk_access(
                            barrier.before,
                            true,
                            on_graphics_queue,
                        ))
                        .bits(),
                        dstStageMask: dst_stage.bits(),
                        dstAccessMask: (usage_to_vk_access(barrier.after, true, on_graphics_queue))
                            .bits(),
                        buffer: state.buffer.raw(),
                        offset: 0,
                        size: sys::VK_WHOLE_SIZE
                    })
                }));
            }
            BarrierResource::Texture(handle) => {
                image_barriers.extend(textures.entries.get(&handle).map(|state| {
                    let old_layout = state.image_layout();
                    let new_layout =
                        usage_to_vk_layout(barrier.after, state.settled_shader_read_layout());
                    state.set_image_layout(new_layout);
                    sys::vk_struct!(sys::VkImageMemoryBarrier2 {
                        srcStageMask: src_stage.bits(),
                        srcAccessMask: (usage_to_vk_access(
                            barrier.before,
                            false,
                            on_graphics_queue,
                        ))
                        .bits(),
                        dstStageMask: dst_stage.bits(),
                        dstAccessMask: (usage_to_vk_access(
                            barrier.after,
                            false,
                            on_graphics_queue,
                        ))
                        .bits(),
                        oldLayout: old_layout,
                        newLayout: new_layout,
                        srcQueueFamilyIndex: sys::VK_QUEUE_FAMILY_IGNORED,
                        dstQueueFamilyIndex: sys::VK_QUEUE_FAMILY_IGNORED,
                        image: state.image.raw(),
                        subresourceRange: super::types::TextureState::full_range()
                    })
                }));
            }
            // Depth attachments are not exposed as sampled textures, so no
            // public-API stream can carry this barrier yet; the render pass
            // itself transitions the depth image. See
            // `BarrierResource::DepthAttachment`.
            BarrierResource::DepthAttachment(_) => {}
        }
    }
    drop(buffers);
    drop(textures);
    let dependency = sys::vk_struct!(sys::VkDependencyInfo {
        bufferMemoryBarrierCount: sys::slice_len(&buffer_barriers),
        pBufferMemoryBarriers: sys::slice_ptr(&buffer_barriers),
        imageMemoryBarrierCount: sys::slice_len(&image_barriers),
        pImageMemoryBarriers: sys::slice_ptr(&image_barriers)
    });
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            device.cmd_pipeline_barrier2(cmd, &dependency),
            "cmd_pipeline_barrier2",
        );
    };
}

/// Acquire a command buffer: recycle from the free-list or allocate a fresh one.
fn acquire_cmd_buffer(
    ld: &LogicalDevice,
    sc: &mut super::types::SubmissionContext,
) -> Result<sys::CommandBuffer> {
    if let Some(cb) = sc.free_cmd_buffers.pop() {
        return Ok(cb);
    }
    let alloc_info = sys::vk_struct!(sys::VkCommandBufferAllocateInfo {
        commandPool: sc.command_pool.raw(),
        level: sys::VkCommandBufferLevel::COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1
    });
    let cbs = unsafe { ld.device.allocate_command_buffers(&alloc_info) }
        .context("Failed to allocate command buffer")?;
    Ok(*cbs.at(0)?)
}

fn context_queue_target(
    scope: &VulkanSubmitScope<'_>,
) -> (sys::Queue, std::sync::Arc<std::sync::Mutex<()>>) {
    let sc = scope.sc.lock_unpoisoned();
    (sc.queue, std::sync::Arc::clone(&sc.queue_lock))
}

fn device_graphics_queue_target(
    ld: &LogicalDevice,
) -> (sys::Queue, std::sync::Arc<std::sync::Mutex<()>>) {
    (ld.queue, std::sync::Arc::clone(&ld.queue_lock))
}

fn record_last_submitted(scope: &VulkanSubmitScope<'_>, route_device: bool, signal_value: u64) {
    scope.sc.lock_unpoisoned().last_submitted_seq = signal_value;
    if route_device
        && let Some(owner) = scope.device_owner
        && let Some(owner_arc) = scope.view.contexts.read_unpoisoned().get(&owner)
    {
        owner_arc.lock_unpoisoned().last_submitted_seq = signal_value;
    }
}

fn build_submit_signals(
    scope: &VulkanSubmitScope<'_>,
    route_device: bool,
    signal_value: u64,
) -> Result<Vec<SemaphoreSignal>> {
    let submit_sem = scope.sc.lock_unpoisoned().timeline_semaphore;
    let mut signals = vec![SemaphoreSignal {
        semaphore: submit_sem,
        value: signal_value,
    }];
    if route_device {
        let owner = scope
            .device_owner
            .context("device owner missing for device-queue render submit")?;
        let owner_sem = scope
            .view
            .contexts
            .read_unpoisoned()
            .get(&owner)
            .context("invalid device owner context")?
            .lock_unpoisoned()
            .timeline_semaphore;
        signals.push(SemaphoreSignal {
            semaphore: owner_sem,
            value: signal_value,
        });
    }
    Ok(signals)
}

fn register_submit_timeline(
    ld: &LogicalDevice,
    value: u64,
    route_device: bool,
    ctx: super::ContextHandle,
) {
    let target = if route_device {
        TimelineWaitTarget::DeviceOwner
    } else {
        TimelineWaitTarget::Context(ctx)
    };
    super::context::register_timeline_wait_target(ld, value, target);
}

#[derive(Debug)]
pub(super) struct VulkanGpuProfilePool {
    pool: sys::QueryPool,
    query_count: u32,
    dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
    period_ns: f32,
    valid_bits: u32,
}

fn push_profile_slots(
    labels: &mut Vec<Option<std::sync::Arc<str>>>,
    label: Option<&std::sync::Arc<str>>,
    n: u32,
) {
    for _ in 0..n {
        labels.push(label.cloned());
    }
}

fn collect_dispatch_labels_compute(
    commands: &[GpuCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for c in commands {
        match c {
            GpuCommand::Dispatch { label, .. } | GpuCommand::DispatchIndirect { label, .. } => {
                push_profile_slots(&mut labels, label.as_ref(), 1);
            }
            GpuCommand::DispatchBatch { label, count, .. } => {
                push_profile_slots(&mut labels, label.as_ref(), *count);
            }
            _ => {}
        }
    }
    let n = labels.len();
    (n, labels)
}

fn collect_dispatch_labels_graph(
    commands: &[GraphCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for gc in commands {
        if let GraphCommand::Compute(cmd) = gc {
            match cmd {
                GpuCommand::Dispatch { label, .. } | GpuCommand::DispatchIndirect { label, .. } => {
                    push_profile_slots(&mut labels, label.as_ref(), 1);
                }
                GpuCommand::DispatchBatch { label, count, .. } => {
                    push_profile_slots(&mut labels, label.as_ref(), *count);
                }
                _ => {}
            }
        }
    }
    let n = labels.len();
    (n, labels)
}

unsafe fn create_vulkan_gpu_profile_pool(
    ld: &LogicalDevice,
    defer_present: bool,
    dispatch_count: usize,
    dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
) -> Result<Option<VulkanGpuProfilePool>> {
    unsafe {
        if defer_present
            || !gpu_profiler::gpu_profile_enabled()
            || !ld.vk_timestamp_compute_and_graphics
        {
            return Ok(None);
        }
        debug_assert_eq!(dispatch_labels.len(), dispatch_count);
        let query_count = 2u32.saturating_add((sat_u32(dispatch_count)).saturating_mul(2));
        let pool = ld
            .device
            .create_query_pool(&sys::vk_struct!(sys::VkQueryPoolCreateInfo {
                queryType: sys::VkQueryType::QUERY_TYPE_TIMESTAMP,
                queryCount: query_count
            }))?;
        Ok(Some(VulkanGpuProfilePool {
            pool,
            query_count,
            dispatch_labels,
            period_ns: ld.vk_timestamp_period_ns,
            valid_bits: 64,
        }))
    }
}

fn vulkan_decode_duration_ns(start: u64, end: u64, valid_bits: u32, period_ns: f32) -> u64 {
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let a = start & mask;
    let b = end & mask;
    let delta = b.wrapping_sub(a);
    sat_u64_from_f64(f64_from_u64(delta) * f64::from(period_ns))
}

pub(super) unsafe fn vulkan_readback_gpu_profile(
    device: &sys::Device,
    signal_value: TimelineValue,
    profile: &VulkanGpuProfilePool,
) -> Result<()> {
    unsafe {
        let mut raw = vec![0u64; profile.query_count as usize];
        if let Err(e) = device.get_query_pool_results(
            profile.pool,
            0,
            &mut raw,
            sys::QueryResult::WAIT | sys::QueryResult::TYPE_64,
        ) {
            device.destroy_query_pool(profile.pool);
            return Err(anyhow::anyhow!("get_query_pool_results: {e:?}"));
        }

        let cb_ns = vulkan_decode_duration_ns(
            *raw.at(0)?,
            *raw.at(1)?,
            profile.valid_bits,
            profile.period_ns,
        );
        gpu_profiler::log_cb_timing("vulkan", signal_value, f64_from_u64(cb_ns) / 1_000_000.0);

        let n = profile.dispatch_labels.len();
        if n > 0 {
            let mut dispatches = Vec::with_capacity(n);
            for i in 0..n {
                let si = 2 + 2 * i;
                let ns = vulkan_decode_duration_ns(
                    *raw.at(si)?,
                    *raw.at(si + 1)?,
                    profile.valid_bits,
                    profile.period_ns,
                );
                let label = profile
                    .dispatch_labels
                    .at(i)?
                    .clone()
                    .unwrap_or_else(|| std::sync::Arc::from("dispatch"));
                dispatches.push(DispatchGpuNs { label, gpu_ns: ns });
            }
            gpu_profiler::log_dispatch_timings("vulkan", signal_value, &dispatches);
        }

        device.destroy_query_pool(profile.pool);
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
fn enqueue_vulkan_compute_with_housekeeping(
    scope: &super::submit_session::VulkanSubmitScope<'_>,
    device_handle: super::DeviceHandle,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    timeline_sem: sys::Semaphore,
    signal_value: crate::timeline::TimelineValue,
    signals: Vec<SemaphoreSignal>,
    cmd: Option<sys::CommandBuffer>,
    sync: Option<&crate::backend::SubmitSync>,
    staging_belt_finish: bool,
    texture_staging_entries: Vec<super::staging::TextureStagingEntry>,
    gpu_profile: Option<super::pending_submit::VulkanGpuProfileWork>,
) -> Result<()> {
    let view = &scope.view;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let completed = scope.completed_timeline_value();
    super::pending_submit::vulkan_drain_context_deletion_up_to(
        ld,
        view.contexts,
        device_handle,
        &scope.sc,
        completed,
    );
    {
        let mut sc_guard = scope.sc.lock_unpoisoned();
        super::pending_submit::vulkan_drain_pending_gpu_profiles_up_to(
            ld,
            &mut sc_guard,
            completed,
        );
    }
    super::pending_submit::enqueue_vulkan_submit(
        ld,
        view.contexts,
        view.buffers,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        cmd,
        sync,
    )?;
    if let Some(prof) = gpu_profile {
        scope
            .sc
            .lock_unpoisoned()
            .pending_gpu_profiles
            .push((signal_value, prof));
    }
    super::pending_submit::vulkan_finish_staging_after_enqueue(
        &scope.sc,
        signal_value,
        staging_belt_finish,
        texture_staging_entries,
    );
    Ok(())
}

/// Reap fences that have already signaled from the compute fence pool.
///
/// Without this, every `submit_graph` that doesn't have a paired `wait_fence`
/// (a common pattern: only the *last* timeline value in a recording is
/// waited on; the intermediate ones are silently dropped) leaks a `VkFence` +
/// `VkCommandBuffer` into the pool. Over a few thousand frames the pool grows
/// large enough that the driver's command-pool / fence-pool internal arenas
/// fall over, the device is lost (`ERROR_DEVICE_LOST` on the next
/// `queue_submit`), and the unbounded `HashMap` teardown corrupts the heap on
/// shutdown.
fn reap_signaled_fences(view: &VulkanSubmitView<'_>) {
    let signaled: Vec<u64> = {
        let pool = view.compute_fence_pool.lock_unpoisoned();
        pool.iter()
            .filter_map(|(token, (device_handle, fence, _))| {
                let logical_device = view.devices.get(device_handle)?;
                let signaled =
                    unsafe { logical_device.device.get_fence_status(*fence) }.unwrap_or(false);
                if signaled { Some(*token) } else { None }
            })
            .collect()
    };

    let mut pool = view.compute_fence_pool.lock_unpoisoned();
    for token in signaled {
        if let Some((device_handle, fence, cmd_buf)) = pool.remove(&token)
            && let Some(logical_device) = view.devices.get(&device_handle)
        {
            if let Some(cb) = cmd_buf {
                logical_device.free_device_cmd_buffers_now(&[cb]);
            }
            unsafe {
                logical_device.device.destroy_fence(fence);
            }
        }
    }
}

/// Create a compute pipeline.
pub(super) fn create(
    devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    compute_pipelines: &SharedComputePipelineTable,
    device_handle: DeviceHandle,
    cs_module: sys::ShaderModule,
    shader_debug_name: String,
) -> Result<ComputePipelineHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let pipeline_layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;
    let owns_layout = false;

    let cs_stage = sys::vk_struct!(sys::VkPipelineShaderStageCreateInfo {
        stage: sys::ShaderStage::COMPUTE.bits(),
        module: cs_module.raw(),
        pName: (c"main").as_ptr()
    });

    let mut robustness = sys::vk_struct!(sys::VkPipelineRobustnessCreateInfo {
        storageBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        uniformBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        images: sys::VkPipelineRobustnessImageBehavior::PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2
    });

    let pipeline_info = sys::chain!(sys::vk_struct!(sys::VkComputePipelineCreateInfo {
        stage: cs_stage,
        layout: pipeline_layout.raw()
    }));
    let pipeline_info = if logical_device
        .enabled_extensions
        .contains(super::types::EnabledDeviceExtensions::PIPELINE_ROBUSTNESS)
    {
        pipeline_info.push(&mut robustness)
    } else {
        pipeline_info
    };

    let _st =
        crate::shader_timing::scope("vk.create_compute_pipelines", shader_debug_name.as_str());
    let pipelines = unsafe {
        logical_device
            .device
            .create_compute_pipelines(logical_device.pipeline_cache, &[*pipeline_info])
    }
    .map_err(|(_, e)| anyhow::anyhow!("Failed to create compute pipeline: {e:?}"))?;

    let handle = compute_pipelines.write_unpoisoned().alloc_handle();

    compute_pipelines.write_unpoisoned().entries.insert(
        handle,
        ComputePipelineState {
            device_handle,
            pipeline: *pipelines.at(0)?,
            layout: pipeline_layout,
            owns_layout,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name,
        },
    );

    tracing::debug!("Created compute pipeline (handle={})", handle);
    Ok(handle)
}

/// Destroy a compute pipeline.
pub(super) fn destroy(
    devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    compute_pipelines: &SharedComputePipelineTable,
    pipeline_handle: ComputePipelineHandle,
) {
    if let Some(pipeline) = compute_pipelines
        .write_unpoisoned()
        .entries
        .remove(&pipeline_handle)
        && let Some(logical_device) = devices.get(&pipeline.device_handle)
    {
        unsafe {
            let _ = logical_device.synchronized_device_wait_idle();
            logical_device.device.destroy_pipeline(pipeline.pipeline);
            if pipeline.owns_layout {
                logical_device
                    .device
                    .destroy_pipeline_layout(pipeline.layout);
            }
        }
    }
}

/// Submit compute commands without blocking. Returns a fence token for polling/waiting.
/// Submit a batch of GPU commands as a single compute submission.
pub(super) fn submit_with_scope(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    scope.assert_ctx(ctx);
    let view = &scope.view;
    let mut commands = commands.to_vec();
    crate::frame_table::lower_gpu_commands(&mut commands);
    let _tz = tracy_zone!("vk.submit");
    if commands.is_empty() {
        return submit_empty_compute(scope, ctx, sync);
    }
    let has_write_buffer = commands
        .iter()
        .any(|c| matches!(c, GpuCommand::WriteBuffer { .. }));
    let has_write_texture = commands.iter().any(|c| {
        matches!(
            c,
            GpuCommand::WriteTexture { .. }
                | GpuCommand::WriteTextureRegion { .. }
                | GpuCommand::CopyBufferToTexture { .. }
        )
    });
    if has_write_buffer || has_write_texture {
        let _rz = tracy_zone!("vk.submit.belt_reclaim");
        reclaim_upload_staging(scope, has_write_buffer, has_write_texture)?;
    }
    let mut uploads = StagedUploads::default();
    for command in &commands {
        uploads.stage_write_buffer(scope, command)?;
    }
    for command in &commands {
        uploads.stage_texture_upload(scope, command)?;
    }

    let (dispatch_count, dispatch_labels) = collect_dispatch_labels_compute(&commands);
    let vk_gpu_profile = unsafe {
        let ld = view
            .devices
            .get(&scope.device_handle)
            .context("Invalid device handle")?;
        create_vulkan_gpu_profile_pool(ld, false, dispatch_count, dispatch_labels)?
    };
    let cmd = begin_command_buffer(scope, false)?;

    let mut recorder =
        GpuCommandRecorder::for_compute(scope, cmd, vk_gpu_profile.as_ref(), &uploads)?;
    recorder.begin(sync);
    for command in &commands {
        recorder.record_gpu_command(command)?;
    }
    let finished = recorder.finish()?;
    enqueue_compute_submission(
        scope,
        ctx,
        sync,
        &commands,
        finished,
        uploads,
        vk_gpu_profile,
    )
}

fn submit_empty_compute(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::ContextHandle,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let signal_value = allocate_timeline_value(&ld.timeline_next);
    register_submit_timeline(ld, signal_value, false, ctx);
    let (queue, queue_lock) = context_queue_target(scope);
    let signals = build_submit_signals(scope, false, signal_value)?;
    let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;
    record_last_submitted(scope, false, signal_value);
    enqueue_vulkan_compute_with_housekeeping(
        scope,
        device_handle,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        None,
        sync,
        false,
        Vec::new(),
        None,
    )?;
    Ok(signal_value)
}

/// Allocates and begins a one-time-submit command buffer on the context queue pool, or on the
/// device graphics queue pool when `on_graphics_queue` is set.
fn begin_command_buffer(
    scope: &VulkanSubmitScope<'_>,
    on_graphics_queue: bool,
) -> Result<sys::CommandBuffer> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });
    if on_graphics_queue {
        let cb = ld.acquire_device_cmd_buffer()?;
        if let Err(e) = unsafe { ld.device.begin_command_buffer(cb, &begin_info) } {
            ld.recycle_device_cmd_buffer(cb);
            return Err(anyhow::anyhow!(
                "Failed to begin device command buffer: {e:?}"
            ));
        }
        Ok(cb)
    } else {
        let mut sc = scope.sc.lock_unpoisoned();
        let cb = acquire_cmd_buffer(ld, &mut sc)?;
        if let Err(e) = unsafe { ld.device.begin_command_buffer(cb, &begin_info) } {
            sc.free_cmd_buffers.push(cb);
            drop(sc);
            return Err(anyhow::anyhow!("Failed to begin command buffer: {e:?}"));
        }
        Ok(cb)
    }
}

/// Stages every upload of a graph submission, buffer and texture per command in order.
fn stage_graph_uploads(
    scope: &VulkanSubmitScope<'_>,
    commands: &[GraphCommand],
) -> Result<StagedUploads> {
    let compute_commands = || {
        commands.iter().filter_map(|c| match c {
            GraphCommand::Compute(gpu) => Some(gpu),
            GraphCommand::Render { .. } => None,
        })
    };
    let has_write_texture = compute_commands().any(|c| {
        matches!(
            c,
            GpuCommand::WriteTexture { .. }
                | GpuCommand::WriteTextureRegion { .. }
                | GpuCommand::CopyBufferToTexture { .. }
        )
    });
    let has_upload = has_write_texture
        || compute_commands().any(|c| matches!(c, GpuCommand::WriteBuffer { .. }));
    let mut uploads = StagedUploads::default();
    if has_upload {
        let _rz = tracy_zone!("vk.submit_graph.belt_reclaim");
        reclaim_upload_staging(scope, true, has_write_texture)?;
        for command in compute_commands() {
            uploads.stage_write_buffer(scope, command)?;
            uploads.stage_texture_upload(scope, command)?;
        }
    }
    Ok(uploads)
}

fn enqueue_compute_submission(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::ContextHandle,
    sync: Option<&SubmitSync>,
    commands: &[GpuCommand],
    recorded: RecordedCommands<'_>,
    uploads: StagedUploads,
    vk_gpu_profile: Option<VulkanGpuProfilePool>,
) -> Result<TimelineValue> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let RecordedCommands {
        cmd,
        belt_idx,
        row_guard,
        accel_uploads,
        ..
    } = recorded;
    let StagedUploads {
        belt_slices,
        texture_scratch: texture_upload_scratch,
    } = uploads;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let signal_value = allocate_timeline_value(&ld.timeline_next);
    register_submit_timeline(ld, signal_value, false, ctx);

    let used_slots = collect_slot_keys_from_gpu_commands(
        commands,
        view.compute_pipelines,
        view.rt_pipelines,
        view.buffers,
    );
    ld.descriptors
        .lock_unpoisoned()
        .record_slot_usage(ctx, signal_value, used_slots);

    let (queue, queue_lock) = context_queue_target(scope);
    let signals = build_submit_signals(scope, false, signal_value)?;
    let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;

    row_guard.commit(signal_value);
    record_last_submitted(scope, false, signal_value);
    super::accel::queue_uploads(scope, signal_value, accel_uploads);
    {
        let mut sc = scope.sc.lock_unpoisoned();
        sc.timeline_cmd_buffers
            .entry(signal_value)
            .or_default()
            .push(cmd);
    }

    debug_assert_eq!(
        belt_idx,
        belt_slices.len(),
        "WriteBuffer DEVICE_LOCAL count must match belt pre-pass"
    );

    let texture_entries: Vec<staging::TextureStagingEntry> = texture_upload_scratch
        .into_iter()
        .map(|s| s.entry)
        .collect();
    let gpu_profile_work =
        vk_gpu_profile.map(|prof| super::pending_submit::VulkanGpuProfileWork { ctx, cmd, prof });

    enqueue_vulkan_compute_with_housekeeping(
        scope,
        device_handle,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        Some(cmd),
        sync,
        true,
        texture_entries,
        gpu_profile_work,
    )?;

    Ok(signal_value)
}

fn enqueue_graph_submission(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::ContextHandle,
    sync: Option<&SubmitSync>,
    commands: &[GraphCommand],
    recorded: RecordedCommands<'_>,
    uploads: StagedUploads,
    vk_gpu_profile: Option<VulkanGpuProfilePool>,
) -> Result<TimelineValue> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let RecordedCommands {
        cmd,
        on_graphics_queue: route_device,
        row_guard,
        accel_uploads,
        ..
    } = recorded;
    let texture_upload_scratch = uploads.texture_scratch;
    let used_slots = collect_slot_keys_from_graph_commands(
        commands,
        view.compute_pipelines,
        view.rt_pipelines,
        view.pipelines,
        view.buffers,
    );

    let submit_device = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let (queue, queue_lock) = if route_device {
        device_graphics_queue_target(submit_device)
    } else {
        context_queue_target(scope)
    };

    let signal_value = {
        let _queue_guard = queue_lock.lock_unpoisoned();
        if route_device {
            super::context::reserve_device_owner_timeline_locked(submit_device)
        } else {
            let value = submit_device.timeline_next.fetch_add(1, Ordering::Relaxed);
            register_submit_timeline(submit_device, value, false, ctx);
            value
        }
    };
    submit_device
        .descriptors
        .lock_unpoisoned()
        .record_slot_usage(ctx, signal_value, used_slots.iter().copied());
    let signals = build_submit_signals(scope, route_device, signal_value)?;
    let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;

    row_guard.commit(signal_value);
    record_last_submitted(scope, route_device, signal_value);
    super::accel::queue_uploads(scope, signal_value, accel_uploads);
    {
        let mut sc = scope.sc.lock_unpoisoned();
        if route_device {
            sc.graphics_timeline_cmd_buffers
                .entry(signal_value)
                .or_default()
                .push(cmd);
        } else {
            sc.timeline_cmd_buffers
                .entry(signal_value)
                .or_default()
                .push(cmd);
        }
    }

    let texture_entries: Vec<staging::TextureStagingEntry> = texture_upload_scratch
        .into_iter()
        .map(|s| s.entry)
        .collect();
    let gpu_profile_work =
        vk_gpu_profile.map(|prof| super::pending_submit::VulkanGpuProfileWork { ctx, cmd, prof });

    enqueue_vulkan_compute_with_housekeeping(
        scope,
        device_handle,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        Some(cmd),
        sync,
        true,
        texture_entries,
        gpu_profile_work,
    )?;

    Ok(signal_value)
}

pub(super) fn submit(
    state: &super::types::VulkanState,
    ctx: super::ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    submit_with_scope(
        &super::submit_session::scope_from_state(state, ctx)?,
        ctx,
        commands,
        sync,
    )
}

/// Submit mixed compute + render graph commands in a single command buffer.
///
/// Eliminates CPU waits between compute and render segments by recording
/// everything into one `VkCommandBuffer` and performing a single
/// `queue_submit2` with a timeline semaphore signal at the end.
#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
    expect(
        dead_code,
        reason = "legacy GpuBackendMut::submit_graph entry point retained for backend parity"
    )
)]
pub(super) fn submit_graph(
    state: &super::types::VulkanState,
    ctx: super::ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    submit_graph_with_scope(
        &super::submit_session::scope_from_state(state, ctx)?,
        ctx,
        commands,
        sync,
    )
}

/// Record and submit mixed compute + render graph commands.
///
/// The command buffer is recorded with `ONE_TIME_SUBMIT`, stored in `timeline_cmd_buffers`
/// after submit, and freed once the GPU retires it.
pub(super) fn submit_graph_with_scope(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    scope.assert_ctx(ctx);
    let _tz = tracy_zone!("vk.submit_graph");
    let route_device = commands
        .iter()
        .any(|c| matches!(c, GraphCommand::Render { .. }));
    let uploads = stage_graph_uploads(scope, commands)?;
    let cmd = begin_command_buffer(scope, route_device)?;

    let (dispatch_count, dispatch_labels) = collect_dispatch_labels_graph(commands);
    let vk_gpu_profile = unsafe {
        let ld = scope
            .view
            .devices
            .get(&scope.device_handle)
            .context("Invalid device handle")?;
        create_vulkan_gpu_profile_pool(ld, false, dispatch_count, dispatch_labels)?
    };

    let mut recorder =
        GpuCommandRecorder::for_graph(scope, cmd, route_device, vk_gpu_profile.as_ref(), &uploads)?;
    recorder.begin(sync);
    for graph_cmd in commands {
        match graph_cmd {
            GraphCommand::Compute(gpu_cmd) => recorder.record_gpu_command(gpu_cmd)?,
            GraphCommand::Render {
                target,
                colors,
                commands: render_cmds,
                ..
            } => recorder.record_render_pass(
                commands,
                (target, colors.as_slice(), render_cmds.as_slice()),
            )?,
        }
    }
    let finished = recorder.finish()?;
    enqueue_graph_submission(
        scope,
        ctx,
        sync,
        commands,
        finished,
        uploads,
        vk_gpu_profile,
    )
}

fn reap_timeline_cmd_buffers_up_to_with_view(
    view: &VulkanSubmitView<'_>,
    ctx: super::ContextHandle,
    max_completed_value: u64,
) {
    let (device, _ctx_pool, ctx_keys, gfx_keys): (
        DeviceHandle,
        sys::CommandPool,
        Vec<u64>,
        Vec<u64>,
    ) = {
        let Some(sc_arc) = view.contexts.read_unpoisoned().get(&ctx).cloned() else {
            return;
        };
        let sc = sc_arc.lock_unpoisoned();
        if sc.timeline_cmd_buffers.is_empty() && sc.graphics_timeline_cmd_buffers.is_empty() {
            return;
        }
        let ctx_keys: Vec<u64> = sc
            .timeline_cmd_buffers
            .keys()
            .copied()
            .filter(|k| *k <= max_completed_value)
            .collect();
        let gfx_keys: Vec<u64> = sc
            .graphics_timeline_cmd_buffers
            .keys()
            .copied()
            .filter(|k| *k <= max_completed_value)
            .collect();
        (sc.device, sc.command_pool, ctx_keys, gfx_keys)
    };
    let (ctx_cbs, gfx_cbs): (Vec<sys::CommandBuffer>, Vec<sys::CommandBuffer>) = {
        let Some(sc_arc) = view.contexts.read_unpoisoned().get(&ctx).cloned() else {
            return;
        };
        let mut sc = sc_arc.lock_unpoisoned();
        let mut ctx_cbs = Vec::new();
        let mut gfx_cbs = Vec::new();
        for k in &ctx_keys {
            if let Some(cbs) = sc.timeline_cmd_buffers.remove(k) {
                ctx_cbs.extend(cbs);
            }
        }
        for k in &gfx_keys {
            if let Some(cbs) = sc.graphics_timeline_cmd_buffers.remove(k) {
                gfx_cbs.extend(cbs);
            }
        }
        (ctx_cbs, gfx_cbs)
    };
    if let Some(ld) = view.devices.get(&device) {
        if !ctx_cbs.is_empty()
            && let Some(sc_arc) = view.contexts.read_unpoisoned().get(&ctx)
        {
            sc_arc.lock_unpoisoned().free_cmd_buffers.extend(ctx_cbs);
        }
        if !gfx_cbs.is_empty() {
            ld.recycle_device_cmd_buffers(&gfx_cbs);
        }
    }
}

pub(super) fn reap_timeline_cmd_buffers_up_to(
    state: &super::types::VulkanState,
    ctx: super::ContextHandle,
    max_completed_value: u64,
) {
    reap_timeline_cmd_buffers_up_to_with_view(&state.submit_view(), ctx, max_completed_value);
}

#[cfg(test)]
mod profile_query_tests {
    use super::{collect_dispatch_labels_compute, collect_dispatch_labels_graph};
    use crate::backend::{GpuCommand, GraphCommand};
    use std::sync::Arc;

    #[test]
    fn a_dispatch_batch_reserves_one_query_pair_per_dispatch() {
        let batch = GpuCommand::DispatchBatch {
            label: Some(std::sync::Arc::from("gemv")),
            arg_data: Arc::from(&[][..]),
            count: 3,
        };
        let (n, labels) = collect_dispatch_labels_compute(std::slice::from_ref(&batch));
        assert_eq!((n, labels.len()), (3, 3));
        let (n, labels) = collect_dispatch_labels_graph(&[GraphCommand::Compute(batch)]);
        assert_eq!((n, labels.len()), (3, 3));
    }
}

#[cfg(test)]
mod barrier_lowering_tests {
    use super::{
        dedupe_resource_barriers, sys, usage_to_vk_access, usage_to_vk_layout, usage_to_vk_stage,
    };
    use crate::backend::{BarrierResource, ResourceBarrier};
    use crate::barrier::{Access, Stage, Usage};

    fn usage(access: Access, stage: Stage) -> Usage {
        Usage { access, stage }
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
                resource: BarrierResource::Texture(2),
                before: Usage::COPY_WRITE,
                after: Usage::COMPUTE_SAMPLED_READ,
            },
            ResourceBarrier {
                resource: BarrierResource::Buffer(1),
                before: Usage::COPY_WRITE,
                after: Usage::INDIRECT_READ,
            },
        ];
        let merged = dedupe_resource_barriers(&barriers);
        assert_eq!(merged.len(), 2);
        assert_eq!(
            merged[0].before,
            Usage::COMPUTE_STORAGE_WRITE.union(Usage::COPY_WRITE)
        );
        assert_eq!(
            merged[0].after,
            Usage::FRAGMENT_SAMPLED_READ.union(Usage::INDIRECT_READ)
        );
        assert_eq!(merged[1], barriers[1]);
    }

    #[test]
    fn render_read_texture_includes_shader_read() {
        // Regression: the old lowering emitted only attachment-write access
        // for render-stage textures, even for reads.
        let access = usage_to_vk_access(usage(Access::Read, Stage::Render), false, true);
        assert!(access.contains(sys::AccessFlags2::SHADER_READ));
        assert!(access.contains(sys::AccessFlags2::SHADER_SAMPLED_READ));
        assert!(!access.contains(sys::AccessFlags2::COLOR_ATTACHMENT_WRITE));
    }

    #[test]
    fn fetch_and_indirect_access_bits() {
        let vertex = usage_to_vk_access(Usage::VERTEX_FETCH, true, true);
        assert!(vertex.contains(sys::AccessFlags2::VERTEX_ATTRIBUTE_READ));
        let index = usage_to_vk_access(Usage::INDEX_FETCH, true, true);
        assert!(index.contains(sys::AccessFlags2::INDEX_READ));
        let indirect = usage_to_vk_access(Usage::INDIRECT_READ, true, true);
        assert!(indirect.contains(sys::AccessFlags2::INDIRECT_COMMAND_READ));
        let stage = usage_to_vk_stage(Usage::INDEX_FETCH, true);
        assert!(stage.contains(sys::PipelineStageFlags2::VERTEX_INPUT));
    }

    #[test]
    fn compute_queue_masks_graphics_stages() {
        let stage = usage_to_vk_stage(usage(Access::Read, Stage::Render), false);
        assert_eq!(stage, sys::PipelineStageFlags2::COMPUTE_SHADER);
        let access = usage_to_vk_access(Usage::COLOR_ATTACHMENT_WRITE, false, false);
        assert!(!access.contains(sys::AccessFlags2::COLOR_ATTACHMENT_WRITE));
    }

    #[test]
    fn layout_follows_after_usage_kind() {
        let sampled_only = sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        let storage = sys::VkImageLayout::IMAGE_LAYOUT_GENERAL;
        assert_eq!(
            usage_to_vk_layout(Usage::FRAGMENT_SAMPLED_READ, sampled_only),
            sampled_only
        );
        // Dual-access / storage images keep GENERAL for sampled reads because
        // their sampled descriptor is registered with that layout.
        assert_eq!(
            usage_to_vk_layout(Usage::FRAGMENT_SAMPLED_READ, storage),
            storage
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COMPUTE_STORAGE_WRITE, sampled_only),
            storage
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COLOR_ATTACHMENT_WRITE, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COPY_READ, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COPY_WRITE, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            usage_to_vk_layout(Usage::PRESENT_READ, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR
        );
        // Legacy compute read resolves to SAMPLED | STORAGE: mixed kinds rest
        // in GENERAL, as before.
        assert_eq!(
            usage_to_vk_layout(usage(Access::Read, Stage::Compute), sampled_only),
            storage
        );
    }
}

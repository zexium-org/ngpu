use super::slots::dedupe_resource_barriers;
use super::{
    Access, BarrierResource, ResourceBarrier, RwLockExt, Stage, Usage, VulkanSubmitView, sys,
};

/// Barrier-side stages from declared bits plus stages implied by access kinds.
/// Off the graphics queue, graphics stages are masked out
/// (VUID-vkCmdPipelineBarrier2-*-09673/09674); an empty mask falls back to `COMPUTE_SHADER`.
pub(in super::super) fn usage_to_vk_stage(
    usage: Usage,
    on_graphics_queue: bool,
) -> sys::PipelineStageFlags2 {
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
        // No mesh/task stage constant; `ALL_GRAPHICS` includes both.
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
        // Present has no stage; synchronize against `COLOR_ATTACHMENT_OUTPUT`.
        out |= VkStage::COLOR_ATTACHMENT_OUTPUT;
    }
    if stage.contains(Stage::ACCEL_BUILD) {
        out |= VkStage::ACCELERATION_STRUCTURE_BUILD_KHR;
    }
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
        // Shader access without a shader stage: assume compute.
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

pub(in super::super) fn record_legacy_acquire_barrier(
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
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

pub(in super::super) fn record_legacy_release_barrier(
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
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

/// Barrier-side access mask; bits are gated on a supporting stage, so
/// graphics-only access drops out on a compute queue
/// (VUID-VkImageMemoryBarrier2-srcAccessMask-03911/03913). Fully gated sides
/// fall back to `MEMORY_READ`/`MEMORY_WRITE`, valid in any stage.
pub(in super::super) fn usage_to_vk_access(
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
        // A copy destination is written, not read, despite the legacy direction bits.
        out |= if writes {
            VkAccess::TRANSFER_WRITE
        } else {
            VkAccess::TRANSFER_READ
        };
    }
    if access.contains(Access::ATTACHMENT) && !for_buffer {
        // Color unless depth-only, depth unless color-only; neither or both means both.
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
    // No AS-read bit for the ray-tracing stage alone: AS access on a plain buffer
    // is a validation error; declared accel-build usage covers AS buffers.
    if access.contains(Access::READ) && shader_stage {
        // Legacy shader-stage reads always included `SHADER_READ`, even for fetch/indirect kinds.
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

/// Resting layout for the `after` side. Mixed read kinds rest where the
/// shared tracker's read-layout class says they rest (sampled for
/// sampled/storage and sampled/copy reads), so a following sampled read
/// needs no barrier and still finds the descriptor layout; resting mixed
/// reads in `GENERAL` broke that. Writes keep their exclusive layout:
/// storage in `GENERAL`, attachment and copy in their optimal layouts.
pub(in super::super) fn usage_to_vk_layout(
    usage: Usage,
    settled_read_layout: sys::VkImageLayout,
) -> sys::VkImageLayout {
    let resolved = usage.resolved(true);
    if resolved.stage.contains(Stage::PRESENT) {
        return sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
    let kind = resolved.kind();
    let attachment_layout = if resolved.stage.contains(Stage::DEPTH_STENCIL)
        && !resolved.stage.contains(Stage::COLOR_OUTPUT)
    {
        sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else {
        sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
    };
    if resolved.writes() {
        if kind.contains(Access::STORAGE) {
            return sys::VkImageLayout::IMAGE_LAYOUT_GENERAL;
        }
        if kind.contains(Access::ATTACHMENT) {
            return attachment_layout;
        }
        if kind.contains(Access::COPY) {
            return sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        }
        return sys::VkImageLayout::IMAGE_LAYOUT_GENERAL;
    }
    // Reads: depth-attachment read rests in its attachment layout (the
    // tracker treats it as compatible with a following sampled read, whose
    // barrier is a no-op for depth attachments).
    if kind.contains(Access::ATTACHMENT)
        && !kind.contains(Access::SAMPLED)
        && resolved.stage.contains(Stage::DEPTH_STENCIL)
        && !resolved.stage.contains(Stage::COLOR_OUTPUT)
    {
        return attachment_layout;
    }
    if kind.contains(Access::SAMPLED) {
        return settled_read_layout;
    }
    if kind.contains(Access::STORAGE) {
        return sys::VkImageLayout::IMAGE_LAYOUT_GENERAL;
    }
    if kind.contains(Access::ATTACHMENT) {
        return attachment_layout;
    }
    if kind.contains(Access::COPY) {
        return sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    settled_read_layout
}

/// Makes prior transfer writes visible to shader, indirect, vertex/index, and
/// attachment uses. Avoids `ALL_COMMANDS`, invalid on an async-compute queue.
pub(in super::super) fn record_transfer_write_visible_barrier(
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
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

/// Records barriers as one `vkCmdPipelineBarrier2` after same-resource dedupe;
/// texture barriers transition from and update the tracked layout.
pub(in super::super) fn record_resource_barriers(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    view: &VulkanSubmitView<'_>,
    barriers: &[ResourceBarrier],
    on_graphics_queue: bool,
    journal: &mut super::super::types::LayoutJournal,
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
        // Resolve first so implied access kinds contribute their stages.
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
                    journal.record(state, old_layout, new_layout);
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
                        subresourceRange: state.range()
                    })
                }));
            }
            // Depth attachments are not sampled textures; the render pass transitions
            // the depth image itself.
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
        device.cmd_pipeline_barrier2(cmd, &dependency);
    };
}

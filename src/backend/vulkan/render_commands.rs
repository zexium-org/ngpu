use super::super::shared;
use super::types::{self, PushLayout};
use super::utils::index_format_to_vk;
use super::{BufferHandle, PipelineHandle, RenderCommand};
use crate::backend::vulkan::sys;
use anyhow::Context;

/// Pipeline kind/stride snapshot taken at `Set*Pipeline`, so draw-kind
/// and vertex-range checks do not re-lookup the pipeline per command.
#[derive(Clone, Copy)]
struct BoundPipeline {
    is_mesh: bool,
    has_task: bool,
    vertex_stride: u32,
}

impl BoundPipeline {
    const fn of(pipeline: &types::PipelineState) -> Self {
        Self {
            is_mesh: pipeline.is_mesh,
            has_task: pipeline.has_task,
            vertex_stride: pipeline.vertex_stride,
        }
    }
}

struct Recorder<'a> {
    cmd: sys::CommandBuffer,
    ld: &'a types::LogicalDevice,
    pipelines: &'a std::collections::HashMap<PipelineHandle, types::PipelineState>,
    buffers: &'a std::collections::HashMap<BufferHandle, types::BufferState>,
    frame_table_slots: (u32, u32),
    depth_format: Option<crate::types::DepthFormat>,
    bound: Option<BoundPipeline>,
    vertex_buffer: Option<(BufferHandle, u64)>,
    index_buffer: Option<(BufferHandle, u64, crate::types::IndexFormat)>,
}

impl Recorder<'_> {
    fn set_pipeline(
        &mut self,
        handle: PipelineHandle,
        expect_mesh: bool,
        current_pipeline: &mut Option<PipelineHandle>,
    ) -> anyhow::Result<()> {
        let variant = if expect_mesh {
            "SetMeshPipeline"
        } else {
            "SetPipeline"
        };
        let pipeline = self
            .pipelines
            .get(&handle)
            .ok_or_else(|| anyhow::anyhow!("{variant}: pipeline handle {handle} not found"))?;
        anyhow::ensure!(
            pipeline.is_mesh == expect_mesh,
            "{variant}: pipeline {handle} is {} pipeline",
            if pipeline.is_mesh {
                "a mesh"
            } else {
                "not a mesh"
            }
        );
        unsafe {
            self.ld.device.cmd_bind_pipeline(
                self.cmd,
                sys::VkPipelineBindPoint::PIPELINE_BIND_POINT_GRAPHICS,
                pipeline.pipeline_for_depth(self.depth_format),
            );
            if let Some(bindless_set) = self.ld.bindless_descriptor_set {
                self.ld.device.cmd_bind_descriptor_sets(
                    self.cmd,
                    sys::VkPipelineBindPoint::PIPELINE_BIND_POINT_GRAPHICS,
                    pipeline.layout,
                    0,
                    std::slice::from_ref(&bindless_set),
                    &[],
                );
            }
        }
        self.bound = Some(BoundPipeline::of(pipeline));
        *current_pipeline = Some(handle);
        Ok(())
    }

    /// Vertex/index buffers need the `VERTEX_BUFFER`/`INDEX_BUFFER`
    /// usage only Scattered (storage) buffers are created with;
    /// Broadcast (uniform) buffers have neither.
    fn storage_buffer(
        &self,
        what: &str,
        buffer: BufferHandle,
    ) -> anyhow::Result<&types::BufferState> {
        let buf = self
            .buffers
            .get(&buffer)
            .ok_or_else(|| anyhow::anyhow!("{what}: buffer handle {buffer} not found"))?;
        anyhow::ensure!(
            buf.state.contains(types::BufferStateFlags::STORAGE),
            "{what}: buffer {buffer} is a Broadcast (uniform) buffer without \
             vertex/index usage; a Scattered (storage) buffer is required"
        );
        Ok(buf)
    }

    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: BufferHandle,
        offset: u64,
    ) -> anyhow::Result<()> {
        // Pipeline vertex input declares exactly one binding, at 0.
        anyhow::ensure!(
            slot == 0,
            "SetVertexBuffer: only vertex buffer slot 0 is supported, got {slot}"
        );
        let buf_state = self.storage_buffer("SetVertexBuffer", buffer)?;
        anyhow::ensure!(
            offset <= buf_state.size,
            "SetVertexBuffer: offset {offset} exceeds buffer size {}",
            buf_state.size
        );
        anyhow::ensure!(
            offset.is_multiple_of(4),
            "SetVertexBuffer: offset {offset} is not 4-byte aligned"
        );
        unsafe {
            self.ld.device.cmd_bind_vertex_buffers(
                self.cmd,
                slot,
                std::slice::from_ref(&buf_state.buffer),
                std::slice::from_ref(&offset),
            );
        }
        self.vertex_buffer = Some((buffer, offset));
        Ok(())
    }

    fn set_index_buffer(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        format: crate::types::IndexFormat,
    ) -> anyhow::Result<()> {
        let buf_state = self.storage_buffer("SetIndexBuffer", buffer)?;
        anyhow::ensure!(
            offset <= buf_state.size,
            "SetIndexBuffer: offset {offset} exceeds buffer size {}",
            buf_state.size
        );
        anyhow::ensure!(
            offset.is_multiple_of(u64::from(format.size())),
            "SetIndexBuffer: offset {offset} is not aligned to the index size {}",
            format.size()
        );
        unsafe {
            self.ld.device.cmd_bind_index_buffer(
                self.cmd,
                buf_state.buffer,
                offset,
                index_format_to_vk(format),
            );
        }
        self.index_buffer = Some((buffer, offset, format));
        Ok(())
    }

    fn push_frame_table(
        &self,
        pipeline: &types::PipelineState,
        frame_table_base: u32,
        user: &[u32],
    ) {
        let mut layout = PushLayout::default();
        shared::fill_frame_table_dispatch(&mut layout, frame_table_base, user);
        shared::set_frame_table_slots(
            &mut layout,
            self.frame_table_slots.0,
            self.frame_table_slots.1,
        );
        unsafe {
            self.ld.device.cmd_push_constants(
                self.cmd,
                pipeline.layout,
                sys::ShaderStage::ALL,
                0,
                layout.as_bytes(),
            );
        }
    }

    /// Non-mesh pipeline bound, or the draw is rejected before any
    /// count check: a mesh pipeline has no vertex stage to draw with.
    fn graphics_pipeline(&self, what: &str) -> anyhow::Result<BoundPipeline> {
        let bound = self
            .bound
            .with_context(|| format!("{what} before SetPipeline"))?;
        anyhow::ensure!(
            !bound.is_mesh,
            "{what} with a mesh pipeline bound; use DispatchMesh"
        );
        Ok(bound)
    }

    fn draw(
        &self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> anyhow::Result<()> {
        let bound = self.graphics_pipeline("Draw")?;
        if vertex_count == 0 || instance_count == 0 {
            return Ok(());
        }
        if bound.vertex_stride > 0 {
            let (buffer, offset) = self
                .vertex_buffer
                .context("Draw with a vertex layout but no vertex buffer bound")?;
            let buf = self
                .buffers
                .get(&buffer)
                .ok_or_else(|| anyhow::anyhow!("Draw: vertex buffer handle {buffer} not found"))?;
            let end_vertex = u64::from(first_vertex) + u64::from(vertex_count);
            let required = end_vertex
                .checked_mul(u64::from(bound.vertex_stride))
                .and_then(|bytes| offset.checked_add(bytes))
                .context("Draw: vertex range overflow")?;
            anyhow::ensure!(
                required <= buf.size,
                "Draw: vertices {first_vertex}..{end_vertex} at stride {} need \
                 {required} bytes from offset {offset}, buffer is {} bytes",
                bound.vertex_stride,
                buf.size
            );
        }
        unsafe {
            self.ld.device.cmd_draw(
                self.cmd,
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            );
        }
        Ok(())
    }

    fn draw_indexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> anyhow::Result<()> {
        let bound = self.graphics_pipeline("DrawIndexed")?;
        if index_count == 0 || instance_count == 0 {
            return Ok(());
        }
        // Index values are GPU-side, so the vertex range itself cannot
        // be checked here; a layout pipeline still needs the buffer
        // bound or the vertex fetch reads an unbound binding.
        if bound.vertex_stride > 0 {
            self.vertex_buffer
                .context("DrawIndexed with a vertex layout but no vertex buffer bound")?;
        }
        let (buffer, offset, format) = self
            .index_buffer
            .context("DrawIndexed with no index buffer bound")?;
        let buf = self.buffers.get(&buffer).ok_or_else(|| {
            anyhow::anyhow!("DrawIndexed: index buffer handle {buffer} not found")
        })?;
        let end_index = u64::from(first_index) + u64::from(index_count);
        let required = end_index
            .checked_mul(u64::from(format.size()))
            .and_then(|bytes| offset.checked_add(bytes))
            .context("DrawIndexed: index range overflow")?;
        anyhow::ensure!(
            required <= buf.size,
            "DrawIndexed: indices {first_index}..{end_index} need {required} \
             bytes from offset {offset}, buffer is {} bytes",
            buf.size
        );
        unsafe {
            self.ld.device.cmd_draw_indexed(
                self.cmd,
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            );
        }
        Ok(())
    }

    fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> anyhow::Result<()> {
        let bound = self.bound.context("DispatchMesh before SetMeshPipeline")?;
        anyhow::ensure!(
            bound.is_mesh,
            "DispatchMesh requires a mesh pipeline (set_mesh_pipeline)"
        );
        if x == 0 || y == 0 || z == 0 {
            return Ok(());
        }
        let mesh_ext = self
            .ld
            .mesh_ext
            .as_ref()
            .context("DispatchMesh: VK_EXT_mesh_shader was not enabled")?;
        let limits = self
            .ld
            .limits
            .mesh
            .context("DispatchMesh: mesh shader limits were not queried (mesh disabled)")?;
        // With a task stage the counts are task workgroups, without
        // one mesh workgroups; each has its own per-dimension and
        // total ceilings.
        let (kind, per_dimension, total_limit) = if bound.has_task {
            (
                "task",
                limits.task_work_groups,
                limits.task_work_group_total,
            )
        } else {
            (
                "mesh",
                limits.mesh_work_groups,
                limits.mesh_work_group_total,
            )
        };
        for (axis, count, limit) in [
            ('x', x, per_dimension[0]),
            ('y', y, per_dimension[1]),
            ('z', z, per_dimension[2]),
        ] {
            anyhow::ensure!(
                count <= limit,
                "DispatchMesh: {kind} workgroup count {axis}={count} exceeds \
                 device limit {limit}"
            );
        }
        let total = u64::from(x) * u64::from(y) * u64::from(z);
        anyhow::ensure!(
            total <= u64::from(total_limit),
            "DispatchMesh: {kind} workgroup total {x}x{y}x{z}={total} exceeds \
             device limit {total_limit}"
        );
        unsafe { mesh_ext.cmd_draw_mesh_tasks(self.cmd, x, y, z) };
        Ok(())
    }
}

fn set_scissor(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    [x, y]: [u32; 2],
    [width, height]: [u32; 2],
) {
    let scissor = sys::vk_plain!(sys::VkRect2D {
        offset: sys::vk_plain!(sys::VkOffset2D {
            x: x.cast_signed(),
            y: y.cast_signed()
        }),
        extent: sys::vk_plain!(sys::VkExtent2D {
            width: width,
            height: height
        })
    });
    // SAFETY: `cmd` は記録中で、矩形は描き先の内側（API で検査済み）。
    unsafe { device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor)) };
}

#[expect(clippy::too_many_arguments)]
pub(super) fn record(
    cmd: sys::CommandBuffer,
    commands: &[RenderCommand],
    logical_device: &types::LogicalDevice,
    pipelines: &std::collections::HashMap<PipelineHandle, types::PipelineState>,
    buffers: &std::collections::HashMap<BufferHandle, types::BufferState>,
    current_pipeline: &mut Option<PipelineHandle>,
    frame_table_slots: (u32, u32),
    depth_format: Option<crate::types::DepthFormat>,
) -> anyhow::Result<()> {
    // A pipeline bound by an earlier segment of this command buffer
    // stays bound; seed the snapshot from it. Vertex/index bindings
    // start unbound per pass, matching the Metal recorder.
    let bound = current_pipeline
        .and_then(|handle| pipelines.get(&handle))
        .map(BoundPipeline::of);
    let mut rec = Recorder {
        cmd,
        ld: logical_device,
        pipelines,
        buffers,
        frame_table_slots,
        depth_format,
        bound,
        vertex_buffer: None,
        index_buffer: None,
    };
    let device = &logical_device.device;
    for command in commands {
        match command {
            RenderCommand::ClearDepth(_) => {}
            RenderCommand::SetPipeline(handle) => {
                rec.set_pipeline(*handle, false, current_pipeline)?;
            }
            RenderCommand::SetMeshPipeline(handle) => {
                rec.set_pipeline(*handle, true, current_pipeline)?;
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
            } => rec.set_vertex_buffer(*slot, *buffer, *offset)?,
            RenderCommand::BindResources { .. } => {
                anyhow::bail!(
                    "RenderCommand::BindResources must be lowered before Vulkan record; \
                     use frame_table::prepare_render_commands or lower_render_pass_commands"
                );
            }
            RenderCommand::BindResourcesRaw {
                indices: _raw_indices,
                user,
                frame_table_base,
            } => {
                if let Some(pipeline) = current_pipeline.and_then(|p| pipelines.get(&p)) {
                    rec.push_frame_table(pipeline, *frame_table_base, user);
                }
            }
            RenderCommand::BindResourcesTyped {
                handles: typed_handles,
            } => {
                if let Some(pipeline) = current_pipeline.and_then(|p| pipelines.get(&p)) {
                    crate::backend::validate_typed_push_constants(
                        typed_handles,
                        &pipeline.push_constant_categories,
                        &pipeline.shader_debug_name,
                    )?;
                }
                anyhow::bail!(
                    "RenderCommand::BindResourcesTyped must be lowered before Vulkan record; \
                     use frame_table::lower_render_pass_commands or prepare_render_commands"
                );
            }
            RenderCommand::SetIndexBuffer {
                buffer,
                offset,
                format,
            } => rec.set_index_buffer(*buffer, *offset, *format)?,
            RenderCommand::SetScissorRect {
                x,
                y,
                width,
                height,
            } => set_scissor(device, cmd, [*x, *y], [*width, *height]),
            RenderCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => rec.draw(
                *vertex_count,
                *instance_count,
                *first_vertex,
                *first_instance,
            )?,
            RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => rec.draw_indexed(
                *index_count,
                *instance_count,
                *first_index,
                *base_vertex,
                *first_instance,
            )?,
            RenderCommand::DispatchMesh { x, y, z } => rec.dispatch_mesh(*x, *y, *z)?,
        }
    }
    Ok(())
}

use super::super::shared;
use super::types::{self, PushLayout};
use super::utils::index_format_to_vk;
use super::{BufferHandle, PipelineHandle, RenderCommand};
use crate::backend::vulkan::sys;
use anyhow::Context;

struct Recorder<'a> {
    cmd: sys::CommandBuffer,
    ld: &'a types::LogicalDevice,
    pipelines: &'a std::collections::HashMap<PipelineHandle, types::PipelineState>,
    buffers: &'a std::collections::HashMap<BufferHandle, types::BufferState>,
    frame_table_slots: (u32, u32),
    depth_format: Option<crate::types::DepthFormat>,
}

impl Recorder<'_> {
    fn bind_pipeline(&self, handle: PipelineHandle) {
        let Some(pipeline) = self.pipelines.get(&handle) else {
            return;
        };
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
    }

    fn set_vertex_buffer(&self, slot: u32, buffer: BufferHandle, offset: u64) {
        let Some(buf_state) = self.buffers.get(&buffer) else {
            return;
        };
        unsafe {
            self.ld.device.cmd_bind_vertex_buffers(
                self.cmd,
                slot,
                std::slice::from_ref(&buf_state.buffer),
                std::slice::from_ref(&offset),
            );
        }
    }

    fn set_index_buffer(
        &self,
        buffer: BufferHandle,
        offset: u64,
        format: crate::types::IndexFormat,
    ) {
        let Some(buf_state) = self.buffers.get(&buffer) else {
            return;
        };
        unsafe {
            self.ld.device.cmd_bind_index_buffer(
                self.cmd,
                buf_state.buffer,
                offset,
                index_format_to_vk(format),
            );
        }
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

    fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> anyhow::Result<()> {
        let mesh = self
            .ld
            .mesh_ext
            .as_ref()
            .context("DispatchMesh: VK_EXT_mesh_shader was not enabled")?;
        unsafe { mesh.cmd_draw_mesh_tasks(self.cmd, x, y, z) };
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
    let rec = Recorder {
        cmd,
        ld: logical_device,
        pipelines,
        buffers,
        frame_table_slots,
        depth_format,
    };
    let device = &logical_device.device;
    for command in commands {
        match command {
            RenderCommand::ClearDepth(_) => {}
            RenderCommand::SetPipeline(handle) | RenderCommand::SetMeshPipeline(handle) => {
                *current_pipeline = Some(*handle);
                rec.bind_pipeline(*handle);
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
            } => rec.set_vertex_buffer(*slot, *buffer, *offset),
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
            } => rec.set_index_buffer(*buffer, *offset, *format),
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
            } => unsafe {
                device.cmd_draw(
                    cmd,
                    *vertex_count,
                    *instance_count,
                    *first_vertex,
                    *first_instance,
                );
            },
            RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => unsafe {
                device.cmd_draw_indexed(
                    cmd,
                    *index_count,
                    *instance_count,
                    *first_index,
                    *base_vertex,
                    *first_instance,
                );
            },
            RenderCommand::DispatchMesh { x, y, z } => rec.dispatch_mesh(*x, *y, *z)?,
        }
    }
    Ok(())
}

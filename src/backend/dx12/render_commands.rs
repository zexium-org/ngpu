//! Shared render command recording logic.
//!
//! This module contains `record` which is used by both
//! `render_to_target` and `surface_render` to avoid code duplication.

use super::super::shared;
use super::cast::saturating_u32;
use super::submit_session::Dx12RecordState;
use super::types;
use super::utils::{index_format_to_dxgi, topology_to_d3d12};
use super::{DeviceHandle, RenderCommand};
use crate::sync::RwLockExt;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList7,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Record render commands into a command list.
/// This is shared between `render_to_target` and `surface_render` to avoid duplication.
pub(super) fn record(
    cmd: &ID3D12GraphicsCommandList7,
    commands: &[RenderCommand],
    device_handle: DeviceHandle,
    record: &Dx12RecordState<'_>,
) -> anyhow::Result<()> {
    let mut recorder = Recorder {
        cmd7: cmd,
        device_handle,
        record,
        vertex_stride: 24,
        pipeline: None,
    };
    commands
        .iter()
        .try_for_each(|command| recorder.apply(command))
}

/// Recording state carried across the commands of one render pass.
struct Recorder<'a> {
    cmd7: &'a ID3D12GraphicsCommandList7,
    device_handle: DeviceHandle,
    record: &'a Dx12RecordState<'a>,
    vertex_stride: u32,
    pipeline: Option<super::PipelineHandle>,
}

impl Recorder<'_> {
    fn apply(&mut self, command: &RenderCommand) -> anyhow::Result<()> {
        let cmd: &ID3D12GraphicsCommandList = self.cmd7;
        match command {
            RenderCommand::ClearDepth(_) => {}
            RenderCommand::SetPipeline(handle) | RenderCommand::SetMeshPipeline(handle) => {
                self.set_pipeline(*handle);
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
            } => self.set_vertex_buffer(*slot, *buffer, *offset)?,
            RenderCommand::SetIndexBuffer {
                buffer,
                offset,
                format,
            } => self.set_index_buffer(*buffer, *offset, index_format_to_dxgi(*format))?,
            RenderCommand::BindResources { .. } => {
                anyhow::bail!(
                    "RenderCommand::BindResources must be lowered before DX12 record; \
                     use frame_table::prepare_render_commands or lower_render_pass_commands"
                );
            }
            RenderCommand::BindResourcesRaw {
                indices,
                user,
                frame_table_base,
            } => self.bind_resources_raw(indices, user, *frame_table_base)?,
            RenderCommand::BindResourcesTyped { handles } => {
                self.validate_typed_handles(handles)?;
                anyhow::bail!(
                    "RenderCommand::BindResourcesTyped must be lowered before DX12 record; \
                     use frame_table::lower_render_pass_commands or prepare_render_commands"
                );
            }
            RenderCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                // SAFETY: `cmd` is an open list; a pipeline and bindings were recorded earlier.
                unsafe {
                    cmd.DrawInstanced(
                        *vertex_count,
                        *instance_count,
                        *first_vertex,
                        *first_instance,
                    );
                }
            }
            RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                // SAFETY: as for `Draw`, with an index buffer bound by `SetIndexBuffer`.
                unsafe {
                    cmd.DrawIndexedInstanced(
                        *index_count,
                        *instance_count,
                        *first_index,
                        *base_vertex,
                        *first_instance,
                    );
                }
            }
            RenderCommand::DispatchMesh { x, y, z } => {
                // SAFETY: `cmd7` is an open list with a mesh pipeline bound.
                unsafe { self.cmd7.DispatchMesh(*x, *y, *z) };
            }
        }
        Ok(())
    }

    /// Binds root signature, PSO and topology; unknown handles are ignored.
    fn set_pipeline(&mut self, handle: super::PipelineHandle) {
        let cmd: &ID3D12GraphicsCommandList = self.cmd7;
        let pipelines_read = self.record.pipelines.read_unpoisoned();
        let Some(pipeline) = pipelines_read.entries.get(&handle) else {
            return;
        };
        self.vertex_stride = pipeline.vertex_stride;
        self.pipeline = Some(handle);
        // SAFETY: `cmd` is an open list; the pipeline objects are kept alive by `pipelines_read`.
        unsafe {
            cmd.SetGraphicsRootSignature(&pipeline.root_signature);
            cmd.SetPipelineState(&pipeline.pso);
            if !pipeline.is_mesh {
                cmd.IASetPrimitiveTopology(topology_to_d3d12(pipeline.topology));
            }
        }
        drop(pipelines_read);
    }

    fn set_vertex_buffer(
        &self,
        slot: u32,
        buffer: super::BufferHandle,
        offset: u64,
    ) -> anyhow::Result<()> {
        let cmd: &ID3D12GraphicsCommandList = self.cmd7;
        let buffers_read = self.record.buffers.read_unpoisoned();
        let Some(buf_state) = buffers_read.entries.get(&buffer) else {
            return Ok(());
        };
        let view = D3D12_VERTEX_BUFFER_VIEW {
            // SAFETY: `buf_state.resource` is a live buffer.
            BufferLocation: unsafe { buf_state.resource.GetGPUVirtualAddress() } + offset,
            SizeInBytes: u32::try_from(buf_state.size - offset)?,
            StrideInBytes: self.vertex_stride,
        };
        drop(buffers_read);
        // SAFETY: `cmd` is an open list; `view` is copied by the call.
        unsafe { cmd.IASetVertexBuffers(slot, Some(&[view])) };
        Ok(())
    }

    fn set_index_buffer(
        &self,
        buffer: super::BufferHandle,
        offset: u64,
        format: DXGI_FORMAT,
    ) -> anyhow::Result<()> {
        let cmd: &ID3D12GraphicsCommandList = self.cmd7;
        let buffers_read = self.record.buffers.read_unpoisoned();
        let Some(buf_state) = buffers_read.entries.get(&buffer) else {
            return Ok(());
        };
        let view = D3D12_INDEX_BUFFER_VIEW {
            // SAFETY: `buf_state.resource` is a live buffer.
            BufferLocation: unsafe { buf_state.resource.GetGPUVirtualAddress() } + offset,
            SizeInBytes: u32::try_from(buf_state.size - offset)?,
            Format: format,
        };
        drop(buffers_read);
        // SAFETY: `cmd` is an open list; `view` is copied by the call.
        unsafe { cmd.IASetIndexBuffer(Some(&raw const view)) };
        Ok(())
    }

    fn bind_resources_raw(
        &self,
        indices: &[u32],
        user: &[u32],
        frame_table_base: u32,
    ) -> anyhow::Result<()> {
        let pipelines_read = self.record.pipelines.read_unpoisoned();
        if let Some(pipeline) = self.pipeline.and_then(|h| pipelines_read.entries.get(&h)) {
            self.validate_slot_kinds(pipeline, indices)?;
        }
        drop(pipelines_read);

        let cmd: &ID3D12GraphicsCommandList = self.cmd7;
        let mut layout = types::PushLayout::default();
        shared::fill_frame_table_dispatch(&mut layout, frame_table_base, user);
        shared::set_frame_table_slots(
            &mut layout,
            self.record.frame_table.selector_slot,
            self.record.frame_table.table_slot,
        );
        // SAFETY: `layout` is `TOTAL_PUSH_BYTES` bytes of plain data and outlives the call, which
        // copies `TOTAL_PUSH_BYTES / 4` dwords from it.
        unsafe {
            cmd.SetGraphicsRoot32BitConstants(
                0,
                saturating_u32(types::TOTAL_PUSH_BYTES / 4),
                (&raw const layout).cast(),
                0,
            );
        }
        Ok(())
    }

    /// Validates typed handles against the bound pipeline's push-constant reflection.
    fn validate_typed_handles(&self, handles: &[crate::types::ResourceHandle]) -> anyhow::Result<()> {
        let pipelines_read = self.record.pipelines.read_unpoisoned();
        if let Some(pipeline) = self.pipeline.and_then(|h| pipelines_read.entries.get(&h)) {
            crate::backend::validate_typed_push_constants(
                handles,
                &pipeline.push_constant_categories,
                &pipeline.shader_debug_name,
            )?;
            let indices: Vec<u32> = handles.iter().map(|h| h.index()).collect();
            self.validate_slot_kinds(pipeline, &indices)?;
        }
        drop(pipelines_read);
        Ok(())
    }

    /// Checks that each bindless index refers to the slot kind the pipeline expects.
    fn validate_slot_kinds(
        &self,
        pipeline: &types::PipelineState,
        indices: &[u32],
    ) -> anyhow::Result<()> {
        crate::backend::with_layout_validation(self.record.validation, || {
            crate::backend::validate_bindless_slot_kinds(
                indices,
                &pipeline.push_constant_slot_kinds,
                |idx| {
                    super::buffer::bindless_slot_kind_for_index(
                        &self.record.buffers.read_unpoisoned().entries,
                        self.device_handle,
                        idx,
                    )
                },
                &pipeline.shader_debug_name,
            )
        })
    }
}

//! Shared render command recording logic.
//!
//! Used by both `render_target` and surface to avoid code duplication.

use super::super::shared;
use super::super::{BufferHandle, DeviceHandle, PipelineHandle, RenderCommand};
use super::mtl;
use mtl::{MTLRenderCommandEncoder as _};
use super::types::{LogicalDevice, PipelineState, PushLayout, RESOURCE_SLOT_BUFFER, TextureState};
use super::utils::index_format_to_mtl;
use crate::sync::MutexExt;
use crate::types::IndexFormat;
use anyhow::{Context, Result};
use mtl::MTLPrimitiveType;
use std::collections::HashMap;

/// metal-rs 0.33 omits object/mesh bits on [`MTLRenderStages`] (macOS 13 / iOS 16).
const RENDER_STAGE_OBJECT: usize = 1 << 3;
const RENDER_STAGE_MESH: usize = 1 << 4;

pub(super) fn commands_use_mesh(commands: &[RenderCommand]) -> bool {
    commands
        .iter()
        .any(|c| matches!(c, RenderCommand::DispatchMesh { .. }))
}

pub(super) const fn render_stages_for_pass(is_mesh: bool) -> mtl::MTLRenderStages {
    let mut bits = mtl::MTLRenderStages::Vertex.bits() | mtl::MTLRenderStages::Fragment.bits();
    if is_mesh {
        bits |= RENDER_STAGE_OBJECT | RENDER_STAGE_MESH;
    }
    mtl::MTLRenderStages::from_bits_truncate(bits)
}

fn bind_ngpu_argument_buffer(
    encoder: &mtl::RenderCommandEncoderRef,
    argument_buffer: &mtl::BufferRef,
    is_mesh: bool,
) -> Result<()> {
    // SAFETY: the encoder is open on this command buffer and used by one thread; indices and offsets
    // lie within the resource sizes checked by the caller; referenced resources are retained
    // by the resource tables until the timeline value completes.
    unsafe { encoder.setFragmentBuffer_offset_atIndex(Some(argument_buffer), 0, 0); }
    if is_mesh {
        super::objc_catch::catch_objc("set_mesh_buffer(0)", || {
            // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
            // offsets lie within the resource sizes checked by the caller; referenced
            // resources are retained by the resource tables until the timeline value
            // completes.
            unsafe { encoder.setMeshBuffer_offset_atIndex(Some(argument_buffer), 0, 0); }
        })?;
        super::objc_catch::catch_objc("set_object_buffer(0)", || {
            // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
            // offsets lie within the resource sizes checked by the caller; referenced
            // resources are retained by the resource tables until the timeline value
            // completes.
            unsafe { encoder.setObjectBuffer_offset_atIndex(Some(argument_buffer), 0, 0); }
        })?;
    } else {
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { encoder.setVertexBuffer_offset_atIndex(Some(argument_buffer), 0, 0); }
    }
    Ok(())
}

fn bind_push_bytes(
    encoder: &mtl::RenderCommandEncoderRef,
    layout_bytes: &[u8],
    is_mesh: bool,
) -> Result<()> {
    // SAFETY: the encoder is open on this command buffer and used by one thread; indices and offsets
    // lie within the resource sizes checked by the caller; referenced resources are retained
    // by the resource tables until the timeline value completes.
    unsafe { encoder.setFragmentBytes_length_atIndex(std::ptr::NonNull::from(layout_bytes).cast(), mtl::ns_uint(layout_bytes.len()), mtl::ns_uint(RESOURCE_SLOT_BUFFER)); }
    if is_mesh {
        super::objc_catch::catch_objc("set_mesh_bytes", || {
            // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
            // offsets lie within the resource sizes checked by the caller; referenced
            // resources are retained by the resource tables until the timeline value
            // completes.
            unsafe { encoder.setMeshBytes_length_atIndex(std::ptr::NonNull::from(layout_bytes).cast(), mtl::ns_uint(layout_bytes.len()), mtl::ns_uint(RESOURCE_SLOT_BUFFER)); }
        })?;
        super::objc_catch::catch_objc("set_object_bytes", || {
            // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
            // offsets lie within the resource sizes checked by the caller; referenced
            // resources are retained by the resource tables until the timeline value
            // completes.
            unsafe { encoder.setObjectBytes_length_atIndex(std::ptr::NonNull::from(layout_bytes).cast(), mtl::ns_uint(layout_bytes.len()), mtl::ns_uint(RESOURCE_SLOT_BUFFER)); }
        })?;
    } else {
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { encoder.setVertexBytes_length_atIndex(std::ptr::NonNull::from(layout_bytes).cast(), mtl::ns_uint(layout_bytes.len()), mtl::ns_uint(RESOURCE_SLOT_BUFFER)); }
    }
    Ok(())
}

/// Heaps, bindless argument buffer, and buffer residency for a render encoder.
pub(super) fn declare_pass_resources(
    encoder: &mtl::RenderCommandEncoderRef,
    logical_device: &LogicalDevice,
    buffers: &HashMap<BufferHandle, super::types::BufferState>,
    textures: &HashMap<super::super::TextureHandle, TextureState>,
    device_handle: DeviceHandle,
    is_mesh: bool,
) -> Result<()> {
    let render_stages = render_stages_for_pass(is_mesh);
    if is_mesh {
        let raw_bits = mtl::MTLRenderStages::Vertex.bits()
            | mtl::MTLRenderStages::Fragment.bits()
            | RENDER_STAGE_OBJECT
            | RENDER_STAGE_MESH;
        eprintln!(
            "[ngpu-mesh] declare_pass_resources raw_stage_bits=0x{raw_bits:x} truncated=0x{:x}",
            render_stages.bits()
        );
        let heap = logical_device.heap_allocator.lock_unpoisoned();
        let tex_heap = logical_device.texture_heap.lock_unpoisoned();
        let ft = logical_device.frame_table.lock_unpoisoned();
        super::objc_catch::catch_objc("use_heaps_and_resources(mesh)", || {
            heap.use_heaps_for_render(encoder, render_stages);
            tex_heap.use_heaps_for_render(encoder, render_stages);
            for buf_state in buffers.values() {
                if buf_state.device_handle == device_handle {
                    encoder.useResource_usage_stages(mtl::as_resource(&**buf_state.buffer), mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write, render_stages);
                }
            }
            declare_render_textures(encoder, textures, device_handle, render_stages);
            encoder.useResource_usage_stages(mtl::as_resource(ft.table_buffer()), mtl::MTLResourceUsage::Read, render_stages);
        })?;
    } else {
        logical_device
            .heap_allocator
            .lock_unpoisoned()
            .use_heaps_for_render(encoder, render_stages);
        logical_device
            .texture_heap
            .lock_unpoisoned()
            .use_heaps_for_render(encoder, render_stages);
        for buf_state in buffers.values() {
            if buf_state.device_handle == device_handle {
                encoder.useResource_usage_stages(mtl::as_resource(&**buf_state.buffer), mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write, render_stages);
            }
        }
        declare_render_textures(encoder, textures, device_handle, render_stages);
        {
            let ft = logical_device.frame_table.lock_unpoisoned();
            encoder.useResource_usage_stages(mtl::as_resource(ft.table_buffer()), mtl::MTLResourceUsage::Read, render_stages);
        }
    }
    bind_ngpu_argument_buffer(encoder, logical_device.gpu_argument_buffer(), is_mesh)?;
    Ok(())
}

fn declare_render_textures(
    encoder: &mtl::RenderCommandEncoderRef,
    textures: &HashMap<super::super::TextureHandle, TextureState>,
    device_handle: DeviceHandle,
    render_stages: mtl::MTLRenderStages,
) {
    for tex_state in textures.values() {
        if tex_state.device_handle != device_handle {
            continue;
        }
        let usage = if tex_state.is_storage_image {
            mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write
        } else {
            mtl::MTLResourceUsage::Read
        };
        encoder.useResource_usage_stages(mtl::as_resource(&**tex_state.texture), usage, render_stages);
    }
}

/// Pipeline and index-buffer state carried across the commands of one render pass.
struct RenderRecorder<'a> {
    encoder: &'a mtl::RenderCommandEncoderRef,
    pipelines: &'a HashMap<PipelineHandle, PipelineState>,
    buffers: &'a HashMap<BufferHandle, super::types::BufferState>,
    prologue_row: Option<u32>,
    index_buffer: Option<(BufferHandle, u64, IndexFormat)>,
    primitive_type: MTLPrimitiveType,
    is_mesh: bool,
    object_threadgroup: mtl::MTLSize,
    mesh_threadgroup: mtl::MTLSize,
}

impl RenderRecorder<'_> {
    fn record(&mut self, cmd: &RenderCommand) -> Result<()> {
        match cmd {
            RenderCommand::ClearDepth(_) => Ok(()),
            RenderCommand::SetPipeline(handle) | RenderCommand::SetMeshPipeline(handle) => {
                self.set_pipeline(*handle)
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
            } => {
                self.set_vertex_buffer(*slot, *buffer, *offset);
                Ok(())
            }
            RenderCommand::SetIndexBuffer {
                buffer,
                offset,
                format,
            } => {
                self.index_buffer = Some((*buffer, *offset, *format));
                Ok(())
            }
            RenderCommand::BindResources { .. } => anyhow::bail!(
                "RenderCommand::BindResources must be lowered before Metal record; \
                 use frame_table::prepare_render_commands or lower_render_pass_commands"
            ),
            RenderCommand::BindResourcesRaw {
                indices,
                user,
                frame_table_base,
            } => self.bind_resources_raw(indices, user, *frame_table_base),
            RenderCommand::BindResourcesTyped { .. } => anyhow::bail!(
                "BindResourcesTyped in frame-table path: \
                 use frame_table::lower_render_pass_commands or prepare_render_commands"
            ),
            RenderCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                if *first_instance != 0 {
                    tracing::warn!("Metal backend: first_instance != 0 not supported");
                }
                // SAFETY: the encoder is open on this command buffer and used by one thread; indices
                // and offsets lie within the resource sizes checked by the caller; referenced
                // resources are retained by the resource tables until the timeline value
                // completes.
                unsafe { self.encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(self.primitive_type, mtl::ns_uint(*first_vertex), mtl::ns_uint(*vertex_count), mtl::ns_uint(*instance_count)); }
                Ok(())
            }
            RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                if *first_instance != 0 || *base_vertex != 0 {
                    tracing::warn!("Metal backend: first_instance/base_vertex != 0 not supported");
                }
                self.draw_indexed(*index_count, *instance_count, *first_index);
                Ok(())
            }
            RenderCommand::DispatchMesh { x, y, z } => self.dispatch_mesh(*x, *y, *z),
        }
    }

    fn set_pipeline(&mut self, handle: PipelineHandle) -> Result<()> {
        let Some(pipeline) = self.pipelines.get(&handle) else {
            return Ok(());
        };
        if pipeline.is_mesh {
            super::objc_catch::catch_objc("set_render_pipeline_state(mesh)", || {
                self.encoder.setRenderPipelineState(&pipeline.pipeline);
            })?;
        } else {
            self.encoder.setRenderPipelineState(&pipeline.pipeline);
        }
        self.primitive_type = pipeline.primitive_type;
        self.is_mesh = pipeline.is_mesh;
        self.object_threadgroup = pipeline.object_threadgroup;
        self.mesh_threadgroup = pipeline.mesh_threadgroup;
        if let Some(ds) = &pipeline.depth_stencil {
            self.encoder.setDepthStencilState(Some(ds.as_ref()));
        }
        Ok(())
    }

    fn set_vertex_buffer(&self, slot: u32, buffer: BufferHandle, offset: u64) {
        let Some(buf) = self.buffers.get(&buffer) else {
            tracing::error!(
                "SetVertexBuffer: buffer handle {buffer} not found; vertex binding will be missing"
            );
            return;
        };
        let metal_slot = u64::from(slot) + super::types::VERTEX_BUFFER_START_SLOT;
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { self.encoder
            .setVertexBuffer_offset_atIndex(Some(buf.buffer.as_ref()), mtl::ns_uint(offset), mtl::ns_uint(metal_slot)) };
    }

    fn bind_resources_raw(
        &self,
        indices: &[u32],
        user: &[u32],
        frame_table_base: u32,
    ) -> Result<()> {
        anyhow::ensure!(
            indices.is_empty(),
            "BindResourcesRaw with indices in frame-table path: \
             use frame_table::prepare_render_commands or lower_render_pass_commands"
        );
        let absolute_base = self.prologue_row.unwrap_or(0)
            * crate::frame_table::FRAME_TABLE_ROW_STRIDE
            + frame_table_base;
        let mut layout = PushLayout::default();
        shared::fill_frame_table_dispatch(&mut layout, absolute_base, user);
        shared::set_frame_table_slots(
            &mut layout,
            crate::frame_table::FRAME_TABLE_SELECTOR_SLOT,
            crate::frame_table::FRAME_TABLE_DEVICE_SLOT,
        );
        bind_push_bytes(self.encoder, layout.as_bytes(), self.is_mesh)
    }

    fn draw_indexed(&self, index_count: u32, instance_count: u32, first_index: u32) {
        let Some((buffer_handle, offset, format)) = self.index_buffer else {
            return;
        };
        let Some(buf) = self.buffers.get(&buffer_handle) else {
            tracing::error!(
                "DrawIndexed: index buffer handle {buffer_handle} not found; draw call skipped"
            );
            return;
        };
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { self.encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(self.primitive_type, mtl::ns_uint(index_count), index_format_to_mtl(format), &buf.buffer, mtl::ns_uint(offset + u64::from(first_index) * u64::from(format.size())), mtl::ns_uint(instance_count)); }
    }

    fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> Result<()> {
        anyhow::ensure!(
            self.is_mesh,
            "DispatchMesh requires a mesh pipeline (set_mesh_pipeline)"
        );
        super::objc_catch::catch_objc("draw_mesh_threadgroups", || {
            self.encoder.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(mtl::MTLSize {
                    width: x as usize,
                    height: y as usize,
                    depth: z as usize,
                }, self.object_threadgroup, self.mesh_threadgroup);
        })?;
        Ok(())
    }
}

/// Record render commands into a Metal render command encoder.
pub(super) fn record(
    encoder: &mtl::RenderCommandEncoderRef,
    commands: &[RenderCommand],
    pipelines: &HashMap<PipelineHandle, PipelineState>,
    buffers: &HashMap<BufferHandle, super::types::BufferState>,
    prologue_row: Option<u32>,
) -> Result<()> {
    let mut recorder = RenderRecorder {
        encoder,
        pipelines,
        buffers,
        prologue_row,
        index_buffer: None,
        primitive_type: MTLPrimitiveType::Triangle,
        is_mesh: false,
        object_threadgroup: mtl::MTLSize {
            width: 0,
            height: 0,
            depth: 0,
        },
        mesh_threadgroup: mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    commands.iter().try_for_each(|cmd| recorder.record(cmd))
}

/// Create a render pass descriptor for the given color attachments (pass slot order).
/// Returns a reference from the autorelease pool (valid until pool drains).
/// Fails when the descriptor lacks a requested color or depth attachment slot.
pub(super) fn create_render_pass<'a>(
    colors: &[(
        &mtl::TextureRef,
        Option<&mtl::TextureRef>,
        crate::types::ColorPassOps,
    )],
    depth_texture: Option<&mtl::TextureRef>,
    clear_depth: Option<f32>,
) -> Result<&'a mtl::RenderPassDescriptorRef> {
    use crate::types::{LoadOp, StoreOp};
    let descriptor = mtl::MTLRenderPassDescriptor::new();

    for (slot, (texture, resolve, ops)) in colors.iter().enumerate() {
        // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
        let color_attachment = unsafe { descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(mtl::ns_uint(slot)) };
        color_attachment.setTexture(Some(texture.as_ref()));

        match ops.load {
            LoadOp::Clear(color) => {
                color_attachment.setLoadAction(mtl::MTLLoadAction::Clear);
                color_attachment.setClearColor(mtl::MTLClearColor {
                    red: f64::from(color.r),
                    green: f64::from(color.g),
                    blue: f64::from(color.b),
                    alpha: f64::from(color.a),
                });
            }
            LoadOp::Load => color_attachment.setLoadAction(mtl::MTLLoadAction::Load),
            LoadOp::Discard => color_attachment.setLoadAction(mtl::MTLLoadAction::DontCare),
        }
        color_attachment.setResolveTexture(*resolve);
        color_attachment.setStoreAction(match (ops.store, resolve) {
            (StoreOp::Store, None) => mtl::MTLStoreAction::Store,
            (StoreOp::Discard, None) => mtl::MTLStoreAction::DontCare,
            (StoreOp::Store, Some(_)) => mtl::MTLStoreAction::StoreAndMultisampleResolve,
            (StoreOp::Discard, Some(_)) => mtl::MTLStoreAction::MultisampleResolve,
        });
    }

    if let Some(depth) = depth_texture {
        let depth_attachment = descriptor.depthAttachment().context(
            "Metal render pass descriptor must have a depth attachment when depth texture is set",
        )?;
        depth_attachment.setTexture(Some(depth.as_ref()));
        if let Some(depth_value) = clear_depth {
            depth_attachment.setLoadAction(mtl::MTLLoadAction::Clear);
            depth_attachment.setClearDepth(f64::from(depth_value));
        } else {
            depth_attachment.setLoadAction(mtl::MTLLoadAction::Load);
        }
        depth_attachment.setStoreAction(mtl::MTLStoreAction::Store);
    }

    Ok(descriptor)
}

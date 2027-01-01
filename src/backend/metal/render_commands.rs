use super::super::shared;
use super::super::{
    AccelerationStructureHandle, BufferHandle, DeviceHandle, PipelineHandle, RenderCommand,
};
use super::mtl;
use super::types::{
    AccelState, LogicalDevice, PipelineState, PushLayout, RESOURCE_SLOT_BUFFER, TextureState,
};
use super::utils::index_format_to_mtl;
use crate::sync::MutexExt;
use crate::types::IndexFormat;
use anyhow::{Context, Result};
use mtl::MTLPrimitiveType;
use mtl::MTLRenderCommandEncoder as _;
use mtl::MTLTexture as _;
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
    // Vertex is bound unconditionally: a pass may mix mesh dispatch with
    // ordinary draws, and the vertex shader reads the same argument buffer.
    unsafe {
        encoder.setVertexBuffer_offset_atIndex(Some(argument_buffer), 0, 0);
        encoder.setFragmentBuffer_offset_atIndex(Some(argument_buffer), 0, 0);
    }
    if is_mesh {
        super::objc_catch::catch_objc("set_mesh_buffer(0)", || unsafe {
            encoder.setMeshBuffer_offset_atIndex(Some(argument_buffer), 0, 0);
        })?;
        super::objc_catch::catch_objc("set_object_buffer(0)", || unsafe {
            encoder.setObjectBuffer_offset_atIndex(Some(argument_buffer), 0, 0);
        })?;
    }
    Ok(())
}

fn bind_push_bytes(
    encoder: &mtl::RenderCommandEncoderRef,
    layout_bytes: &[u8],
    is_mesh: bool,
) -> Result<()> {
    // Vertex likewise: `is_mesh` tracks the current pipeline, so a bind
    // recorded under a mesh pipeline must still serve a later ordinary draw.
    unsafe {
        encoder.setVertexBytes_length_atIndex(
            std::ptr::NonNull::from(layout_bytes).cast(),
            mtl::ns_uint(layout_bytes.len()),
            mtl::ns_uint(RESOURCE_SLOT_BUFFER),
        );
        encoder.setFragmentBytes_length_atIndex(
            std::ptr::NonNull::from(layout_bytes).cast(),
            mtl::ns_uint(layout_bytes.len()),
            mtl::ns_uint(RESOURCE_SLOT_BUFFER),
        );
    }
    if is_mesh {
        super::objc_catch::catch_objc("set_mesh_bytes", || unsafe {
            encoder.setMeshBytes_length_atIndex(
                std::ptr::NonNull::from(layout_bytes).cast(),
                mtl::ns_uint(layout_bytes.len()),
                mtl::ns_uint(RESOURCE_SLOT_BUFFER),
            );
        })?;
        super::objc_catch::catch_objc("set_object_bytes", || unsafe {
            encoder.setObjectBytes_length_atIndex(
                std::ptr::NonNull::from(layout_bytes).cast(),
                mtl::ns_uint(layout_bytes.len()),
                mtl::ns_uint(RESOURCE_SLOT_BUFFER),
            );
        })?;
    }
    Ok(())
}

pub(super) fn declare_pass_resources(
    encoder: &mtl::RenderCommandEncoderRef,
    logical_device: &LogicalDevice,
    buffers: &HashMap<BufferHandle, super::types::BufferState>,
    textures: &HashMap<super::super::TextureHandle, TextureState>,
    accels: &HashMap<AccelerationStructureHandle, AccelState>,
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
                    encoder.useResource_usage_stages(
                        mtl::as_resource(&*buf_state.buffer),
                        mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write,
                        render_stages,
                    );
                }
            }
            declare_render_textures(encoder, textures, device_handle, render_stages);
            declare_render_accels(encoder, accels, device_handle, render_stages);
            encoder.useResource_usage_stages(
                mtl::as_resource(ft.table_buffer()),
                mtl::MTLResourceUsage::Read,
                render_stages,
            );
            encoder.useResource_usage_stages(
                mtl::as_resource(ft.selector_buffer()),
                mtl::MTLResourceUsage::Read,
                render_stages,
            );
            encoder.useResource_usage_stages(
                mtl::as_resource(&**logical_device.gpu_argument_buffer()),
                mtl::MTLResourceUsage::Read,
                render_stages,
            );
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
                encoder.useResource_usage_stages(
                    mtl::as_resource(&*buf_state.buffer),
                    mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write,
                    render_stages,
                );
            }
        }
        declare_render_textures(encoder, textures, device_handle, render_stages);
        declare_render_accels(encoder, accels, device_handle, render_stages);
        {
            let ft = logical_device.frame_table.lock_unpoisoned();
            encoder.useResource_usage_stages(
                mtl::as_resource(ft.table_buffer()),
                mtl::MTLResourceUsage::Read,
                render_stages,
            );
            encoder.useResource_usage_stages(
                mtl::as_resource(ft.selector_buffer()),
                mtl::MTLResourceUsage::Read,
                render_stages,
            );
        }
        encoder.useResource_usage_stages(
            mtl::as_resource(&**logical_device.gpu_argument_buffer()),
            mtl::MTLResourceUsage::Read,
            render_stages,
        );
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
        encoder.useResource_usage_stages(
            mtl::as_resource(&*tex_state.texture),
            usage,
            render_stages,
        );
        // Mip views are separate MTLTexture resources; the parent
        // declaration does not make them resident (see residency.rs).
        for view in &tex_state.storage_views {
            encoder.useResource_usage_stages(
                mtl::as_resource(&**view),
                mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write,
                render_stages,
            );
        }
    }
}

/// Inline ray query in vertex/fragment/mesh/object stages reads the AS
/// through the argument buffer; without `useResource` it is not resident
/// (compute declares every accel the same way, see residency.rs).
fn declare_render_accels(
    encoder: &mtl::RenderCommandEncoderRef,
    accels: &HashMap<AccelerationStructureHandle, AccelState>,
    device_handle: DeviceHandle,
    render_stages: mtl::MTLRenderStages,
) {
    for accel_state in accels.values() {
        if accel_state.device_handle != device_handle {
            continue;
        }
        encoder.useResource_usage_stages(
            mtl::as_resource(&*accel_state.accel),
            mtl::MTLResourceUsage::Read,
            render_stages,
        );
    }
}

struct RenderRecorder<'a> {
    encoder: &'a mtl::RenderCommandEncoderRef,
    pipelines: &'a HashMap<PipelineHandle, PipelineState>,
    buffers: &'a HashMap<BufferHandle, super::types::BufferState>,
    prologue_row: Option<u32>,
    index_buffer: Option<(BufferHandle, u64, IndexFormat)>,
    vertex_buffer: Option<(BufferHandle, u64)>,
    vertex_stride: u32,
    pipeline_bound: bool,
    primitive_type: MTLPrimitiveType,
    is_mesh: bool,
    object_threadgroup: mtl::MTLSize,
    mesh_threadgroup: mtl::MTLSize,
}

impl RenderRecorder<'_> {
    fn record(&mut self, cmd: &RenderCommand) -> Result<()> {
        match cmd {
            RenderCommand::ClearDepth(_) => Ok(()),
            RenderCommand::SetScissorRect {
                x,
                y,
                width,
                height,
            } => {
                self.encoder.setScissorRect(mtl::MTLScissorRect {
                    x: mtl::ns_uint(*x),
                    y: mtl::ns_uint(*y),
                    width: mtl::ns_uint(*width),
                    height: mtl::ns_uint(*height),
                });
                Ok(())
            }
            RenderCommand::SetPipeline(handle) | RenderCommand::SetMeshPipeline(handle) => {
                self.set_pipeline(*handle)
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
            } => self.set_vertex_buffer(*slot, *buffer, *offset),
            RenderCommand::SetIndexBuffer {
                buffer,
                offset,
                format,
            } => self.set_index_buffer(*buffer, *offset, *format),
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
            } => self.draw(
                *vertex_count,
                *instance_count,
                *first_vertex,
                *first_instance,
            ),
            RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => self.draw_indexed(
                *index_count,
                *instance_count,
                *first_index,
                *base_vertex,
                *first_instance,
            ),
            RenderCommand::DispatchMesh { x, y, z } => self.dispatch_mesh(*x, *y, *z),
        }
    }

    fn set_pipeline(&mut self, handle: PipelineHandle) -> Result<()> {
        let pipeline = self
            .pipelines
            .get(&handle)
            .ok_or_else(|| anyhow::anyhow!("SetPipeline: pipeline handle {handle} not found"))?;
        if pipeline.is_mesh {
            super::objc_catch::catch_objc("set_render_pipeline_state(mesh)", || {
                self.encoder.setRenderPipelineState(&pipeline.pipeline);
            })?;
        } else {
            self.encoder.setRenderPipelineState(&pipeline.pipeline);
        }
        self.primitive_type = pipeline.primitive_type;
        self.vertex_stride = pipeline.vertex_stride;
        self.pipeline_bound = true;
        self.is_mesh = pipeline.is_mesh;
        self.object_threadgroup = pipeline.object_threadgroup;
        self.mesh_threadgroup = pipeline.mesh_threadgroup;
        // Always set: pipelines without depth state carry an explicit
        // Always/no-write state, so switching away from a depth pipeline
        // cannot leave its test/write enabled.
        self.encoder
            .setDepthStencilState(Some(pipeline.depth_stencil.as_ref()));
        Ok(())
    }

    fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferHandle, offset: u64) -> Result<()> {
        // The pipeline vertex descriptor names exactly one interleaved
        // buffer at VERTEX_BUFFER_START_SLOT; any other API slot would
        // bind where no layout reads it (and slot >= 29 exceeds the
        // 31-entry vertex buffer table).
        anyhow::ensure!(
            slot == 0,
            "SetVertexBuffer: Metal supports only vertex buffer slot 0, got {slot}"
        );
        let buf = self
            .buffers
            .get(&buffer)
            .ok_or_else(|| anyhow::anyhow!("SetVertexBuffer: buffer handle {buffer} not found"))?;
        anyhow::ensure!(
            offset <= buf.size,
            "SetVertexBuffer: offset {offset} exceeds buffer size {}",
            buf.size
        );
        anyhow::ensure!(
            offset.is_multiple_of(4),
            "SetVertexBuffer: offset {offset} is not 4-byte aligned"
        );
        unsafe {
            self.encoder.setVertexBuffer_offset_atIndex(
                Some(buf.buffer.as_ref()),
                mtl::ns_uint(offset),
                mtl::ns_uint(super::types::VERTEX_BUFFER_START_SLOT),
            );
        };
        self.vertex_buffer = Some((buffer, offset));
        Ok(())
    }

    fn set_index_buffer(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        format: IndexFormat,
    ) -> Result<()> {
        let buf = self
            .buffers
            .get(&buffer)
            .ok_or_else(|| anyhow::anyhow!("SetIndexBuffer: buffer handle {buffer} not found"))?;
        anyhow::ensure!(
            offset <= buf.size,
            "SetIndexBuffer: offset {offset} exceeds buffer size {}",
            buf.size
        );
        anyhow::ensure!(
            offset.is_multiple_of(u64::from(format.size())),
            "SetIndexBuffer: offset {offset} is not aligned to the index size {}",
            format.size()
        );
        self.index_buffer = Some((buffer, offset, format));
        Ok(())
    }

    fn draw(
        &self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Result<()> {
        anyhow::ensure!(self.pipeline_bound, "Draw before SetPipeline");
        if vertex_count == 0 || instance_count == 0 {
            return Ok(());
        }
        if self.vertex_stride > 0 {
            let (buffer, offset) = self
                .vertex_buffer
                .context("Draw with a vertex layout but no vertex buffer bound")?;
            let buf = self
                .buffers
                .get(&buffer)
                .ok_or_else(|| anyhow::anyhow!("Draw: vertex buffer handle {buffer} not found"))?;
            let end_vertex = u64::from(first_vertex) + u64::from(vertex_count);
            let required = offset
                .checked_add(end_vertex * u64::from(self.vertex_stride))
                .context("Draw: vertex range overflow")?;
            anyhow::ensure!(
                required <= buf.size,
                "Draw: vertices {first_vertex}..{end_vertex} at stride {} need {required}                  bytes from offset {offset}, buffer is {} bytes",
                self.vertex_stride,
                buf.size
            );
        }
        unsafe {
            self.encoder
                .drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    self.primitive_type,
                    mtl::ns_uint(first_vertex),
                    mtl::ns_uint(vertex_count),
                    mtl::ns_uint(instance_count),
                    mtl::ns_uint(first_instance),
                );
        }
        Ok(())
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

    fn draw_indexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Result<()> {
        anyhow::ensure!(self.pipeline_bound, "DrawIndexed before SetPipeline");
        if index_count == 0 || instance_count == 0 {
            return Ok(());
        }
        let (buffer_handle, offset, format) = self
            .index_buffer
            .context("DrawIndexed with no index buffer bound")?;
        let buf = self.buffers.get(&buffer_handle).ok_or_else(|| {
            anyhow::anyhow!("DrawIndexed: index buffer handle {buffer_handle} not found")
        })?;
        let byte_offset = offset + u64::from(first_index) * u64::from(format.size());
        let required = byte_offset + u64::from(index_count) * u64::from(format.size());
        anyhow::ensure!(
            required <= buf.size,
            "DrawIndexed: indices {first_index}..{} need {required} bytes, buffer is {} bytes",
            u64::from(first_index) + u64::from(index_count),
            buf.size
        );
        unsafe {
            self.encoder
                .drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                    self.primitive_type,
                    mtl::ns_uint(index_count),
                    index_format_to_mtl(format),
                    &buf.buffer,
                    mtl::ns_uint(byte_offset),
                    mtl::ns_uint(instance_count),
                    base_vertex as isize,
                    mtl::ns_uint(first_instance),
                );
        }
        Ok(())
    }

    fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> Result<()> {
        anyhow::ensure!(
            self.is_mesh,
            "DispatchMesh requires a mesh pipeline (set_mesh_pipeline)"
        );
        if x == 0 || y == 0 || z == 0 {
            return Ok(());
        }
        super::objc_catch::catch_objc("draw_mesh_threadgroups", || {
            self.encoder
                .drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                    mtl::MTLSize {
                        width: x as usize,
                        height: y as usize,
                        depth: z as usize,
                    },
                    self.object_threadgroup,
                    self.mesh_threadgroup,
                );
        })?;
        Ok(())
    }
}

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
        vertex_buffer: None,
        vertex_stride: 0,
        pipeline_bound: false,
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

/// Render pass descriptor for `attachments` in pass-slot order.
pub(super) fn create_render_pass(
    colors: &[(
        &mtl::TextureRef,
        Option<&mtl::TextureRef>,
        crate::types::ColorPassOps,
    )],
    depth_texture: Option<&mtl::TextureRef>,
    clear_depth: Option<f32>,
) -> Result<mtl::RenderPassDescriptor> {
    use crate::types::{LoadOp, StoreOp};
    anyhow::ensure!(
        colors.len() <= crate::types::MAX_COLOR_TARGETS,
        "color attachment count {} exceeds Metal limit {}",
        colors.len(),
        crate::types::MAX_COLOR_TARGETS
    );
    let descriptor = mtl::MTLRenderPassDescriptor::new();

    for (slot, (texture, resolve, ops)) in colors.iter().enumerate() {
        let color_attachment = unsafe {
            descriptor
                .colorAttachments()
                .objectAtIndexedSubscript(mtl::ns_uint(slot))
        };
        color_attachment.setTexture(Some(*texture));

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
        let depth_attachment = descriptor.depthAttachment();
        depth_attachment.setTexture(Some(depth));
        if let Some(depth_value) = clear_depth {
            depth_attachment.setLoadAction(mtl::MTLLoadAction::Clear);
            depth_attachment.setClearDepth(f64::from(depth_value));
        } else {
            depth_attachment.setLoadAction(mtl::MTLLoadAction::Load);
        }
        depth_attachment.setStoreAction(mtl::MTLStoreAction::Store);
        // Combined depth/stencil formats need the stencil attachment set
        // to the same texture or validation rejects the pass.
        if matches!(
            depth.pixelFormat(),
            mtl::MTLPixelFormat::Depth32Float_Stencil8
                | mtl::MTLPixelFormat::Depth24Unorm_Stencil8
                | mtl::MTLPixelFormat::Stencil8
        ) {
            let stencil_attachment = descriptor.stencilAttachment();
            stencil_attachment.setTexture(Some(depth));
            stencil_attachment.setLoadAction(mtl::MTLLoadAction::Load);
            stencil_attachment.setStoreAction(mtl::MTLStoreAction::Store);
        }
    }

    Ok(descriptor)
}

//! Command-buffer recording shared by the compute-only and graph submit paths.

use super::super::types::{SharedLogicalDevice, TextureState};
use super::super::{RayTracingPipelineHandle, RenderTargetHandle, TextureHandle};
use super::upload_staging::StagedUploads;
use super::{
    Arc, BufferHandle, CheckedSpan, ComputePipelineHandle, Context, GpuCommand, GraphCommand,
    MutexExt, PushLayout, RenderCommand, ResourceBarrier, Result, RwLockExt, SubmitSync,
    VulkanGpuProfilePool, VulkanSubmitScope, buffer_stride_for_bindless_index, read_u32_ne,
    record_legacy_acquire_barrier, record_legacy_release_barrier, record_resource_barriers,
    record_transfer_write_visible_barrier, sat_u32, shared, tracy_zone,
};
use crate::backend::vulkan::sys;
use crate::backend::{AccelBuildCommand, TextureCopyFootprint, TextureRegion};
use crate::types::ColorPassOps;

/// Command buffer recorded by [`GpuCommandRecorder::finish`] plus the state its submit needs.
pub(super) struct RecordedCommands<'a> {
    pub(super) cmd: sys::CommandBuffer,
    pub(super) on_graphics_queue: bool,
    pub(super) belt_idx: usize,
    pub(super) row_guard: super::super::frame_table::RowReservation<'a>,
    pub(super) accel_uploads: Vec<super::super::accel::AccelUpload>,
}

/// Records [`GpuCommand`]s and offscreen render passes into one command buffer.
///
/// `'a` is the borrow of the submit scope; `'u` is the borrow of the staged uploads and GPU
/// profile pool, which the submit consumes after [`Self::finish`].
pub(super) struct GpuCommandRecorder<'a, 's, 'u> {
    scope: &'a VulkanSubmitScope<'s>,
    logical_device: &'a SharedLogicalDevice,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
    /// Layout checks applied to raw bindings; empty on the graph path, which does not validate them.
    raw_binding_validation: crate::validation_env::Validation,
    vk_gpu_profile: Option<&'u VulkanGpuProfilePool>,
    belt_slices: &'u [(sys::Buffer, u64)],
    texture_upload_scratch: &'u [super::super::texture::ComputeTextureScratch],
    current_pipeline: Option<ComputePipelineHandle>,
    current_rt: Option<RayTracingPipelineHandle>,
    vk_dispatch_idx: usize,
    belt_idx: usize,
    texture_upload_idx: usize,
    accel_uploads: Vec<super::super::accel::AccelUpload>,
    frame_table_prologue_in_cb: bool,
    frame_table_row: Option<u32>,
    row_guard: super::super::frame_table::RowReservation<'a>,
}

/// Single-mip, single-layer color subresource: the only shape render-target copies use.
const COLOR_LAYERS: sys::VkImageSubresourceLayers = sys::VkImageSubresourceLayers {
    aspectMask: sys::ImageAspect::COLOR.bits(),
    mipLevel: 0,
    baseArrayLayer: 0,
    layerCount: 1,
};

/// Layout to record an image copy source in: the tracked layout when it is
/// copy-valid, else `GENERAL` (the historical assumption).
const fn copy_src_layout(tracked: sys::VkImageLayout) -> sys::VkImageLayout {
    match tracked {
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        | sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => tracked,
        _ => sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
    }
}

/// Layout to record an image copy destination in (see [`copy_src_layout`]).
const fn copy_dst_layout(tracked: sys::VkImageLayout) -> sys::VkImageLayout {
    match tracked {
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        | sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => tracked,
        _ => sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
    }
}

/// Vulkan objects of a render-target color copy, resolved from the resource tables.
struct RenderTargetCopy {
    src_image: sys::Image,
    /// Layout the source rests in outside the copy; restored afterwards.
    src_layout: sys::VkImageLayout,
    dst_image: sys::Image,
    /// Layout to record the destination copy in (tracked, copy-valid).
    dst_layout: sys::VkImageLayout,
    extent: sys::VkExtent3D,
}

impl RenderTargetCopy {
    /// Layout transition of the source image.
    fn src_barrier(
        &self,
        old: sys::VkImageLayout,
        new: sys::VkImageLayout,
    ) -> sys::VkImageMemoryBarrier2 {
        sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
            srcAccessMask: sys::AccessFlags2::MEMORY_WRITE.bits(),
            dstStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
            dstAccessMask: (sys::AccessFlags2::MEMORY_READ | sys::AccessFlags2::MEMORY_WRITE)
                .bits(),
            oldLayout: old,
            newLayout: new,
            image: self.src_image.raw(),
            subresourceRange: TextureState::full_range()
        })
    }

    /// Whole-image copy region from the origin of the source to the origin of the destination.
    const fn region(&self) -> sys::VkImageCopy {
        sys::VkImageCopy {
            srcSubresource: COLOR_LAYERS,
            srcOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: COLOR_LAYERS,
            dstOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            extent: self.extent,
        }
    }
}

impl<'a, 's, 'u> GpuCommandRecorder<'a, 's, 'u> {
    /// Recorder for a compute-only submission on the context queue.
    pub(super) fn for_compute(
        scope: &'a VulkanSubmitScope<'s>,
        cmd: sys::CommandBuffer,
        vk_gpu_profile: Option<&'u VulkanGpuProfilePool>,
        uploads: &'u StagedUploads,
    ) -> Result<Self> {
        Self::new(
            scope,
            cmd,
            false,
            scope.view.validation,
            vk_gpu_profile,
            uploads,
        )
    }

    /// Recorder for a graph submission; `on_graphics_queue` selects the device graphics queue.
    pub(super) fn for_graph(
        scope: &'a VulkanSubmitScope<'s>,
        cmd: sys::CommandBuffer,
        on_graphics_queue: bool,
        vk_gpu_profile: Option<&'u VulkanGpuProfilePool>,
        uploads: &'u StagedUploads,
    ) -> Result<Self> {
        Self::new(
            scope,
            cmd,
            on_graphics_queue,
            crate::validation_env::Validation::empty(),
            vk_gpu_profile,
            uploads,
        )
    }

    fn new(
        scope: &'a VulkanSubmitScope<'s>,
        cmd: sys::CommandBuffer,
        on_graphics_queue: bool,
        raw_binding_validation: crate::validation_env::Validation,
        vk_gpu_profile: Option<&'u VulkanGpuProfilePool>,
        uploads: &'u StagedUploads,
    ) -> Result<Self> {
        let logical_device = scope
            .view
            .devices
            .get(&scope.device_handle)
            .context("Invalid device handle")?;
        Ok(Self {
            scope,
            logical_device,
            cmd,
            on_graphics_queue,
            raw_binding_validation,
            vk_gpu_profile,
            belt_slices: &uploads.belt_slices,
            texture_upload_scratch: &uploads.texture_scratch,
            current_pipeline: None,
            current_rt: None,
            vk_dispatch_idx: 0,
            belt_idx: 0,
            texture_upload_idx: 0,
            accel_uploads: Vec::new(),
            frame_table_prologue_in_cb: false,
            frame_table_row: None,
            row_guard: super::super::frame_table::RowReservation::new(&scope.frame_table),
        })
    }

    /// Emits the acquire barrier, binds the bindless and ray-tracing descriptor sets, and resets
    /// the GPU profile query pool.
    pub(super) fn begin(&self, sync: Option<&SubmitSync>) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        if SubmitSync::use_legacy_acquire_from(sync) {
            record_legacy_acquire_barrier(&logical_device.device, cmd, self.on_graphics_queue);
        }
        unsafe {
            if let (Some(bindless_set), Some(bindless_layout)) = (
                logical_device.bindless_descriptor_set,
                logical_device.bindless_pipeline_layout,
            ) {
                logical_device.device.cmd_bind_descriptor_sets(
                    cmd,
                    sys::VkPipelineBindPoint::PIPELINE_BIND_POINT_COMPUTE,
                    bindless_layout,
                    0,
                    std::slice::from_ref(&bindless_set),
                    &[],
                );
            }
        }
        super::super::rt_pipeline::bind_rt_descriptor_set(logical_device, cmd);
        if let Some(prof) = self.vk_gpu_profile {
            unsafe {
                logical_device
                    .device
                    .cmd_reset_query_pool(cmd, prof.pool, 0, prof.query_count);
                crate::backend::vulkan::utils::log_failed(
                    logical_device.device.cmd_write_timestamp2(
                        cmd,
                        sys::PipelineStageFlags2::TOP_OF_PIPE,
                        prof.pool,
                        0,
                    ),
                    "cmd_write_timestamp2",
                );
            }
        }
    }

    /// Records one compute, transfer, barrier, or ray-tracing command.
    pub(super) fn record_gpu_command(&mut self, command: &GpuCommand) -> Result<()> {
        match command {
            GpuCommand::FrameTableStaging { data } => self.frame_table_staging(data)?,
            GpuCommand::SetPipeline(handle) => self.set_pipeline((handle,)),
            GpuCommand::BindResourcesRaw {
                indices: raw_indices,
                user: raw_user,
                frame_table_base,
            } => self.bind_resources_raw((raw_indices, raw_user, frame_table_base))?,
            GpuCommand::Dispatch {
                label: _label,
                workgroups_x,
                workgroups_y,
                workgroups_z,
            } => self.dispatch((workgroups_x, workgroups_y, workgroups_z)),
            GpuCommand::DispatchBatch {
                label: _,
                arg_data,
                count,
            } => self.dispatch_batch((arg_data, count))?,
            GpuCommand::DispatchIndirect {
                label: _label,
                buffer,
                offset,
            } => self.dispatch_indirect((buffer, offset))?,
            GpuCommand::BuildAccelerationStructure(build) => {
                self.build_acceleration_structure(build)?;
            }
            GpuCommand::SetRayTracingPipeline(handle) => self.set_ray_tracing_pipeline((handle,)),
            GpuCommand::TraceRays {
                width,
                height,
                depth,
                ..
            } => self.trace_rays((width, height, depth))?,
            GpuCommand::ResourceBarrier(barriers) => self.resource_barrier(barriers),
            // Declaration marker only; the queue inserts any needed explicit
            // barriers ahead of it, so there is nothing to record.
            GpuCommand::DeclaredUses(_) => {}
            GpuCommand::ClearBuffer {
                buffer,
                offset,
                size,
            } => self.clear_buffer((buffer, offset, size))?,
            GpuCommand::WriteBuffer {
                buffer: buf_handle,
                offset,
                data,
            } => self.write_buffer((buf_handle, offset, data))?,
            GpuCommand::WriteTexture { .. }
            | GpuCommand::WriteTextureRegion { .. }
            | GpuCommand::CopyBufferToTexture { .. } => self.write_texture()?,
            GpuCommand::CopyTexture { src, dst } => self.copy_texture((src, dst))?,
            GpuCommand::CopyTextureRegion {
                src,
                src_region,
                dst,
                dst_region,
            } => self.copy_texture_region((src, src_region, dst, dst_region))?,
            GpuCommand::CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => self.copy_buffer((src, src_offset, dst, dst_offset, size))?,
            GpuCommand::CopyToCpuReadableTwin { .. } => {
                anyhow::bail!("CopyToCpuReadableTwin is DX12-only")
            }
            GpuCommand::CopyTextureToReadback { src, dst, layout } => {
                self.copy_texture_to_readback((src, dst, layout))?;
            }
            GpuCommand::CopyRenderTarget { src, dst } => self.copy_render_target((src, dst))?,
        }
        Ok(())
    }

    /// Records the frame-table prologue and reserves its row.
    fn frame_table_staging(&mut self, data: &Arc<[u32]>) -> Result<()> {
        self.frame_table_prologue_in_cb = true;
        let row = super::super::frame_table::record_prologue(
            self.scope.view.contexts,
            self.scope.ctx,
            super::super::frame_table::PrologueRecording {
                frame_table: &self.scope.frame_table,
                buffers: self.scope.view.buffers,
                ld: self.logical_device,
                cmd: self.cmd,
                on_graphics_queue: self.on_graphics_queue,
            },
            data,
        )?;
        self.frame_table_row = Some(row);
        self.row_guard.set(row);
        Ok(())
    }

    fn set_pipeline(&mut self, (handle,): (&ComputePipelineHandle,)) {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let compute_pipelines = &view.compute_pipelines;
        let _tz = tracy_zone!("vk.set_pipeline");
        if let Some(pipeline_state) = compute_pipelines.read_unpoisoned().entries.get(handle) {
            unsafe {
                logical_device.device.cmd_bind_pipeline(
                    cmd,
                    sys::VkPipelineBindPoint::PIPELINE_BIND_POINT_COMPUTE,
                    pipeline_state.pipeline,
                );
            }
            self.current_pipeline = Some(*handle);
            self.current_rt = None;
        }
    }

    fn bind_resources_raw(
        &self,
        (raw_indices, raw_user, frame_table_base): (&Vec<u32>, &Vec<u32>, &u32),
    ) -> Result<()> {
        let scope = self.scope;
        let view = &self.scope.view;
        let device_handle = self.scope.device_handle;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let buffers = &view.buffers;
        let compute_pipelines = &view.compute_pipelines;
        let pipelines_read = compute_pipelines.read_unpoisoned();
        if let Some(pipeline) = self
            .current_pipeline
            .and_then(|h| pipelines_read.entries.get(&h))
        {
            crate::backend::with_layout_validation(self.raw_binding_validation, || {
                crate::backend::validate_raw_binding_strides(
                    raw_indices,
                    &pipeline.push_constant_categories,
                    &pipeline.binding_element_strides,
                    |idx, cat| {
                        buffer_stride_for_bindless_index(
                            &buffers.read_unpoisoned().entries,
                            device_handle,
                            idx,
                            cat,
                        )
                    },
                    &pipeline.shader_debug_name,
                )
            })?;
            let mut layout = PushLayout::default();
            shared::fill_frame_table_dispatch(&mut layout, *frame_table_base, raw_user);
            shared::set_frame_table_slots(
                &mut layout,
                scope.frame_table.selector_slot,
                scope.frame_table.table_slot,
            );
            unsafe {
                logical_device.device.cmd_push_constants(
                    cmd,
                    pipeline.layout,
                    sys::ShaderStage::ALL,
                    0,
                    layout.as_bytes(),
                );
            }
        } else if let Some(h) = self.current_rt {
            let rt_read = view.rt_pipelines.read_unpoisoned();
            if let Some(pipeline) = rt_read.entries.get(&h) {
                crate::backend::with_layout_validation(self.raw_binding_validation, || {
                    crate::backend::validate_raw_binding_strides(
                        raw_indices,
                        &pipeline.push_constant_categories,
                        &pipeline.binding_element_strides,
                        |idx, cat| {
                            buffer_stride_for_bindless_index(
                                &buffers.read_unpoisoned().entries,
                                device_handle,
                                idx,
                                cat,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )
                })?;
                let mut layout = PushLayout::default();
                shared::fill_frame_table_dispatch(&mut layout, *frame_table_base, raw_user);
                shared::set_frame_table_slots(
                    &mut layout,
                    scope.frame_table.selector_slot,
                    scope.frame_table.table_slot,
                );
                unsafe {
                    logical_device.device.cmd_push_constants(
                        cmd,
                        pipeline.layout,
                        sys::ShaderStage::ALL,
                        0,
                        layout.as_bytes(),
                    );
                }
            }
        }
        Ok(())
    }

    fn dispatch(&mut self, (workgroups_x, workgroups_y, workgroups_z): (&u32, &u32, &u32)) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let vk_gpu_profile = self.vk_gpu_profile;
        let _tz = tracy_zone!("vk.dispatch");
        unsafe {
            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                crate::backend::vulkan::utils::log_failed(
                    logical_device.device.cmd_write_timestamp2(
                        cmd,
                        sys::PipelineStageFlags2::TOP_OF_PIPE,
                        prof.pool,
                        base,
                    ),
                    "cmd_write_timestamp2",
                );
            }
            logical_device
                .device
                .cmd_dispatch(cmd, *workgroups_x, *workgroups_y, *workgroups_z);
            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                crate::backend::vulkan::utils::log_failed(
                    logical_device.device.cmd_write_timestamp2(
                        cmd,
                        sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                        prof.pool,
                        base + 1,
                    ),
                    "cmd_write_timestamp2",
                );
            }
            self.vk_dispatch_idx += 1;
        }
    }

    fn dispatch_batch(&mut self, (arg_data, count): (&Arc<[u8]>, &u32)) -> Result<()> {
        let scope = self.scope;
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let vk_gpu_profile = self.vk_gpu_profile;
        let compute_pipelines = &view.compute_pipelines;
        let _tz = tracy_zone!("vk.dispatch_batch");
        let push_size = std::mem::size_of::<crate::backend::shared::PushLayout>();
        let stride = crate::backend::shared::DISPATCH_BATCH_STRIDE;
        let pipelines_read = compute_pipelines.read_unpoisoned();
        let pipeline_layout = self
            .current_pipeline
            .and_then(|h| pipelines_read.entries.get(&h))
            .map(|p| p.layout);
        let mut patched_args = arg_data.to_vec();
        crate::backend::shared::patch_dispatch_batch_frame_table_slots(
            &mut patched_args,
            *count as usize,
            scope.frame_table.selector_slot,
            scope.frame_table.table_slot,
        );
        for i in 0..*count as usize {
            let base = i * stride;
            let layout_bytes = patched_args.span(base..base + push_size)?;
            let wg_off = base + push_size;
            let wg_x = read_u32_ne(arg_data, wg_off)?;
            let wg_y = read_u32_ne(arg_data, wg_off + 4)?;
            let wg_z = read_u32_ne(arg_data, wg_off + 8)?;
            unsafe {
                if let Some(layout) = pipeline_layout {
                    logical_device.device.cmd_push_constants(
                        cmd,
                        layout,
                        sys::ShaderStage::ALL,
                        0,
                        layout_bytes,
                    );
                }
                if let Some(prof) = vk_gpu_profile {
                    let q = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                    logical_device.device.cmd_write_timestamp2(
                        cmd,
                        sys::PipelineStageFlags2::TOP_OF_PIPE,
                        prof.pool,
                        q,
                    )?;
                }
                logical_device.device.cmd_dispatch(cmd, wg_x, wg_y, wg_z);
                if let Some(prof) = vk_gpu_profile {
                    let q = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                    logical_device.device.cmd_write_timestamp2(
                        cmd,
                        sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                        prof.pool,
                        q + 1,
                    )?;
                }
            }
            self.vk_dispatch_idx += 1;
        }
        Ok(())
    }

    fn dispatch_indirect(&mut self, (buffer, offset): (&BufferHandle, &u64)) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let vk_gpu_profile = self.vk_gpu_profile;
        let buffers = &view.buffers;
        let _tz = tracy_zone!("vk.dispatch_indirect");
        let vk_buf = buffers
            .read_unpoisoned()
            .entries
            .get(buffer)
            .context("DispatchIndirect: invalid buffer handle")?
            .buffer;
        unsafe {
            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::TOP_OF_PIPE,
                    prof.pool,
                    base,
                )?;
            }
            logical_device
                .device
                .cmd_dispatch_indirect(cmd, vk_buf, *offset);

            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    prof.pool,
                    base + 1,
                )?;
            }
        }
        self.vk_dispatch_idx += 1;
        Ok(())
    }

    fn build_acceleration_structure(&mut self, build: &AccelBuildCommand) -> Result<()> {
        let view = &self.scope.view;
        let device_handle = self.scope.device_handle;
        let cmd = self.cmd;
        super::super::accel::record_build(
            view,
            cmd,
            device_handle,
            build,
            &mut self.accel_uploads,
        )?;
        Ok(())
    }

    fn set_ray_tracing_pipeline(&mut self, (handle,): (&RayTracingPipelineHandle,)) {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        self.current_pipeline = None;
        self.current_rt = Some(*handle);
        let rt_read = view.rt_pipelines.read_unpoisoned();
        if let Some(ps) = rt_read.entries.get(handle) {
            super::super::rt_pipeline::bind_pipeline(logical_device, cmd, ps);
        }
    }

    fn trace_rays(&self, (width, height, depth): (&u32, &u32, &u32)) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let rt_read = view.rt_pipelines.read_unpoisoned();
        if let Some(h) = self.current_rt
            && let Some(ps) = rt_read.entries.get(&h)
        {
            super::super::rt_pipeline::cmd_trace_rays(
                logical_device,
                cmd,
                ps,
                *width,
                *height,
                *depth,
            )?;
        } else {
            eprintln!("DIAG TraceRays skipped: current_rt={:?}", self.current_rt);
        }
        drop(rt_read);
        Ok(())
    }

    fn resource_barrier(&self, barriers: &[ResourceBarrier]) {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.resource_barrier");
        record_resource_barriers(
            &logical_device.device,
            cmd,
            view,
            barriers,
            self.on_graphics_queue,
        );
    }

    fn clear_buffer(&self, (buffer, offset, size): (&BufferHandle, &u64, &u64)) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let buffers = &view.buffers;
        let _tz = tracy_zone!("vk.clear_buffer");
        let (vk_buf, buf_size) = buffers
            .read_unpoisoned()
            .entries
            .get(buffer)
            .map(|bs| (bs.buffer, bs.size))
            .context("ClearBuffer: invalid buffer handle")?;
        let clear_size = if *size == 0 {
            buf_size.saturating_sub(*offset)
        } else {
            *size
        };
        if clear_size > 0 {
            unsafe {
                logical_device
                    .device
                    .cmd_fill_buffer(cmd, vk_buf, *offset, clear_size, 0);
            }
            // Broad post-barrier: the cleared buffer may next be read by
            // compute / vertex / fragment shaders or as indirect / vertex /
            // index input, not only by compute.
            record_transfer_write_visible_barrier(
                &logical_device.device,
                cmd,
                self.on_graphics_queue,
                false,
            );
        }
        Ok(())
    }

    fn write_buffer(
        &mut self,
        (buf_handle, offset, data): (&BufferHandle, &u64, &Arc<[u8]>),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let belt_slices = self.belt_slices;
        let buffers = &view.buffers;
        let _tz = tracy_zone!("vk.write_buffer");
        let (is_storage, host_mapped, vk_buf) = buffers
            .read_unpoisoned()
            .entries
            .get(buf_handle)
            .map(|bs| {
                (
                    bs.state
                        .contains(super::super::types::BufferStateFlags::STORAGE),
                    bs.host_mapped,
                    bs.buffer,
                )
            })
            .context("WriteBuffer: invalid buffer handle")?;
        if is_storage && host_mapped.is_none() {
            let (stg, stg_off) = belt_slices
                .get(self.belt_idx)
                .context("WriteBuffer: belt slice missing (internal error)")?;
            self.belt_idx += 1;
            let region = sys::vk_plain!(sys::VkBufferCopy {
                srcOffset: *stg_off,
                dstOffset: *offset,
                size: data.len() as u64
            });
            unsafe {
                logical_device.device.cmd_copy_buffer(
                    cmd,
                    *stg,
                    vk_buf,
                    std::slice::from_ref(&region),
                );
            }
            // Broad post-barrier, as in `clear_buffer`.
            record_transfer_write_visible_barrier(
                &logical_device.device,
                cmd,
                self.on_graphics_queue,
                false,
            );
        }
        Ok(())
    }

    fn write_texture(&mut self) -> Result<()> {
        let view = &self.scope.view;
        let cmd = self.cmd;
        let texture_upload_scratch = self.texture_upload_scratch;
        let _tz = tracy_zone!("vk.write_texture");
        let scratch = texture_upload_scratch
            .get(self.texture_upload_idx)
            .context("WriteTexture: scratch missing (internal)")?;
        self.texture_upload_idx += 1;
        super::super::texture::record_compute_texture_upload(
            view.devices,
            view.textures,
            cmd,
            scratch,
        )?;
        Ok(())
    }

    fn copy_texture(&self, (src, dst): (&TextureHandle, &TextureHandle)) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_texture");
        let (src_image, width, height, dst_image, src_layout, dst_layout) = {
            let textures_read = view.textures.read_unpoisoned();
            let ts = textures_read
                .entries
                .get(src)
                .context("CopyTexture: src texture not found")?;
            let dst_state = textures_read
                .entries
                .get(dst)
                .context("CopyTexture: dst texture not found")?;
            // Copy in the tracked layout when it is copy-valid (an explicit
            // barrier may have moved the image to TRANSFER_SRC/DST_OPTIMAL);
            // otherwise keep the historical GENERAL assumption.
            let src_layout = copy_src_layout(ts.image_layout());
            let dst_layout = copy_dst_layout(dst_state.image_layout());
            let copied = (
                ts.image,
                ts.width,
                ts.height,
                dst_state.image,
                src_layout,
                dst_layout,
            );
            drop(textures_read);
            copied
        };

        unsafe {
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                dstAccessMask: (sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            logical_device
                .device
                .cmd_pipeline_barrier2(cmd, &dep_info)?;

            let region = sys::VkImageCopy {
                srcSubresource: sys::VkImageSubresourceLayers {
                    aspectMask: sys::ImageAspect::COLOR.bits(),
                    mipLevel: 0,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
                srcOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
                dstSubresource: sys::VkImageSubresourceLayers {
                    aspectMask: sys::ImageAspect::COLOR.bits(),
                    mipLevel: 0,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
                dstOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
                extent: sys::vk_plain!(sys::VkExtent3D {
                    width: width,
                    height: height,
                    depth: 1
                }),
            };
            logical_device.device.cmd_copy_image(
                cmd,
                src_image,
                src_layout,
                dst_image,
                dst_layout,
                std::slice::from_ref(&region),
            );
        }
        record_transfer_write_visible_barrier(
            &logical_device.device,
            cmd,
            self.on_graphics_queue,
            true,
        );
        Ok(())
    }

    fn copy_texture_region(
        &self,
        (src, src_region, dst, dst_region): (
            &TextureHandle,
            &TextureRegion,
            &TextureHandle,
            &TextureRegion,
        ),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_texture_region");
        anyhow::ensure!(
            src_region.width == dst_region.width && src_region.height == dst_region.height,
            "CopyTextureRegion: src and dst extents differ"
        );
        let (src_image, dst_image, src_layout, dst_layout) = {
            let textures_read = view.textures.read_unpoisoned();
            let ts = textures_read
                .entries
                .get(src)
                .context("CopyTextureRegion: src texture not found")?;
            ts.mip_extent(src_region.mip_level)
                .context("CopyTextureRegion: src mip_level out of range")?;
            let dst_state = textures_read
                .entries
                .get(dst)
                .context("CopyTextureRegion: dst texture not found")?;
            dst_state
                .mip_extent(dst_region.mip_level)
                .context("CopyTextureRegion: dst mip_level out of range")?;
            let copied = (
                ts.image,
                dst_state.image,
                copy_src_layout(ts.image_layout()),
                copy_dst_layout(dst_state.image_layout()),
            );
            drop(textures_read);
            copied
        };

        unsafe {
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                dstAccessMask: (sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            logical_device
                .device
                .cmd_pipeline_barrier2(cmd, &dep_info)?;

            let region = sys::VkImageCopy {
                srcSubresource: sys::VkImageSubresourceLayers {
                    mipLevel: src_region.mip_level,
                    ..COLOR_LAYERS
                },
                srcOffset: sys::VkOffset3D {
                    x: src_region.x.cast_signed(),
                    y: src_region.y.cast_signed(),
                    z: 0,
                },
                dstSubresource: sys::VkImageSubresourceLayers {
                    mipLevel: dst_region.mip_level,
                    ..COLOR_LAYERS
                },
                dstOffset: sys::VkOffset3D {
                    x: dst_region.x.cast_signed(),
                    y: dst_region.y.cast_signed(),
                    z: 0,
                },
                extent: sys::vk_plain!(sys::VkExtent3D {
                    width: src_region.width,
                    height: src_region.height,
                    depth: 1
                }),
            };
            logical_device.device.cmd_copy_image(
                cmd,
                src_image,
                src_layout,
                dst_image,
                dst_layout,
                std::slice::from_ref(&region),
            );
        }
        record_transfer_write_visible_barrier(
            &logical_device.device,
            cmd,
            self.on_graphics_queue,
            true,
        );
        Ok(())
    }

    fn copy_buffer(
        &self,
        (src, src_offset, dst, dst_offset, size): (&BufferHandle, &u64, &BufferHandle, &u64, &u64),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_buffer");
        let (src_buf, dst_buf) = {
            let buffers_read = view.buffers.read_unpoisoned();
            let src_state = buffers_read
                .entries
                .get(src)
                .context("CopyBuffer: invalid src")?;
            let dst_state = buffers_read
                .entries
                .get(dst)
                .context("CopyBuffer: invalid dst")?;
            if src_offset.saturating_add(*size) > src_state.size
                || dst_offset.saturating_add(*size) > dst_state.size
            {
                anyhow::bail!("CopyBuffer: size exceeds buffer bounds");
            }
            let copied = (src_state.buffer, dst_state.buffer);
            drop(buffers_read);
            copied
        };
        unsafe {
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                dstAccessMask: (sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            logical_device
                .device
                .cmd_pipeline_barrier2(cmd, &dep_info)?;
            let region = sys::vk_plain!(sys::VkBufferCopy {
                srcOffset: *src_offset,
                dstOffset: *dst_offset,
                size: *size
            });
            logical_device.device.cmd_copy_buffer(
                cmd,
                src_buf,
                dst_buf,
                std::slice::from_ref(&region),
            );
        }
        // Post-barrier (previously missing): without it the copy destination
        // writes were not made visible to subsequent shader / indirect /
        // vertex / index reads in the same submission.
        record_transfer_write_visible_barrier(
            &logical_device.device,
            cmd,
            self.on_graphics_queue,
            false,
        );
        Ok(())
    }

    fn copy_texture_to_readback(
        &self,
        (src, dst, layout): (&TextureHandle, &BufferHandle, &TextureCopyFootprint),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_texture_to_readback");
        let staging_buffer = {
            let buffers_read = view.buffers.read_unpoisoned();
            buffers_read
                .entries
                .get(dst)
                .context("CopyTextureToReadback: invalid dst")?
                .buffer
        };
        super::super::texture::record_copy_texture_to_readback(
            cmd,
            logical_device,
            view.textures,
            staging_buffer,
            *src,
            *layout,
        )?;
        Ok(())
    }

    fn copy_render_target(&self, (src, dst): (&RenderTargetHandle, &TextureHandle)) -> Result<()> {
        let _tz = tracy_zone!("vk.copy_render_target");
        let copy = self.resolve_render_target_copy(*src, *dst)?;
        self.record_render_target_copy(&copy);
        Ok(())
    }

    /// Resolves the Vulkan images and source layout of a render-target color copy.
    /// Each table lock is released as soon as its entries are read.
    fn resolve_render_target_copy(
        &self,
        src: RenderTargetHandle,
        dst: TextureHandle,
    ) -> Result<RenderTargetCopy> {
        let view = &self.scope.view;

        let render_targets = view.render_targets.read_unpoisoned();
        let rt = render_targets
            .entries
            .get(&src)
            .context("CopyRenderTarget: src render target not found")?;
        let src_texture = *rt
            .colors
            .first()
            .context("CopyRenderTarget: render target has no color attachment")?;
        let extent = sys::vk_plain!(sys::VkExtent3D {
            width: rt.width,
            height: rt.height,
            depth: 1
        });
        drop(render_targets);

        let textures = view.textures.read_unpoisoned();
        let src_state = textures
            .entries
            .get(&src_texture)
            .context("CopyRenderTarget: src color texture not found")?;
        let dst_state = textures
            .entries
            .get(&dst)
            .context("CopyRenderTarget: dst texture not found")?;
        let copy = RenderTargetCopy {
            src_image: src_state.image,
            src_layout: src_state.image_layout(),
            dst_image: dst_state.image,
            dst_layout: copy_dst_layout(dst_state.image_layout()),
            extent,
        };
        drop(textures);
        Ok(copy)
    }

    /// Records the copy: source to `TRANSFER_SRC_OPTIMAL`, copy into the `GENERAL` destination,
    /// compute-visible write barrier, source back to its original layout.
    fn record_render_target_copy(&self, copy: &RenderTargetCopy) {
        let to_src = copy.src_barrier(
            copy.src_layout,
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        );
        let from_src = copy.src_barrier(
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            copy.src_layout,
        );
        let read_before_write = sys::vk_struct!(sys::VkMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
            srcAccessMask: sys::AccessFlags2::TRANSFER_READ.bits(),
            dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
            dstAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits()
        });
        let region = copy.region();

        self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&to_src)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&to_src))
        }));
        self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
            memoryBarrierCount: sys::slice_len(std::slice::from_ref(&read_before_write)),
            pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&read_before_write))
        }));
        unsafe {
            self.logical_device.device.cmd_copy_image(
                self.cmd,
                copy.src_image,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                copy.dst_image,
                copy.dst_layout,
                std::slice::from_ref(&region),
            );
        }
        record_transfer_write_visible_barrier(
            &self.logical_device.device,
            self.cmd,
            self.on_graphics_queue,
            true,
        );
        self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&from_src)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&from_src))
        }));
    }

    /// Records `dependency` into the current command buffer.
    fn submit_dependency(&self, dependency: &sys::VkDependencyInfo) {
        unsafe {
            crate::backend::vulkan::utils::log_failed(
                self.logical_device
                    .device
                    .cmd_pipeline_barrier2(self.cmd, dependency),
                "cmd_pipeline_barrier2",
            );
        }
    }

    /// Orders prior compute/transfer work before the render pass.
    fn barrier_before_render_pass(&self) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        unsafe {
            let barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: (sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                    | sys::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | sys::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | sys::PipelineStageFlags2::VERTEX_SHADER
                    | sys::PipelineStageFlags2::FRAGMENT_SHADER
                    | sys::PipelineStageFlags2::VERTEX_INPUT
                    | sys::PipelineStageFlags2::DRAW_INDIRECT)
                    .bits(),
                dstAccessMask: (sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
                    | sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | sys::AccessFlags2::SHADER_READ
                    | sys::AccessFlags2::MEMORY_READ
                    | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ
                    | sys::AccessFlags2::INDEX_READ
                    | sys::AccessFlags2::INDIRECT_COMMAND_READ)
                    .bits()
            });
            let dep = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
            });
            crate::backend::vulkan::utils::log_failed(
                logical_device.device.cmd_pipeline_barrier2(cmd, &dep),
                "cmd_pipeline_barrier2",
            );
        }
    }

    /// Makes the frame-table row visible to the render pass and returns the lowered render commands.
    fn prepare_render_frame_table(
        &mut self,
        graph_commands: &[GraphCommand],
        render_cmds: &[RenderCommand],
    ) -> Result<Vec<RenderCommand>> {
        let scope = self.scope;
        let view = &self.scope.view;
        let ctx = self.scope.ctx;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let buffers = &view.buffers;
        let (staging_data, lowered, has_render_bindings) =
            super::super::frame_table::prepare_render_commands(
                view.validation,
                buffers,
                view.pipelines,
                render_cmds,
            )?;
        if has_render_bindings {
            if self.frame_table_prologue_in_cb {
                let graph_staging =
                    super::super::frame_table::extract_staging_from_graph(graph_commands)
                        .map_or_default(|data| data.to_vec());
                let sync_data = super::super::frame_table::merge_staging_for_render_sync(
                    &graph_staging,
                    &staging_data,
                );
                super::super::frame_table::sync_table_row_to_device(
                    &scope.frame_table,
                    view.buffers,
                    logical_device,
                    cmd,
                    &sync_data,
                    self.frame_table_row.context("frame-table prologue row")?,
                    self.on_graphics_queue,
                )?;
            } else {
                let row = super::super::frame_table::record_prologue(
                    view.contexts,
                    ctx,
                    super::super::frame_table::PrologueRecording {
                        frame_table: &scope.frame_table,
                        buffers: view.buffers,
                        ld: logical_device,
                        cmd,
                        on_graphics_queue: self.on_graphics_queue,
                    },
                    &staging_data,
                )?;
                self.frame_table_row = Some(row);
                self.row_guard.set(row);
            }
        }
        Ok(lowered)
    }

    /// Orders the render pass before subsequent compute/transfer work.
    fn barrier_after_render_pass(&self) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        unsafe {
            // Src includes shader writes: a render pass may write storage
            // buffers/images from vertex/fragment shaders, not only
            // attachments. Dst includes indirect / vertex / index fetch for
            // a following render or indirect dispatch.
            let barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: (sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                    | sys::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | sys::PipelineStageFlags2::VERTEX_SHADER
                    | sys::PipelineStageFlags2::FRAGMENT_SHADER)
                    .bits(),
                srcAccessMask: (sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
                    | sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | sys::AccessFlags2::SHADER_WRITE)
                    .bits(),
                dstStageMask: (sys::PipelineStageFlags2::COMPUTE_SHADER
                    | sys::PipelineStageFlags2::TRANSFER
                    | sys::PipelineStageFlags2::DRAW_INDIRECT
                    | sys::PipelineStageFlags2::VERTEX_INPUT)
                    .bits(),
                dstAccessMask: (sys::AccessFlags2::SHADER_READ
                    | sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE
                    | sys::AccessFlags2::INDIRECT_COMMAND_READ
                    | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ
                    | sys::AccessFlags2::INDEX_READ)
                    .bits()
            });
            let dep = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
            });
            crate::backend::vulkan::utils::log_failed(
                logical_device.device.cmd_pipeline_barrier2(cmd, &dep),
                "cmd_pipeline_barrier2",
            );
        }
    }

    /// Records one offscreen render pass of a graph submission.
    pub(super) fn record_render_pass(
        &mut self,
        graph_commands: &[GraphCommand],
        (target, color_ops, render_cmds): (&RenderTargetHandle, &[ColorPassOps], &[RenderCommand]),
    ) -> Result<()> {
        let _tz = tracy_zone!("vk.render_pass");
        self.barrier_before_render_pass();
        let lowered = self.prepare_render_frame_table(graph_commands, render_cmds)?;
        let scope = self.scope;
        let view = &self.scope.view;
        let device_handle = self.scope.device_handle;
        let cmd = self.cmd;
        super::super::render_target::record_render_pass_to_buffer(
            view.devices,
            view.render_targets,
            view.textures,
            device_handle,
            *target,
            color_ops,
            &lowered,
            cmd,
            |cb, cmds, ld, cur_pipe| {
                let pipelines_read = view.pipelines.read_unpoisoned();
                let buffers_read = view.buffers.read_unpoisoned();
                super::super::render_commands::record(
                    cb,
                    cmds,
                    ld,
                    &pipelines_read.entries,
                    &buffers_read.entries,
                    cur_pipe,
                    (
                        scope.frame_table.selector_slot,
                        scope.frame_table.table_slot,
                    ),
                )
            },
        )?;
        self.barrier_after_render_pass();
        Ok(())
    }

    /// Emits the release barrier and timestamp, ends the command buffer, and returns the submit state.
    ///
    /// # Errors
    /// Returns an error if `vkEndCommandBuffer` fails; the command buffer is returned to its pool.
    pub(super) fn finish(self) -> Result<RecordedCommands<'a>> {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        debug_assert_eq!(
            self.texture_upload_idx,
            self.texture_upload_scratch.len(),
            "WriteTexture commands mismatch texture scratch pre-pass"
        );
        record_legacy_release_barrier(&logical_device.device, cmd, self.on_graphics_queue);
        if let Some(prof) = self.vk_gpu_profile {
            debug_assert_eq!(
                self.vk_dispatch_idx,
                prof.dispatch_labels.len(),
                "one timestamp pair per label"
            );
            unsafe {
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    prof.pool,
                    1,
                )?;
            }
        }
        if let Err(e) = unsafe { logical_device.device.end_command_buffer(cmd) } {
            if self.on_graphics_queue {
                logical_device.recycle_device_cmd_buffer(cmd);
            } else {
                self.scope.sc.lock_unpoisoned().free_cmd_buffers.push(cmd);
            }
            return Err(anyhow::anyhow!("Failed to end command buffer: {e:?}"));
        }
        Ok(RecordedCommands {
            cmd,
            on_graphics_queue: self.on_graphics_queue,
            belt_idx: self.belt_idx,
            row_guard: self.row_guard,
            accel_uploads: self.accel_uploads,
        })
    }
}

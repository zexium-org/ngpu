use super::super::RayTracingPipelineHandle;
use super::super::types::{LayoutJournal, SharedLogicalDevice, TextureState};
use super::upload_staging::StagedUploads;
use super::{
    ComputePipelineHandle, Context, GpuCommand, Result, SubmitSync, VulkanGpuProfilePool,
    VulkanSubmitScope, record_legacy_acquire_barrier, sys,
};
use crate::sync::{MutexExt, RwLockExt};

pub(super) struct RecordedCommands<'a> {
    pub(super) cmd: sys::CommandBuffer,
    pub(super) on_graphics_queue: bool,
    pub(super) belt_idx: usize,
    pub(super) row_guard: super::super::frame_table::RowReservation<'a>,
    pub(super) accel_uploads: Vec<super::super::accel::AccelUpload>,
    /// Layout transitions recorded into `cmd`; travels with the pending
    /// work so a failed submit can roll back / invalidate them.
    pub(super) layout_journal: LayoutJournal,
}

/// `'a` borrows the submit scope; `'u` borrows staged uploads and the profile
/// pool, consumed by the submit after `finish`.
pub(super) struct GpuCommandRecorder<'a, 's, 'u> {
    scope: &'a VulkanSubmitScope<'s>,
    logical_device: &'a SharedLogicalDevice,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
    /// Layout checks for raw bindings; empty on the graph path.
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
    /// Row of the compute segment's frame-table payload, if any. A render
    /// segment switches the selector to its own row; the recorder restores
    /// this row afterwards so later compute binds read the right payload.
    compute_frame_table_row: Option<u32>,
    row_guard: super::super::frame_table::RowReservation<'a>,
    /// Armed while recording: dropping the recorder on a recording error
    /// rolls tracked layouts back to their pre-submission values.
    layout_journal: LayoutJournal,
}

const COLOR_LAYERS: sys::VkImageSubresourceLayers = sys::VkImageSubresourceLayers {
    aspectMask: sys::ImageAspect::COLOR.bits(),
    mipLevel: 0,
    baseArrayLayer: 0,
    layerCount: 1,
};

/// Copy-source layout: the tracked layout when copy-valid, else `GENERAL`.
const fn copy_src_layout(tracked: sys::VkImageLayout) -> sys::VkImageLayout {
    match tracked {
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        | sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => tracked,
        _ => sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
    }
}

const fn copy_dst_layout(tracked: sys::VkImageLayout) -> sys::VkImageLayout {
    match tracked {
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        | sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => tracked,
        _ => sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
    }
}

mod dispatch;
mod render_copy;
mod render_pass;
mod transfer;

impl<'a, 's, 'u> GpuCommandRecorder<'a, 's, 'u> {
    /// Moves `state` into `layout` and tracks it. A copy may only name the
    /// layout the image is really in: without the transition a later barrier
    /// would start from the stale tracked layout (`UNDEFINED` discards).
    fn enter_layout(
        &mut self,
        state: &TextureState,
        layout: sys::VkImageLayout,
    ) -> sys::VkImageLayout {
        let old = state.image_layout();
        if old == layout {
            return layout;
        }
        // `ALL_COMMANDS` names graphics stages, invalid on an async-compute
        // queue; mask to the stages that queue family supports.
        let barrier_stage = if self.on_graphics_queue {
            sys::PipelineStageFlags2::ALL_COMMANDS
        } else {
            sys::PipelineStageFlags2::COMPUTE_SHADER
                | sys::PipelineStageFlags2::TRANSFER
                | sys::PipelineStageFlags2::DRAW_INDIRECT
                | sys::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
                | sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        };
        let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: barrier_stage.bits(),
            srcAccessMask: sys::AccessFlags2::MEMORY_WRITE.bits(),
            dstStageMask: barrier_stage.bits(),
            dstAccessMask: (sys::AccessFlags2::MEMORY_READ | sys::AccessFlags2::MEMORY_WRITE)
                .bits(),
            oldLayout: old,
            newLayout: layout,
            image: state.image.raw(),
            subresourceRange: state.range()
        });
        self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
        }));
        self.layout_journal.record(state, old, layout);
        state.set_image_layout(layout);
        layout
    }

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
            compute_frame_table_row: None,
            row_guard: super::super::frame_table::RowReservation::new(&scope.frame_table),
            layout_journal: LayoutJournal::new(),
        })
    }

    /// Record initial UNDEFINED -> GENERAL transitions for storage
    /// textures created since the last submission. Creation used to
    /// submit + `wait_idle` per texture; now the transition rides this
    /// submission's prologue, before any command that could read the
    /// texture (declared reads derive no barrier for fresh resources,
    /// so this is the only guarantee for read-first use). Entries are
    /// dropped once a prologue observes a non-UNDEFINED layout:
    /// retaining them across the claiming submission means a failure
    /// that rolls the layout back to UNDEFINED re-claims next time.
    fn claim_pending_texture_inits(&mut self) {
        let logical_device = self.logical_device;
        let mut pending = logical_device.pending_texture_inits.lock_unpoisoned();
        if pending.is_empty() {
            return;
        }
        let textures = self.scope.view.textures.read_unpoisoned();
        pending.retain(|handle| {
            let Some(state) = textures.entries.get(handle) else {
                return false;
            };
            if state.image_layout() != sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED {
                return false;
            }
            self.enter_layout(state, sys::VkImageLayout::IMAGE_LAYOUT_GENERAL);
            true
        });
    }

    pub(super) fn begin(&mut self, sync: Option<&SubmitSync>) {
        self.claim_pending_texture_inits();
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
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::TOP_OF_PIPE,
                    prof.pool,
                    0,
                );
            }
        }
    }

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
            // Declaration marker only; the queue inserts any needed barriers ahead of it.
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
            GpuCommand::WriteTexture { .. } | GpuCommand::WriteTextureRegion { .. } => {
                self.write_texture()?;
            }
            GpuCommand::CopyBufferToTexture {
                src,
                src_offset,
                src_row_pitch,
                dst,
                region,
            } => self.copy_buffer_to_texture((src, src_offset, src_row_pitch, dst, region))?,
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
            GpuCommand::CopyRenderTargetDepth { src, dst } => {
                self.copy_render_target_depth((src, dst))?;
            }
        }
        Ok(())
    }
}

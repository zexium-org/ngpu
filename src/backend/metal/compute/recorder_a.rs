use super::{
    ActiveEncoder, Borrow, BufferHandle, CommandRecorder, Context, GpuCommand,
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLOrigin, MTLSize, RESOURCE_SLOT_BUFFER, RecordContext, Result, Retained, SubmissionUploads,
    TextureHandle, TextureRegion, begin_compute_encoder, mtl, write_host_mapped,
};

impl Drop for CommandRecorder<'_, '_> {
    fn drop(&mut self) {
        self.active.end();
    }
}

impl<'a, 'u> CommandRecorder<'a, 'u> {
    pub(in super::super) fn new<C: Borrow<GpuCommand>>(
        cx: RecordContext<'a>,
        commands: &[C],
        frame_table_slot: Option<u32>,
        uploads: &'u mut SubmissionUploads<'a>,
    ) -> Self {
        let timer = if super::super::dispatch_timing::enabled() {
            let dispatches = commands
                .iter()
                .filter(|c| matches!((*c).borrow(), GpuCommand::Dispatch { .. }))
                .count();
            super::super::dispatch_timing::DispatchTimer::new(&cx.logical_device.device, dispatches)
        } else {
            None
        };
        Self {
            cx,
            uploads,
            frame_table_slot,
            debug_groups: super::super::metal_capture::debug_groups(),
            active: ActiveEncoder::Idle,
            current_pipeline: None,
            has_recorded_gpu_work: false,
            blit_touched_bufs: Vec::new(),
            blit_touched_texs: Vec::new(),
            pending_declared: Vec::new(),
            timer,
            last_push_bytes: None,
        }
    }

    pub(in super::super) fn finish(mut self) {
        self.active.end();
        if let Some(timer) = self.timer.take() {
            timer.attach(self.cx.command_buffer);
        }
    }

    pub(in super::super) fn record(&mut self, command: &GpuCommand) -> Result<()> {
        match command {
            GpuCommand::ClearBuffer {
                buffer,
                offset,
                size,
            } => self.clear_buffer(*buffer, *offset, *size),
            GpuCommand::WriteBuffer {
                buffer,
                offset,
                data,
            } => self.write_buffer(*buffer, *offset, data),
            GpuCommand::WriteTexture {
                texture,
                data,
                width,
                height,
            } => self.write_texture(*texture, data.len(), *width, *height),
            GpuCommand::WriteTextureRegion {
                texture,
                region,
                data,
            } => self.write_texture_region(*texture, region, data.len()),
            GpuCommand::CopyBufferToTexture {
                src,
                src_offset,
                src_row_pitch,
                dst,
                region,
            } => self.copy_buffer_to_texture(*src, *src_offset, *src_row_pitch, *dst, region),
            GpuCommand::SetPipeline(handle) => self.set_pipeline(*handle),
            GpuCommand::BindResourcesRaw {
                indices,
                user,
                frame_table_base,
            } => self.bind_resources_raw(indices, user, *frame_table_base),
            GpuCommand::Dispatch {
                label,
                workgroups_x,
                workgroups_y,
                workgroups_z,
            } => self.dispatch(
                label.as_deref(),
                [*workgroups_x, *workgroups_y, *workgroups_z],
            ),
            GpuCommand::DispatchBatch {
                label,
                arg_data,
                count,
            } => self.dispatch_batch(label.as_deref(), arg_data, *count),
            GpuCommand::DispatchIndirect {
                label,
                buffer,
                offset,
            } => self.dispatch_indirect(label.as_deref(), *buffer, *offset),
            GpuCommand::CopyTexture { src, dst } => self.copy_texture(*src, *dst),
            GpuCommand::CopyTextureRegion {
                src,
                src_region,
                dst,
                dst_region,
            } => self.copy_texture_region(*src, src_region, *dst, dst_region),
            GpuCommand::CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => self.copy_buffer(*src, *src_offset, *dst, *dst_offset, *size),
            GpuCommand::CopyToCpuReadableTwin { .. } => {
                anyhow::bail!("CopyToCpuReadableTwin is DX12-only")
            }
            GpuCommand::CopyTextureToReadback { src, dst, layout } => {
                self.copy_texture_to_readback(*src, *dst, layout)
            }
            GpuCommand::CopyRenderTarget { src, dst } => self.copy_render_target(*src, *dst),
            GpuCommand::CopyRenderTargetDepth { src, dst } => {
                self.copy_render_target_depth(*src, *dst)
            }
            GpuCommand::BuildAccelerationStructure(build) => {
                self.build_acceleration_structure(build)
            }
            GpuCommand::SetRayTracingPipeline(_) | GpuCommand::TraceRays { .. } => {
                anyhow::bail!("Metal backend does not support ray tracing pipelines")
            }
            GpuCommand::ResourceBarrier(barriers) => self.resource_barrier(barriers),
            // Residency source: declare on the open compute encoder, or
            // queue for the next one. Barriers were derived by the queue.
            GpuCommand::DeclaredUses(uses) => {
                if let ActiveEncoder::Compute(encoder) = &self.active {
                    super::super::residency::declare_declared_uses(encoder, self.cx.state, uses);
                } else {
                    self.pending_declared.extend_from_slice(uses);
                }
                Ok(())
            }
            GpuCommand::FrameTableStaging { .. } => Ok(()),
        }
    }

    pub(in super::super) fn compute_encoder(&mut self) -> Result<mtl::ComputeCommandEncoder> {
        self.blit_touched_bufs.clear();
        self.blit_touched_texs.clear();
        self.has_recorded_gpu_work = true;
        if let ActiveEncoder::Compute(encoder) = &self.active {
            return Ok(Retained::clone(encoder));
        }
        self.active.end();
        if super::super::api_log::enabled() {
            super::super::api_log::log_encoder_open("compute");
        }
        let pass = self
            .timer
            .as_mut()
            .and_then(super::super::dispatch_timing::DispatchTimer::next_pass);
        let encoder = begin_compute_encoder(
            self.cx.command_buffer,
            pass.as_deref(),
            self.cx.state,
            self.cx.ctx,
            self.cx.logical_device,
            self.cx.snapshot.as_ref(),
        )?;
        if !self.pending_declared.is_empty() {
            let pending = std::mem::take(&mut self.pending_declared);
            super::super::residency::declare_declared_uses(&encoder, self.cx.state, &pending);
        }
        if let Some(pipeline) = self.current_pipeline {
            encoder.setComputePipelineState(&pipeline.pipeline);
        }
        if self.timer.is_some()
            && let Some(bytes) = &self.last_push_bytes
        {
            unsafe {
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(bytes).cast(),
                    mtl::ns_uint(bytes.len()),
                    mtl::ns_uint(RESOURCE_SLOT_BUFFER),
                );
            }
        }
        self.active = ActiveEncoder::Compute(Retained::clone(&encoder));
        Ok(encoder)
    }

    pub(in super::super) fn begin_blit(&mut self) -> Result<mtl::BlitCommandEncoder> {
        self.active.end();
        if super::super::api_log::enabled() {
            super::super::api_log::log_encoder_open("blit");
        }
        let encoder = self
            .cx
            .command_buffer
            .blitCommandEncoder()
            .context("blitCommandEncoder returned nil")?;
        self.active = ActiveEncoder::Blit(Retained::clone(&encoder));
        self.blit_touched_bufs.clear();
        self.blit_touched_texs.clear();
        self.has_recorded_gpu_work = true;
        Ok(encoder)
    }

    pub(in super::super) fn open_blit(&self) -> Option<mtl::BlitCommandEncoder> {
        match &self.active {
            ActiveEncoder::Blit(encoder) => Some(Retained::clone(encoder)),
            _ => None,
        }
    }

    /// Split the blit encoder only if `handle` was written in this session.
    pub(in super::super) fn blit_for_buffer(
        &mut self,
        handle: BufferHandle,
    ) -> Result<mtl::BlitCommandEncoder> {
        let reusable = if self.blit_touched_bufs.contains(&handle) {
            None
        } else {
            self.open_blit()
        };
        let encoder = match reusable {
            Some(encoder) => encoder,
            None => self.begin_blit()?,
        };
        self.blit_touched_bufs.push(handle);
        Ok(encoder)
    }

    /// Split the blit encoder only if `handle` was written in this session.
    pub(in super::super) fn blit_for_texture(
        &mut self,
        handle: TextureHandle,
    ) -> Result<mtl::BlitCommandEncoder> {
        let reusable = if self.blit_touched_texs.contains(&handle) {
            None
        } else {
            self.open_blit()
        };
        let encoder = match reusable {
            Some(encoder) => encoder,
            None => self.begin_blit()?,
        };
        self.blit_touched_texs.push(handle);
        Ok(encoder)
    }

    pub(in super::super) fn in_debug_group<R>(
        &self,
        encoder: &mtl::ComputeCommandEncoderRef,
        label: Option<&str>,
        encode: impl FnOnce() -> R,
    ) -> R {
        let group = label.filter(|_| self.debug_groups);
        if let Some(name) = group {
            encoder.pushDebugGroup(&mtl::NSString::from_str(name));
        }
        let result = encode();
        if group.is_some() {
            encoder.popDebugGroup();
        }
        result
    }

    pub(in super::super) fn clear_buffer(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let state = self.cx.state;
        let buf_state = state
            .resources
            .buffers
            .get(&buffer)
            .context("ClearBuffer: invalid buffer handle")?;
        let clear_size = if size == 0 {
            buf_state.size.saturating_sub(offset)
        } else {
            size
        };
        if clear_size == 0 {
            return Ok(());
        }
        let encoder = self.blit_for_buffer(buffer)?;
        let range = mtl::NSRange::new(mtl::ns_uint(offset), mtl::ns_uint(clear_size));
        if super::super::api_log::enabled() {
            super::super::api_log::log_fill_buffer(buffer, clear_size);
        }
        encoder.fillBuffer_range_value(&buf_state.buffer, range, 0);
        Ok(())
    }

    pub(in super::super) fn write_buffer(
        &mut self,
        handle: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        let state = self.cx.state;
        let buf_state = state
            .resources
            .buffers
            .get(&handle)
            .context("WriteBuffer: invalid buffer handle")?;
        if data.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(
            offset + data.len() as u64 <= buf_state.size,
            "WriteBuffer: write exceeds buffer bounds"
        );
        // Decision fixed by the staging pre-pass in submission order;
        // re-deriving it per compute batch desyncs belt pairing across
        // render passes and barriers.
        if !self.uploads.next_write_staged()? {
            anyhow::ensure!(
                write_host_mapped(&buf_state.buffer, offset, data)?,
                "WriteBuffer: fast-path target is not host-mapped"
            );
            return Ok(());
        }

        let encoder = self.blit_for_buffer(handle)?;
        let (stg_buf, stg_off) = self.uploads.next_belt_slice()?;
        unsafe {
            encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                stg_buf,
                mtl::ns_uint(*stg_off),
                &buf_state.buffer,
                mtl::ns_uint(offset),
                mtl::ns_uint(data.len()),
            );
        }
        Ok(())
    }

    pub(in super::super) fn write_texture(
        &mut self,
        handle: TextureHandle,
        data_len: usize,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let state = self.cx.state;
        let tex_state = state
            .resources
            .textures
            .get(&handle)
            .context("WriteTexture: invalid texture handle")?;
        anyhow::ensure!(
            width == tex_state.width && height == tex_state.height,
            "WriteTexture: dimension mismatch"
        );
        let bpp = tex_state.format.bytes_per_pixel();
        let expected = (width as usize) * (height as usize) * (bpp as usize);
        anyhow::ensure!(
            data_len == expected,
            "WriteTexture: expected {expected} bytes for {width}x{height}, got {data_len}"
        );
        if expected == 0 {
            return Ok(());
        }
        let encoder = self.blit_for_texture(handle)?;
        let scratch = self.uploads.next_texture_scratch("WriteTexture")?;
        let bytes_per_row = u64::from(width) * u64::from(bpp);
        if super::super::api_log::enabled() {
            super::super::api_log::log_write_texture(handle, width, height, data_len);
        }
        unsafe {
            encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(&scratch.buffer, 0, mtl::ns_uint(bytes_per_row), 0, MTLSize {
                width: width as usize,
                height: height as usize,
                depth: 1,
            }, &tex_state.texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, mtl::MTLBlitOption::empty());
        };
        Ok(())
    }

    pub(in super::super) fn write_texture_region(
        &mut self,
        handle: TextureHandle,
        region: &TextureRegion,
        data_len: usize,
    ) -> Result<()> {
        let state = self.cx.state;
        let tex_state = state
            .resources
            .textures
            .get(&handle)
            .context("WriteTextureRegion: invalid texture handle")?;
        let (level_width, level_height) = tex_state.level_extent(region.mip_level)?;
        anyhow::ensure!(
            region.x + region.width <= level_width && region.y + region.height <= level_height,
            "WriteTextureRegion: region out of bounds"
        );
        let bpp = tex_state.format.bytes_per_pixel();
        let expected = (region.width as usize) * (region.height as usize) * (bpp as usize);
        anyhow::ensure!(
            data_len == expected,
            "WriteTextureRegion: expected {expected} bytes, got {data_len}"
        );
        if expected == 0 {
            return Ok(());
        }
        let encoder = self.blit_for_texture(handle)?;
        let scratch = self.uploads.next_texture_scratch("WriteTextureRegion")?;
        Self::encode_buffer_to_region(
            &encoder,
            &scratch.buffer,
            0,
            u64::from(region.width) * u64::from(bpp),
            tex_state,
            region,
        );
        Ok(())
    }

    /// GPU blit directly from `src`, ordered after earlier work in this
    /// submission (a dispatch writing `src` is visible); no CPU readback
    /// and no `CPU_WRITABLE` requirement on the source.
    pub(in super::super) fn copy_buffer_to_texture(
        &mut self,
        src: BufferHandle,
        src_offset: u64,
        src_row_pitch: u32,
        dst: TextureHandle,
        region: &TextureRegion,
    ) -> Result<()> {
        let state = self.cx.state;
        let src_state = state
            .resources
            .buffers
            .get(&src)
            .context("CopyBufferToTexture: invalid src buffer handle")?;
        let tex_state = state
            .resources
            .textures
            .get(&dst)
            .context("CopyBufferToTexture: invalid texture handle")?;
        let (level_width, level_height) = tex_state.level_extent(region.mip_level)?;
        anyhow::ensure!(
            u64::from(region.x) + u64::from(region.width) <= u64::from(level_width)
                && u64::from(region.y) + u64::from(region.height) <= u64::from(level_height),
            "CopyBufferToTexture: region out of bounds"
        );
        let bpp = tex_state.format.bytes_per_pixel();
        let tight_row = u64::from(region.width)
            .checked_mul(u64::from(bpp))
            .context("CopyBufferToTexture: flat byte size overflow")?;
        // `src_row_pitch == 0` is tightly packed; `> 0` is footprint-aligned
        // and the blit reads rows at that pitch directly.
        let row_pitch = if src_row_pitch == 0 {
            tight_row
        } else {
            u64::from(src_row_pitch)
        };
        anyhow::ensure!(
            row_pitch >= tight_row,
            "CopyBufferToTexture: src_row_pitch {src_row_pitch} below tight row {tight_row}"
        );
        let span = if region.height == 0 {
            0
        } else {
            row_pitch
                .checked_mul(u64::from(region.height - 1))
                .and_then(|rows| rows.checked_add(tight_row))
                .context("CopyBufferToTexture: flat byte size overflow")?
        };
        anyhow::ensure!(
            src_offset
                .checked_add(span)
                .is_some_and(|end| end <= src_state.size),
            "CopyBufferToTexture: source range exceeds buffer bounds"
        );
        if region.width == 0 || region.height == 0 {
            return Ok(());
        }
        // Split the blit session if either side was written in it, so the
        // copy is ordered after that write.
        self.blit_for_buffer(src)?;
        let encoder = self.blit_for_texture(dst)?;
        Self::encode_buffer_to_region(
            &encoder,
            &src_state.buffer,
            src_offset,
            row_pitch,
            tex_state,
            region,
        );
        Ok(())
    }

    pub(in super::super) fn encode_buffer_to_region(
        encoder: &mtl::BlitCommandEncoderRef,
        buffer: &mtl::BufferRef,
        buffer_offset: u64,
        bytes_per_row: u64,
        tex_state: &super::super::types::TextureState,
        region: &TextureRegion,
    ) {
        unsafe {
            encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(buffer, mtl::ns_uint(buffer_offset), mtl::ns_uint(bytes_per_row), 0, MTLSize {
                width: region.width as usize,
                height: region.height as usize,
                depth: 1,
            }, &tex_state.texture, 0, mtl::ns_uint(region.mip_level), MTLOrigin {
                x: region.x as usize,
                y: region.y as usize,
                z: 0,
            }, mtl::MTLBlitOption::empty());
        };
    }
}

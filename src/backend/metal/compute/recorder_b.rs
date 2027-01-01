use super::{
    AccelBuildCommand, BarrierResource, BufferHandle, CheckedSpan, CommandRecorder,
    ComputePipelineHandle, Context, MTLBlitCommandEncoder, MTLBlitOption, MTLComputeCommandEncoder,
    MTLOrigin, MTLSize, PushLayout, RESOURCE_SLOT_BUFFER, ResourceBarrier, Result,
    TextureCopyFootprint, TextureHandle, TextureRegion, buffer_stride_for_arg_index, msg_send, mtl,
    read_u32_ne, shared, thread_group_size,
};

impl CommandRecorder<'_, '_> {
    pub(in super::super) fn set_pipeline(&mut self, handle: ComputePipelineHandle) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.compute_encoder()?;
        let pipeline = state
            .resources
            .compute_pipelines
            .get(&handle)
            .with_context(|| format!("SetPipeline: compute pipeline handle {handle} not found"))?;
        encoder.setComputePipelineState(&pipeline.pipeline);
        self.current_pipeline = Some(pipeline);
        Ok(())
    }

    pub(in super::super) fn bind_resources_raw(
        &mut self,
        indices: &[u32],
        user: &[u32],
        frame_table_base: u32,
    ) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.compute_encoder()?;
        // Residency follows the bind, not declared uses: declaring
        // nothing is legal explicit-barrier style, and undeclared
        // argument-buffer access reads stale / drops writes. User
        // words may carry bindless ids with no category metadata, so
        // over-declare every category for each (as slot-usage
        // recording does); a word that is not an id resolves to
        // whatever live resource holds that slot, which only adds
        // hazard tracking.
        {
            let categories: &[Option<super::ResourceCategory>] = self
                .current_pipeline
                .map_or(&[], |pipeline| &pipeline.push_constant_categories);
            let mut keys = super::slots::collect_metal_slots_from_raw_bind(indices, categories);
            for word in user {
                super::slots::push_all_categories(&mut keys, *word);
            }
            super::super::residency::declare_bound_slots(
                &encoder,
                state,
                &self.cx.logical_device.resource_registry,
                &keys,
            );
        }
        if let Some(pipeline) = self.current_pipeline {
            crate::backend::with_layout_validation(state.validation, || {
                crate::backend::validate_raw_binding_strides(
                    indices,
                    &pipeline.push_constant_categories,
                    &pipeline.binding_element_strides,
                    |idx, cat| buffer_stride_for_arg_index(state, idx, cat),
                    &pipeline.shader_debug_name,
                )
            })?;
        }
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
        let layout_bytes = layout.as_bytes();
        unsafe {
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(layout_bytes).cast(),
                mtl::ns_uint(layout_bytes.len()),
                mtl::ns_uint(RESOURCE_SLOT_BUFFER),
            );
        }
        if self.timer.is_some() {
            self.last_push_bytes = Some(layout_bytes.to_vec());
        }
        Ok(())
    }

    pub(in super::super) fn dispatch(
        &mut self,
        label: Option<&str>,
        [x, y, z]: [u32; 3],
    ) -> Result<()> {
        let encoder = self.compute_encoder()?;
        let pipeline = self
            .current_pipeline
            .context("Dispatch: no pipeline bound")?;
        if x == 0 || y == 0 || z == 0 {
            return Ok(());
        }
        if super::super::api_log::enabled() {
            super::super::api_log::log_dispatch(label, x, y, z);
        }
        self.in_debug_group(&encoder, label, || {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: x as usize,
                    height: y as usize,
                    depth: z as usize,
                },
                thread_group_size(pipeline),
            );
        });
        if let Some(timer) = self.timer.as_mut() {
            timer.label_current(label);
            self.active.end();
        }
        Ok(())
    }

    pub(in super::super) fn dispatch_batch(
        &mut self,
        label: Option<&str>,
        arg_data: &[u8],
        count: u32,
    ) -> Result<()> {
        let encoder = self.compute_encoder()?;
        if super::super::api_log::enabled() {
            super::super::api_log::log_dispatch_batch(label, count);
        }
        let pipeline = self
            .current_pipeline
            .context("DispatchBatch: no pipeline bound")?;
        let stride = shared::DISPATCH_BATCH_STRIDE;
        let entry_count = count as usize;
        let needed = entry_count
            .checked_mul(stride)
            .context("DispatchBatch: stride overflow")?;
        anyhow::ensure!(
            arg_data.len() >= needed,
            "DispatchBatch: arg_data len {} < {} entries × stride {}",
            arg_data.len(),
            entry_count,
            stride,
        );
        let threads_per_group = thread_group_size(pipeline);
        // Batch entries carry bindless ids in user words; declare
        // their owners like a raw bind (see bind_resources_raw).
        let keys = super::slots::collect_metal_slots_from_dispatch_batch(arg_data, count);
        super::super::residency::declare_bound_slots(
            &encoder,
            self.cx.state,
            &self.cx.logical_device.resource_registry,
            &keys,
        );
        self.in_debug_group(&encoder, label, || {
            self.encode_batch_entries(&encoder, threads_per_group, arg_data, entry_count)
        })
    }

    /// Packed `[PushLayout | wg_x | wg_y | wg_z]` entries.
    pub(in super::super) fn encode_batch_entries(
        &self,
        encoder: &mtl::ComputeCommandEncoderRef,
        threads_per_group: MTLSize,
        arg_data: &[u8],
        entry_count: usize,
    ) -> Result<()> {
        let push_size = std::mem::size_of::<PushLayout>();
        let stride = shared::DISPATCH_BATCH_STRIDE;
        let row_offset = self
            .prologue_row
            .map_or(0, |r| r * crate::frame_table::FRAME_TABLE_ROW_STRIDE);
        for i in 0..entry_count {
            let base = i * stride;
            let layout_slice = arg_data.span(base..base + push_size)?;
            if self.prologue_row.is_some() {
                let mut patched = PushLayout::default();
                bytemuck::bytes_of_mut(&mut patched).copy_from_slice(layout_slice);
                patched.routing[0] = patched.routing[0].wrapping_add(row_offset);
                shared::set_frame_table_slots(
                    &mut patched,
                    crate::frame_table::FRAME_TABLE_SELECTOR_SLOT,
                    crate::frame_table::FRAME_TABLE_DEVICE_SLOT,
                );
                unsafe {
                    encoder.setBytes_length_atIndex(
                        std::ptr::NonNull::from(&patched).cast(),
                        mtl::ns_uint(std::mem::size_of::<PushLayout>() as u64),
                        mtl::ns_uint(RESOURCE_SLOT_BUFFER),
                    );
                }
            } else {
                unsafe {
                    encoder.setBytes_length_atIndex(
                        std::ptr::NonNull::from(layout_slice).cast(),
                        mtl::ns_uint(layout_slice.len()),
                        mtl::ns_uint(RESOURCE_SLOT_BUFFER),
                    );
                }
            }
            let wg_off = base + push_size;
            let wg_x = read_u32_ne(arg_data, wg_off)?;
            let wg_y = read_u32_ne(arg_data, wg_off + 4)?;
            let wg_z = read_u32_ne(arg_data, wg_off + 8)?;
            if wg_x == 0 || wg_y == 0 || wg_z == 0 {
                continue;
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: wg_x as usize,
                    height: wg_y as usize,
                    depth: wg_z as usize,
                },
                threads_per_group,
            );
        }
        Ok(())
    }

    pub(in super::super) fn dispatch_indirect(
        &mut self,
        label: Option<&str>,
        buffer: BufferHandle,
        offset: u64,
    ) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.compute_encoder()?;
        let buf_state = state
            .resources
            .buffers
            .get(&buffer)
            .context("DispatchIndirect: invalid buffer handle")?;
        let pipeline = self
            .current_pipeline
            .context("DispatchIndirect: no pipeline bound")?;
        anyhow::ensure!(
            offset.is_multiple_of(4),
            "DispatchIndirect: offset {offset} is not 4-byte aligned"
        );
        anyhow::ensure!(
            offset
                .checked_add(12)
                .is_some_and(|end| end <= buf_state.size),
            "DispatchIndirect: offset {offset} + 12 exceeds buffer size {}",
            buf_state.size
        );
        let threads_per_group = thread_group_size(pipeline);
        super::super::residency::declare_resources(
            &encoder,
            state,
            [(BarrierResource::Buffer(buffer), false)],
        );
        if super::super::api_log::enabled() {
            super::super::api_log::log_dispatch_indirect(label, buffer, offset);
        }
        self.in_debug_group(&encoder, label, || unsafe {
            encoder
                .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &buf_state.buffer,
                    mtl::ns_uint(offset),
                    threads_per_group,
                );
        });
        Ok(())
    }

    pub(in super::super) fn copy_texture(
        &mut self,
        src: TextureHandle,
        dst: TextureHandle,
    ) -> Result<()> {
        let state = self.cx.state;
        self.blit_for_texture(src)?;
        let encoder = self.blit_for_texture(dst)?;
        let src_state = state
            .resources
            .textures
            .get(&src)
            .context("CopyTexture: src texture not found")?;
        let dst_state = state
            .resources
            .textures
            .get(&dst)
            .context("CopyTexture: dst texture not found")?;
        let w = u64::from(src_state.width);
        let h = u64::from(src_state.height);
        if super::super::api_log::enabled() {
            super::super::api_log::log_copy_texture(src, dst, w, h);
        }
        unsafe {
            encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(&src_state.texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize {
                width: src_state.width as usize,
                height: src_state.height as usize,
                depth: 1,
            }, &dst_state.texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 });
        };
        Ok(())
    }

    pub(in super::super) fn copy_texture_region(
        &mut self,
        src: TextureHandle,
        src_region: &TextureRegion,
        dst: TextureHandle,
        dst_region: &TextureRegion,
    ) -> Result<()> {
        let state = self.cx.state;
        self.blit_for_texture(src)?;
        let encoder = self.blit_for_texture(dst)?;
        let src_state = state
            .resources
            .textures
            .get(&src)
            .context("CopyTextureRegion: src texture not found")?;
        let dst_state = state
            .resources
            .textures
            .get(&dst)
            .context("CopyTextureRegion: dst texture not found")?;
        src_state.level_extent(src_region.mip_level)?;
        dst_state.level_extent(dst_region.mip_level)?;
        unsafe {
            encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(&src_state.texture, 0, mtl::ns_uint(src_region.mip_level), MTLOrigin {
                x: src_region.x as usize,
                y: src_region.y as usize,
                z: 0,
            }, MTLSize {
                width: src_region.width as usize,
                height: src_region.height as usize,
                depth: 1,
            }, &dst_state.texture, 0, mtl::ns_uint(dst_region.mip_level), MTLOrigin {
                x: dst_region.x as usize,
                y: dst_region.y as usize,
                z: 0,
            });
        };
        Ok(())
    }

    pub(in super::super) fn copy_buffer(
        &mut self,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        let state = self.cx.state;
        self.blit_for_buffer(src)?;
        let encoder = self.blit_for_buffer(dst)?;
        let src_state = state
            .resources
            .buffers
            .get(&src)
            .context("CopyBuffer: invalid src")?;
        let dst_state = state
            .resources
            .buffers
            .get(&dst)
            .context("CopyBuffer: invalid dst")?;
        if src_offset.saturating_add(size) > src_state.size
            || dst_offset.saturating_add(size) > dst_state.size
        {
            anyhow::bail!("CopyBuffer: size exceeds buffer bounds");
        }
        if super::super::api_log::enabled() {
            super::super::api_log::log_copy_buffer(src, dst, size);
        }
        unsafe {
            encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &src_state.buffer,
                mtl::ns_uint(src_offset),
                &dst_state.buffer,
                mtl::ns_uint(dst_offset),
                mtl::ns_uint(size),
            );
        }
        Ok(())
    }

    pub(in super::super) fn copy_texture_to_readback(
        &mut self,
        src: TextureHandle,
        dst: BufferHandle,
        layout: &TextureCopyFootprint,
    ) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.blit_for_buffer(dst)?;
        let src_state = state
            .resources
            .textures
            .get(&src)
            .context("CopyTextureToReadback: invalid src")?;
        src_state.level_extent(layout.mip_level)?;
        let dst_state = state
            .resources
            .buffers
            .get(&dst)
            .context("CopyTextureToReadback: invalid dst")?;
        unsafe {
            encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(&src_state.texture, 0, mtl::ns_uint(layout.mip_level), MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize {
                width: layout.width as usize,
                height: layout.height as usize,
                depth: 1,
            }, &dst_state.buffer, mtl::ns_uint(layout.footprint_offset), mtl::ns_uint(layout.tight_row_bytes()), mtl::ns_uint(layout.staging_bytes), MTLBlitOption::empty());
        };
        Ok(())
    }

    pub(in super::super) fn copy_render_target(
        &mut self,
        src: super::super::super::RenderTargetHandle,
        dst: TextureHandle,
    ) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.blit_for_texture(dst)?;
        let src_rt = state
            .resources
            .render_targets
            .get(&src)
            .context("CopyRenderTarget: src render target not found")?;
        let src_color = src_rt
            .colors
            .first()
            .and_then(|handle| state.resources.textures.get(handle))
            .context("CopyRenderTarget: src color texture not found")?;
        let dst_state = state
            .resources
            .textures
            .get(&dst)
            .context("CopyRenderTarget: dst texture not found")?;
        unsafe {
            encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(&src_color.texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize {
                width: src_rt.width as usize,
                height: src_rt.height as usize,
                depth: 1,
            }, &dst_state.texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 });
        };
        Ok(())
    }

    pub(in super::super) fn copy_render_target_depth(
        &mut self,
        src: super::super::super::RenderTargetHandle,
        dst: BufferHandle,
    ) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.blit_for_buffer(dst)?;
        let src_rt = state
            .resources
            .render_targets
            .get(&src)
            .context("CopyRenderTargetDepth: src render target not found")?;
        let depth = src_rt
            .depth_texture
            .as_deref()
            .context("CopyRenderTargetDepth: render target has no depth")?;
        let dst_state = state
            .resources
            .buffers
            .get(&dst)
            .context("CopyRenderTargetDepth: invalid dst")?;
        let row = crate::types::depth_row_bytes(src_rt.width);
        // SAFETY: コピー元は描画先全体で、コピー先の大きさは API で検査済み。
        unsafe {
            encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(depth, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize {
                width: src_rt.width as usize,
                height: src_rt.height as usize,
                depth: 1,
            }, &dst_state.buffer, 0, mtl::ns_uint(row), mtl::ns_uint(u64::from(row) * u64::from(src_rt.height)), MTLBlitOption::empty());
        };
        Ok(())
    }

    pub(in super::super) fn build_acceleration_structure(
        &mut self,
        build: &AccelBuildCommand,
    ) -> Result<()> {
        self.active.end();
        super::super::accel::encode_build(
            self.cx.state,
            self.cx.command_buffer,
            build,
            &mut self.uploads.accel_uploads,
        )?;
        self.has_recorded_gpu_work = true;
        Ok(())
    }

    /// One `memoryBarrierWithResources`; never dropped — a compute encoder is opened
    /// first if none is active. Same-resource entries deduped.
    pub(in super::super) fn resource_barrier(
        &mut self,
        barriers: &[ResourceBarrier],
    ) -> Result<()> {
        let state = self.cx.state;
        let mut seen: Vec<BarrierResource> = Vec::new();
        let mut resources: Vec<&mtl::ResourceRef> = Vec::new();
        for barrier in barriers {
            if seen.contains(&barrier.resource) {
                continue;
            }
            seen.push(barrier.resource);
            match barrier.resource {
                BarrierResource::Buffer(handle) => {
                    if let Some(buf_state) = state.resources.buffers.get(&handle) {
                        let buf_ref: &mtl::BufferRef = &buf_state.buffer;
                        resources.push(mtl::as_resource(buf_ref));
                    }
                }
                BarrierResource::Texture(handle) => {
                    if let Some(tex_state) = state.resources.textures.get(&handle) {
                        let tex_ref: &mtl::TextureRef = &tex_state.texture;
                        resources.push(mtl::as_resource(tex_ref));
                        // Dispatches access mip views, not the parent;
                        // barrier the views they actually touched.
                        for view in &tex_state.storage_views {
                            let view_ref: &mtl::TextureRef = view;
                            resources.push(mtl::as_resource(view_ref));
                        }
                    }
                }
                // Depth is not a sampled texture; the render pass orders depth access.
                // See `BarrierResource::DepthAttachment`.
                BarrierResource::DepthAttachment(_) => {}
            }
        }
        if resources.is_empty() {
            return Ok(());
        }
        if super::super::api_log::enabled() {
            let buffer_count = seen
                .iter()
                .filter(|r| matches!(r, BarrierResource::Buffer(_)))
                .count();
            super::super::api_log::log_resource_barrier(buffer_count, seen.len() - buffer_count);
        }
        let encoder = self.compute_encoder()?;
        // Explicit barriers may name resources no DeclaredUses marker
        // covered; declare them for residency as well.
        let declared: Vec<super::DeclaredUse> = barriers
            .iter()
            .map(|barrier| super::DeclaredUse {
                resource: barrier.resource,
                usage: barrier.after,
            })
            .collect();
        super::super::residency::declare_declared_uses(&encoder, state, &declared);
        let encoder = &encoder;
        let count: mtl::NSUInteger = resources.len() as mtl::NSUInteger;
        let ptr = resources.as_ptr();
        let () = unsafe { msg_send![encoder, memoryBarrierWithResources: ptr, count: count] };
        Ok(())
    }
}

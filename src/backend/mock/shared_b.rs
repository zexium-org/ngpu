use super::barrier_state::BarrierStreamBuilder;

use super::types_a::MockShared;

use super::*;

impl MockShared {
    pub(super) fn record_submit_sync(&self, sync: Option<&SubmitSync>) -> Result<()> {
        if let Some(sync) = sync {
            {
                let mut log = self.log.lock_unpoisoned();
                log.recorded_waits.push(sync.waits.clone());
                log.recorded_host_observed_waits
                    .push(sync.host_observed_waits.clone());
                log.recorded_deferred_host_writes
                    .push(sync.deferred_host_writes.clone());
            }
            for epoch in sync.waits.iter().chain(&sync.host_observed_waits) {
                self.finish_timeline_wait(epoch.context, epoch.value)?;
            }
            for write in &sync.deferred_host_writes {
                self.write_buffer(write.buffer, write.offset, &write.data)?;
            }
        } else {
            let mut log = self.log.lock_unpoisoned();
            log.recorded_waits.push(Vec::new());
            log.recorded_host_observed_waits.push(Vec::new());
            log.recorded_deferred_host_writes.push(Vec::new());
        }
        Ok(())
    }

    pub(super) fn execute_copy_buffer(
        &self,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        let mut tables = self.tables.write();
        let copy_len = usize::try_from(size)?;
        let src_data = {
            let src_buf = tables
                .buffers
                .get(&src)
                .ok_or_else(|| anyhow::anyhow!("CopyBuffer: invalid src"))?;
            if src_offset.saturating_add(copy_len as u64) > src_buf.size {
                anyhow::bail!("CopyBuffer: size exceeds src bounds");
            }
            let start = usize::try_from(src_offset)?;
            src_buf.data.span(start..start + copy_len)?.to_vec()
        };
        let dst_buf = tables
            .buffers
            .get_mut(&dst)
            .ok_or_else(|| anyhow::anyhow!("CopyBuffer: invalid dst"))?;
        if dst_offset.saturating_add(copy_len as u64) > dst_buf.size {
            anyhow::bail!("CopyBuffer: size exceeds dst bounds");
        }
        let dst_start = usize::try_from(dst_offset)?;
        dst_buf
            .data
            .span_mut(dst_start..dst_start + copy_len)?
            .copy_from_slice(&src_data);
        drop(tables);
        Ok(())
    }

    pub(super) fn execute_copy_texture_to_readback(
        &self,
        src: TextureHandle,
        dst: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<()> {
        let mut guard = self.tables.write();
        let tables = &mut *guard;
        let tex = tables
            .textures
            .get_mut(&src)
            .ok_or_else(|| anyhow::anyhow!("CopyTextureToReadback: invalid src"))?;
        let level = tex.level_mut(layout.mip_level)?;
        let row_bytes = layout.tight_row_bytes() as usize;
        let pitch = layout.row_pitch as usize;
        let dst_buf = tables
            .buffers
            .get_mut(&dst)
            .ok_or_else(|| anyhow::anyhow!("CopyTextureToReadback: invalid dst"))?;
        if dst_buf.size < layout.staging_bytes {
            anyhow::bail!("CopyTextureToReadback: dst too small");
        }
        // Disjoint table borrows; stage through a temporary to avoid split-borrow gymnastics.
        let mut src_data = Vec::with_capacity(row_bytes * layout.height as usize);
        for row in 0..layout.height as usize {
            let src_off = row * row_bytes;
            src_data.extend_from_slice(level.data.span(src_off..src_off + row_bytes)?);
        }
        for row in 0..layout.height as usize {
            let dst_off = usize::try_from(layout.footprint_offset)? + row * pitch;
            dst_buf
                .data
                .span_mut(dst_off..dst_off + row_bytes)?
                .copy_from_slice(src_data.span(row * row_bytes..(row + 1) * row_bytes)?);
        }
        drop(guard);
        Ok(())
    }

    #[cfg(feature = "graphics")]
    pub(super) fn render_to_target_execute(
        &self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: Vec<RenderCommand>,
    ) -> Result<()> {
        self.check_device(device)?;
        let attachments = {
            let tables = self.tables.read();
            let render_target = tables
                .render_targets
                .get(&target)
                .ok_or_else(|| anyhow::anyhow!("Invalid render target handle"))?;
            if render_target.device_handle != device {
                anyhow::bail!("Render target belongs to a different device");
            }
            let attachments = colors
                .iter()
                .map(|ops| {
                    let texture = usize::try_from(ops.index)
                        .ok()
                        .and_then(|index| render_target.textures.get(index).copied())
                        .ok_or_else(|| {
                            anyhow::anyhow!("Color attachment {} out of range", ops.index)
                        })?;
                    Ok((texture, ops.load))
                })
                .collect::<Result<Vec<_>>>()?;
            drop(tables);
            attachments
        };
        self.log.lock_unpoisoned().recorded_commands.push(commands);
        let mut tables = self.tables.write();
        for (texture, load) in attachments {
            let crate::types::LoadOp::Clear(clear_color) = load else {
                continue;
            };
            let pixel = [
                unorm8(clear_color.r),
                unorm8(clear_color.g),
                unorm8(clear_color.b),
                unorm8(clear_color.a),
            ];
            let data = &mut tables
                .textures
                .get_mut(&texture)
                .context("Render target texture missing")?
                .level_mut(0)?
                .data;
            let (chunks, _) = data.as_chunks_mut::<4>();
            for chunk in chunks {
                *chunk = pixel;
            }
        }
        drop(tables);
        Ok(())
    }

    #[cfg(all(test, feature = "graphics"))]
    pub(super) fn render_to_target(
        &self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        self.check_device(device)?;
        if !self.tables.read().render_targets.contains_key(&target) {
            anyhow::bail!("Invalid render target handle");
        }
        let mut builder = BarrierStreamBuilder::new(self.barrier_snapshot());
        let (attachments, has_depth): (Vec<TextureHandle>, bool) = builder
            .snapshot
            .render_targets
            .get(&target)
            .map_or_default(|(textures, has_depth)| {
                (
                    colors
                        .iter()
                        .filter_map(|ops| {
                            usize::try_from(ops.index)
                                .ok()
                                .and_then(|index| textures.get(index).copied())
                        })
                        .collect(),
                    *has_depth,
                )
            });
        // No recorded depth usage here, so record the conservative attachment write.
        let depth_attachment = has_depth.then_some(Usage::DEPTH_ATTACHMENT_WRITE);
        builder.render_segment(target, &attachments, depth_attachment, commands);
        self.validate_events(&builder.events)?;
        self.render_to_target_execute(device, target, colors, commands.to_vec())
    }

    pub(super) fn submit_standalone_execute(
        &self,
        ctx: ContextHandle,
        commands: Vec<GpuCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self.context_device(ctx)?;
        self.check_device(device)?;
        self.record_submit_sync(sync)?;
        for command in &commands {
            match command {
                GpuCommand::CopyBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => self.execute_copy_buffer(*src, *src_offset, *dst, *dst_offset, *size)?,
                GpuCommand::CopyTextureToReadback { src, dst, layout } => {
                    self.execute_copy_texture_to_readback(*src, *dst, *layout)?;
                }
                GpuCommand::WriteBuffer {
                    buffer,
                    offset,
                    data,
                } => self.apply_write_buffer(*buffer, *offset, data)?,
                GpuCommand::WriteTexture {
                    texture,
                    data,
                    width,
                    height,
                } => self.apply_write_texture_region(
                    *texture,
                    crate::backend::TextureRegion {
                        mip_level: 0,
                        x: 0,
                        y: 0,
                        width: *width,
                        height: *height,
                    },
                    data,
                )?,
                GpuCommand::WriteTextureRegion {
                    texture,
                    region,
                    data,
                } => self.apply_write_texture_region(*texture, *region, data)?,
                _ => {}
            }
        }
        {
            let mut log = self.log.lock_unpoisoned();
            log.recorded_compute_commands.push(commands);
            log.compute_dispatch_count += 1;
        }
        let (timeline_next, _) = self.device_parts(device)?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&timeline_next);
        {
            let state = self.context_arc(ctx)?;
            let mut state = state.lock_unpoisoned();
            state.last_submitted_seq = state.last_submitted_seq.max(tv);
        }
        self.execute_submit_immediately(ctx, tv)?;
        self.await_submit(ctx, tv)?;
        Ok(tv)
    }

    /// Validate once, rendezvous lock-free, then record and execute.
    #[cfg(test)]
    pub(super) fn submit_standalone(
        &self,
        ctx: ContextHandle,
        commands: Vec<GpuCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self.context_device(ctx)?;
        self.check_device(device)?;
        let mut builder = BarrierStreamBuilder::new(self.barrier_snapshot());
        for command in &commands {
            builder.gpu_command(command);
        }
        self.validate_events(&builder.events)?;
        self.await_rendezvous();
        self.submit_standalone_execute(ctx, commands, sync)
    }

    /// Validate the whole stream before any batch executes, rendezvous lock-free, then execute;
    /// shared by direct and session paths so neither needs the global mutex.
    pub(super) fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: Vec<GraphCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self.context_device(ctx)?;
        self.check_device(device)?;
        #[cfg(not(feature = "graphics"))]
        if commands
            .iter()
            .any(|command| matches!(command, GraphCommand::Render { .. }))
        {
            anyhow::bail!("render graph commands require the `graphics` feature");
        }
        let mut builder = BarrierStreamBuilder::new(self.barrier_snapshot());
        for command in &commands {
            match command {
                GraphCommand::Compute(gpu) => builder.gpu_command(gpu),
                GraphCommand::Render {
                    target,
                    attachments,
                    depth_attachment,
                    commands: render_commands,
                    ..
                } => {
                    #[cfg(feature = "graphics")]
                    builder.render_segment(
                        *target,
                        attachments,
                        *depth_attachment,
                        render_commands,
                    );
                    #[cfg(not(feature = "graphics"))]
                    let _ = (target, attachments, depth_attachment, render_commands);
                }
            }
        }
        self.validate_events(&builder.events)?;
        self.await_rendezvous();
        self.log
            .lock_unpoisoned()
            .recorded_graph_syncs
            .push(sync.is_some());
        let mut batch: Vec<GpuCommand> = Vec::new();
        let mut last_tv = self.gpu_progress(ctx);
        for command in commands {
            match command {
                GraphCommand::Compute(gpu) => batch.push(gpu),
                GraphCommand::Render {
                    target,
                    colors,
                    commands: render_commands,
                    ..
                } => {
                    #[cfg(feature = "graphics")]
                    {
                        if !batch.is_empty() {
                            #[expect(
                                unused_assignments,
                                reason = "timeline advances again after the render segment"
                            )]
                            {
                                last_tv = self.submit_standalone_execute(
                                    ctx,
                                    std::mem::take(&mut batch),
                                    sync,
                                )?;
                            }
                        }
                        self.render_to_target_execute(device, target, &colors, render_commands)?;
                        last_tv = self.submit_standalone_execute(ctx, Vec::new(), sync)?;
                    }
                    #[cfg(not(feature = "graphics"))]
                    {
                        let _ = (target, colors, render_commands);
                        anyhow::bail!("render graph commands rejected above");
                    }
                }
            }
        }
        if !batch.is_empty() {
            last_tv = self.submit_standalone_execute(ctx, batch, sync)?;
        }
        Ok(last_tv)
    }
}

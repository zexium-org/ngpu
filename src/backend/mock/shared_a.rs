use super::barrier_state::{BarrierEvent, BarrierSnapshot, BindlessRef};

use super::types_a::{MockContextState, MockPendingSubmit, MockShared};

use super::*;

impl MockShared {
    pub(super) fn context_arc(&self, ctx: ContextHandle) -> Result<Arc<Mutex<MockContextState>>> {
        self.tables
            .read()
            .contexts
            .get(&ctx)
            .map(Arc::clone)
            .context("invalid context handle")
    }

    pub(super) fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        Ok(self.context_arc(ctx)?.lock_unpoisoned().device)
    }

    pub(super) fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.context_arc(ctx)
            .map_or(0, |state| state.lock_unpoisoned().completed)
    }

    pub(super) fn device_parts(
        &self,
        device: DeviceHandle,
    ) -> Result<(
        Arc<std::sync::atomic::AtomicU64>,
        Arc<crate::backend::submission_worker::SubmissionWorker>,
    )> {
        let tables = self.tables.read();
        let dev = tables
            .devices
            .get(&device)
            .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
        let parts = (
            Arc::clone(&dev.timeline_next),
            Arc::clone(&dev.submission_worker),
        );
        drop(tables);
        Ok(parts)
    }

    pub(super) fn check_device(&self, device: DeviceHandle) -> Result<()> {
        if self.tables.read().devices.contains_key(&device) {
            Ok(())
        } else {
            anyhow::bail!("Invalid device handle")
        }
    }

    pub(super) fn scheduled_horizon(&self, device: DeviceHandle) -> u64 {
        self.tables.read().devices.get(&device).map_or(0, |dev| {
            dev.timeline_next.load(Ordering::Acquire).saturating_sub(1)
        })
    }

    pub(super) fn complete_device_seq_on_all_contexts(&self, device: DeviceHandle, seq: u64) {
        let contexts: Vec<_> = self
            .tables
            .read()
            .contexts
            .values()
            .map(Arc::clone)
            .collect();
        for ctx in contexts {
            let mut state = ctx.lock_unpoisoned();
            if state.device == device {
                state.completed = state.completed.max(seq);
                state.last_submitted_seq = state.last_submitted_seq.max(seq);
            }
        }
    }

    #[cfg(feature = "graphics")]
    pub(super) fn push_context_signal(&self, ctx: ContextHandle, signal: crate::signal::Signal) {
        if let Ok(state) = self.context_arc(ctx) {
            state.lock_unpoisoned().signal_queue.push(signal);
        }
    }

    pub(super) fn pending_submit(&self, ctx: ContextHandle, tv: u64) -> Result<MockPendingSubmit> {
        Ok(MockPendingSubmit {
            tv,
            context_state: self.context_arc(ctx)?,
        })
    }

    /// Enqueue on the FIFO worker so ordering matches real backends.
    #[cfg(feature = "graphics")]
    pub(super) fn enqueue_submit(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let (_, worker) = self.device_parts(device)?;
        worker.check_error()?;
        worker.enqueue(tv, Box::new(self.pending_submit(ctx, tv)?))
    }

    /// Run synchronously on the caller thread (no worker mutex wait).
    pub(super) fn execute_submit_immediately(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let (_, worker) = self.device_parts(device)?;
        worker.execute_immediately(tv, Box::new(self.pending_submit(ctx, tv)?))
    }

    pub(super) fn await_submit(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let (_, worker) = self.device_parts(device)?;
        worker.wait_submitted(tv)
    }

    pub(super) fn finish_timeline_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        let device = self.context_device(ctx)?;
        if let Ok((_, worker)) = self.device_parts(device) {
            worker.flush()?;
            let horizon = self.scheduled_horizon(device);
            worker.wait_submitted_if_scheduled(value, horizon)?;
        }
        self.log.lock_unpoisoned().wait_until_count += 1;
        let state = self.context_arc(ctx)?;
        let mut state = state.lock_unpoisoned();
        state.completed = state.completed.max(value);
        drop(state);
        Ok(())
    }

    pub(super) fn forget_resource(&self, resource: BarrierResource) {
        self.barrier.lock_unpoisoned().forget(resource);
    }

    pub(super) fn barrier_snapshot(&self) -> BarrierSnapshot {
        let tables = self.tables.read();
        let mut bindless = HashMap::new();
        for (handle, buffer) in &tables.buffers {
            if buffer.bindless_index != 0 {
                bindless.insert(buffer.bindless_index, BindlessRef::Buffer(*handle));
            }
        }
        for (handle, texture) in &tables.textures {
            for (mip, index) in texture.storage_indices.iter().enumerate() {
                if let Ok(mip) = u32::try_from(mip) {
                    bindless.insert(*index, BindlessRef::TextureStorage(*handle, mip));
                }
            }
            if let Some(index) = texture.sampled_bindless_index {
                bindless.insert(index, BindlessRef::TextureSampled(*handle));
            }
        }
        BarrierSnapshot {
            bindless,
            #[cfg(feature = "graphics")]
            render_targets: tables
                .render_targets
                .iter()
                .map(|(handle, target)| {
                    (
                        *handle,
                        (target.textures.clone(), target.depth_format.is_some()),
                    )
                })
                .collect(),
        }
    }

    /// Validate against a clone; commit only on success. Nothing records before `Ok`.
    pub(super) fn validate_events(&self, events: &[BarrierEvent]) -> Result<()> {
        let enforce = self.barrier_validation.load(Ordering::Relaxed);
        let mut guard = self.barrier.lock_unpoisoned();
        let mut next = guard.clone();
        next.apply(events, enforce)?;
        next.submit_boundary();
        *guard = next;
        drop(guard);
        Ok(())
    }

    pub(super) fn await_rendezvous(&self) {
        let hook = self.submit_rendezvous.lock_unpoisoned().clone();
        if let Some(hook) = hook {
            hook.wait();
        }
    }

    pub(super) fn write_buffer(
        &self,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        self.apply_write_buffer(buffer, offset, data)?;
        // Host writes synchronize outside the barrier model.
        self.forget_resource(BarrierResource::Buffer(buffer));
        Ok(())
    }

    /// Encoder-recorded write: applies data without forgetting the
    /// resource; the barrier tracker keeps its `COPY_WRITE` record.
    pub(super) fn apply_write_buffer(
        &self,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        let mut tables = self.tables.write();
        let buf = tables
            .buffers
            .get_mut(&buffer)
            .ok_or_else(|| anyhow::anyhow!("Invalid buffer handle"))?;
        let start = usize::try_from(offset)?;
        let end = start + data.len();
        if end > usize::try_from(buf.size)? {
            anyhow::bail!("Write exceeds buffer size");
        }
        buf.data.span_mut(start..end)?.copy_from_slice(data);
        drop(tables);
        Ok(())
    }

    pub(super) fn write_texture_region(
        &self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        self.apply_write_texture_region(texture, region, data)?;
        self.forget_resource(BarrierResource::Texture(texture));
        Ok(())
    }

    pub(super) fn apply_write_texture_region(
        &self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        let mut tables = self.tables.write();
        let tex = tables
            .textures
            .get_mut(&texture)
            .ok_or_else(|| anyhow::anyhow!("Invalid texture handle"))?;
        let bpp = tex.format.bytes_per_pixel() as usize;
        let level = tex.level_mut(region.mip_level)?;
        let (x, y, width, height) = (region.x, region.y, region.width, region.height);
        if x + width > level.width || y + height > level.height {
            anyhow::bail!(
                "Region out of bounds: {width}x{height} at ({x},{y}) exceeds {}x{} mip {}",
                level.width,
                level.height,
                region.mip_level
            );
        }
        let expected_size = (width * height) as usize * bpp;
        if data.len() != expected_size {
            anyhow::bail!(
                "Data size mismatch: expected {}, got {}",
                expected_size,
                data.len()
            );
        }
        let tex_row_bytes = level.width as usize * bpp;
        for row in 0..(height as usize) {
            let src_offset = row * (width as usize) * bpp;
            let dst_offset = ((y as usize + row) * tex_row_bytes) + (x as usize * bpp);
            let row_bytes = (width as usize) * bpp;
            level
                .data
                .span_mut(dst_offset..dst_offset + row_bytes)?
                .copy_from_slice(data.span(src_offset..src_offset + row_bytes)?);
        }
        drop(tables);
        Ok(())
    }
}

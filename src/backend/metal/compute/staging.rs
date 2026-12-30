use super::{
    Borrow, BufferHandle, CommandRecorder, Context, ContextHandle, GpuCommand, MTLSharedEvent,
    MetalState, MutexExt, RecordContext, Result, StagedBufferUpload, StagedUploads,
    SubmissionUploads, TextureHandle, TextureRegion, TextureStagingEntry, device_of, mtl,
    submission_has_gpu_encoder_work,
};

/// `uploads` advances in place, so repeated calls share one staging pre-pass.
pub(in super::super) fn record_commands_to_buffer<'a, C: Borrow<GpuCommand>>(
    cx: RecordContext<'a>,
    commands: &[C],
    prologue_row: Option<u32>,
    uploads: &mut SubmissionUploads<'a>,
) -> Result<()> {
    let mut recorder = CommandRecorder::new(cx, commands, prologue_row, uploads);
    for command in commands.iter().map(Borrow::borrow) {
        recorder.record(command)?;
    }
    recorder.finish();
    Ok(())
}

/// Accumulates staged uploads for [`stage_uploads`]; see it for pairing rules.
pub(in super::super) struct UploadStager<'s> {
    state: &'s MetalState,
    ctx: ContextHandle,
    device: mtl::Device,
    fast_path_allowed: bool,
    belt_slices: Vec<StagedBufferUpload>,
    texture_scratches: Vec<TextureStagingEntry>,
    has_gpu_work: bool,
}

impl UploadStager<'_> {
    const SMALL_WRITE_THRESHOLD: usize = 4096;

    pub(in super::super) fn context(
        &self,
    ) -> Result<&super::super::types::SharedMetalSubmissionContext> {
        self.state
            .contexts
            .map
            .get(&self.ctx)
            .context("stage_uploads: invalid context handle")
    }

    pub(in super::super) fn stage_write_buffer(
        &mut self,
        buffer: BufferHandle,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let host_mapped_contents = self
            .state
            .resources
            .buffers
            .get(&buffer)
            .is_some_and(|b| b.placement.host_mapped());
        let fast_path = self.fast_path_allowed
            && !self.has_gpu_work
            && host_mapped_contents
            && data.len() <= Self::SMALL_WRITE_THRESHOLD;
        if fast_path {
            return Ok(());
        }
        let slice = self
            .context()?
            .lock_unpoisoned()
            .staging_belt
            .write(&self.device, data)?;
        self.belt_slices.push(slice);
        self.has_gpu_work = true;
        Ok(())
    }

    pub(in super::super) fn stage_texture_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let entry = self
            .context()?
            .lock_unpoisoned()
            .texture_staging_pool
            .acquire(&self.device, u64::try_from(bytes.len())?)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), entry.mapped_ptr(), bytes.len());
        }
        entry.flush(bytes.len());
        self.texture_scratches.push(entry);
        self.has_gpu_work = true;
        Ok(())
    }

    pub(in super::super) fn stage_buffer_to_texture(
        &mut self,
        src: BufferHandle,
        src_offset: u64,
        dst: TextureHandle,
        region: &TextureRegion,
    ) -> Result<()> {
        let tex = self
            .state
            .resources
            .textures
            .get(&dst)
            .context("CopyBufferToTexture: invalid texture handle")?;
        let bpp = tex.format.bytes_per_pixel();
        let flat_len = usize::try_from(region.width)?
            .checked_mul(usize::try_from(region.height)?)
            .and_then(|pixels| pixels.checked_mul(usize::try_from(bpp).ok()?))
            .context("CopyBufferToTexture: flat byte size overflow")?;
        if flat_len == 0 {
            return Ok(());
        }
        let data = super::super::buffer::cpu_writable_flat_slice(
            &self.state.resources.buffers,
            src,
            src_offset,
            flat_len,
        )?;
        self.stage_texture_bytes(data)
    }

    pub(in super::super) fn stage_command(&mut self, cmd: &GpuCommand) -> Result<()> {
        match cmd {
            GpuCommand::WriteBuffer { buffer, data, .. } => self.stage_write_buffer(*buffer, data),
            GpuCommand::WriteTexture { data, .. } | GpuCommand::WriteTextureRegion { data, .. } => {
                if data.is_empty() {
                    return Ok(());
                }
                self.stage_texture_bytes(data)
            }
            GpuCommand::CopyBufferToTexture {
                src,
                src_offset,
                dst,
                region,
                ..
            } => self.stage_buffer_to_texture(*src, *src_offset, *dst, region),
            GpuCommand::ClearBuffer { .. }
            | GpuCommand::CopyBuffer { .. }
            | GpuCommand::CopyTexture { .. }
            | GpuCommand::CopyTextureRegion { .. }
            | GpuCommand::CopyTextureToReadback { .. }
            | GpuCommand::CopyToCpuReadableTwin { .. }
            | GpuCommand::CopyRenderTarget { .. }
            | GpuCommand::CopyRenderTargetDepth { .. }
            | GpuCommand::SetPipeline(_)
            | GpuCommand::BindResourcesRaw { .. }
            | GpuCommand::Dispatch { .. }
            | GpuCommand::DispatchBatch { .. }
            | GpuCommand::DispatchIndirect { .. }
            | GpuCommand::BuildAccelerationStructure(_) => {
                self.has_gpu_work = true;
                Ok(())
            }
            GpuCommand::FrameTableStaging { .. }
            | GpuCommand::ResourceBarrier(_)
            | GpuCommand::DeclaredUses(_)
            | GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::TraceRays { .. } => Ok(()),
        }
    }
}

/// Pre-stage uploads in command order; returns `(belt_slices, texture_scratches,
/// gpu_idle)`, pairing slices with matching commands. `gpu_idle` is computed here
/// so pre-pass and record loop agree on the fast path.
pub(in super::super) fn stage_uploads<C: Borrow<GpuCommand>>(
    state: &MetalState,
    ctx: ContextHandle,
    device_handle: super::super::super::DeviceHandle,
    commands: &[C],
) -> Result<StagedUploads> {
    let has_upload = commands.iter().any(|c| {
        matches!(
            c.borrow(),
            GpuCommand::WriteBuffer { .. }
                | GpuCommand::WriteTexture { .. }
                | GpuCommand::WriteTextureRegion { .. }
                | GpuCommand::CopyBufferToTexture { .. }
        )
    });

    let gpu_idle = state.contexts.map.get(&ctx).is_none_or(|sc_arc| {
        let sc = sc_arc.lock_unpoisoned();
        sc.last_committed_timeline
            .is_none_or(|last| sc.timeline_event.signaledValue() >= last)
    });

    if !has_upload {
        return Ok((Vec::new(), Vec::new(), gpu_idle));
    }

    if let Some(sc_arc) = state.contexts.map.get(&ctx) {
        let mut sc = sc_arc.lock_unpoisoned();
        let completed = sc.timeline_event.signaledValue();
        sc.staging_belt.reclaim(completed);
        sc.texture_staging_pool.reclaim(completed);
    }

    let mut stager = UploadStager {
        state,
        ctx,
        device: device_of(state, device_handle)?.device.clone(),
        fast_path_allowed: gpu_idle && submission_has_gpu_encoder_work(commands),
        belt_slices: Vec::new(),
        texture_scratches: Vec::new(),
        has_gpu_work: false,
    };
    for cmd in commands.iter().map(Borrow::borrow) {
        stager.stage_command(cmd)?;
    }
    Ok((stager.belt_slices, stager.texture_scratches, gpu_idle))
}

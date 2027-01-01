use super::{
    BeltSession, Borrow, BufferHandle, CommandRecorder, Context, ContextHandle, GpuCommand,
    GraphCommand, MTLSharedEvent, MetalState, MutexExt, RecordContext, Result, StagedBufferUpload,
    StagedUploads, SubmissionUploads, TextureHandle, TextureRegion, TextureStagingEntry, device_of,
    mtl, submission_has_gpu_encoder_work,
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
    write_staged: Vec<bool>,
    texture_scratches: Vec<TextureStagingEntry>,
    belt_session: BeltSession,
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
            self.write_staged.push(false);
            return Ok(());
        }
        let context = self.context()?.clone();
        let device = self.device.clone();
        let slice = context.lock_unpoisoned().staging_belt.write_session(
            &mut self.belt_session,
            &device,
            data,
        )?;
        self.belt_slices.push(slice);
        self.write_staged.push(true);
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
            // A barrier opens a compute encoder at record time, so a later
            // WriteBuffer must not take the CPU fast path past it.
            GpuCommand::ResourceBarrier(barriers) => {
                if !barriers.is_empty() {
                    self.has_gpu_work = true;
                }
                Ok(())
            }
            GpuCommand::FrameTableStaging { .. }
            | GpuCommand::DeclaredUses(_)
            | GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::TraceRays { .. } => Ok(()),
        }
    }
}

fn gpu_idle(state: &MetalState, ctx: ContextHandle) -> bool {
    state.contexts.map.get(&ctx).is_none_or(|sc_arc| {
        let sc = sc_arc.lock_unpoisoned();
        sc.last_committed_timeline
            .is_none_or(|last| sc.timeline_event.signaledValue() >= last)
    })
}

fn reclaim_staging(state: &MetalState, ctx: ContextHandle) {
    if let Some(sc_arc) = state.contexts.map.get(&ctx) {
        let mut sc = sc_arc.lock_unpoisoned();
        let completed = sc.timeline_event.signaledValue();
        sc.staging_belt.reclaim(completed);
        sc.texture_staging_pool.reclaim(completed);
    }
}

fn new_stager(
    state: &MetalState,
    ctx: ContextHandle,
    device_handle: super::super::super::DeviceHandle,
    fast_path_allowed: bool,
) -> Result<UploadStager<'_>> {
    Ok(UploadStager {
        state,
        ctx,
        device: device_of(state, device_handle)?.device.clone(),
        fast_path_allowed,
        belt_slices: Vec::new(),
        write_staged: Vec::new(),
        texture_scratches: Vec::new(),
        belt_session: BeltSession::new(),
        has_gpu_work: false,
    })
}

impl UploadStager<'_> {
    fn finish(self) -> StagedUploads {
        StagedUploads {
            belt_slices: self.belt_slices,
            write_staged: self.write_staged,
            texture_scratches: self.texture_scratches,
            belt_session: self.belt_session,
        }
    }
}

/// Pre-stage uploads in command order, pairing slices with matching
/// commands. The fast-path decision is recorded in `write_staged` here;
/// the recorder consumes it verbatim.
pub(in super::super) fn stage_uploads<C: Borrow<GpuCommand>>(
    state: &MetalState,
    ctx: ContextHandle,
    device_handle: super::super::super::DeviceHandle,
    commands: &[C],
) -> Result<StagedUploads> {
    let idle = gpu_idle(state, ctx);
    reclaim_staging(state, ctx);
    let mut stager = new_stager(
        state,
        ctx,
        device_handle,
        idle && submission_has_gpu_encoder_work(commands),
    )?;
    for cmd in commands.iter().map(Borrow::borrow) {
        stager.stage_command(cmd)?;
    }
    Ok(stager.finish())
}

/// Graph variant: scan in graph order so a render pass counts as prior GPU
/// work. A `WriteBuffer` after a render pass therefore stages through the
/// belt (ordered after the pass) instead of CPU-writing host-mapped memory
/// the still-unexecuted pass would then read.
pub(in super::super) fn stage_uploads_graph(
    state: &MetalState,
    ctx: ContextHandle,
    device_handle: super::super::super::DeviceHandle,
    commands: &[GraphCommand],
) -> Result<StagedUploads> {
    let idle = gpu_idle(state, ctx);
    reclaim_staging(state, ctx);
    let compute_cmds: Vec<&GpuCommand> = commands
        .iter()
        .filter_map(|c| match c {
            GraphCommand::Compute(gpu_cmd) => Some(gpu_cmd),
            GraphCommand::Render { .. } => None,
        })
        .collect();
    let mut stager = new_stager(
        state,
        ctx,
        device_handle,
        idle && submission_has_gpu_encoder_work(&compute_cmds),
    )?;
    for cmd in commands {
        match cmd {
            GraphCommand::Compute(gpu_cmd) => stager.stage_command(gpu_cmd)?,
            GraphCommand::Render { .. } => stager.has_gpu_work = true,
        }
    }
    Ok(stager.finish())
}

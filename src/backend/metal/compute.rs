//! Metal compute submission: pipeline creation, command recording, staging,
//! and submit paths, split into submodules under 500 lines each.

pub(super) use super::super::shared;
pub(super) use super::super::{
    ComputePipelineHandle, ContextHandle, DeviceHandle, GpuCommand, GraphCommand, RenderCommand,
    ShaderHandle, SubmitSync,
};
pub(super) use super::mtl;
pub(super) use super::staging::{BeltSession, TextureStagingEntry};
pub(super) use super::types::MetalSlotKey;
pub(super) use super::types::RESOURCE_SLOT_BUFFER;
pub(super) use super::types::{ComputePipelineState, MetalState, PushLayout};
pub(super) use crate::backend::{
    AccelBuildCommand, BarrierResource, BufferHandle, DeclaredUse, ResourceBarrier,
    TextureCopyFootprint, TextureHandle, TextureRegion,
};
pub(super) use crate::checked::{CheckedSpan, read_u32_ne};
pub(super) use crate::slang::SlangStage;
pub(super) use crate::slang::parse_numthreads;
pub(super) use crate::sync::MutexExt;
pub(super) use crate::timeline::TimelineValue;
pub(super) use crate::tracy_zone;
pub(super) use crate::types::{BufferFlags, BufferKind, ResourceCategory};
pub(super) use anyhow::{Context, Result};
pub(super) use mtl::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLDevice, MTLFunction, MTLLibrary, MTLRenderCommandEncoder,
    MTLSharedEvent,
};
pub(super) use mtl::{MTLBlitOption, MTLOrigin, MTLSize};
pub(super) use objc2::msg_send;
pub(super) use objc2::rc::{Retained, autoreleasepool};
pub(super) use std::borrow::Borrow;
pub(super) use std::sync::Arc;
pub(super) use std::sync::OnceLock;
pub(super) use std::sync::atomic::{AtomicU64, Ordering};

/// Fallback when `[numthreads]` cannot be parsed.
const DEFAULT_WORKGROUP: [u32; 3] = [64, 1, 1];

mod encoder;
mod graph;
mod pipeline;
mod recorder_a;
mod recorder_b;
mod render;
mod sidecar;
mod slots;
mod staging;
mod submit;

pub(super) use encoder::begin_compute_encoder;
pub(super) use graph::submit_graph;
pub(super) use pipeline::{create, destroy};
pub(super) use render::read_command_buffer_error_description;
pub(super) use submit::submit;

use encoder::{thread_group_size, write_host_mapped};
use pipeline::summarise_commands;
use render::record_render_pass_to_buffer;
use sidecar::{
    buffer_stride_for_arg_index, encode_wait_for_epochs, maybe_log_mem_diag, resolve_host_sidecar,
};
use slots::{
    apply_cpu_epoch_waits, collect_metal_slots_from_gpu_commands, graph_slot_set,
    submission_has_gpu_encoder_work,
};
use staging::{record_commands_to_buffer, stage_uploads, stage_uploads_graph};
use submit::{
    commit_submission, context_signaled_value, device_of, ensure_device_alive, open_command_buffer,
};

/// One encoder at a time per command buffer; variants make "both open"
/// unrepresentable and encoder access total (no `Option` to unwrap).
enum ActiveEncoder {
    Idle,
    Compute(mtl::ComputeCommandEncoder),
    Blit(mtl::BlitCommandEncoder),
}

impl ActiveEncoder {
    fn end(&mut self) {
        match std::mem::replace(self, Self::Idle) {
            Self::Idle => {}
            Self::Compute(encoder) => {
                if super::api_log::enabled() {
                    super::api_log::log_encoder_end("compute");
                }
                encoder.endEncoding();
            }
            Self::Blit(encoder) => {
                if super::api_log::enabled() {
                    super::api_log::log_encoder_end("blit");
                }
                encoder.endEncoding();
            }
        }
    }
}

struct RecordContext<'a> {
    state: &'a MetalState,
    command_buffer: &'a mtl::CommandBufferRef,
    logical_device: &'a super::types::LogicalDevice,
    ctx: ContextHandle,
    /// This compute segment's frame-table snapshot, if it has bindings.
    snapshot: Option<super::frame_table::FrameTableSnapshot>,
}

/// Staged uploads in command order: `belt_slices`/`texture_scratches` pair with
/// the i-th matching command; cursors persist across batches of one submission.
/// `write_staged` is the pre-pass decision for each non-empty `WriteBuffer`
/// (true = consume a belt slice, false = CPU fast path); the recorder must
/// not re-derive it, or batch/render boundaries desync the pairing.
/// `accel_uploads` must outlive the command buffer.
struct SubmissionUploads<'a> {
    belt_slices: &'a [StagedBufferUpload],
    write_staged: &'a [bool],
    texture_scratches: &'a [TextureStagingEntry],
    belt_idx: usize,
    write_idx: usize,
    tex_idx: usize,
    accel_uploads: Vec<mtl::Buffer>,
}

impl<'a> SubmissionUploads<'a> {
    const fn new(
        belt_slices: &'a [StagedBufferUpload],
        write_staged: &'a [bool],
        texture_scratches: &'a [TextureStagingEntry],
    ) -> Self {
        Self {
            belt_slices,
            write_staged,
            texture_scratches,
            belt_idx: 0,
            write_idx: 0,
            tex_idx: 0,
            accel_uploads: Vec::new(),
        }
    }

    fn next_write_staged(&mut self) -> Result<bool> {
        let staged = self
            .write_staged
            .get(self.write_idx)
            .copied()
            .context("WriteBuffer: write_staged index out of range (pre-pass mismatch)")?;
        self.write_idx += 1;
        Ok(staged)
    }

    fn next_belt_slice(&mut self) -> Result<&'a StagedBufferUpload> {
        let slices: &'a [StagedBufferUpload] = self.belt_slices;
        let slice = slices
            .get(self.belt_idx)
            .context("WriteBuffer: belt_slices index out of range (pre-pass mismatch)")?;
        self.belt_idx += 1;
        Ok(slice)
    }

    fn next_texture_scratch(&mut self, command: &str) -> Result<&'a TextureStagingEntry> {
        let scratches: &'a [TextureStagingEntry] = self.texture_scratches;
        let scratch = scratches
            .get(self.tex_idx)
            .with_context(|| format!("{command}: texture_scratches index out of range"))?;
        self.tex_idx += 1;
        Ok(scratch)
    }

    fn into_accel_uploads(self) -> Vec<mtl::Buffer> {
        self.accel_uploads
    }
}

/// Records one batch, lazily switching blit/compute encoders; Metal's sequential
/// encoder execution preserves ordering. The active encoder ends on every exit
/// path: Metal asserts at dealloc if one was never ended.
struct CommandRecorder<'a, 'u> {
    cx: RecordContext<'a>,
    uploads: &'u mut SubmissionUploads<'a>,
    prologue_row: Option<u32>,
    debug_groups: bool,
    active: ActiveEncoder,
    current_pipeline: Option<&'a ComputePipelineState>,
    has_recorded_gpu_work: bool,
    blit_touched_bufs: Vec<BufferHandle>,
    blit_touched_texs: Vec<TextureHandle>,
    /// Declared uses seen before a compute encoder opened; declared
    /// for residency when it does (see residency.rs).
    pending_declared: Vec<DeclaredUse>,
    timer: Option<super::dispatch_timing::DispatchTimer>,
    last_push_bytes: Option<Vec<u8>>,
}

type StagedBufferUpload = (mtl::Buffer, u64);

/// Output of the staging pre-pass; `belt_session` owns the chunks behind
/// `belt_slices` until commit tags them with the submission token.
struct StagedUploads {
    belt_slices: Vec<StagedBufferUpload>,
    write_staged: Vec<bool>,
    texture_scratches: Vec<TextureStagingEntry>,
    belt_session: BeltSession,
}

struct CommitRequest<'a> {
    command_buffer: mtl::CommandBuffer,
    sync: Option<&'a SubmitSync>,
    log_kind: &'static str,
    api_log_commit: bool,
    commit_instant: Option<std::time::Instant>,
    /// Every frame-table snapshot of this submission (compute plus one
    /// per render segment with bindings).
    frame_snapshots: Vec<super::frame_table::FrameTableSnapshot>,
    belt_session: BeltSession,
    texture_scratches: Vec<TextureStagingEntry>,
    accel_uploads: Vec<mtl::Buffer>,
}

struct RenderPassSubmit<'a> {
    target: super::super::RenderTargetHandle,
    color_ops: &'a [crate::types::ColorPassOps],
    commands: &'a [RenderCommand],
    prologue_row: Option<u32>,
    snapshot: Option<super::frame_table::FrameTableSnapshot>,
}

//! Compute pipeline and dispatch logic.

use super::super::shared;
use super::super::{
    ComputePipelineHandle, ContextHandle, DeviceHandle, GpuCommand, GraphCommand, RenderCommand,
    ShaderHandle, SubmitSync,
};
use super::staging::TextureStagingEntry;
use super::types::MetalSlotKey;
use super::types::RESOURCE_SLOT_BUFFER;
use super::types::{ComputePipelineState, MetalState, PushLayout};
use crate::backend::{
    AccelBuildCommand, BarrierResource, BufferHandle, ResourceBarrier, TextureCopyFootprint,
    TextureHandle, TextureRegion,
};
use crate::checked::{CheckedSpan, read_u32_ne};
use crate::slang::SlangStage;
use crate::slang::parse_numthreads;
use crate::sync::MutexExt;
use crate::tracy_zone;
use std::borrow::Borrow;
use std::sync::Arc;

/// Fallback workgroup size used when a compute shader's `[numthreads]` annotation
/// cannot be parsed. Matches the Metal/Slang default used elsewhere in the codebase.
const DEFAULT_WORKGROUP: [u32; 3] = [64, 1, 1];
use crate::timeline::TimelineValue;
use crate::types::{BufferFlags, BufferKind, ResourceCategory};
use objc2::rc::{Retained, autoreleasepool};

/// True when this submission records GPU encoder work beyond CPU-only `WriteBuffer` nodes.
///
/// CPU-mapped `WriteBuffer` fast paths are only sound when a dispatch (or other GPU
/// command) in the *same* command buffer follows the write. Upload-only submissions
/// must use the blit slow path so a later submission on the queue observes the data.
fn submission_has_gpu_encoder_work<C: Borrow<GpuCommand>>(commands: &[C]) -> bool {
    commands.iter().any(|c| {
        !matches!(
            c.borrow(),
            GpuCommand::WriteBuffer { .. }
                | GpuCommand::FrameTableStaging { .. }
                | GpuCommand::ResourceBarrier(_)
                | GpuCommand::DeclaredUses(_)
        )
    })
}

const fn metal_slot_key_from_category(cat: ResourceCategory, index: u32) -> Option<MetalSlotKey> {
    match cat {
        ResourceCategory::Scattered => Some(MetalSlotKey::StorageBuffer(index)),
        ResourceCategory::Broadcast => Some(MetalSlotKey::UniformBuffer(index)),
        ResourceCategory::Texture => Some(MetalSlotKey::Texture(index)),
        ResourceCategory::StorageImage => Some(MetalSlotKey::StorageImage(index)),
        ResourceCategory::Sampler => None,
        ResourceCategory::Accel => Some(MetalSlotKey::Accel(index)),
    }
}

fn collect_metal_slots_from_raw_bind(
    indices: &[u32],
    categories: &[Option<ResourceCategory>],
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    for (i, &idx) in indices.iter().enumerate() {
        if let Some(Some(cat)) = categories.get(i)
            && let Some(key) = metal_slot_key_from_category(*cat, idx)
        {
            slots.push(key);
        }
    }
    slots
}

fn collect_metal_slots_from_graph_commands(
    state: &MetalState,
    commands: &[GraphCommand],
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    let mut current_compute_pipeline = None;
    let mut current_render_pipeline = None;
    for gc in commands {
        match gc {
            GraphCommand::Compute(cmd) => {
                collect_metal_slots_from_gpu_command(
                    state,
                    cmd,
                    &mut current_compute_pipeline,
                    &mut slots,
                );
            }
            GraphCommand::Render {
                commands: render_cmds,
                ..
            } => {
                for rc in render_cmds {
                    match rc {
                        RenderCommand::SetPipeline(p) | RenderCommand::SetMeshPipeline(p) => {
                            current_render_pipeline = Some(*p);
                        }
                        RenderCommand::BindResources {
                            buffers: buf_handles,
                        } => {
                            for h in buf_handles {
                                if let Some(buf) = state.resources.buffers.get(h) {
                                    slots.push(MetalSlotKey::from_buffer(
                                        buf.access,
                                        buf.arg_buffer_index,
                                    ));
                                }
                            }
                        }
                        RenderCommand::BindResourcesRaw { indices, .. } => {
                            if let Some(h) = current_render_pipeline
                                && let Some(p) = state.resources.pipelines.get(&h)
                            {
                                slots.extend(collect_metal_slots_from_raw_bind(
                                    indices,
                                    &p.push_constant_categories,
                                ));
                            }
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for h in handles {
                                if let Some(key) =
                                    metal_slot_key_from_category(h.category(), h.index())
                                {
                                    slots.push(key);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    slots
}

fn graph_slot_set(state: &MetalState, commands: &[GraphCommand]) -> Arc<[MetalSlotKey]> {
    let mut slots = collect_metal_slots_from_graph_commands(state, commands);
    slots.sort_unstable();
    slots.dedup();
    slots.into()
}

fn collect_metal_slots_from_gpu_commands(
    state: &MetalState,
    commands: &[GpuCommand],
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    let mut current_pipeline = None;
    for cmd in commands {
        collect_metal_slots_from_gpu_command(state, cmd, &mut current_pipeline, &mut slots);
    }
    slots
}

fn collect_metal_slots_from_gpu_command(
    state: &MetalState,
    cmd: &GpuCommand,
    current_pipeline: &mut Option<ComputePipelineHandle>,
    slots: &mut Vec<MetalSlotKey>,
) {
    match cmd {
        GpuCommand::SetPipeline(p) => *current_pipeline = Some(*p),
        GpuCommand::BindResourcesRaw { indices, .. } => {
            if let Some(h) = *current_pipeline
                && let Some(p) = state.resources.compute_pipelines.get(&h)
            {
                slots.extend(collect_metal_slots_from_raw_bind(
                    indices,
                    &p.push_constant_categories,
                ));
            }
        }
        _ => {}
    }
}

/// Encode GPU-side waits on producer-context shared events before consumer work.
fn apply_cpu_epoch_waits(state: &MetalState, sync: Option<&SubmitSync>) -> Result<()> {
    let Some(s) = sync else {
        return Ok(());
    };
    if s.cpu_waits.is_empty() {
        return Ok(());
    }
    for epoch in &s.cpu_waits {
        let waiter = state
            .contexts
            .map
            .get(&epoch.context)
            .with_context(|| {
                format!(
                    "cross-submit cpu wait: unknown producer context {:?}",
                    epoch.context
                )
            })?
            .lock_unpoisoned()
            .timeline_waiter
            .clone();
        if !waiter.wait_until(epoch.value, std::time::Duration::from_secs(120)) {
            anyhow::bail!(
                "cross-submit cpu wait timed out waiting for context {:?} value {}",
                epoch.context,
                epoch.value
            );
        }
    }
    Ok(())
}

/// Resolve host-observed waits and deferred CPU writes for the submission worker.
///
/// **Enqueue-time resolution:** Metal binds `BufferHandle → mtl::Buffer` here on the
/// render/submit-enqueue thread and ships owned `MTLBuffer` refs in the sidecar. DX12
/// instead keeps `BufferHandle`s and re-resolves `cpu_writable_upload_mapped` at execute
/// time on the worker. If a buffer is physically reallocated between enqueue and commit,
/// Metal therefore writes the *old* allocation — consistent with the command buffer that
/// was recorded against those handles, but a semantic divergence from DX12's execute-time
/// lookup.
fn resolve_host_sidecar(
    state: &MetalState,
    sync: Option<&SubmitSync>,
) -> Result<super::pending_submit::MetalHostSidecar> {
    let Some(s) = sync else {
        return Ok(super::pending_submit::MetalHostSidecar {
            host_observed: Vec::new(),
            deferred_writes: Vec::new(),
        });
    };
    let mut host_observed = Vec::with_capacity(s.host_observed_waits.len());
    for epoch in &s.host_observed_waits {
        let waiter = state
            .contexts
            .map
            .get(&epoch.context)
            .with_context(|| {
                format!(
                    "host-observed wait: unknown producer context {:?}",
                    epoch.context
                )
            })?
            .lock_unpoisoned()
            .timeline_waiter
            .clone();
        host_observed.push((waiter, epoch.value));
    }
    let mut deferred_writes = Vec::with_capacity(s.deferred_host_writes.len());
    for w in &s.deferred_host_writes {
        let buffer_state =
            state.resources.buffers.get(&w.buffer).with_context(|| {
                format!("deferred host write: invalid buffer handle {}", w.buffer)
            })?;
        if !buffer_state.flags.contains(BufferFlags::CPU_WRITABLE) {
            anyhow::bail!(
                "deferred host write requires CPU_WRITABLE buffer (handle={})",
                w.buffer
            );
        }
        let end = w.offset.checked_add(w.data.len() as u64).ok_or_else(|| {
            anyhow::anyhow!(
                "deferred host write: offset+len overflow (handle={}, offset={}, len={})",
                w.buffer,
                w.offset,
                w.data.len()
            )
        })?;
        if end > buffer_state.size {
            anyhow::bail!(
                "deferred host write exceeds logical buffer size (handle={}, offset={}, len={}, size={})",
                w.buffer,
                w.offset,
                w.data.len(),
                buffer_state.size
            );
        }
        deferred_writes.push(super::pending_submit::MetalDeferredHostWrite {
            buffer: buffer_state.buffer.clone(),
            offset: w.offset,
            logical_size: buffer_state.size,
            data: Arc::clone(&w.data),
        });
    }
    Ok(super::pending_submit::MetalHostSidecar {
        host_observed,
        deferred_writes,
    })
}

fn encode_wait_for_epochs(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    sync: Option<&SubmitSync>,
) -> Result<()> {
    apply_cpu_epoch_waits(state, sync)?;
    let Some(s) = sync else {
        return Ok(());
    };
    for epoch in &s.waits {
        let producer_event = state
            .contexts
            .map
            .get(&epoch.context)
            .with_context(|| {
                format!(
                    "cross-submit wait: unknown producer context {:?}",
                    epoch.context
                )
            })?
            .lock_unpoisoned()
            .timeline_event
            .clone();
        command_buffer.encodeWaitForEvent_value(producer_event.as_ref(), epoch.value);
    }
    Ok(())
}

fn buffer_stride_for_arg_index(
    state: &MetalState,
    index: u32,
    cat: ResourceCategory,
) -> Option<u32> {
    let expected_kind = match cat {
        ResourceCategory::Scattered => BufferKind::Scattered,
        ResourceCategory::Broadcast => BufferKind::Broadcast,
        _ => return None,
    };
    state
        .resources
        .buffers
        .values()
        .find(|b| b.arg_buffer_index == index && b.access == expected_kind)
        .and_then(|b| b.element_stride)
}
use super::mtl;
use anyhow::{Context, Result};
use mtl::{
    MTLBlitCommandEncoder as _, MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _,
    MTLCommandQueue as _, MTLComputeCommandEncoder as _, MTLDevice as _, MTLFunction as _,
    MTLLibrary as _, MTLRenderCommandEncoder as _, MTLSharedEvent as _,
};
use mtl::{MTLBlitOption, MTLOrigin, MTLSize};
use objc2::msg_send;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Submit counter for `ngpu::diag::mem` throttling.
static MEM_DIAG_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Cadence for `ngpu::diag::mem` snapshots. Reads `NGPU_MEM_CADENCE` once, defaults to 60.
fn mem_diag_cadence() -> u64 {
    static CADENCE: OnceLock<u64> = OnceLock::new();
    *CADENCE.get_or_init(|| {
        std::env::var("NGPU_MEM_CADENCE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60)
    })
}

fn maybe_log_mem_diag(ld: &super::types::LogicalDevice) {
    if tracing::enabled!(target: "ngpu::diag::mem", tracing::Level::INFO) {
        let n = MEM_DIAG_COUNTER.fetch_add(1, Ordering::Relaxed);
        if n.is_multiple_of(mem_diag_cadence()) {
            let mib = mtl::u64_from_ns(ld.device.currentAllocatedSize()) / (1024 * 1024);
            let ha = ld.heap_allocator.lock_unpoisoned();
            let heap_primary_mib = ha.primary_size() / (1024 * 1024);
            let heap_overflow = ha.overflow_count();
            let heap_hwm_mib = ha.high_water_mark() / (1024 * 1024);
            drop(ha);
            tracing::info!(
                target: "ngpu::diag::mem",
                metal_current_allocated_mib = mib,
                heap_primary_mib,
                heap_overflow,
                heap_hwm_mib,
                "metal-alloc"
            );
        }
    }
}

/// Pre-scan a `GpuCommand` slice and return a compact submit summary for logging.
///
/// Collects the unique sequence of pipeline names (in order of first appearance)
/// and counts total dispatch calls. Used by `submit` / `submit_graph` when
/// `ngpu::diag::submit` is enabled in `RUST_LOG`.
fn summarise_commands<'a>(
    commands: impl Iterator<Item = &'a super::super::GpuCommand>,
) -> (usize, Vec<&'a str>) {
    let mut dispatch_count = 0usize;
    let mut pipeline_names: Vec<&'a str> = Vec::new();
    let mut pending_label: Option<&str> = None;
    for cmd in commands {
        match cmd {
            super::super::GpuCommand::SetPipeline(_) => {
                pending_label = None;
            }
            super::super::GpuCommand::Dispatch { label, .. }
            | super::super::GpuCommand::DispatchIndirect { label, .. }
            | super::super::GpuCommand::DispatchBatch { label, .. } => {
                dispatch_count += match cmd {
                    super::super::GpuCommand::DispatchBatch { count, .. } => *count as usize,
                    _ => 1,
                };
                if let Some(name) = label.as_deref().or(pending_label)
                    && !pipeline_names.contains(&name)
                {
                    pipeline_names.push(name);
                }
                pending_label = None;
            }
            _ => {}
        }
    }
    (dispatch_count, pipeline_names)
}

/// Create a compute pipeline.
pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    compute_shader: ShaderHandle,
    debug_name: Option<&str>,
) -> Result<ComputePipelineHandle> {
    super::shader::ensure_stage_compiled(state, compute_shader, SlangStage::Compute)?;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let shader = state
        .resources
        .shaders
        .get(&compute_shader)
        .context("Invalid compute shader")?;

    let workgroup_size = parse_numthreads(&shader.slang_source).unwrap_or_else(|| {
        tracing::warn!(
            "Could not parse [numthreads] annotation for compute shader {}; \
             using default workgroup {:?}",
            compute_shader,
            DEFAULT_WORKGROUP
        );
        DEFAULT_WORKGROUP
    });

    let library = shader
        .compute_library
        .as_ref()
        .context("compute library must be compiled before pipeline creation")?;

    let shader_debug_name =
        debug_name.map_or_else(|| format!("compute_shader#{compute_shader}"), str::to_owned);

    library.setLabel(Some(&mtl::NSString::from_str(&shader_debug_name)));

    let function = library
        .newFunctionWithName(&mtl::NSString::from_str("cs_main"))
        .ok_or_else(|| anyhow::anyhow!("newFunctionWithName returned nil"))
        .map_err(|e| anyhow::anyhow!("Failed to get compute function: {e}"))?;
    function.setLabel(Some(&mtl::NSString::from_str(&shader_debug_name)));

    let desc = mtl::MTLComputePipelineDescriptor::new();
    desc.setLabel(Some(&mtl::NSString::from_str(&shader_debug_name)));
    desc.setComputeFunction(Some(function.as_ref()));
    let pipeline = logical_device
        .device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            &desc,
            mtl::MTLPipelineOption::None,
            None,
        )
        .map_err(|e| anyhow::anyhow!("Failed to create compute pipeline: {e}"))?;

    let handle = state.resources.next_compute_pipeline_handle;
    state.resources.next_compute_pipeline_handle += 1;

    let (cats, strides) = state
        .resources
        .shaders
        .get(&compute_shader)
        .and_then(|s| s.reflection.as_ref())
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.binding_element_strides.clone(),
            )
        });

    state.resources.compute_pipelines.insert(
        handle,
        ComputePipelineState {
            device_handle,
            pipeline,
            workgroup_size,
            push_constant_categories: cats,
            binding_element_strides: strides,
            shader_debug_name,
        },
    );

    tracing::debug!(
        "Created compute pipeline (handle={}, workgroup_size={:?})",
        handle,
        workgroup_size
    );
    Ok(handle)
}

/// Destroy a compute pipeline.
pub(super) fn destroy(state: &mut MetalState, pipeline_handle: ComputePipelineHandle) {
    state.resources.compute_pipelines.remove(&pipeline_handle);
}

/// Begin a fresh compute encoder on the command buffer with heap and argument buffer bindings.
///
/// Calls `useResources:count:usage:` (batch form) on all device-owned buffers and textures
/// so Metal's hazard tracking can detect cross-encoder dependencies (e.g. compute→blit→compute).
/// `use_heap` alone provides residency but NOT hazard tracking — without per-resource
/// declarations, Metal GPU Validation rejects dispatches that touch heap-resident
/// resources via argument buffers.
///
/// Using the batched form reduces Objective-C `msg_send` overhead from O(N) per encoder open
/// to O(1) regardless of how many resources the device owns.
///
fn resolve_context_residency(
    state: &MetalState,
    ctx: ContextHandle,
    logical_device: &super::types::LogicalDevice,
) -> Arc<super::residency::ResidencyLists> {
    state.contexts.map.get(&ctx).map_or_else(
        || logical_device.residency.snapshot(),
        |sc_arc| {
            sc_arc
                .lock_unpoisoned()
                .residency
                .resolve(&logical_device.residency)
        },
    )
}

/// `pass` carries counter sample attachments when dispatch timing is on.
pub(super) fn begin_compute_encoder(
    command_buffer: &mtl::CommandBufferRef,
    pass: Option<&mtl::ComputePassDescriptorRef>,
    _state: &MetalState,
    logical_device: &super::types::LogicalDevice,
    residency: &super::residency::ResidencyLists,
) -> Result<mtl::ComputeCommandEncoder> {
    const _: () = assert!(std::mem::size_of::<&mtl::ResourceRef>() == std::mem::size_of::<usize>());

    super::frame_table::stage_bindless_uploads(logical_device, command_buffer);
    let encoder = pass
        .map_or_else(
            || command_buffer.computeCommandEncoder(),
            |pass| command_buffer.computeCommandEncoderWithDescriptor(pass),
        )
        .context("computeCommandEncoder returned nil")?;
    logical_device
        .heap_allocator
        .lock_unpoisoned()
        .use_heaps_for_compute(&encoder);
    logical_device
        .texture_heap
        .lock_unpoisoned()
        .use_heaps_for_compute(&encoder);

    unsafe {
        residency.declare_for_compute(&encoder);
    }

    let frame_table = logical_device.frame_table.lock_unpoisoned();
    let table_resource: &mtl::ResourceRef = mtl::as_resource(frame_table.table_buffer());
    unsafe {
        encoder.useResources_count_usage(
            std::ptr::NonNull::from(&[table_resource]).cast(),
            [table_resource].len(),
            mtl::MTLResourceUsage::Read,
        );
    }
    drop(frame_table);

    unsafe {
        encoder.setBuffer_offset_atIndex(Some(logical_device.gpu_argument_buffer()), 0, 0);
    }
    Ok(encoder)
}

/// Encoder currently recording into the command buffer.
///
/// Metal records one encoder at a time per command buffer, so blit and compute encoders are
/// mutually exclusive. The variants make "both open" unrepresentable and make every encoder
/// access total: [`CommandRecorder::compute_encoder`] and the `blit_for_*` methods return the
/// encoder directly instead of an `Option` that callers must unwrap.
enum ActiveEncoder {
    Idle,
    Compute(mtl::ComputeCommandEncoder),
    Blit(mtl::BlitCommandEncoder),
}

impl ActiveEncoder {
    /// Ends the active encoder, if any, and returns to [`Self::Idle`].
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

/// Immutable inputs shared by every [`record_commands_to_buffer`] call of one submission.
///
/// `gpu_idle` must equal `last_committed_timeline.map(|l| signaled >= l).unwrap_or(true)`
/// as computed by the caller before the [`stage_uploads`] pre-pass.
#[derive(Clone, Copy)]
struct RecordContext<'a> {
    state: &'a MetalState,
    command_buffer: &'a mtl::CommandBufferRef,
    logical_device: &'a super::types::LogicalDevice,
    residency: &'a super::residency::ResidencyLists,
    gpu_idle: bool,
}

/// Pre-staged upload data consumed in command order across every
/// [`record_commands_to_buffer`] call of one submission.
///
/// `belt_slices[i]` pairs with the i-th non-fast-path `WriteBuffer` command and
/// `texture_scratches[i]` with the i-th texture upload command, both produced by
/// [`stage_uploads`]. The cursors persist between calls so that graph submissions share a
/// single staging pre-pass across all compute batches. `accel_uploads` collects
/// acceleration-structure scratch buffers that must outlive the command buffer.
struct SubmissionUploads<'a> {
    belt_slices: &'a [StagedBufferUpload],
    texture_scratches: &'a [TextureStagingEntry],
    belt_idx: usize,
    tex_idx: usize,
    accel_uploads: Vec<mtl::Buffer>,
}

impl<'a> SubmissionUploads<'a> {
    const fn new(
        belt_slices: &'a [StagedBufferUpload],
        texture_scratches: &'a [TextureStagingEntry],
    ) -> Self {
        Self {
            belt_slices,
            texture_scratches,
            belt_idx: 0,
            tex_idx: 0,
            accel_uploads: Vec::new(),
        }
    }

    /// Takes the next staged belt slice.
    fn next_belt_slice(&mut self) -> Result<&'a StagedBufferUpload> {
        let slices: &'a [StagedBufferUpload] = self.belt_slices;
        let slice = slices
            .get(self.belt_idx)
            .context("WriteBuffer: belt_slices index out of range (pre-pass mismatch)")?;
        self.belt_idx += 1;
        Ok(slice)
    }

    /// Takes the next staged texture scratch buffer for `command`.
    fn next_texture_scratch(&mut self, command: &str) -> Result<&'a TextureStagingEntry> {
        let scratches: &'a [TextureStagingEntry] = self.texture_scratches;
        let scratch = scratches
            .get(self.tex_idx)
            .with_context(|| format!("{command}: texture_scratches index out of range"))?;
        self.tex_idx += 1;
        Ok(scratch)
    }

    /// Releases the acceleration-structure scratch buffers for retention until completion.
    fn into_accel_uploads(self) -> Vec<mtl::Buffer> {
        self.accel_uploads
    }
}

/// Threads per threadgroup declared by `pipeline`'s `[numthreads]` attribute.
const fn thread_group_size(pipeline: &ComputePipelineState) -> MTLSize {
    MTLSize {
        width: pipeline.workgroup_size[0] as usize,
        height: pipeline.workgroup_size[1] as usize,
        depth: pipeline.workgroup_size[2] as usize,
    }
}

/// Copies `data` into a host-mapped `buffer` at `offset`; returns `false` when the buffer
/// has no CPU mapping.
///
/// Callers guarantee `offset + data.len() <= buffer.length()`.
///
/// # Errors
/// Fails when `offset` does not fit in `usize`.
fn write_host_mapped(buffer: &mtl::BufferRef, offset: u64, data: &[u8]) -> Result<bool> {
    let ptr = buffer.contents();
    let offset = usize::try_from(offset)?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr(),
            ptr.cast::<u8>().add(offset).as_ptr(),
            data.len(),
        );
    }
    Ok(true)
}

/// Records one batch of compute-queue commands into a command buffer.
///
/// Uses a **single-pass** structure that lazily transitions between blit and compute
/// encoders as needed. Consecutive blit commands (clears, uploads) share one blit encoder;
/// consecutive compute commands share one compute encoder. When a command of the other type
/// is encountered, the active encoder is ended before the new one begins. Metal guarantees
/// sequential execution of encoders within a command buffer, so this preserves the caller's
/// intended ordering (e.g. dispatch → clear → dispatch).
///
/// Ends the active encoder on every exit path, including early `?` returns: Metal asserts at
/// dealloc time if an encoder was never ended.
struct CommandRecorder<'a, 'u> {
    cx: RecordContext<'a>,
    uploads: &'u mut SubmissionUploads<'a>,
    prologue_row: Option<u32>,
    /// `gpu_idle` and the submission records GPU encoder work beyond CPU-only writes.
    cpu_write_fast_path: bool,
    debug_groups: bool,
    active: ActiveEncoder,
    current_pipeline: Option<&'a ComputePipelineState>,
    has_recorded_gpu_work: bool,
    blit_touched_bufs: Vec<BufferHandle>,
    blit_touched_texs: Vec<TextureHandle>,
    timer: Option<super::dispatch_timing::DispatchTimer>,
    last_push_bytes: Option<Vec<u8>>,
}

impl Drop for CommandRecorder<'_, '_> {
    fn drop(&mut self) {
        self.active.end();
    }
}

impl<'a, 'u> CommandRecorder<'a, 'u> {
    fn new<C: Borrow<GpuCommand>>(
        cx: RecordContext<'a>,
        commands: &[C],
        prologue_row: Option<u32>,
        uploads: &'u mut SubmissionUploads<'a>,
    ) -> Self {
        let timer = if super::dispatch_timing::enabled() {
            let dispatches = commands
                .iter()
                .filter(|c| matches!((*c).borrow(), GpuCommand::Dispatch { .. }))
                .count();
            super::dispatch_timing::DispatchTimer::new(&cx.logical_device.device, dispatches)
        } else {
            None
        };
        Self {
            cx,
            uploads,
            prologue_row,
            cpu_write_fast_path: cx.gpu_idle && submission_has_gpu_encoder_work(commands),
            debug_groups: super::metal_capture::debug_groups(),
            active: ActiveEncoder::Idle,
            current_pipeline: None,
            has_recorded_gpu_work: false,
            blit_touched_bufs: Vec::new(),
            blit_touched_texs: Vec::new(),
            timer,
            last_push_bytes: None,
        }
    }

    /// Ends the open encoder and, when dispatch timing is on, attaches the timer.
    fn finish(mut self) {
        self.active.end();
        if let Some(timer) = self.timer.take() {
            timer.attach(self.cx.command_buffer);
        }
    }

    fn record(&mut self, command: &GpuCommand) -> Result<()> {
        match command {
            GpuCommand::FrameTableStaging { .. } => Ok(()),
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
            GpuCommand::CopyBufferToTexture { dst, region, .. } => {
                self.copy_buffer_to_texture(*dst, region)
            }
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
            GpuCommand::BuildAccelerationStructure(build) => {
                self.build_acceleration_structure(build)
            }
            GpuCommand::SetRayTracingPipeline(_) | GpuCommand::TraceRays { .. } => {
                anyhow::bail!("Metal backend does not support ray tracing pipelines")
            }
            GpuCommand::ResourceBarrier(barriers) => self.resource_barrier(barriers),
            // Declaration marker only; the queue inserts any needed explicit
            // barriers ahead of it, so there is nothing to record.
            GpuCommand::DeclaredUses(_) => Ok(()),
        }
    }

    /// Returns the compute encoder, ending an open blit encoder and opening a compute
    /// encoder when none is active.
    fn compute_encoder(&mut self) -> Result<mtl::ComputeCommandEncoder> {
        self.blit_touched_bufs.clear();
        self.blit_touched_texs.clear();
        self.has_recorded_gpu_work = true;
        if let ActiveEncoder::Compute(encoder) = &self.active {
            return Ok(Retained::clone(encoder));
        }
        self.active.end();
        if super::api_log::enabled() {
            super::api_log::log_encoder_open("compute");
        }
        let pass = self
            .timer
            .as_mut()
            .and_then(super::dispatch_timing::DispatchTimer::next_pass);
        let encoder = begin_compute_encoder(
            self.cx.command_buffer,
            pass.as_deref(),
            self.cx.state,
            self.cx.logical_device,
            self.cx.residency,
        )?;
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

    /// Ends the active encoder and opens a fresh blit encoder.
    fn begin_blit(&mut self) -> Result<mtl::BlitCommandEncoder> {
        self.active.end();
        if super::api_log::enabled() {
            super::api_log::log_encoder_open("blit");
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

    /// Returns the open blit encoder when one is active.
    fn open_blit(&self) -> Option<mtl::BlitCommandEncoder> {
        match &self.active {
            ActiveEncoder::Blit(encoder) => Some(Retained::clone(encoder)),
            _ => None,
        }
    }

    /// Returns a blit encoder, splitting only if `handle` was already written in the
    /// current encoder session.
    fn blit_for_buffer(&mut self, handle: BufferHandle) -> Result<mtl::BlitCommandEncoder> {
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

    /// Returns a blit encoder, splitting only if `handle` was already written in the
    /// current encoder session.
    fn blit_for_texture(&mut self, handle: TextureHandle) -> Result<mtl::BlitCommandEncoder> {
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

    /// Runs `encode` inside a debug group named `label` when capture debug groups are on.
    fn in_debug_group<R>(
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

    fn clear_buffer(&mut self, buffer: BufferHandle, offset: u64, size: u64) -> Result<()> {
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
        if super::api_log::enabled() {
            super::api_log::log_fill_buffer(buffer, clear_size);
        }
        encoder.fillBuffer_range_value(&buf_state.buffer, range, 0);
        Ok(())
    }

    fn write_buffer(&mut self, handle: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        const SMALL_WRITE_THRESHOLD: usize = 4096;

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
        if self.cpu_write_fast_path
            && !self.has_recorded_gpu_work
            && buf_state.placement.host_mapped()
            && data.len() <= SMALL_WRITE_THRESHOLD
            && write_host_mapped(&buf_state.buffer, offset, data)?
        {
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

    fn write_texture(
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
        if super::api_log::enabled() {
            super::api_log::log_write_texture(handle, width, height, data_len);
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

    fn write_texture_region(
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
        Self::encode_scratch_to_region(&encoder, scratch, tex_state, region, bpp);
        Ok(())
    }

    fn copy_buffer_to_texture(
        &mut self,
        handle: TextureHandle,
        region: &TextureRegion,
    ) -> Result<()> {
        let state = self.cx.state;
        let tex_state = state
            .resources
            .textures
            .get(&handle)
            .context("CopyBufferToTexture: invalid texture handle")?;
        let (level_width, level_height) = tex_state.level_extent(region.mip_level)?;
        anyhow::ensure!(
            region.x + region.width <= level_width && region.y + region.height <= level_height,
            "CopyBufferToTexture: region out of bounds"
        );
        let bpp = tex_state.format.bytes_per_pixel();
        let expected = (region.width as usize) * (region.height as usize) * (bpp as usize);
        if expected == 0 {
            return Ok(());
        }
        let encoder = self.blit_for_texture(handle)?;
        let scratch = self.uploads.next_texture_scratch("CopyBufferToTexture")?;
        Self::encode_scratch_to_region(&encoder, scratch, tex_state, region, bpp);
        Ok(())
    }

    /// Copies a tightly packed `scratch` buffer into `region` of `tex_state`.
    fn encode_scratch_to_region(
        encoder: &mtl::BlitCommandEncoderRef,
        scratch: &TextureStagingEntry,
        tex_state: &super::types::TextureState,
        region: &TextureRegion,
        bytes_per_pixel: u32,
    ) {
        unsafe {
            encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(&scratch.buffer, 0, mtl::ns_uint(u64::from(region.width) * u64::from(bytes_per_pixel)), 0, MTLSize {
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

    fn set_pipeline(&mut self, handle: ComputePipelineHandle) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.compute_encoder()?;
        if let Some(pipeline) = state.resources.compute_pipelines.get(&handle) {
            encoder.setComputePipelineState(&pipeline.pipeline);
            self.current_pipeline = Some(pipeline);
        }
        Ok(())
    }

    fn bind_resources_raw(
        &mut self,
        indices: &[u32],
        user: &[u32],
        frame_table_base: u32,
    ) -> Result<()> {
        let state = self.cx.state;
        let encoder = self.compute_encoder()?;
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

    fn dispatch(&mut self, label: Option<&str>, [x, y, z]: [u32; 3]) -> Result<()> {
        let encoder = self.compute_encoder()?;
        let Some(pipeline) = self.current_pipeline else {
            return Ok(());
        };
        if super::api_log::enabled() {
            super::api_log::log_dispatch(label, x, y, z);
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

    fn dispatch_batch(&mut self, label: Option<&str>, arg_data: &[u8], count: u32) -> Result<()> {
        let encoder = self.compute_encoder()?;
        if super::api_log::enabled() {
            super::api_log::log_dispatch_batch(label, count);
        }
        let Some(pipeline) = self.current_pipeline else {
            return Ok(());
        };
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
        self.in_debug_group(&encoder, label, || {
            self.encode_batch_entries(&encoder, threads_per_group, arg_data, entry_count)
        })
    }

    /// Encodes `entry_count` packed `[PushLayout | wg_x | wg_y | wg_z]` dispatch entries.
    fn encode_batch_entries(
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

    fn dispatch_indirect(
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
        let threads_per_group = thread_group_size(pipeline);
        if super::api_log::enabled() {
            super::api_log::log_dispatch_indirect(label, buffer, offset);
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

    fn copy_texture(&mut self, src: TextureHandle, dst: TextureHandle) -> Result<()> {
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
        if super::api_log::enabled() {
            super::api_log::log_copy_texture(src, dst, w, h);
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

    fn copy_texture_region(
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

    fn copy_buffer(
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
        if super::api_log::enabled() {
            super::api_log::log_copy_buffer(src, dst, size);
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

    fn copy_texture_to_readback(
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

    fn copy_render_target(
        &mut self,
        src: super::super::RenderTargetHandle,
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

    fn build_acceleration_structure(&mut self, build: &AccelBuildCommand) -> Result<()> {
        self.active.end();
        super::accel::encode_build(
            self.cx.state,
            self.cx.command_buffer,
            build,
            &mut self.uploads.accel_uploads,
        )?;
        self.has_recorded_gpu_work = true;
        Ok(())
    }

    /// Emits one `memoryBarrierWithResources` for the whole barrier vec.
    ///
    /// The barrier is never dropped: when no compute encoder is open (idle,
    /// or a blit encoder is active after copies/clears), a compute encoder is
    /// opened first — ending the blit encoder — so the barrier is recorded
    /// between the prior work and whatever follows. Same-resource entries
    /// are deduped; Metal barriers carry no per-resource usage, so the
    /// before/after sides need no merging beyond that.
    fn resource_barrier(&mut self, barriers: &[ResourceBarrier]) -> Result<()> {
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
                    }
                }
                // Depth attachments are not exposed as sampled textures,
                // so no public-API stream can carry this barrier yet; the
                // render pass itself orders depth access. See
                // `BarrierResource::DepthAttachment`.
                BarrierResource::DepthAttachment(_) => {}
            }
        }
        if resources.is_empty() {
            return Ok(());
        }
        if super::api_log::enabled() {
            let buffer_count = seen
                .iter()
                .filter(|r| matches!(r, BarrierResource::Buffer(_)))
                .count();
            super::api_log::log_resource_barrier(buffer_count, seen.len() - buffer_count);
        }
        let encoder = self.compute_encoder()?;
        let encoder = &encoder;
        let count: mtl::NSUInteger = resources.len() as mtl::NSUInteger;
        let ptr = resources.as_ptr();
        let () = unsafe { msg_send![encoder, memoryBarrierWithResources: ptr, count: count] };
        Ok(())
    }
}

/// Record compute commands to a command buffer (shared by submit and dispatch).
///
/// See [`CommandRecorder`] for the encoder-transition rules. `uploads` carries the
/// pre-staged data produced by [`stage_uploads`] and advances in place, so callers that
/// invoke this function multiple times (e.g. `submit_graph`) share a single staging
/// pre-pass across all compute batches.
fn record_commands_to_buffer<'a, C: Borrow<GpuCommand>>(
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

type StagedBufferUpload = (mtl::Buffer, u64);
type StagedUploads = (Vec<StagedBufferUpload>, Vec<TextureStagingEntry>, bool);

/// Reclaim completed staging resources and pre-stage all upload commands.
///
/// Returns `(belt_slices, texture_scratches, gpu_idle)`.
///
/// `belt_slices[i]` corresponds to the i-th non-fast-path `WriteBuffer` command
/// in `commands` (in source order).  `texture_scratches[i]` corresponds to the
/// i-th `WriteTexture` or `WriteTextureRegion` command in `commands`.
///
/// `gpu_idle` is `true` when no previously-committed GPU work is still in flight
/// (i.e. the GPU timeline has caught up to `last_committed_timeline`).  It is
/// forwarded to `record_commands_to_buffer` so the fast-path check there uses the
/// same value computed here — keeping the pre-pass and command loop in sync.
/// Accumulates staged upload buffers while [`stage_uploads`] walks one submission.
struct UploadStager<'s> {
    state: &'s MetalState,
    ctx: ContextHandle,
    device: mtl::Device,
    /// `gpu_idle` and the submission encodes GPU work: small host-mapped writes bypass the belt.
    fast_path_allowed: bool,
    belt_slices: Vec<StagedBufferUpload>,
    texture_scratches: Vec<TextureStagingEntry>,
    has_gpu_work: bool,
}

impl UploadStager<'_> {
    const SMALL_WRITE_THRESHOLD: usize = 4096;

    fn context(&self) -> Result<&super::types::SharedMetalSubmissionContext> {
        self.state
            .contexts
            .map
            .get(&self.ctx)
            .context("stage_uploads: invalid context handle")
    }

    fn stage_write_buffer(&mut self, buffer: BufferHandle, data: &[u8]) -> Result<()> {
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

    /// Copies `bytes` into a pooled texture staging buffer.
    fn stage_texture_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let entry = self
            .context()?
            .lock_unpoisoned()
            .texture_staging_pool
            .acquire(&self.device, u64::try_from(bytes.len())?)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), entry.mapped_ptr(), bytes.len());
        }
        self.texture_scratches.push(entry);
        self.has_gpu_work = true;
        Ok(())
    }

    fn stage_buffer_to_texture(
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
        let data = super::buffer::cpu_writable_flat_slice(
            &self.state.resources.buffers,
            src,
            src_offset,
            flat_len,
        )?;
        self.stage_texture_bytes(data)
    }

    fn stage_command(&mut self, cmd: &GpuCommand) -> Result<()> {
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

fn stage_uploads<C: Borrow<GpuCommand>>(
    state: &MetalState,
    ctx: ContextHandle,
    device_handle: super::super::DeviceHandle,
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

/// Submit compute commands without blocking. Returns the timeline value signaled when the work completes.
pub(super) fn submit(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    autoreleasepool(|_| submit_inner(state, ctx, commands, sync))
}

/// Rejects new work after a wait timeout marked the device lost.
fn ensure_device_alive(state: &MetalState) -> Result<()> {
    anyhow::ensure!(
        !state.device_lost.load(Ordering::Relaxed),
        "GPU device is lost (earlier wait timed out); refusing to submit new work"
    );
    Ok(())
}

fn device_of(
    state: &MetalState,
    device_handle: DeviceHandle,
) -> Result<&super::types::SharedLogicalDevice> {
    state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")
}

fn context_signaled_value(state: &MetalState, ctx: ContextHandle) -> TimelineValue {
    state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
        sc_arc.lock_unpoisoned().timeline_event.signaledValue()
    })
}

/// Starts a GPU capture (when requested) and a labelled command buffer on the device queue.
fn open_command_buffer(
    ld: &super::types::LogicalDevice,
    label: &str,
) -> Result<(super::metal_capture::CaptureSession, mtl::CommandBuffer)> {
    let capture_session = super::metal_capture::CaptureSession::start(ld.command_queue.as_ref());
    let command_buffer = ld
        .command_queue
        .commandBuffer()
        .map(mtl::CommandBuffer::from)
        .context("commandBuffer returned nil")?;
    if capture_session.is_active() {
        command_buffer.setLabel(Some(&mtl::NSString::from_str(label)));
    }
    Ok((capture_session, command_buffer))
}

/// Per-submission values of [`commit_submission`].
struct CommitRequest<'a> {
    command_buffer: mtl::CommandBuffer,
    sync: Option<&'a SubmitSync>,
    log_kind: &'static str,
    api_log_commit: bool,
    commit_instant: Option<std::time::Instant>,
    prologue_row: Option<u32>,
    texture_scratches: Vec<TextureStagingEntry>,
    accel_uploads: Vec<mtl::Buffer>,
}

/// Enqueues the recorded command buffer and retires per-submission bookkeeping.
fn commit_submission(
    state: &MetalState,
    ctx: ContextHandle,
    device_handle: DeviceHandle,
    used_slots: impl IntoIterator<Item = MetalSlotKey>,
    request: CommitRequest<'_>,
) -> Result<TimelineValue> {
    let ld = device_of(state, device_handle)?.clone();
    let sc_arc = state
        .contexts
        .map
        .get(&ctx)
        .context("Invalid context handle")?
        .clone();
    let (waiter, timeline_event) = {
        let sc = sc_arc.lock_unpoisoned();
        (sc.timeline_waiter.clone(), sc.timeline_event.clone())
    };

    // Resolve before allocating so a bad sync descriptor does not burn a
    // timeline value, then hold the commit-order lock across allocation +
    // enqueue: parallel recordings must reach the single command queue (and
    // signal their shared events) in timeline order. See
    // `LogicalDevice::commit_order_lock`.
    let host_sidecar = resolve_host_sidecar(state, request.sync)?;
    let signal_value = {
        let _commit_order = ld.commit_order_lock.lock_unpoisoned();
        let signal_value = super::pending_submit::preallocate_device_timeline(&ld);
        ld.descriptors
            .lock_unpoisoned()
            .record_slot_usage(ctx, signal_value, used_slots);
        super::pending_submit::enqueue_metal_commit(
            &ld,
            request.command_buffer,
            signal_value,
            timeline_event,
            waiter,
            host_sidecar,
            Some(&sc_arc),
            request.log_kind,
            request.api_log_commit,
            request.commit_instant,
        )?;
        signal_value
    };

    {
        let mut sc = sc_arc.lock_unpoisoned();
        sc.staging_belt.finish(signal_value);
        sc.texture_staging_pool
            .release(signal_value, request.texture_scratches);
        // Parallel submissions on one context can reach this tail out of
        // allocation order; never move the watermarks backwards.
        sc.last_committed_timeline = Some(
            sc.last_committed_timeline
                .map_or(signal_value, |last| last.max(signal_value)),
        );
        sc.last_submitted_seq = sc.last_submitted_seq.max(signal_value);
        for buffer in request.accel_uploads {
            sc.deletion_queue.queue(
                signal_value,
                super::types::PendingDeletion::AccelUpload { buffer },
            );
        }
    }
    if let Some(row) = request.prologue_row {
        super::frame_table::record_submission_for_device(&ld, row, signal_value);
    }
    super::drain_context_deletion_queue_to_signaled(&sc_arc);
    let retired = super::context::device_retired(state, device_handle);
    super::process_device_deletions_up_to(state, device_handle, retired);
    maybe_log_mem_diag(&ld);

    Ok(signal_value)
}

fn submit_inner(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let _tz = tracy_zone!("mtl.submit");
    ensure_device_alive(state)?;

    let mut owned_commands = commands.to_vec();
    crate::frame_table::lower_gpu_commands(&mut owned_commands);
    let commands = owned_commands.as_slice();

    if tracing::enabled!(target: "ngpu::diag::submit", tracing::Level::INFO) {
        let (dispatch_count, pipeline_names) = summarise_commands(commands.iter());
        tracing::info!(
            target: "ngpu::diag::submit",
            dispatch_count,
            ?pipeline_names,
            "gpu.submit kind=compute"
        );
    }

    let device_handle = super::context::context_device(state, ctx)?;
    let ld = device_of(state, device_handle)?;
    let completed = context_signaled_value(state, ctx);
    let prologue_row = super::frame_table::extract_staging_from_commands(commands)
        .map(|data| {
            super::frame_table::run_prologue_for_device(state, device_handle, ld, &data, completed)
        })
        .transpose()?;

    let (_capture_session, command_buffer) = open_command_buffer(ld, "ngpu.capture.submit")?;
    encode_wait_for_epochs(state, command_buffer.as_ref(), sync)?;

    let (belt_slices, texture_scratches, gpu_idle) =
        stage_uploads(state, ctx, device_handle, commands)?;
    let residency = resolve_context_residency(state, ctx, ld);
    let mut uploads = SubmissionUploads::new(&belt_slices, &texture_scratches);
    record_commands_to_buffer(
        RecordContext {
            state,
            command_buffer: command_buffer.as_ref(),
            logical_device: ld,
            residency: &residency,
            gpu_idle,
        },
        commands,
        prologue_row,
        &mut uploads,
    )?;
    let accel_uploads = uploads.into_accel_uploads();

    commit_submission(
        state,
        ctx,
        device_handle,
        collect_metal_slots_from_gpu_commands(state, commands),
        CommitRequest {
            command_buffer,
            sync,
            log_kind: "compute",
            api_log_commit: true,
            commit_instant: Some(std::time::Instant::now()),
            prologue_row,
            texture_scratches,
            accel_uploads,
        },
    )
}

/// Submit a mixed compute + render graph in a single command buffer.
///
/// Unlike the default `submit_graph` which does CPU waits between compute
/// batches and render passes, this records everything into one `MTLCommandBuffer`
/// by switching between compute, blit, and render encoders. Metal guarantees
/// sequential execution of encoders within a command buffer, so GPU ordering
/// is preserved without any CPU-side synchronization.
pub(super) fn submit_graph(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[super::super::GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    autoreleasepool(|_| submit_graph_inner(state, ctx, commands, sync))
}

/// Compute batching and render-pass interleaving state of one graph submission.
struct GraphRecording<'a> {
    cx: RecordContext<'a>,
    graph: &'a [GraphCommand],
    device_handle: DeviceHandle,
    completed: TimelineValue,
    prologue_row: Option<u32>,
    uploads: SubmissionUploads<'a>,
    compute_batch: Vec<&'a GpuCommand>,
}

impl<'a> GraphRecording<'a> {
    fn record(&mut self, cmd: &'a GraphCommand) -> Result<()> {
        match cmd {
            GraphCommand::Compute(compute) => {
                self.compute_batch.push(compute);
                Ok(())
            }
            GraphCommand::Render {
                target,
                colors,
                commands,
                ..
            } => {
                self.flush_compute()?;
                self.record_render(*target, colors, commands)
            }
        }
    }

    /// Records the pending compute batch; Metal orders it before the next encoder.
    fn flush_compute(&mut self) -> Result<()> {
        if self.compute_batch.is_empty() {
            return Ok(());
        }
        record_commands_to_buffer(
            self.cx,
            &self.compute_batch,
            self.prologue_row,
            &mut self.uploads,
        )?;
        self.compute_batch.clear();
        Ok(())
    }

    fn record_render(
        &mut self,
        target: super::super::RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        render_cmds: &[RenderCommand],
    ) -> Result<()> {
        let state = self.cx.state;
        let (render_staging, lowered_render, has_render_bindings) =
            super::frame_table::prepare_render_commands(
                state.validation,
                &state.resources.buffers,
                &state.resources.pipelines,
                render_cmds,
            )?;
        if has_render_bindings {
            self.sync_render_bindings(&render_staging)?;
        }
        record_render_pass_to_buffer(
            state,
            self.cx.command_buffer,
            self.cx.logical_device,
            self.device_handle,
            RenderPassSubmit {
                target,
                color_ops: colors,
                commands: &lowered_render,
                prologue_row: self.prologue_row,
            },
        )
    }

    /// Publishes the render pass's frame-table words, running the prologue on first use.
    fn sync_render_bindings(&mut self, render_staging: &[u32]) -> Result<()> {
        let ld = self.cx.logical_device;
        let Some(row) = self.prologue_row else {
            self.prologue_row = Some(super::frame_table::run_prologue_for_device(
                self.cx.state,
                self.device_handle,
                ld,
                render_staging,
                self.completed,
            )?);
            return Ok(());
        };
        let graph_staging = super::frame_table::extract_staging_from_graph(self.graph).map_or_else(
            || vec![0u32; crate::frame_table::FRAME_TABLE_TABLE_U32S],
            |data| data.to_vec(),
        );
        let sync_data =
            super::frame_table::merge_staging_for_render_sync(&graph_staging, render_staging);
        super::frame_table::sync_table_row_to_device(ld, &sync_data, row)
    }
}

fn log_graph_submit_diag(commands: &[GraphCommand]) {
    if !tracing::enabled!(target: "ngpu::diag::submit", tracing::Level::INFO) {
        return;
    }
    let gpu_cmds = commands.iter().filter_map(|c| match c {
        GraphCommand::Compute(gc) => Some(gc),
        GraphCommand::Render { .. } => None,
    });
    let (dispatch_count, pipeline_names) = summarise_commands(gpu_cmds);
    let render_passes = commands
        .iter()
        .filter(|c| matches!(c, GraphCommand::Render { .. }))
        .count();
    tracing::info!(
        target: "ngpu::diag::submit",
        dispatch_count,
        render_passes,
        ?pipeline_names,
        "gpu.submit kind=graph"
    );
}

fn submit_graph_inner(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let _tz = tracy_zone!("mtl.submit_graph");
    ensure_device_alive(state)?;
    log_graph_submit_diag(commands);

    let device_handle = super::context::context_device(state, ctx)?;
    let ld = device_of(state, device_handle)?;
    let completed = context_signaled_value(state, ctx);
    let prologue_row = super::frame_table::extract_staging_from_graph(commands)
        .map(|data| {
            super::frame_table::run_prologue_for_device(state, device_handle, ld, &data, completed)
        })
        .transpose()?;

    let (_capture_session, command_buffer) = open_command_buffer(ld, "ngpu.capture.submit_graph")?;
    encode_wait_for_epochs(state, command_buffer.as_ref(), sync)?;

    let all_compute_cmds: Vec<&GpuCommand> = commands
        .iter()
        .filter_map(|c| match c {
            GraphCommand::Compute(gpu_cmd) => Some(gpu_cmd),
            GraphCommand::Render { .. } => None,
        })
        .collect();
    let (belt_slices, texture_scratches, gpu_idle) =
        stage_uploads(state, ctx, device_handle, &all_compute_cmds)?;

    let residency = resolve_context_residency(state, ctx, ld);
    let mut recording = GraphRecording {
        cx: RecordContext {
            state,
            command_buffer: command_buffer.as_ref(),
            logical_device: ld,
            residency: &residency,
            gpu_idle,
        },
        graph: commands,
        device_handle,
        completed,
        prologue_row,
        uploads: SubmissionUploads::new(&belt_slices, &texture_scratches),
        compute_batch: Vec::with_capacity(all_compute_cmds.len()),
    };
    for cmd in commands {
        recording.record(cmd)?;
    }
    recording.flush_compute()?;
    let GraphRecording {
        prologue_row,
        uploads,
        ..
    } = recording;
    let accel_uploads = uploads.into_accel_uploads();

    commit_submission(
        state,
        ctx,
        device_handle,
        graph_slot_set(state, commands).iter().copied(),
        CommitRequest {
            command_buffer,
            sync,
            log_kind: "graph",
            api_log_commit: false,
            commit_instant: None,
            prologue_row,
            texture_scratches,
            accel_uploads,
        },
    )
}

/// One offscreen render pass of a graph submission.
#[derive(Clone, Copy)]
struct RenderPassSubmit<'a> {
    target: super::super::RenderTargetHandle,
    color_ops: &'a [crate::types::ColorPassOps],
    commands: &'a [RenderCommand],
    prologue_row: Option<u32>,
}

/// Record an offscreen render pass into an existing command buffer (no commit/wait).
fn record_render_pass_to_buffer(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    logical_device: &super::types::LogicalDevice,
    device_handle: DeviceHandle,
    pass: RenderPassSubmit<'_>,
) -> Result<()> {
    let RenderPassSubmit {
        target,
        color_ops,
        commands,
        prologue_row,
    } = pass;
    let render_target = state
        .resources
        .render_targets
        .get(&target)
        .context("Invalid render target")?;

    let clear_depth = commands.iter().find_map(|cmd| match cmd {
        RenderCommand::ClearDepth(depth) => Some(*depth),
        _ => None,
    });

    let color_textures = super::render_target::color_attachments(state, render_target, color_ops)?;
    let attachments: Vec<_> = color_textures
        .iter()
        .map(|(texture, resolve, ops)| (&**texture, resolve.as_ref().map(|r| &**r), *ops))
        .collect();
    let render_pass = super::render_commands::create_render_pass(
        &attachments,
        render_target.depth_texture.as_deref(),
        clear_depth,
    );

    let is_mesh = super::render_commands::commands_use_mesh(commands);
    super::frame_table::stage_bindless_uploads(logical_device, command_buffer);
    let encoder = if is_mesh {
        super::objc_catch::catch_objc("new_render_command_encoder(mesh)", || {
            command_buffer.renderCommandEncoderWithDescriptor(&render_pass)
        })?
        .ok_or_else(|| anyhow::anyhow!("renderCommandEncoderWithDescriptor returned nil"))?
    } else {
        command_buffer
            .renderCommandEncoderWithDescriptor(&render_pass)
            .ok_or_else(|| anyhow::anyhow!("renderCommandEncoderWithDescriptor returned nil"))?
    };
    super::render_commands::declare_pass_resources(
        &encoder,
        logical_device,
        &state.resources.buffers,
        &state.resources.textures,
        device_handle,
        is_mesh,
    )?;

    encoder.setViewport(mtl::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: f64::from(render_target.width),
        height: f64::from(render_target.height),
        znear: 0.0,
        zfar: 1.0,
    });
    encoder.setScissorRect(mtl::MTLScissorRect {
        x: 0,
        y: 0,
        width: render_target.width as usize,
        height: render_target.height as usize,
    });

    super::render_commands::record(
        &encoder,
        commands,
        &state.resources.pipelines,
        &state.resources.buffers,
        prologue_row,
    )?;

    if is_mesh {
        super::objc_catch::catch_objc("end_encoding(mesh)", || encoder.endEncoding())?;
    } else {
        encoder.endEncoding();
    }
    Ok(())
}

/// Extract `localizedDescription` from an `MTLCommandBuffer`'s `error` property.
/// Returns `"<none>"` when the buffer has no attached error, or a best-effort
/// diagnostic string when it does.
pub(super) fn read_command_buffer_error_description(buf: &mtl::CommandBufferRef) -> String {
    use objc2::runtime::AnyObject;
    unsafe {
        let err: *mut AnyObject = msg_send![buf, error];
        if err.is_null() {
            return "<none>".into();
        }
        let nsstr: *mut AnyObject = msg_send![err, localizedDescription];
        if nsstr.is_null() {
            return "<error with no description>".into();
        }
        let utf8: *const std::os::raw::c_char = msg_send![nsstr, UTF8String];
        if utf8.is_null() {
            return "<error with null UTF8>".into();
        }
        std::ffi::CStr::from_ptr(utf8)
            .to_string_lossy()
            .into_owned()
    }
}

//! Mock backend for testing.
//!
//! This backend validates command sequences without requiring GPU hardware,
//! enabling unit tests to run in CI environments.

use super::{
    AccelerationStructureHandle, AdapterInfo, BufferHandle, ComputePipelineHandle,
    ContextDestroyHandle, ContextHandle, DeviceHandle, GpuAccelCreate, GpuBackendMut, GpuCommand,
    GraphCommand, RenderCommand, SamplerHandle, ShaderHandle, SubmitSync, TextureHandle,
};
#[cfg(feature = "graphics")]
use super::{FrameToken, PipelineHandle, RenderTargetHandle, SurfaceHandle, SwapchainImageHandle};
use crate::checked::CheckedSpan;
#[cfg(feature = "graphics")]
use crate::checked::unorm8;
use crate::sync::MutexExt;
#[cfg(feature = "graphics")]
use crate::types::DepthStencilState;
use crate::types::{
    BackendType, BufferFlags, BufferKind, DepthFormat, DeviceType, SamplerDesc, TextureFlags,
    TextureFormat, TextureKind,
};
use anyhow::{Context as _, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Mock GPU backend for testing.
///
/// Tracks resource creation/destruction and command recording
/// without actually performing GPU operations.
pub struct MockBackend {
    adapters: Vec<AdapterInfo>,
    devices: HashMap<DeviceHandle, MockDevice>,
    next_device_handle: DeviceHandle,
    buffers: HashMap<BufferHandle, MockBuffer>,
    next_buffer_handle: BufferHandle,
    shaders: HashMap<ShaderHandle, MockShader>,
    next_shader_handle: ShaderHandle,
    #[cfg(feature = "graphics")]
    pipelines: HashMap<PipelineHandle, MockPipeline>,
    #[cfg(feature = "graphics")]
    next_pipeline_handle: PipelineHandle,
    compute_pipelines: HashMap<ComputePipelineHandle, MockComputePipeline>,
    next_compute_pipeline_handle: ComputePipelineHandle,
    #[cfg(feature = "graphics")]
    render_targets: HashMap<RenderTargetHandle, MockRenderTarget>,
    #[cfg(feature = "graphics")]
    next_render_target_handle: RenderTargetHandle,
    #[cfg(feature = "graphics")]
    surfaces: HashMap<SurfaceHandle, MockSurface>,
    #[cfg(feature = "graphics")]
    next_surface_handle: SurfaceHandle,
    textures: HashMap<TextureHandle, MockTexture>,
    next_texture_handle: TextureHandle,
    samplers: HashMap<SamplerHandle, MockSampler>,
    next_sampler_handle: SamplerHandle,
    accels: HashMap<AccelerationStructureHandle, u32>,
    next_accel_handle: AccelerationStructureHandle,
    /// Next bindless index to assign (shared across buffers, textures, samplers).
    /// Starts at 1: 0 is reserved (`video::UNUSED_PLANE_WORD`).
    next_bindless_index: u32,
    /// Render commands recorded during render operations
    pub recorded_commands: Vec<Vec<RenderCommand>>,
    /// Compute commands recorded during dispatch operations
    pub recorded_compute_commands: Vec<Vec<GpuCommand>>,
    /// Targets that were created (for verification)
    pub targets_created: Vec<(u32, u32, TextureFormat)>,
    /// Targets with depth buffer that were created (for verification)
    pub targets_with_depth_created: Vec<(u32, u32, TextureFormat, Option<DepthFormat>)>,
    /// Color format list of every render target created, in creation order.
    pub target_format_lists_created: Vec<Vec<TextureFormat>>,
    /// Count of surface presents performed
    pub surface_present_count: usize,
    /// Count of textures created
    pub textures_created: usize,
    /// Count of samplers created
    pub samplers_created: usize,
    /// Count of compute/graph submits performed
    pub compute_dispatch_count: usize,
    /// Cross-context epoch waits recorded per standalone/graph submit (mock tests).
    pub recorded_waits: Vec<Vec<crate::timeline::Epoch>>,
    /// Host-observed epochs recorded per submit (mock tests / deferred host writes).
    pub recorded_host_observed_waits: Vec<Vec<crate::timeline::Epoch>>,
    /// Deferred host writes recorded per submit (mock tests).
    pub recorded_deferred_host_writes: Vec<Vec<crate::backend::DeferredHostWrite>>,
    /// Whether each `submit_graph` call received `sync = Some(...)`.
    ///
    /// When `Some`, the backend knows to suppress its legacy blanket-acquire barrier and
    /// rely on the scoped prologue that was folded into the command list.
    pub recorded_graph_syncs: Vec<bool>,
    /// Count of `wait_until` calls (for verifying no CPU waits in unified paths)
    pub wait_until_count: usize,
    /// Count of withdraw staging staging buffer allocations
    pub readback_alloc_count: usize,
    /// Withdraw staging buffers freed via [`GpuBackendMut::free_readback_buffer`].
    pub readback_free_count: usize,
    /// Count of `create_buffer_view` calls (for verifying transient view cache hit rate)
    pub buffer_view_create_count: usize,
    /// Default format for new surfaces (simulates GPU/display preference)
    #[cfg(feature = "graphics")]
    pub default_surface_format: TextureFormat,
    /// Error returned by the next `begin_frame` call, then cleared.
    #[cfg(feature = "graphics")]
    pub next_acquire_error: Option<crate::error::SurfaceError>,
    /// When true, fresh/replay planners fuse upload partitions with the following compute
    /// partition (Metal submit path tests).
    pub fuse_upload_with_compute_partitions: bool,
    /// Reported as [`crate::RuntimeCapabilities::subgroup_width`].
    pub subgroup_width: Option<u32>,
    /// Runtime-global submission sequence (shared value space across contexts on one queue).
    device_retired_floor: HashMap<DeviceHandle, Arc<std::sync::atomic::AtomicU64>>,
    #[cfg(feature = "graphics")]
    surface_pending_acquire: HashMap<SurfaceHandle, u32>,
    contexts: HashMap<ContextHandle, Arc<Mutex<MockContextState>>>,
    next_context_id: ContextHandle,
}

#[expect(dead_code)]
struct MockDevice {
    adapter_id: u32,
    timeline_next: std::sync::Arc<std::sync::atomic::AtomicU64>,
    submission_worker: std::sync::Arc<crate::backend::submission_worker::SubmissionWorker>,
}

struct MockPendingSubmit {
    tv: u64,
    context_state: std::sync::Arc<std::sync::Mutex<MockContextState>>,
}

impl crate::backend::submission_worker::PendingSubmit for MockPendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.mock");
        let mut state = self.context_state.lock_unpoisoned();
        state.completed = self.tv;
        state.signal_queue.push_boundary_crossed(self.tv);
        drop(state);
        Ok(())
    }
}

/// Per-context submission stream state (mock timeline + signals).
struct MockContextState {
    device: DeviceHandle,
    completed: u64,
    last_submitted_seq: u64,
    signal_queue: crate::signal::SignalQueue,
}

struct MockContextDestroyHandle;

struct MockContextGpuProgress {
    state: std::sync::Arc<std::sync::Mutex<MockContextState>>,
}

impl crate::backend::ContextGpuProgress for MockContextGpuProgress {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue {
        self.state.lock_unpoisoned().completed
    }
}

impl ContextDestroyHandle for MockContextDestroyHandle {
    fn wait(&self) -> Result<()> {
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

#[expect(dead_code)]
struct MockBuffer {
    device_handle: DeviceHandle,
    /// Logical byte size.
    size: u64,
    /// Backing storage (`data.len()`).
    alloc_size: u64,
    data: Vec<u8>,
    bindless_index: u32,
    flags: BufferFlags,
    /// Grant-read staging buffer (persistently CPU-readable; no bindless slot).
    is_withdraw_staging: bool,
    texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

#[expect(dead_code)]
struct MockShader {
    device_handle: DeviceHandle,
    source: String,
}

#[cfg(feature = "graphics")]
struct MockPipeline {
    device_handle: DeviceHandle,
}

struct MockComputePipeline {
    device_handle: DeviceHandle,
}

#[cfg(feature = "graphics")]
#[expect(dead_code)]
struct MockRenderTarget {
    device_handle: DeviceHandle,
    width: u32,
    height: u32,
    formats: Vec<TextureFormat>,
    depth_format: Option<DepthFormat>,
    /// Color attachments as mock textures (pixel data all zeros by default).
    textures: Vec<TextureHandle>,
}

/// One mip level of a [`MockTexture`].
struct MockLevel {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

struct MockTexture {
    device_handle: DeviceHandle,
    format: TextureFormat,
    /// Pixel data per mip level; `levels[0]` is the largest.
    levels: Vec<MockLevel>,
    /// Storage (UAV) slots indexed by mip level. Empty for sampled-only textures.
    storage_indices: Vec<u32>,
    /// Sampled (SRV) slot covering all mip levels. `None` for storage-only textures.
    sampled_bindless_index: Option<u32>,
}

impl MockTexture {
    fn new(
        device_handle: DeviceHandle,
        (extent, format): (crate::backend::TextureExtent, TextureFormat),
        (storage_indices, sampled_bindless_index): (Vec<u32>, Option<u32>),
    ) -> Self {
        let levels = (0..extent.mip_levels)
            .filter_map(|level| extent.level_size(level))
            .map(|(width, height)| MockLevel {
                width,
                height,
                data: vec![0u8; (width * height * format.bytes_per_pixel()) as usize],
            })
            .collect();
        Self {
            device_handle,
            format,
            levels,
            storage_indices,
            sampled_bindless_index,
        }
    }

    fn level_mut(&mut self, mip_level: u32) -> Result<&mut MockLevel> {
        usize::try_from(mip_level)
            .ok()
            .and_then(|level| self.levels.get_mut(level))
            .ok_or_else(|| anyhow::anyhow!("mip_level {mip_level} out of range"))
    }
}

struct MockSampler {
    device_handle: DeviceHandle,
    #[expect(dead_code)]
    desc: SamplerDesc,
    bindless_index: u32,
}

/// Simulated swapchain depth.
///
/// Real backends rotate a fixed `frame_slot` set (`MAX_FRAMES_IN_FLIGHT`); mock
/// must do the same.
#[cfg(feature = "graphics")]
const MOCK_SWAPCHAIN_IMAGES: u32 = 2;

#[cfg(feature = "graphics")]
struct MockSurface {
    device_handle: DeviceHandle,
    width: u32,
    height: u32,
    format: TextureFormat,
    /// Next `frame_slot` / image index in `0..MOCK_SWAPCHAIN_IMAGES`.
    next_image: SwapchainImageHandle,
    current_texture_handle: Option<TextureHandle>,
    pending_frame_compute: Vec<GpuCommand>,
}

impl MockBackend {
    /// Create a new mock backend with one simulated adapter.
    pub fn new() -> Self {
        Self {
            adapters: vec![AdapterInfo {
                id: 0,
                name: "Mock GPU".to_string(),
                vendor: "Ngpu Test".to_string(),
                backend: BackendType::Vulkan,
                device_type: DeviceType::DiscreteGpu,
            }],
            devices: HashMap::new(),
            next_device_handle: 1,
            buffers: HashMap::new(),
            next_buffer_handle: 1,
            shaders: HashMap::new(),
            next_shader_handle: 1,
            #[cfg(feature = "graphics")]
            pipelines: HashMap::new(),
            #[cfg(feature = "graphics")]
            next_pipeline_handle: 1,
            compute_pipelines: HashMap::new(),
            next_compute_pipeline_handle: 1,
            #[cfg(feature = "graphics")]
            render_targets: HashMap::new(),
            #[cfg(feature = "graphics")]
            next_render_target_handle: 1,
            #[cfg(feature = "graphics")]
            surfaces: HashMap::new(),
            #[cfg(feature = "graphics")]
            next_surface_handle: 1,
            textures: HashMap::new(),
            next_texture_handle: 1,
            samplers: HashMap::new(),
            next_sampler_handle: 1,
            accels: HashMap::new(),
            next_accel_handle: 1,
            next_bindless_index: 1,
            recorded_commands: Vec::new(),
            recorded_compute_commands: Vec::new(),
            targets_created: Vec::new(),
            targets_with_depth_created: Vec::new(),
            target_format_lists_created: Vec::new(),
            surface_present_count: 0,
            textures_created: 0,
            samplers_created: 0,
            compute_dispatch_count: 0,
            recorded_waits: Vec::new(),
            recorded_host_observed_waits: Vec::new(),
            recorded_deferred_host_writes: Vec::new(),
            recorded_graph_syncs: Vec::new(),
            wait_until_count: 0,
            readback_alloc_count: 0,
            readback_free_count: 0,
            buffer_view_create_count: 0,
            #[cfg(feature = "graphics")]
            default_surface_format: TextureFormat::Bgra8UnormSrgb,
            #[cfg(feature = "graphics")]
            next_acquire_error: None,
            fuse_upload_with_compute_partitions: false,
            subgroup_width: None,
            device_retired_floor: HashMap::new(),
            #[cfg(feature = "graphics")]
            surface_pending_acquire: HashMap::new(),
            contexts: HashMap::new(),
            next_context_id: 1,
        }
    }

    /// Live buffer count (destroy/deferral tests).
    #[cfg(test)]
    pub(crate) fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// Live texture count (destroy/deferral tests).
    #[cfg(test)]
    pub(crate) fn texture_count(&self) -> usize {
        self.textures.len()
    }

    fn context_state(
        &self,
        ctx: ContextHandle,
    ) -> Result<std::sync::MutexGuard<'_, MockContextState>> {
        Ok(self
            .contexts
            .get(&ctx)
            .context("invalid context handle")?
            .lock_unpoisoned())
    }

    fn context_state_mut(
        &self,
        ctx: ContextHandle,
    ) -> Result<std::sync::MutexGuard<'_, MockContextState>> {
        self.context_state(ctx)
    }

    /// Max completed over live contexts on `device`, floored by `retired_floor`.
    #[cfg(test)]
    fn device_retired(&self, device: DeviceHandle) -> u64 {
        let floor = self
            .device_retired_floor
            .get(&device)
            .map_or(0, |f| f.load(std::sync::atomic::Ordering::Relaxed));
        let max_ctx = self
            .contexts
            .values()
            .filter(|c| c.lock_unpoisoned().device == device)
            .map(|c| c.lock_unpoisoned().completed)
            .max()
            .unwrap_or(0);
        floor.max(max_ctx)
    }

    /// Runtime-scoped idle: advance every context on `device` to the scheduled horizon.
    fn complete_device_seq_on_all_contexts(&self, device: DeviceHandle, seq: u64) {
        for ctx in self.contexts.values() {
            let mut state = ctx.lock_unpoisoned();
            if state.device == device {
                state.completed = seq;
                state.last_submitted_seq = seq;
            }
        }
    }

    #[cfg(feature = "graphics")]
    fn push_context_signal(&self, ctx: ContextHandle, signal: crate::signal::Signal) {
        if let Ok(state) = self.context_state(ctx) {
            state.signal_queue.push(signal);
        }
    }

    fn mock_pending_submit(
        ctx: ContextHandle,
        tv: u64,
        backend: &Self,
    ) -> Result<MockPendingSubmit> {
        let context_state = Arc::clone(
            backend
                .contexts
                .get(&ctx)
                .ok_or_else(|| anyhow::anyhow!("Invalid context handle"))?,
        );
        Ok(MockPendingSubmit { tv, context_state })
    }

    /// Present-at-submit path: enqueue on the FIFO worker so ordering matches real backends.
    #[cfg(feature = "graphics")]
    fn enqueue_mock_submit(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let dev = self
            .devices
            .get(&device)
            .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
        dev.submission_worker.check_error()?;
        dev.submission_worker
            .enqueue(tv, Box::new(Self::mock_pending_submit(ctx, tv, self)?))
    }

    /// Compute/transfer path: run synchronously on the caller thread (no worker mutex wait).
    fn execute_mock_submit_immediately(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let dev = self
            .devices
            .get(&device)
            .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
        dev.submission_worker
            .execute_immediately(tv, Box::new(Self::mock_pending_submit(ctx, tv, self)?))
    }

    /// Block until the worker has executed a mock submit (uses condvar, not spin-wait).
    fn await_mock_submit(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let dev = self
            .devices
            .get(&device)
            .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
        dev.submission_worker.wait_submitted(tv)
    }

    fn mock_scheduled_horizon(&self, device: DeviceHandle) -> u64 {
        self.devices.get(&device).map_or(0, |d| {
            d.timeline_next
                .load(std::sync::atomic::Ordering::Acquire)
                .saturating_sub(1)
        })
    }

    fn record_submit_sync(&mut self, sync: Option<&SubmitSync>) -> Result<()> {
        if let Some(s) = sync {
            self.recorded_waits.push(s.waits.clone());
            self.recorded_host_observed_waits
                .push(s.host_observed_waits.clone());
            self.recorded_deferred_host_writes
                .push(s.deferred_host_writes.clone());
            for epoch in &s.waits {
                self.wait_until(epoch.context, epoch.value)?;
            }
            for epoch in &s.host_observed_waits {
                self.wait_until(epoch.context, epoch.value)?;
            }
            for write in &s.deferred_host_writes {
                self.write_buffer(write.buffer, write.offset, &write.data)?;
            }
        } else {
            self.recorded_waits.push(Vec::new());
            self.recorded_host_observed_waits.push(Vec::new());
            self.recorded_deferred_host_writes.push(Vec::new());
        }
        Ok(())
    }

    /// Reset recorded state for a new test.
    pub fn reset_tracking(&mut self) {
        self.recorded_commands.clear();
        self.recorded_compute_commands.clear();
        self.targets_created.clear();
        self.targets_with_depth_created.clear();
        self.target_format_lists_created.clear();
        self.surface_present_count = 0;
        self.textures_created = 0;
        self.samplers_created = 0;
        self.compute_dispatch_count = 0;
        self.recorded_waits.clear();
        self.recorded_host_observed_waits.clear();
        self.recorded_deferred_host_writes.clear();
        self.recorded_graph_syncs.clear();
        self.wait_until_count = 0;
        self.buffer_view_create_count = 0;
    }

    fn execute_copy_buffer(
        &mut self,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        let copy_len = usize::try_from(size)?;
        let src_data = {
            let src_buf = self
                .buffers
                .get(&src)
                .ok_or_else(|| anyhow::anyhow!("CopyBuffer: invalid src"))?;
            if src_offset.saturating_add(copy_len as u64) > src_buf.size {
                anyhow::bail!("CopyBuffer: size exceeds src bounds");
            }
            let start = usize::try_from(src_offset)?;
            src_buf.data.span(start..start + copy_len)?.to_vec()
        };
        let dst_buf = self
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
        Ok(())
    }

    fn execute_copy_texture_to_readback(
        &mut self,
        src: TextureHandle,
        dst: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<()> {
        let tex = self
            .textures
            .get_mut(&src)
            .ok_or_else(|| anyhow::anyhow!("CopyTextureToReadback: invalid src"))?;
        let level = tex.level_mut(layout.mip_level)?;
        let row_bytes = layout.tight_row_bytes() as usize;
        let pitch = layout.row_pitch as usize;
        let dst_buf = self
            .buffers
            .get_mut(&dst)
            .ok_or_else(|| anyhow::anyhow!("CopyTextureToReadback: invalid dst"))?;
        if dst_buf.size < layout.staging_bytes {
            anyhow::bail!("CopyTextureToReadback: dst too small");
        }
        for row in 0..layout.height as usize {
            let src_off = row * row_bytes;
            let dst_off = usize::try_from(layout.footprint_offset)? + row * pitch;
            dst_buf
                .data
                .span_mut(dst_off..dst_off + row_bytes)?
                .copy_from_slice(level.data.span(src_off..src_off + row_bytes)?);
        }
        Ok(())
    }
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl crate::backend::GpuBackendTimelineWait for MockBackend {
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<crate::backend::submission_worker::SubmissionEpochWait>> {
        if self.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let device = self.context_device(ctx)?;
        let Some(dev) = self.devices.get(&device) else {
            return Ok(None);
        };
        let horizon = self.mock_scheduled_horizon(device);
        if value == 0 || value > horizon {
            return Ok(None);
        }
        Ok(Some(
            crate::backend::submission_worker::SubmissionEpochWait::new(
                std::sync::Arc::clone(&dev.submission_worker),
                value,
                horizon,
            ),
        ))
    }

    fn take_timeline_blocking_wait(
        &self,
        _ctx: ContextHandle,
        _value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn crate::backend::TimelineBlockingWait>>> {
        Ok(None)
    }

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        let device = self.context_device(ctx)?;
        if let Some(dev) = self.devices.get(&device) {
            dev.submission_worker.flush()?;
            let horizon = self.mock_scheduled_horizon(device);
            dev.submission_worker
                .wait_submitted_if_scheduled(value, horizon)?;
        }
        self.wait_until_count += 1;
        let cur = self.gpu_progress(ctx);
        if value > cur {
            self.context_state_mut(ctx)?.completed = value;
        }
        Ok(())
    }
}

#[cfg(feature = "graphics")]
impl crate::backend::GpuBackendPresentSplit for MockBackend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        _submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        if let Some(tex_handle) = self
            .surfaces
            .get_mut(&frame.surface)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?
            .current_texture_handle
            .take()
        {
            self.textures.remove(&tex_handle);
        }
        Ok(Box::new(MockPresentGpuWork { frame }))
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        _submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self
            .surfaces
            .get(&finish.frame.surface)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?
            .device_handle;
        self.surface_present_count += 1;
        let image_index = u32::try_from(finish.frame.image)?;
        self.push_context_signal(
            finish.frame.context,
            crate::signal::Signal::SwapchainReturned { image_index },
        );
        if let Some(count) = self.surface_pending_acquire.get_mut(&finish.frame.surface) {
            *count = count.saturating_sub(1);
        }
        let dev = self
            .devices
            .get(&device)
            .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&dev.timeline_next);
        self.context_state_mut(finish.frame.context)?
            .last_submitted_seq = tv;
        self.enqueue_mock_submit(finish.frame.context, tv)?;
        self.await_mock_submit(finish.frame.context, tv)?;
        Ok(tv)
    }
}

#[cfg(feature = "graphics")]
struct MockPresentGpuWork {
    frame: FrameToken,
}

#[cfg(feature = "graphics")]
impl crate::backend::PresentGpuWork for MockPresentGpuWork {
    fn run(self: Box<Self>) -> Result<crate::backend::PresentFinishState> {
        Ok(crate::backend::PresentFinishState {
            frame: self.frame,
            return_fence: 0,
            scratch_texture: None,
            scratch_layout_updated: false,
            present_timeline: 0,
            copy_timeline: None,
            frame_compute_timeline: None,
            signal_timeline: None,
            render_pass_submitted: false,
            present_ok: true,
        })
    }
}

impl crate::backend::GpuBackendSubmitSession for MockBackend {
    fn clone_context_submit_session(
        &self,
        _ctx: ContextHandle,
        backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        Ok(crate::backend::LockedSubmitSession::shared(backend))
    }
}

impl GpuBackendMut for MockBackend {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Vulkan
    }

    fn validation(&self) -> crate::Validation {
        crate::Validation::from_env()
    }

    fn enumerate_adapters(&self) -> Vec<AdapterInfo> {
        self.adapters.clone()
    }

    fn adapter_capabilities(&self, _adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        crate::runtime::RuntimeCapabilities {
            features: crate::runtime::RuntimeCapabilities::default().features
                | crate::runtime::RuntimeFeatures::HOST_SIDECAR_ON_SUBMIT_WORKER
                | crate::runtime::RuntimeFeatures::MESH_SHADERS
                | crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS
                | crate::runtime::RuntimeFeatures::RAY_QUERY
                | crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES
                | crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE
                | if self.fuse_upload_with_compute_partitions {
                    crate::runtime::RuntimeFeatures::FUSE_UPLOAD_WITH_COMPUTE_PARTITIONS
                } else {
                    crate::runtime::RuntimeFeatures::empty()
                },
            subgroup_width: self.subgroup_width,
            ..crate::runtime::RuntimeCapabilities::default()
        }
    }

    fn create_device(&mut self, adapter_id: u32) -> Result<DeviceHandle> {
        if adapter_id as usize >= self.adapters.len() {
            anyhow::bail!("Invalid adapter id: {adapter_id}");
        }

        let handle = self.next_device_handle;
        self.next_device_handle += 1;

        self.devices.insert(
            handle,
            MockDevice {
                adapter_id,
                timeline_next: Arc::new(std::sync::atomic::AtomicU64::new(1)),
                submission_worker: Arc::new(
                    crate::backend::submission_worker::SubmissionWorker::new(
                        crate::backend::submission_worker::SUBMISSION_QUEUE_CAPACITY,
                    )?,
                ),
            },
        );
        self.device_retired_floor
            .insert(handle, Arc::new(std::sync::atomic::AtomicU64::new(0)));
        Ok(handle)
    }

    fn destroy_device(&mut self, device: DeviceHandle) {
        if let Some(dev) = self.devices.remove(&device) {
            let _ = dev.submission_worker.flush();
        }
        self.contexts
            .retain(|_, c| c.lock_unpoisoned().device != device);
        self.device_retired_floor.remove(&device);

        self.buffers.retain(|_, b| b.device_handle != device);
        self.shaders.retain(|_, s| s.device_handle != device);
        #[cfg(feature = "graphics")]
        self.pipelines.retain(|_, p| p.device_handle != device);
        self.compute_pipelines
            .retain(|_, p| p.device_handle != device);
        #[cfg(feature = "graphics")]
        self.render_targets.retain(|_, t| t.device_handle != device);
        self.textures.retain(|_, t| t.device_handle != device);
        self.samplers.retain(|_, s| s.device_handle != device);
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        self.devices.contains_key(&device)
    }

    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let scheduled = self.mock_scheduled_horizon(device);
        if scheduled > 0 {
            if let Some(dev) = self.devices.get(&device) {
                dev.submission_worker.flush()?;
                dev.submission_worker.wait_submitted(scheduled)?;
            }
            self.complete_device_seq_on_all_contexts(device, scheduled);
        }
        Ok(())
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let id = self.next_context_id;
        self.next_context_id = self.next_context_id.saturating_add(1);
        self.contexts.insert(
            id,
            Arc::new(Mutex::new(MockContextState {
                device,
                completed: 0,
                last_submitted_seq: 0,
                signal_queue: crate::signal::SignalQueue::new(),
            })),
        );
        Ok(id)
    }

    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        if let Some(state) = self.contexts.remove(&ctx) {
            let state = state.lock_unpoisoned();
            let retired_horizon = state.completed.max(state.last_submitted_seq);
            if let Some(floor) = self.device_retired_floor.get(&state.device) {
                floor.fetch_max(retired_horizon, std::sync::atomic::Ordering::Relaxed);
            }
            drop(state);
            Some(Box::new(MockContextDestroyHandle) as Box<dyn crate::backend::ContextDestroyHandle>)
        } else {
            None
        }
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextDeferredDeletionFlush>> {
        let _ = ctx;
        Some(std::sync::Arc::new(
            crate::backend::NoOpDeferredDeletionFlush,
        ))
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        Some(std::sync::Arc::new(MockContextGpuProgress {
            state: std::sync::Arc::clone(self.contexts.get(&ctx)?),
        }))
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        Ok(self.context_state(ctx)?.device)
    }

    fn create_buffer(
        &mut self,
        device: DeviceHandle,
        size: u64,
        _access: BufferKind,
        _element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.next_buffer_handle;
        self.next_buffer_handle += 1;

        let bindless_index = self.next_bindless_index;
        self.next_bindless_index += 1;

        self.buffers.insert(
            handle,
            MockBuffer {
                device_handle: device,
                size,
                alloc_size: size,
                data: vec![0u8; usize::try_from(size)?],
                bindless_index,
                flags,
                is_withdraw_staging: false,
                texture_copy_footprint: None,
            },
        );

        Ok(handle)
    }

    fn destroy_buffer(&mut self, buffer: BufferHandle) {
        self.buffers.remove(&buffer);
    }

    fn write_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let buf = self
            .buffers
            .get_mut(&buffer)
            .ok_or_else(|| anyhow::anyhow!("Invalid buffer handle"))?;

        let start = usize::try_from(offset)?;
        let end = start + data.len();
        if end > usize::try_from(buf.size)? {
            anyhow::bail!("Write exceeds buffer size");
        }

        buf.data.span_mut(start..end)?.copy_from_slice(data);
        Ok(())
    }

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.buffers.get(&buffer).map(|b| b.bindless_index)
    }

    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.buffers.get(&buffer).map(|b| b.bindless_index)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.next_buffer_handle;
        self.next_buffer_handle += 1;
        self.readback_alloc_count += 1;
        self.buffers.insert(
            handle,
            MockBuffer {
                device_handle: device,
                size,
                alloc_size: size,
                data: vec![0u8; usize::try_from(size)?],
                bindless_index: 0,
                flags: BufferFlags::empty(),
                is_withdraw_staging: true,
                texture_copy_footprint: None,
            },
        );
        Ok(handle)
    }

    fn query_texture_copy_footprint(
        &self,
        _device: DeviceHandle,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<crate::backend::TextureCopyFootprint> {
        let row_pitch = width.saturating_mul(format.bytes_per_pixel());
        let logical_bytes = u64::from(row_pitch) * u64::from(height);
        Ok(crate::backend::TextureCopyFootprint {
            width,
            height,
            format,
            logical_bytes,
            staging_bytes: logical_bytes,
            row_pitch,
            footprint_offset: 0,
            mip_level: 0,
        })
    }

    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.next_buffer_handle;
        self.next_buffer_handle += 1;
        self.readback_alloc_count += 1;
        self.buffers.insert(
            handle,
            MockBuffer {
                device_handle: device,
                size: layout.staging_bytes,
                alloc_size: layout.staging_bytes,
                data: vec![0u8; usize::try_from(layout.staging_bytes)?],
                bindless_index: 0,
                flags: BufferFlags::empty(),
                is_withdraw_staging: true,
                texture_copy_footprint: Some(layout),
            },
        );
        Ok(handle)
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        if output.len() as u64 != layout.logical_bytes {
            anyhow::bail!(
                "read_texture_readback_staging size mismatch: expected {}, got {}",
                layout.logical_bytes,
                output.len()
            );
        }
        let buf = self
            .buffers
            .get(&buffer)
            .ok_or_else(|| anyhow::anyhow!("Invalid buffer handle"))?;
        if !buf.is_withdraw_staging {
            anyhow::bail!("read_texture_readback_staging requires a withdraw staging buffer");
        }
        let row_bytes = layout.tight_row_bytes() as usize;
        let pitch = layout.row_pitch as usize;
        for row in 0..layout.height as usize {
            let src = row * pitch;
            let dst = row * row_bytes;
            output
                .span_mut(dst..dst + row_bytes)?
                .copy_from_slice(buf.data.span(src..src + row_bytes)?);
        }
        Ok(())
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        let buf = self
            .buffers
            .get(&buffer)
            .ok_or_else(|| anyhow::anyhow!("Invalid buffer handle"))?;
        if !buf.is_withdraw_staging {
            anyhow::bail!("read_readback_buffer requires a withdraw staging buffer");
        }
        let len = output.len().min(buf.data.len());
        output
            .span_mut(..len)?
            .copy_from_slice(buf.data.span(..len)?);
        Ok(())
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        self.buffers.remove(&buffer);
        self.readback_free_count += 1;
    }

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        _search_paths: &[&str],
        _defines: &[(&str, &str)],
        _optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.next_shader_handle;
        self.next_shader_handle += 1;

        self.shaders.insert(
            handle,
            MockShader {
                device_handle: device,
                source: slang_source.to_string(),
            },
        );

        Ok(handle)
    }

    fn destroy_shader(&mut self, shader: ShaderHandle) {
        self.shaders.remove(&shader);
    }

    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &mut self,
        device: DeviceHandle,
        _vertex_shader: ShaderHandle,
        _fragment_shader: ShaderHandle,
        _raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.next_pipeline_handle;
        self.next_pipeline_handle += 1;

        self.pipelines.insert(
            handle,
            MockPipeline {
                device_handle: device,
            },
        );

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&mut self, pipeline: PipelineHandle) {
        self.pipelines.remove(&pipeline);
    }

    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        _depth_stencil: Option<&DepthStencilState>,
        _debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        self.create_pipeline(device, desc.mesh, desc.fragment, raster)
    }

    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &mut self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let (width, height) = (spec.width, spec.height);
        let first_format = *spec
            .color_formats
            .first()
            .context("render target needs a color format")?;

        let mut textures = Vec::with_capacity(spec.color_formats.len());
        for &format in spec.color_formats {
            textures.push(self.create_texture(
                device,
                crate::backend::TextureExtent::single_level(width, height),
                format,
                TextureKind::Interpolated,
                TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
            )?);
        }

        let handle = self.next_render_target_handle;
        self.next_render_target_handle += 1;
        self.render_targets.insert(
            handle,
            MockRenderTarget {
                device_handle: device,
                width,
                height,
                formats: spec.color_formats.to_vec(),
                depth_format: spec.depth,
                textures,
            },
        );

        self.targets_created.push((width, height, first_format));
        self.targets_with_depth_created
            .push((width, height, first_format, spec.depth));
        self.target_format_lists_created
            .push(spec.color_formats.to_vec());

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        let index = usize::try_from(index).ok()?;
        self.render_targets
            .get(&target)?
            .textures
            .get(index)
            .copied()
    }

    #[cfg(feature = "graphics")]
    fn destroy_render_target(&mut self, target: RenderTargetHandle) {
        if let Some(render_target) = self.render_targets.remove(&target) {
            for texture in render_target.textures {
                self.textures.remove(&texture);
            }
        }
    }

    #[cfg(feature = "graphics")]
    fn render_to_target(
        &mut self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let render_target = self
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

        self.recorded_commands.push(commands.to_vec());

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
            let data = &mut self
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

        Ok(())
    }

    #[cfg(feature = "graphics")]
    fn create_surface(
        &mut self,
        device: DeviceHandle,
        _window: &dyn raw_window_handle::HasWindowHandle,
        _display: &dyn raw_window_handle::HasDisplayHandle,
        _config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.next_surface_handle;
        self.next_surface_handle += 1;

        self.surfaces.insert(
            handle,
            MockSurface {
                device_handle: device,
                width: 800,
                height: 600,
                format: self.default_surface_format,
                next_image: 0,
                current_texture_handle: None,
                pending_frame_compute: Vec::new(),
            },
        );
        self.surface_pending_acquire.insert(handle, 0);

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    fn destroy_surface(&mut self, surface: SurfaceHandle) {
        self.surfaces.remove(&surface);
        self.surface_pending_acquire.remove(&surface);
    }

    #[cfg(feature = "graphics")]
    fn begin_frame(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        if let Some(error) = self.next_acquire_error.take() {
            anyhow::bail!(error);
        }
        let surf = self
            .surfaces
            .get_mut(&surface)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;

        let frame_slot = u32::try_from(surf.next_image)?;
        surf.next_image = ((frame_slot + 1) % MOCK_SWAPCHAIN_IMAGES) as SwapchainImageHandle;
        surf.pending_frame_compute.clear();

        let tex_handle = self.next_texture_handle;
        self.next_texture_handle += 1;
        let bindless_index = self.next_bindless_index;
        self.next_bindless_index += 1;
        let width = surf.width;
        let height = surf.height;
        let format = surf.format;
        let device_handle = surf.device_handle;
        surf.current_texture_handle = Some(tex_handle);

        self.textures.insert(
            tex_handle,
            MockTexture::new(
                device_handle,
                (
                    crate::backend::TextureExtent::single_level(width, height),
                    format,
                ),
                (vec![bindless_index], None),
            ),
        );

        *self.surface_pending_acquire.entry(surface).or_insert(0) += 1;
        self.push_context_signal(
            ctx,
            crate::signal::Signal::SwapchainAcquired {
                image_index: frame_slot,
            },
        );

        Ok((
            FrameToken {
                surface,
                image: frame_slot as SwapchainImageHandle,
                context: ctx,
                frame_slot,
                present_slot: frame_slot,
            },
            tex_handle,
        ))
    }

    #[cfg(feature = "graphics")]
    fn surface_resize(&mut self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()> {
        let surf = self
            .surfaces
            .get_mut(&surface)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;

        surf.width = width;
        surf.height = height;
        if let Some(count) = self.surface_pending_acquire.get_mut(&surface) {
            *count = 0;
        }
        Ok(())
    }

    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32) {
        self.surfaces
            .get(&surface)
            .map_or((0, 0), |s| (s.width, s.height))
    }

    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        let surf = self
            .surfaces
            .get(&surface)
            .context("Invalid surface handle")?;
        Ok(crate::types::SurfaceCapabilities {
            formats: vec![surf.format],
            present_modes: vec![crate::types::PresentMode::Fifo],
            alpha_modes: vec![crate::types::SurfaceAlphaMode::Opaque],
        })
    }

    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat {
        self.surfaces
            .get(&surface)
            .map_or(TextureFormat::Bgra8UnormSrgb, |s| s.format)
    }

    fn create_texture(
        &mut self,
        device: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        _flags: TextureFlags,
    ) -> Result<TextureHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        extent.validate()?;

        let handle = self.next_texture_handle;
        self.next_texture_handle += 1;

        let mut next_slot = || {
            let slot = self.next_bindless_index;
            self.next_bindless_index += 1;
            slot
        };
        let has_storage = matches!(
            access,
            TextureKind::Direct | TextureKind::DirectInterpolated
        );
        let has_sampled = matches!(
            access,
            TextureKind::Interpolated | TextureKind::DirectInterpolated
        );
        let storage_indices: Vec<u32> = if has_storage {
            (0..extent.mip_levels).map(|_| next_slot()).collect()
        } else {
            Vec::new()
        };
        let sampled_bindless_index = has_sampled.then(&mut next_slot);

        self.textures.insert(
            handle,
            MockTexture::new(
                device,
                (extent, format),
                (storage_indices, sampled_bindless_index),
            ),
        );

        self.textures_created += 1;
        Ok(handle)
    }

    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        let tex = self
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
        Ok(())
    }

    fn destroy_texture(&mut self, texture: TextureHandle) {
        self.textures.remove(&texture);
    }

    fn import_external_texture(
        &mut self,
        device: DeviceHandle,
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        #[cfg(unix)]
        if let crate::types::ExternalHandle::DmaBuf { fds, planes, .. } = desc.handle
            && (planes.len() < desc.planes.len() || planes.iter().any(|p| p.fd_index >= fds.len()))
        {
            anyhow::bail!("dma-buf import needs a valid fd index for every plane layout");
        }
        desc.planes
            .iter()
            .map(|plane| {
                self.create_texture(
                    device,
                    crate::backend::TextureExtent::single_level(plane.width, plane.height),
                    plane.format,
                    TextureKind::Interpolated,
                    TextureFlags::empty(),
                )
            })
            .collect()
    }

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32> {
        let tex = self.textures.get(&texture)?;
        let storage = usize::try_from(mip_level)
            .ok()
            .and_then(|level| tex.storage_indices.get(level).copied());
        storage.or(if mip_level == 0 {
            tex.sampled_bindless_index
        } else {
            None
        })
    }

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32> {
        self.textures
            .get(&texture)
            .and_then(|t| t.sampled_bindless_index)
    }

    fn create_sampler(
        &mut self,
        device: DeviceHandle,
        desc: &SamplerDesc,
    ) -> Result<SamplerHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.next_sampler_handle;
        self.next_sampler_handle += 1;

        let bindless_index = self.next_bindless_index;
        self.next_bindless_index += 1;

        self.samplers.insert(
            handle,
            MockSampler {
                device_handle: device,
                desc: desc.clone(),
                bindless_index,
            },
        );

        self.samplers_created += 1;
        Ok(handle)
    }

    fn destroy_sampler(&mut self, sampler: SamplerHandle) {
        self.samplers.remove(&sampler);
    }

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32> {
        self.samplers.get(&sampler).map(|s| s.bindless_index)
    }

    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        _desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.next_accel_handle;
        self.next_accel_handle += 1;
        let bindless = self.next_bindless_index;
        self.next_bindless_index += 1;
        self.accels.insert(handle, bindless);
        Ok(handle)
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        self.accels.remove(&accel);
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        self.accels.get(&accel).copied()
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.context_state(ctx).map_or(0, |state| state.completed)
    }

    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        _progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        self.context_state(ctx).map_or_else(
            |_| Vec::new(),
            |state| crate::signal::drain_all_queued_signals(&state.signal_queue),
        )
    }

    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self.context_device(ctx)?;
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        self.record_submit_sync(sync)?;

        let effective = commands;
        self.recorded_compute_commands.push(effective.to_vec());
        self.compute_dispatch_count += 1;

        for cmd in effective {
            match cmd {
                GpuCommand::CopyBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    self.execute_copy_buffer(*src, *src_offset, *dst, *dst_offset, *size)?;
                }
                GpuCommand::CopyTextureToReadback { src, dst, layout } => {
                    self.execute_copy_texture_to_readback(*src, *dst, *layout)?;
                }
                _ => {}
            }
        }

        let dev = self
            .devices
            .get(&device)
            .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&dev.timeline_next);
        {
            let mut state = self.context_state_mut(ctx)?;
            state.last_submitted_seq = tv;
        }
        self.execute_mock_submit_immediately(ctx, tv)?;
        self.await_mock_submit(ctx, tv)?;
        Ok(tv)
    }

    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self.context_device(ctx)?;
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        self.recorded_graph_syncs.push(sync.is_some());

        let mut batch: Vec<GpuCommand> = Vec::new();
        let mut last_tv;
        last_tv = self.gpu_progress(ctx);
        for cmd in commands {
            match cmd {
                GraphCommand::Compute(c) => batch.push(c.clone()),
                GraphCommand::Render {
                    target,
                    colors,
                    commands: render_cmds,
                } => {
                    #[cfg(feature = "graphics")]
                    {
                        if !batch.is_empty() {
                            #[expect(unused_assignments)]
                            {
                                last_tv = self.submit_standalone(ctx, &batch, sync)?;
                            }
                            batch.clear();
                        }
                        self.render_to_target(device, *target, colors, render_cmds)?;
                        last_tv = self.submit_standalone(ctx, &[], sync)?;
                    }
                    #[cfg(not(feature = "graphics"))]
                    {
                        let _ = (target, colors, render_cmds);
                        anyhow::bail!("render graph commands require the `graphics` feature");
                    }
                }
            }
        }
        if !batch.is_empty() {
            last_tv = self.submit_standalone(ctx, &batch, sync)?;
        }
        Ok(last_tv)
    }

    #[cfg(feature = "graphics")]
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        let device = self
            .surfaces
            .get(&frame.surface)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?
            .device_handle;

        let pending = {
            let surf = self
                .surfaces
                .get_mut(&frame.surface)
                .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
            std::mem::take(&mut surf.pending_frame_compute)
        };
        if !pending.is_empty() {
            self.recorded_compute_commands.push(pending);
            self.compute_dispatch_count += 1;
        }

        let dev = self
            .devices
            .get(&device)
            .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&dev.timeline_next);
        self.context_state_mut(frame.context)?.last_submitted_seq = tv;
        self.enqueue_mock_submit(frame.context, tv)?;
        self.await_mock_submit(frame.context, tv)?;
        Ok(tv)
    }

    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        _compute_shader: ShaderHandle,
        _debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        if !self.devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.next_compute_pipeline_handle;
        self.next_compute_pipeline_handle += 1;

        self.compute_pipelines.insert(
            handle,
            MockComputePipeline {
                device_handle: device,
            },
        );

        Ok(handle)
    }

    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle) {
        self.compute_pipelines.remove(&pipeline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "graphics")]
    use crate::backend::GpuBackendPresentSplit;
    use crate::types::{Color, ColorPassOps, LoadOp, RenderTargetSpec, StoreOp};

    #[cfg(feature = "graphics")]
    const fn rgba_target(width: u32, height: u32) -> RenderTargetSpec<'static> {
        RenderTargetSpec {
            width,
            height,
            color_formats: &[TextureFormat::Rgba8Unorm],
            samples: crate::types::SampleCount::X1,
            depth: None,
        }
    }

    #[cfg(feature = "graphics")]
    const fn clear0(color: Color) -> [ColorPassOps; 1] {
        [ColorPassOps {
            index: 0,
            load: LoadOp::Clear(color),
            store: StoreOp::Store,
        }]
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_multi_target_clears_each_attachment_independently() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let formats = [TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm];
        let target = backend
            .create_render_target_with_depth(
                device,
                &RenderTargetSpec {
                    width: 2,
                    height: 2,
                    color_formats: &formats,
                    samples: crate::types::SampleCount::X1,
                    depth: None,
                },
            )
            .unwrap();

        let first = backend.render_target_texture(target, 0).unwrap();
        let second = backend.render_target_texture(target, 1).unwrap();
        assert_ne!(first, second);
        assert_ne!(
            backend.texture_bindless_index(first, 0),
            backend.texture_bindless_index(second, 0)
        );
        assert!(backend.render_target_texture(target, 2).is_none());
        assert_eq!(backend.target_format_lists_created, vec![formats.to_vec()]);

        let ops = [ColorPassOps {
            index: 1,
            load: LoadOp::Clear(Color::RED),
            store: StoreOp::Store,
        }];
        backend.render_to_target(device, target, &ops, &[]).unwrap();
        assert!(
            backend.textures[&first].levels[0]
                .data
                .iter()
                .all(|&byte| byte == 0)
        );
        assert_eq!(
            &backend.textures[&second].levels[0].data[..4],
            &[255, 0, 0, 255]
        );

        let out_of_range = [ColorPassOps { index: 2, ..ops[0] }];
        assert!(
            backend
                .render_to_target(device, target, &out_of_range, &[])
                .is_err()
        );

        backend.destroy_render_target(target);
        assert!(!backend.textures.contains_key(&first));
    }

    #[cfg(feature = "graphics")]
    fn mock_pending_acquire(backend: &MockBackend, surface: SurfaceHandle) -> u32 {
        backend
            .surface_pending_acquire
            .get(&surface)
            .copied()
            .unwrap_or(0)
    }

    #[cfg(feature = "graphics")]
    fn mock_present(backend: &mut MockBackend, frame: FrameToken, submit_tv: u64) {
        let work = backend.take_present_gpu_work(frame, submit_tv).unwrap();
        let finish = work.run().unwrap();
        backend.finish_present(finish, submit_tv).unwrap();
    }

    #[test]
    fn test_mock_backend_creation() {
        let backend = MockBackend::new();
        assert_eq!(backend.enumerate_adapters().len(), 1);
        assert_eq!(backend.enumerate_adapters()[0].name, "Mock GPU");
    }

    #[test]
    fn test_device_creation() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        assert!(backend.is_device_valid(device));

        backend.destroy_device(device);
        assert!(!backend.is_device_valid(device));
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_render_target_creation() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let _target = backend
            .create_render_target_with_depth(device, &rgba_target(800, 600))
            .unwrap();

        assert_eq!(backend.targets_created.len(), 1);
        assert_eq!(
            backend.targets_created[0],
            (800, 600, TextureFormat::Rgba8Unorm)
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_render_without_readback() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(100, 100))
            .unwrap();

        let commands: Vec<RenderCommand> = vec![];
        backend
            .render_to_target(device, target, &clear0(Color::RED), &commands)
            .unwrap();

        assert_eq!(backend.recorded_commands.len(), 1);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_multiple_renders_same_target() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(10, 10))
            .unwrap();

        backend
            .render_to_target(device, target, &clear0(Color::RED), &[])
            .unwrap();
        backend
            .render_to_target(device, target, &clear0(Color::GREEN), &[])
            .unwrap();
        backend
            .render_to_target(device, target, &clear0(Color::BLUE), &[])
            .unwrap();

        assert_eq!(backend.recorded_commands.len(), 3);

        assert_eq!(backend.targets_created.len(), 1);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_indexed_drawing_commands() {
        use crate::types::IndexFormat;

        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(100, 100))
            .unwrap();

        let index_buffer = backend
            .create_buffer(
                device,
                12,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();

        let indices: [u16; 6] = [0, 1, 2, 2, 3, 0];
        backend
            .write_buffer(index_buffer, 0, bytemuck::cast_slice(&indices))
            .unwrap();

        let commands = vec![
            RenderCommand::SetIndexBuffer {
                buffer: index_buffer,
                offset: 0,
                format: IndexFormat::Uint16,
            },
            RenderCommand::DrawIndexed {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            },
        ];

        backend
            .render_to_target(device, target, &clear0(Color::BLACK), &commands)
            .unwrap();

        assert_eq!(backend.recorded_commands.len(), 1);
        assert_eq!(backend.recorded_commands[0].len(), 2);

        match &backend.recorded_commands[0][0] {
            RenderCommand::SetIndexBuffer {
                buffer,
                offset,
                format,
            } => {
                assert_eq!(*buffer, index_buffer);
                assert_eq!(*offset, 0);
                assert_eq!(*format, IndexFormat::Uint16);
            }
            _ => panic!("Expected SetIndexBuffer command"),
        }

        match &backend.recorded_commands[0][1] {
            RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                assert_eq!(*index_count, 6);
                assert_eq!(*instance_count, 1);
                assert_eq!(*first_index, 0);
                assert_eq!(*base_vertex, 0);
                assert_eq!(*first_instance, 0);
            }
            _ => panic!("Expected DrawIndexed command"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_indexed_drawing_with_offset() {
        use crate::types::IndexFormat;

        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(100, 100))
            .unwrap();
        let index_buffer = backend
            .create_buffer(
                device,
                24,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();

        let commands = vec![
            RenderCommand::SetIndexBuffer {
                buffer: index_buffer,
                offset: 12,
                format: IndexFormat::Uint32,
            },
            RenderCommand::DrawIndexed {
                index_count: 3,
                instance_count: 10,
                first_index: 0,
                base_vertex: 100,
                first_instance: 5,
            },
        ];

        backend
            .render_to_target(device, target, &clear0(Color::BLACK), &commands)
            .unwrap();

        match &backend.recorded_commands[0][0] {
            RenderCommand::SetIndexBuffer { offset, format, .. } => {
                assert_eq!(*offset, 12);
                assert_eq!(*format, IndexFormat::Uint32);
            }
            _ => panic!("Expected SetIndexBuffer command"),
        }

        match &backend.recorded_commands[0][1] {
            RenderCommand::DrawIndexed {
                base_vertex,
                first_instance,
                instance_count,
                ..
            } => {
                assert_eq!(*base_vertex, 100);
                assert_eq!(*first_instance, 5);
                assert_eq!(*instance_count, 10);
            }
            _ => panic!("Expected DrawIndexed command"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_surface_format_default() {
        impl raw_window_handle::HasDisplayHandle for MockWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::DisplayHandle::borrow_raw(
                        raw_window_handle::RawDisplayHandle::Web(
                            raw_window_handle::WebDisplayHandle::new(),
                        ),
                    )
                })
            }
        }
        impl raw_window_handle::HasWindowHandle for MockWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::WindowHandle::borrow_raw(
                        raw_window_handle::RawWindowHandle::Web(
                            raw_window_handle::WebWindowHandle::new(0),
                        ),
                    )
                })
            }
        }
        struct MockWindow;
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let surface = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();

        assert_eq!(
            backend.surface_format(surface),
            TextureFormat::Bgra8UnormSrgb
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_surface_format_configurable() {
        impl raw_window_handle::HasDisplayHandle for MockWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::DisplayHandle::borrow_raw(
                        raw_window_handle::RawDisplayHandle::Web(
                            raw_window_handle::WebDisplayHandle::new(),
                        ),
                    )
                })
            }
        }
        impl raw_window_handle::HasWindowHandle for MockWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::WindowHandle::borrow_raw(
                        raw_window_handle::RawWindowHandle::Web(
                            raw_window_handle::WebWindowHandle::new(0),
                        ),
                    )
                })
            }
        }
        struct MockWindow;
        let mut backend = MockBackend::new();

        backend.default_surface_format = TextureFormat::Rgba8Unorm;

        let device = backend.create_device(0).unwrap();

        let surface = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();

        assert_eq!(backend.surface_format(surface), TextureFormat::Rgba8Unorm);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn begin_frame_propagates_each_surface_error_once() {
        impl raw_window_handle::HasDisplayHandle for MockWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::DisplayHandle::borrow_raw(
                        raw_window_handle::RawDisplayHandle::Web(
                            raw_window_handle::WebDisplayHandle::new(),
                        ),
                    )
                })
            }
        }
        impl raw_window_handle::HasWindowHandle for MockWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::WindowHandle::borrow_raw(
                        raw_window_handle::RawWindowHandle::Web(
                            raw_window_handle::WebWindowHandle::new(0),
                        ),
                    )
                })
            }
        }
        struct MockWindow;
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let ctx = backend.create_context(device).unwrap();
        let surface = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();

        for expected in [
            crate::error::SurfaceError::Outdated,
            crate::error::SurfaceError::Lost,
            crate::error::SurfaceError::Timeout,
            crate::error::SurfaceError::Occluded,
        ] {
            backend.next_acquire_error = Some(expected);
            let error = backend.begin_frame(surface, ctx).unwrap_err();
            assert_eq!(
                error.downcast_ref::<crate::error::SurfaceError>(),
                Some(&expected)
            );
        }
        assert!(backend.begin_frame(surface, ctx).is_ok());
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_surface_format_multiple_formats() {
        impl raw_window_handle::HasDisplayHandle for MockWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::DisplayHandle::borrow_raw(
                        raw_window_handle::RawDisplayHandle::Web(
                            raw_window_handle::WebDisplayHandle::new(),
                        ),
                    )
                })
            }
        }
        impl raw_window_handle::HasWindowHandle for MockWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::WindowHandle::borrow_raw(
                        raw_window_handle::RawWindowHandle::Web(
                            raw_window_handle::WebWindowHandle::new(0),
                        ),
                    )
                })
            }
        }
        struct MockWindow;
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let surface1 = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();
        assert_eq!(
            backend.surface_format(surface1),
            TextureFormat::Bgra8UnormSrgb
        );

        backend.default_surface_format = TextureFormat::Rgba8UnormSrgb;
        let surface2 = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();

        assert_eq!(
            backend.surface_format(surface1),
            TextureFormat::Bgra8UnormSrgb
        );
        assert_eq!(
            backend.surface_format(surface2),
            TextureFormat::Rgba8UnormSrgb
        );
    }

    #[test]
    fn test_buffer_bindless_index() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let buffer1 = backend
            .create_buffer(
                device,
                64,
                BufferKind::Broadcast,
                None,
                BufferFlags::empty(),
            )
            .unwrap();
        let buffer2 = backend
            .create_buffer(
                device,
                128,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();
        let buffer3 = backend
            .create_buffer(
                device,
                256,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();

        assert_eq!(backend.buffer_bindless_index(buffer1), Some(1));
        assert_eq!(backend.buffer_bindless_index(buffer2), Some(2));
        assert_eq!(backend.buffer_bindless_index(buffer3), Some(3));
    }

    #[test]
    fn test_texture_bindless_index() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let _buffer = backend
            .create_buffer(
                device,
                64,
                BufferKind::Broadcast,
                None,
                BufferFlags::empty(),
            )
            .unwrap();

        let texture1 = backend
            .create_texture(
                device,
                crate::backend::TextureExtent::single_level(256, 256),
                TextureFormat::Rgba8Unorm,
                TextureKind::Interpolated,
                TextureFlags::empty(),
            )
            .unwrap();
        let texture2 = backend
            .create_texture(
                device,
                crate::backend::TextureExtent::single_level(512, 512),
                TextureFormat::Rgba8Unorm,
                TextureKind::Interpolated,
                TextureFlags::empty(),
            )
            .unwrap();

        assert_eq!(backend.texture_bindless_index(texture1, 0), Some(2));
        assert_eq!(backend.texture_bindless_index(texture2, 0), Some(3));
    }

    #[test]
    fn test_texture_bindless_index_rejects_missing_mip() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let texture = backend
            .create_texture(
                device,
                crate::backend::TextureExtent::single_level(4, 4),
                TextureFormat::Rgba8Unorm,
                TextureKind::Direct,
                TextureFlags::empty(),
            )
            .unwrap();

        assert!(backend.texture_bindless_index(texture, 0).is_some());
        assert_eq!(backend.texture_bindless_index(texture, 1), None);
    }

    fn mip_texture(
        backend: &mut MockBackend,
        device: DeviceHandle,
        kind: TextureKind,
        mip_levels: u32,
    ) -> TextureHandle {
        backend
            .create_texture(
                device,
                crate::backend::TextureExtent {
                    width: 8,
                    height: 4,
                    mip_levels,
                },
                TextureFormat::Rgba8Unorm,
                kind,
                TextureFlags::empty(),
            )
            .unwrap()
    }

    /// Each mip level of a storage texture owns its own slot; the sampled slot is separate.
    #[test]
    fn test_texture_bindless_slots_per_mip() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let storage = mip_texture(&mut backend, device, TextureKind::Direct, 3);
        let slots: Vec<_> = (0..4)
            .map(|mip| backend.texture_bindless_index(storage, mip))
            .collect();
        assert_eq!(slots, [Some(1), Some(2), Some(3), None]);
        assert_eq!(backend.texture_bindless_sampled_index(storage), None);

        let dual = mip_texture(&mut backend, device, TextureKind::DirectInterpolated, 2);
        assert_eq!(backend.texture_bindless_index(dual, 0), Some(4));
        assert_eq!(backend.texture_bindless_index(dual, 1), Some(5));
        assert_eq!(backend.texture_bindless_sampled_index(dual), Some(6));

        let sampled = mip_texture(&mut backend, device, TextureKind::Interpolated, 3);
        assert_eq!(backend.texture_bindless_index(sampled, 0), Some(7));
        assert_eq!(backend.texture_bindless_index(sampled, 1), None);
        assert_eq!(backend.texture_bindless_sampled_index(sampled), Some(7));
    }

    #[test]
    fn test_create_texture_rejects_invalid_mip_count() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        for mip_levels in [0, 5] {
            let result = backend.create_texture(
                device,
                crate::backend::TextureExtent {
                    width: 8,
                    height: 4,
                    mip_levels,
                },
                TextureFormat::Rgba8Unorm,
                TextureKind::Direct,
                TextureFlags::empty(),
            );
            assert!(result.is_err(), "mip_levels {mip_levels} must be rejected");
        }
    }

    /// A region write addresses one mip level, bounded by that level's extent.
    #[test]
    fn test_write_texture_region_targets_mip_level() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let texture = mip_texture(&mut backend, device, TextureKind::Direct, 3);
        let region = |mip_level, width, height| crate::backend::TextureRegion {
            mip_level,
            x: 0,
            y: 0,
            width,
            height,
        };

        backend
            .write_texture_region(texture, region(1, 4, 2), &[7u8; 4 * 2 * 4])
            .unwrap();
        let levels = &backend.textures[&texture].levels;
        assert!(levels[0].data.iter().all(|&byte| byte == 0));
        assert!(levels[1].data.iter().all(|&byte| byte == 7));
        assert!(levels[2].data.iter().all(|&byte| byte == 0));

        assert!(
            backend
                .write_texture_region(texture, region(1, 5, 2), &[0u8; 40])
                .is_err()
        );
        assert!(
            backend
                .write_texture_region(texture, region(3, 1, 1), &[0u8; 4])
                .is_err()
        );
    }

    #[test]
    fn test_texture_readback_reads_requested_mip_level() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let texture = mip_texture(&mut backend, device, TextureKind::Direct, 2);
        backend
            .write_texture_region(
                texture,
                crate::backend::TextureRegion {
                    mip_level: 1,
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 2,
                },
                &[9u8; 4 * 2 * 4],
            )
            .unwrap();

        let mut layout = backend
            .query_texture_copy_footprint(device, 4, 2, TextureFormat::Rgba8Unorm)
            .unwrap();
        layout.mip_level = 1;
        let staging = backend
            .alloc_texture_readback_staging(device, layout)
            .unwrap();
        backend
            .execute_copy_texture_to_readback(texture, staging, layout)
            .unwrap();
        let mut out = vec![0u8; usize::try_from(layout.logical_bytes).unwrap()];
        backend
            .read_texture_readback_staging(staging, layout, &mut out)
            .unwrap();
        assert!(out.iter().all(|&byte| byte == 9));
    }

    #[test]
    fn test_sampler_bindless_index() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let sampler1 = backend
            .create_sampler(device, &SamplerDesc::default())
            .unwrap();
        let sampler2 = backend
            .create_sampler(device, &SamplerDesc::default())
            .unwrap();

        assert_eq!(backend.sampler_bindless_index(sampler1), Some(1));
        assert_eq!(backend.sampler_bindless_index(sampler2), Some(2));
    }

    #[test]
    fn test_bindless_indices_shared_namespace() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let buffer1 = backend
            .create_buffer(
                device,
                64,
                BufferKind::Broadcast,
                None,
                BufferFlags::empty(),
            )
            .unwrap();
        let texture1 = backend
            .create_texture(
                device,
                crate::backend::TextureExtent::single_level(256, 256),
                TextureFormat::Rgba8Unorm,
                TextureKind::Interpolated,
                TextureFlags::empty(),
            )
            .unwrap();
        let sampler1 = backend
            .create_sampler(device, &SamplerDesc::default())
            .unwrap();
        let buffer2 = backend
            .create_buffer(
                device,
                128,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();

        assert_eq!(backend.buffer_bindless_index(buffer1), Some(1));
        assert_eq!(backend.texture_bindless_index(texture1, 0), Some(2));
        assert_eq!(backend.sampler_bindless_index(sampler1), Some(3));
        assert_eq!(backend.buffer_bindless_index(buffer2), Some(4));
    }

    #[test]
    fn test_bindless_index_invalid_handle() {
        let backend = MockBackend::new();

        assert_eq!(backend.buffer_bindless_index(999), None);
        assert_eq!(backend.texture_bindless_index(999, 0), None);
        assert_eq!(backend.sampler_bindless_index(999), None);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_bind_resources_command_recording() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(100, 100))
            .unwrap();

        let buffer1 = backend
            .create_buffer(
                device,
                64,
                BufferKind::Broadcast,
                None,
                BufferFlags::empty(),
            )
            .unwrap();
        let buffer2 = backend
            .create_buffer(
                device,
                128,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();

        let commands = vec![RenderCommand::BindResources {
            buffers: vec![buffer1, buffer2],
        }];

        backend
            .render_to_target(device, target, &clear0(Color::BLACK), &commands)
            .unwrap();

        assert_eq!(backend.recorded_commands.len(), 1);
        assert_eq!(backend.recorded_commands[0].len(), 1);

        match &backend.recorded_commands[0][0] {
            RenderCommand::BindResources { buffers } => {
                assert_eq!(buffers.len(), 2);
                assert_eq!(buffers[0], buffer1);
                assert_eq!(buffers[1], buffer2);
            }
            _ => panic!("Expected BindResources command"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn test_bind_resources_raw_command_recording() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(100, 100))
            .unwrap();

        let commands = vec![RenderCommand::BindResourcesRaw {
            indices: vec![0, 1, 2, 3],
            user: vec![],
            frame_table_base: 0,
        }];

        backend
            .render_to_target(device, target, &clear0(Color::BLACK), &commands)
            .unwrap();

        assert_eq!(backend.recorded_commands.len(), 1);
        assert_eq!(backend.recorded_commands[0].len(), 1);

        match &backend.recorded_commands[0][0] {
            RenderCommand::BindResourcesRaw { indices, .. } => {
                assert_eq!(*indices, vec![0, 1, 2, 3]);
            }
            _ => panic!("Expected BindResourcesRaw command"),
        }
    }

    #[test]
    fn test_compute_bind_resources_recording() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();

        let buffer1 = backend
            .create_buffer(
                device,
                64,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();
        let buffer2 = backend
            .create_buffer(
                device,
                128,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();

        let idx1 = backend.buffer_bindless_index(buffer1).unwrap();
        let idx2 = backend.buffer_bindless_index(buffer2).unwrap();
        let commands = vec![
            GpuCommand::BindResourcesRaw {
                indices: vec![idx1, idx2],
                user: Vec::new(),
                frame_table_base: 0,
            },
            GpuCommand::Dispatch {
                label: None,
                workgroups_x: 8,
                workgroups_y: 8,
                workgroups_z: 1,
            },
        ];

        let ctx = backend.create_context(device).unwrap();
        let tv = backend.submit_standalone(ctx, &commands, None).unwrap();
        backend.wait_until(ctx, tv).unwrap();

        assert_eq!(backend.recorded_compute_commands.len(), 1);
        assert_eq!(backend.recorded_compute_commands[0].len(), 2);

        match &backend.recorded_compute_commands[0][0] {
            GpuCommand::BindResourcesRaw { indices, .. } => {
                assert_eq!(indices.as_slice(), &[idx1, idx2]);
            }
            _ => panic!("Expected BindResourcesRaw command"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn submit_graph_does_not_cpu_wait() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(8, 8))
            .unwrap();

        let commands = vec![
            GraphCommand::Compute(GpuCommand::SetPipeline(0)),
            GraphCommand::Compute(GpuCommand::Dispatch {
                label: None,
                workgroups_x: 1,
                workgroups_y: 1,
                workgroups_z: 1,
            }),
            GraphCommand::Render {
                target,
                colors: clear0(Color::RED).to_vec(),
                commands: vec![],
            },
            GraphCommand::Compute(GpuCommand::SetPipeline(0)),
            GraphCommand::Compute(GpuCommand::Dispatch {
                label: None,
                workgroups_x: 1,
                workgroups_y: 1,
                workgroups_z: 1,
            }),
        ];

        assert_eq!(backend.wait_until_count, 0);
        let ctx = backend.create_context(device).unwrap();
        backend.submit_graph(ctx, &commands, None).unwrap();
        assert_eq!(
            backend.wait_until_count, 0,
            "submit_graph should not call wait_until (no CPU waits)"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn acquire_release_pairs_on_mock() {
        struct MockWindow;
        impl raw_window_handle::HasWindowHandle for MockWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::WindowHandle::borrow_raw(
                        raw_window_handle::RawWindowHandle::Web(
                            raw_window_handle::WebWindowHandle::new(0),
                        ),
                    )
                })
            }
        }
        impl raw_window_handle::HasDisplayHandle for MockWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::DisplayHandle::borrow_raw(
                        raw_window_handle::RawDisplayHandle::Web(
                            raw_window_handle::WebDisplayHandle::new(),
                        ),
                    )
                })
            }
        }

        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let ctx = backend.create_context(device).unwrap();
        let surface = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();

        let (frame, _tex) = backend.begin_frame(surface, ctx).unwrap();
        assert_eq!(mock_pending_acquire(&backend, surface), 1);

        mock_present(&mut backend, frame, 0);
        assert_eq!(mock_pending_acquire(&backend, surface), 0);

        let signals = backend.poll_signals(ctx, backend.gpu_progress(ctx));
        assert!(signals.iter().any(|s| {
            matches!(
                s,
                crate::signal::QueuedSignal::Client(
                    crate::signal::Signal::SwapchainAcquired { .. }
                )
            )
        }));
        assert!(signals.iter().any(|s| {
            matches!(
                s,
                crate::signal::QueuedSignal::Client(
                    crate::signal::Signal::SwapchainReturned { .. }
                )
            )
        }));
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn surface_frame_signals_stay_on_presenting_context() {
        struct MockWindow;
        impl raw_window_handle::HasWindowHandle for MockWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::WindowHandle::borrow_raw(
                        raw_window_handle::RawWindowHandle::Web(
                            raw_window_handle::WebWindowHandle::new(0),
                        ),
                    )
                })
            }
        }
        impl raw_window_handle::HasDisplayHandle for MockWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::DisplayHandle::borrow_raw(
                        raw_window_handle::RawDisplayHandle::Web(
                            raw_window_handle::WebDisplayHandle::new(),
                        ),
                    )
                })
            }
        }

        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let ctx_a = backend.create_context(device).unwrap();
        let ctx_b = backend.create_context(device).unwrap();
        let surface = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();

        let (frame, _tex) = backend.begin_frame(surface, ctx_a).unwrap();
        assert_eq!(
            backend.poll_signals(ctx_b, backend.gpu_progress(ctx_b)),
            [] as [crate::signal::QueuedSignal; 0]
        );

        let tv = backend.submit_frame(&frame).unwrap();
        assert_eq!(backend.gpu_progress(ctx_a), tv);
        assert_eq!(backend.gpu_progress(ctx_b), 0);

        mock_present(&mut backend, frame, tv);
        let a_signals = backend.poll_signals(ctx_a, backend.gpu_progress(ctx_a));
        assert!(a_signals.iter().any(|s| {
            matches!(
                s,
                crate::signal::QueuedSignal::Client(
                    crate::signal::Signal::SwapchainReturned { .. }
                )
            )
        }));
        assert_eq!(
            backend.poll_signals(ctx_b, backend.gpu_progress(ctx_b)),
            [] as [crate::signal::QueuedSignal; 0]
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn counter_zero_after_resize() {
        struct MockWindow;
        impl raw_window_handle::HasWindowHandle for MockWindow {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::WindowHandle::borrow_raw(
                        raw_window_handle::RawWindowHandle::Web(
                            raw_window_handle::WebWindowHandle::new(0),
                        ),
                    )
                })
            }
        }
        impl raw_window_handle::HasDisplayHandle for MockWindow {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Ok(unsafe {
                    raw_window_handle::DisplayHandle::borrow_raw(
                        raw_window_handle::RawDisplayHandle::Web(
                            raw_window_handle::WebDisplayHandle::new(),
                        ),
                    )
                })
            }
        }

        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let ctx = backend.create_context(device).unwrap();
        let surface = backend
            .create_surface(
                device,
                &MockWindow,
                &MockWindow,
                &crate::types::SurfaceConfig::default(),
            )
            .unwrap();

        let (_frame, _tex) = backend.begin_frame(surface, ctx).unwrap();
        assert_eq!(mock_pending_acquire(&backend, surface), 1);

        backend.surface_resize(surface, 1024, 768).unwrap();
        assert_eq!(mock_pending_acquire(&backend, surface), 0);

        let signals = backend.poll_signals(ctx, backend.gpu_progress(ctx));
        assert!(!signals.iter().any(|s| {
            matches!(
                s,
                crate::signal::QueuedSignal::Client(
                    crate::signal::Signal::SwapchainReturned { .. }
                )
            )
        }));
    }

    #[test]
    fn destroy_context_floors_device_retired_when_signaled_lags_submitted() {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let ctx = backend.create_context(device).unwrap();
        {
            let mut state = backend.context_state_mut(ctx).expect("context exists");
            state.completed = 7;
            state.last_submitted_seq = 10;
        }
        backend
            .devices
            .get(&device)
            .unwrap()
            .timeline_next
            .store(10, std::sync::atomic::Ordering::Relaxed);

        crate::backend::destroy_context_mut(&mut backend, ctx);

        assert_eq!(
            backend.device_retired(device),
            10,
            "retired floor must include last_submitted_seq after destroy removes the context"
        );
    }
}

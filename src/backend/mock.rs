//! Mock backend for testing.
//!
//! This backend validates command sequences without requiring GPU hardware,
//! enabling unit tests to run in CI environments.

use super::{
    AccelBuildCommand, AccelerationStructureHandle, AdapterInfo, BarrierResource, BufferHandle,
    ComputePipelineHandle, ContextDestroyHandle, ContextHandle, DeviceHandle, GpuAccelCreate,
    GpuBackendMut, GpuCommand, GraphCommand, RenderCommand, SamplerHandle, ShaderHandle,
    SubmitSync, TextureHandle,
};
#[cfg(feature = "graphics")]
use super::{FrameToken, PipelineHandle, RenderTargetHandle, SurfaceHandle, SwapchainImageHandle};
use crate::barrier::{Access, BarrierViolation, BarrierViolationKind, Stage, Usage, UsageTracker};
use crate::checked::CheckedSpan;
#[cfg(feature = "graphics")]
use crate::checked::unorm8;
use crate::sync::{MutexExt, SharedState};
#[cfg(feature = "graphics")]
use crate::types::DepthStencilState;
use crate::types::{
    BackendType, BufferFlags, BufferKind, DepthFormat, DeviceType, SamplerDesc, TextureFlags,
    TextureFormat, TextureKind,
};
use anyhow::{Context as _, Result};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{
    Arc, Barrier as ThreadBarrier, Mutex, MutexGuard, RwLockReadGuard, RwLockWriteGuard,
};

/// Mock GPU backend for testing.
///
/// Tracks resource creation/destruction and command recording
/// without actually performing GPU operations.
///
/// All mutable state lives in [`MockShared`] so a per-context
/// [`MockSubmitSession`] can submit without the global backend mutex
/// (mirroring the Vulkan/DX12 sessions). `MockBackend` itself only holds
/// test-configuration knobs read on the `GpuBackendMut` path.
pub struct MockBackend {
    shared: Arc<MockShared>,
    /// Barrier state-machine validation on submit (default `true`).
    ///
    /// Synced into the shared state when a submit session is cloned and on
    /// every `GpuBackendMut` submit, so toggling it before context creation
    /// (or before a direct backend submit) takes effect. Toggling it after
    /// a session was cloned, without an intervening backend submit, does
    /// not affect that session.
    pub barrier_validation: bool,
    /// Default format for new surfaces (simulates GPU/display preference)
    #[cfg(feature = "graphics")]
    pub default_surface_format: TextureFormat,
    /// Error returned by the next `begin_frame` call, then cleared.
    #[cfg(feature = "graphics")]
    pub next_acquire_error: Option<crate::error::SurfaceError>,
    /// When true, fresh/replay planners fuse upload partitions with the following compute
    /// partition (Metal submit path tests).
    pub fuse_upload_with_compute_partitions: bool,
    /// Reported as [`crate::runtime::RuntimeCapabilities::subgroup_width`].
    pub subgroup_width: Option<u32>,
}

/// Resource tables shared between [`MockBackend`] and submit sessions.
///
/// Guarded by a [`SharedState`]: submits take it briefly (snapshot for barrier
/// validation, then per-copy execution), never across a whole submit.
struct MockTables {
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
    /// Runtime-global submission sequence (shared value space across contexts on one queue).
    device_retired_floor: HashMap<DeviceHandle, Arc<std::sync::atomic::AtomicU64>>,
    #[cfg(feature = "graphics")]
    surface_pending_acquire: HashMap<SurfaceHandle, u32>,
    contexts: HashMap<ContextHandle, Arc<Mutex<MockContextState>>>,
    next_context_id: ContextHandle,
}

/// Recorded command log + counters, for test verification.
///
/// Behind its own `Mutex`, separate from the tables, so recording a submit
/// never needs the tables lock. Read back through the `MockBackend`
/// accessors (`recorded_commands()`, `compute_dispatch_count()`, ...),
/// which clone out of the lock.
#[derive(Default)]
struct MockLog {
    /// Render commands recorded during render operations
    recorded_commands: Vec<Vec<RenderCommand>>,
    /// Compute commands recorded during dispatch operations
    recorded_compute_commands: Vec<Vec<GpuCommand>>,
    /// Targets that were created (for verification)
    targets_created: Vec<(u32, u32, TextureFormat)>,
    /// Targets with depth buffer that were created (for verification)
    targets_with_depth_created: Vec<(u32, u32, TextureFormat, Option<DepthFormat>)>,
    /// Color format list of every render target created, in creation order.
    target_format_lists_created: Vec<Vec<TextureFormat>>,
    /// Count of surface presents performed
    surface_present_count: usize,
    /// Count of textures created
    textures_created: usize,
    /// Count of samplers created
    samplers_created: usize,
    /// Count of compute/graph submits performed
    compute_dispatch_count: usize,
    /// Cross-context epoch waits recorded per standalone/graph submit (mock tests).
    recorded_waits: Vec<Vec<crate::timeline::Epoch>>,
    /// Host-observed epochs recorded per submit (mock tests / deferred host writes).
    recorded_host_observed_waits: Vec<Vec<crate::timeline::Epoch>>,
    /// Deferred host writes recorded per submit (mock tests).
    recorded_deferred_host_writes: Vec<Vec<crate::backend::DeferredHostWrite>>,
    /// Whether each `submit_graph` call received `sync = Some(...)`.
    ///
    /// When `Some`, the backend knows to suppress its legacy blanket-acquire barrier and
    /// rely on the scoped prologue that was folded into the command list.
    recorded_graph_syncs: Vec<bool>,
    /// Count of `wait_until` calls (for verifying no CPU waits in unified paths)
    wait_until_count: usize,
    /// Count of withdraw staging staging buffer allocations
    readback_alloc_count: usize,
    /// Withdraw staging buffers freed via [`GpuBackendMut::free_readback_buffer`].
    readback_free_count: usize,
}

/// State shared between [`MockBackend`] and every [`MockSubmitSession`].
struct MockShared {
    tables: SharedState<MockTables>,
    log: Mutex<MockLog>,
    /// Barrier state machine. Locked only to clone-validate-commit a
    /// submit stream, never across recording/execution.
    barrier: Mutex<MockBarrierState>,
    /// Mirror of [`MockBackend::barrier_validation`] for sessions.
    barrier_validation: AtomicBool,
    /// Test hook: when set, every top-level submit waits on this rendezvous
    /// after barrier validation and before recording/execution, holding no
    /// locks. Two concurrent submits must both reach it; under the old
    /// `LockedSubmitSession` design (global backend mutex held across the
    /// whole submit) the second submit could never arrive and the first
    /// would wait forever.
    submit_rendezvous: Mutex<Option<Arc<ThreadBarrier>>>,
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
        state.completed = state.completed.max(self.tv);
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
            shared: Arc::new(MockShared {
                tables: SharedState::new(MockTables {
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
                    device_retired_floor: HashMap::new(),
                    #[cfg(feature = "graphics")]
                    surface_pending_acquire: HashMap::new(),
                    contexts: HashMap::new(),
                    next_context_id: 1,
                }),
                log: Mutex::new(MockLog::default()),
                barrier: Mutex::new(MockBarrierState::default()),
                barrier_validation: AtomicBool::new(true),
                submit_rendezvous: Mutex::new(None),
            }),
            barrier_validation: true,
            #[cfg(feature = "graphics")]
            default_surface_format: TextureFormat::Bgra8UnormSrgb,
            #[cfg(feature = "graphics")]
            next_acquire_error: None,
            fuse_upload_with_compute_partitions: false,
            subgroup_width: None,
        }
    }

    fn tables(&self) -> RwLockReadGuard<'_, MockTables> {
        self.shared.tables.read()
    }

    fn tables_mut(&self) -> RwLockWriteGuard<'_, MockTables> {
        self.shared.tables.write()
    }

    fn log_mut(&self) -> MutexGuard<'_, MockLog> {
        self.shared.log.lock_unpoisoned()
    }

    /// Retire a surface's current frame image: remove its texture and forget
    /// its barrier state, mirroring present. Resize, present-mode change,
    /// surface destruction, and a fresh acquire all retire the previous
    /// image; without this the mock leaked the texture and kept stale
    /// synced usage for a handle a real backend would reuse.
    #[cfg(feature = "graphics")]
    fn retire_surface_texture(&self, surface: SurfaceHandle) {
        let texture = {
            let mut tables = self.tables_mut();
            let texture = tables
                .surfaces
                .get_mut(&surface)
                .and_then(|surf| surf.current_texture_handle.take());
            if let Some(texture) = texture {
                tables.textures.remove(&texture);
            }
            texture
        };
        if let Some(texture) = texture {
            self.shared
                .forget_resource(BarrierResource::Texture(texture));
        }
    }

    /// Push [`Self::barrier_validation`] into the shared state sessions read.
    fn sync_barrier_validation(&self) {
        self.shared
            .barrier_validation
            .store(self.barrier_validation, Ordering::Relaxed);
    }

    /// Install (or clear) the submit rendezvous test hook. See
    /// `MockShared::submit_rendezvous`.
    #[cfg_attr(not(test), expect(dead_code, reason = "test hook"))]
    pub(crate) fn set_submit_rendezvous(&self, rendezvous: Option<Arc<ThreadBarrier>>) {
        *self.shared.submit_rendezvous.lock_unpoisoned() = rendezvous;
    }

    /// Render commands recorded during render operations (clone).
    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn recorded_commands(&self) -> Vec<Vec<RenderCommand>> {
        self.log_mut().recorded_commands.clone()
    }

    /// Compute commands recorded during dispatch operations (clone).
    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn recorded_compute_commands(&self) -> Vec<Vec<GpuCommand>> {
        self.log_mut().recorded_compute_commands.clone()
    }

    /// Targets that were created (clone).
    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn targets_created(&self) -> Vec<(u32, u32, TextureFormat)> {
        self.log_mut().targets_created.clone()
    }

    /// Targets with depth buffer that were created (clone).
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn targets_with_depth_created(
        &self,
    ) -> Vec<(u32, u32, TextureFormat, Option<DepthFormat>)> {
        self.log_mut().targets_with_depth_created.clone()
    }

    /// Color format list of every render target created (clone).
    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn target_format_lists_created(&self) -> Vec<Vec<TextureFormat>> {
        self.log_mut().target_format_lists_created.clone()
    }

    /// Count of surface presents performed.
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn surface_present_count(&self) -> usize {
        self.log_mut().surface_present_count
    }

    /// Count of textures created.
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn textures_created(&self) -> usize {
        self.log_mut().textures_created
    }

    /// Count of samplers created.
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn samplers_created(&self) -> usize {
        self.log_mut().samplers_created
    }

    /// Count of compute/graph submits performed.
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn compute_dispatch_count(&self) -> usize {
        self.log_mut().compute_dispatch_count
    }

    /// Cross-context epoch waits recorded per submit (clone).
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_waits(&self) -> Vec<Vec<crate::timeline::Epoch>> {
        self.log_mut().recorded_waits.clone()
    }

    /// Host-observed epochs recorded per submit (clone).
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_host_observed_waits(&self) -> Vec<Vec<crate::timeline::Epoch>> {
        self.log_mut().recorded_host_observed_waits.clone()
    }

    /// Deferred host writes recorded per submit (clone).
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_deferred_host_writes(&self) -> Vec<Vec<crate::backend::DeferredHostWrite>> {
        self.log_mut().recorded_deferred_host_writes.clone()
    }

    /// Whether each `submit_graph` call received `sync = Some(...)` (clone).
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_graph_syncs(&self) -> Vec<bool> {
        self.log_mut().recorded_graph_syncs.clone()
    }

    /// Count of `wait_until` calls.
    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn wait_until_count(&self) -> usize {
        self.log_mut().wait_until_count
    }

    /// Count of withdraw staging buffer allocations.
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn readback_alloc_count(&self) -> usize {
        self.log_mut().readback_alloc_count
    }

    /// Withdraw staging buffers freed via `free_readback_buffer`.
    #[expect(dead_code, reason = "test verification accessor")]
    pub fn readback_free_count(&self) -> usize {
        self.log_mut().readback_free_count
    }

    /// Live buffer count (destroy/deferral tests).
    #[cfg(test)]
    pub(crate) fn buffer_count(&self) -> usize {
        self.tables().buffers.len()
    }

    /// Live texture count (destroy/deferral tests).
    #[cfg(test)]
    pub(crate) fn texture_count(&self) -> usize {
        self.tables().textures.len()
    }

    #[cfg(test)]
    fn context_arc(&self, ctx: ContextHandle) -> Result<Arc<Mutex<MockContextState>>> {
        self.shared.context_arc(ctx)
    }

    /// Max completed over live contexts on `device`, floored by `retired_floor`.
    #[cfg(test)]
    fn device_retired(&self, device: DeviceHandle) -> u64 {
        let tables = self.tables();
        let floor = tables
            .device_retired_floor
            .get(&device)
            .map_or(0, |f| f.load(Ordering::Relaxed));
        let contexts: Vec<_> = tables.contexts.values().map(Arc::clone).collect();
        drop(tables);
        let max_ctx = contexts
            .iter()
            .filter(|c| c.lock_unpoisoned().device == device)
            .map(|c| c.lock_unpoisoned().completed)
            .max()
            .unwrap_or(0);
        floor.max(max_ctx)
    }

    /// Pixel data of one mip level (test verification).
    #[cfg(test)]
    fn texture_level_data(&self, texture: TextureHandle, mip_level: u32) -> Vec<u8> {
        let tables = self.tables();
        tables
            .textures
            .get(&texture)
            .and_then(|tex| tex.levels.get(mip_level as usize))
            .map_or_default(|level| level.data.clone())
    }

    /// Whether a texture handle is live (test verification).
    #[cfg(test)]
    fn has_texture(&self, texture: TextureHandle) -> bool {
        self.tables().textures.contains_key(&texture)
    }

    #[cfg(test)]
    fn execute_copy_texture_to_readback(
        &self,
        src: TextureHandle,
        dst: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<()> {
        self.shared
            .execute_copy_texture_to_readback(src, dst, layout)
    }
}

/// Barrier tracker key: resource plus optional mip level.
///
/// `None` is the whole resource (declared uses, explicit barriers, whole
/// copies); `Some(mip)` is a single mip (region copies/writes, storage-image
/// bindless slots). Whole-resource and per-mip state cross-check each other
/// in [`MockBarrierState`], so a whole-texture write still blocks a
/// single-mip read and vice versa.
type BarrierKey = (BarrierResource, Option<u32>);

/// Barrier state machine: a [`UsageTracker`] plus the set of mip levels
/// seen per texture (needed to expand whole-resource checks to mips).
#[derive(Clone, Default)]
struct MockBarrierState {
    tracker: UsageTracker<BarrierKey>,
    known_mips: HashMap<BarrierResource, BTreeSet<u32>>,
}

impl MockBarrierState {
    fn mip_keys(&self, resource: BarrierResource) -> Vec<BarrierKey> {
        self.known_mips
            .get(&resource)
            .map_or_default(|mips| mips.iter().map(|&mip| (resource, Some(mip))).collect())
    }

    fn register_mip(&mut self, key: BarrierKey) {
        if let (resource, Some(mip)) = key {
            self.known_mips.entry(resource).or_default().insert(mip);
        }
    }

    /// Record a use, checking whole-resource state against per-mip uses and
    /// per-mip state against whole-resource uses. On violation every key is
    /// still applied (the caller discards the clone when enforcing, or
    /// records an implicit use when not), and the first violation wins.
    fn check_use(
        &mut self,
        key: BarrierKey,
        usage: Usage,
    ) -> Result<(), BarrierViolation<BarrierKey>> {
        let (resource, mip) = key;
        let mut first_err = None;
        if mip.is_some() {
            let whole = (resource, None);
            if self.tracker.needed_barrier(&whole, usage).is_some() {
                let pending = self.tracker.pending_usage(&whole);
                let kind = match pending {
                    Some(pending) if pending.writes() => BarrierViolationKind::PendingWrite,
                    Some(_) => BarrierViolationKind::PendingReadBlocksWrite,
                    None => BarrierViolationKind::SyncedMismatch,
                };
                first_err = Some(BarrierViolation {
                    resource: key,
                    kind,
                    expected: pending.or_else(|| self.tracker.synced_usage(&whole)),
                    actual: usage,
                });
            }
            self.register_mip(key);
        } else {
            for mip_key in self.mip_keys(resource) {
                if let Err(err) = self.tracker.check_use(mip_key, usage) {
                    first_err.get_or_insert(err);
                }
            }
        }
        if let Err(err) = self.tracker.check_use(key, usage) {
            first_err.get_or_insert(err);
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Record an explicit barrier. Barriers name the whole resource, so
    /// they also advance every known mip.
    fn check_barrier(
        &mut self,
        resource: BarrierResource,
        before: Usage,
        after: Usage,
    ) -> Result<(), BarrierViolation<BarrierKey>> {
        let mut first_err = None;
        for mip_key in self.mip_keys(resource) {
            if let Err(err) = self.tracker.check_barrier(mip_key, before, after) {
                first_err.get_or_insert(err);
            }
        }
        if let Err(err) = self.tracker.check_barrier((resource, None), before, after) {
            first_err.get_or_insert(err);
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Implicit-sync use (copies, clears, batched writes, render
    /// attachments): prior state is treated as synced, this use becomes
    /// both synced and pending, so the next use is judged normally.
    fn record_implicit(&mut self, key: BarrierKey, usage: Usage) {
        let (resource, mip) = key;
        if mip.is_some() {
            self.register_mip(key);
        } else {
            for mip_key in self.mip_keys(resource) {
                self.tracker.record_implicit_use(mip_key, usage);
            }
        }
        self.tracker.record_implicit_use(key, usage);
    }

    /// Forget all state for a resource (host write, destroy).
    fn forget(&mut self, resource: BarrierResource) {
        for mip_key in self.mip_keys(resource) {
            self.tracker.forget(&mip_key);
        }
        self.tracker.forget(&(resource, None));
        self.known_mips.remove(&resource);
    }

    fn submit_boundary(&mut self) {
        self.tracker.submit_boundary();
    }

    /// Apply one submit stream. When `enforce` is false, violations are
    /// absorbed as implicit uses so the tracker stays roughly current and
    /// re-enabling validation does not start from stale state.
    fn apply(&mut self, events: &[BarrierEvent], enforce: bool) -> Result<()> {
        for event in events {
            let outcome = match *event {
                BarrierEvent::FeedbackLoop(resource) => {
                    if enforce {
                        anyhow::bail!(
                            "render pass declares a sampled/storage use of its own attachment {resource:?} (feedback loop)"
                        );
                    }
                    continue;
                }
                BarrierEvent::Use(key, usage) => self.check_use(key, usage),
                BarrierEvent::ImplicitUse(key, usage) => {
                    self.record_implicit(key, usage);
                    Ok(())
                }
                BarrierEvent::Barrier {
                    resource,
                    before,
                    after,
                } => self.check_barrier(resource, before, after),
            };
            if let Err(violation) = outcome {
                if enforce {
                    return Err(anyhow::anyhow!("{violation}"));
                }
                if let BarrierEvent::Use(key, usage) = *event {
                    self.record_implicit(key, usage);
                }
                // Barrier violations already advanced the tracker to `after`.
            }
        }
        Ok(())
    }
}

/// One barrier-relevant step of a submit stream, in stream order.
#[derive(Debug, Clone, Copy)]
enum BarrierEvent {
    /// A use that must be hazard-free against prior state.
    Use(BarrierKey, Usage),
    /// A use with implicit synchronization before it (copy/clear/write).
    ImplicitUse(BarrierKey, Usage),
    /// An explicit `ResourceBarrier` (whole resource).
    Barrier {
        resource: BarrierResource,
        before: Usage,
        after: Usage,
    },
    /// A render segment declared a sampled/storage use of its own
    /// color/depth attachment (feedback loop).
    FeedbackLoop(BarrierResource),
}

/// What a bindless index refers to, for reverse-mapping bound indices to
/// resources during barrier inference. Samplers/accels are omitted (no
/// barrier state); unknown indices are ignored by the builder.
#[derive(Debug, Clone, Copy)]
enum BindlessRef {
    Buffer(BufferHandle),
    TextureStorage(TextureHandle, u32),
    TextureSampled(TextureHandle),
}

/// Tables snapshot taken under a brief read lock before validation, so the
/// stream walk itself holds no locks.
struct BarrierSnapshot {
    bindless: HashMap<u32, BindlessRef>,
    #[cfg(feature = "graphics")]
    /// Color attachment textures and whether the target has a depth buffer.
    render_targets: HashMap<RenderTargetHandle, (Vec<TextureHandle>, bool)>,
}

/// Shader stage a bound resource is inferred to be used from.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "graphics"),
    expect(dead_code, reason = "fragment/mesh stages need render commands")
)]
enum UseStage {
    Compute,
    Fragment,
    Mesh,
    RayTracing,
}

impl UseStage {
    const fn stage(self) -> Stage {
        match self {
            Self::Compute => Stage::COMPUTE,
            Self::Fragment => Stage::FRAGMENT,
            Self::Mesh => Stage::MESH,
            Self::RayTracing => Stage::RAY_TRACING,
        }
    }

    /// Conservative storage write (bindless buffers/storage images: the
    /// mock cannot tell read from write, so assume write).
    fn storage_write(self) -> Usage {
        match self {
            Self::Compute => Usage::COMPUTE_STORAGE_WRITE,
            Self::Fragment => Usage::FRAGMENT_STORAGE_WRITE,
            Self::Mesh | Self::RayTracing => Usage {
                access: Access::READ | Access::WRITE | Access::STORAGE,
                stage: self.stage(),
            },
        }
    }

    fn sampled_read(self) -> Usage {
        match self {
            Self::Compute => Usage::COMPUTE_SAMPLED_READ,
            Self::Fragment => Usage::FRAGMENT_SAMPLED_READ,
            Self::Mesh | Self::RayTracing => Usage {
                access: Access::READ | Access::SAMPLED,
                stage: self.stage(),
            },
        }
    }

    fn uniform_read(self) -> Usage {
        Usage {
            access: Access::READ | Access::UNIFORM,
            stage: self.stage(),
        }
    }
}

/// A resource bound for the next dispatch/draw, before stage is known.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "graphics"),
    expect(
        dead_code,
        reason = "uniform bindings are only typed in render commands"
    )
)]
enum BoundRef {
    Buffer(BufferHandle),
    BufferUniform(BufferHandle),
    TextureStorage(TextureHandle, u32),
    TextureSampled(TextureHandle),
}

impl BoundRef {
    const fn from_bindless(bindless: BindlessRef) -> Self {
        match bindless {
            BindlessRef::Buffer(buffer) => Self::Buffer(buffer),
            BindlessRef::TextureStorage(texture, mip) => Self::TextureStorage(texture, mip),
            BindlessRef::TextureSampled(texture) => Self::TextureSampled(texture),
        }
    }

    const fn key(self) -> BarrierKey {
        match self {
            Self::Buffer(buffer) | Self::BufferUniform(buffer) => {
                (BarrierResource::Buffer(buffer), None)
            }
            Self::TextureStorage(texture, mip) => (BarrierResource::Texture(texture), Some(mip)),
            Self::TextureSampled(texture) => (BarrierResource::Texture(texture), None),
        }
    }

    fn usage(self, stage: UseStage) -> Usage {
        match self {
            Self::Buffer(_) | Self::TextureStorage(..) => stage.storage_write(),
            Self::BufferUniform(_) => stage.uniform_read(),
            Self::TextureSampled(_) => stage.sampled_read(),
        }
    }
}

/// Merge uses of the same key into their union (one dispatch may bind a
/// texture as both storage and sampled; that is one use, not a hazard
/// against itself).
fn merge_uses(uses: Vec<(BarrierKey, Usage)>) -> Vec<(BarrierKey, Usage)> {
    let mut merged: Vec<(BarrierKey, Usage)> = Vec::with_capacity(uses.len());
    for (key, usage) in uses {
        if let Some((_, held)) = merged.iter_mut().find(|(held, _)| *held == key) {
            *held = held.union(usage);
        } else {
            merged.push((key, usage));
        }
    }
    merged
}

/// Walks a command stream and derives the barrier events it implies.
///
/// Inference rules:
/// - `DeclaredUses` is authoritative for the next dispatch/trace: its uses
///   are checked as-is and bindless inference for that dispatch is skipped.
///   A marker immediately before a render segment is authoritative for the
///   whole segment's draws the same way (the queue derives its barriers
///   before the pass begins, so the declared uses are checked before the
///   segment's attachment writes).
/// - Copies/clears/batched writes are implicit-sync uses (`COPY_READ` /
///   `COPY_WRITE` pending afterwards), mirroring the queue's tracker.
/// - `DispatchIndirect` reads its argument buffer (`INDIRECT_READ`).
/// - Render color attachments are implicit `COLOR_ATTACHMENT_WRITE`s and
///   the depth attachment is an implicit use with the segment's recorded
///   usage; a marker declaring a sampled/storage use of the segment's own
///   color/depth attachment is a feedback loop. Vertex/index buffers are
///   read at draw; bound resources are inferred
///   at draw like at dispatch, unless the segment declared its uses.
/// - Bindless indices reverse-map through the snapshot: textures keep
///   their sampled/storage (and mip) identity, buffers are conservatively
///   storage writes, unknown indices are ignored.
#[cfg_attr(
    not(feature = "graphics"),
    expect(dead_code, reason = "vertex/index state needs render commands")
)]
struct BarrierStreamBuilder {
    snapshot: BarrierSnapshot,
    events: Vec<BarrierEvent>,
    bindings: Vec<BoundRef>,
    declared_for_next_dispatch: bool,
    /// The current render segment declared its uses (marker right before
    /// it): draw/mesh bound-resource inference is skipped for the segment.
    declared_for_draws: bool,
    /// Uses from the most recent `DeclaredUses` marker, for the feedback
    /// loop check when the next command is a render segment. Cleared by
    /// any other command.
    last_declared: Vec<(BarrierResource, Usage)>,
    vertex_buffers: Vec<Option<BufferHandle>>,
    index_buffer: Option<BufferHandle>,
}

impl BarrierStreamBuilder {
    const fn new(snapshot: BarrierSnapshot) -> Self {
        Self {
            snapshot,
            events: Vec::new(),
            bindings: Vec::new(),
            declared_for_next_dispatch: false,
            declared_for_draws: false,
            last_declared: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
        }
    }

    fn push_uses(&mut self, uses: Vec<(BarrierKey, Usage)>) {
        for (key, usage) in merge_uses(uses) {
            self.events.push(BarrierEvent::Use(key, usage));
        }
    }

    fn push_implicit(&mut self, key: BarrierKey, usage: Usage) {
        self.events.push(BarrierEvent::ImplicitUse(key, usage));
    }

    /// Inferred bound-resource uses at a dispatch/draw, unless the dispatch
    /// (or the enclosing render segment) declared its uses. Bindings are
    /// consumed either way.
    fn dispatch_uses(&mut self, stage: UseStage) {
        let bindings = std::mem::take(&mut self.bindings);
        if !std::mem::take(&mut self.declared_for_next_dispatch) && !self.declared_for_draws {
            self.push_uses(
                bindings
                    .into_iter()
                    .map(|bound| (bound.key(), bound.usage(stage)))
                    .collect(),
            );
        }
    }

    fn bind_indices(&mut self, indices: &[u32]) {
        self.bindings.extend(
            indices
                .iter()
                .filter_map(|index| self.snapshot.bindless.get(index))
                .map(|bindless| BoundRef::from_bindless(*bindless)),
        );
    }

    fn gpu_command(&mut self, command: &GpuCommand) {
        if !matches!(command, GpuCommand::DeclaredUses(_)) {
            self.last_declared.clear();
        }
        let buffer = |handle| (BarrierResource::Buffer(handle), None);
        match command {
            GpuCommand::SetPipeline(_)
            | GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::FrameTableStaging { .. } => {}
            GpuCommand::BindResourcesRaw { indices, .. } => self.bind_indices(indices),
            GpuCommand::DeclaredUses(uses) => {
                self.last_declared = uses
                    .iter()
                    .map(|declared| (declared.resource, declared.usage))
                    .collect();
                self.push_uses(
                    uses.iter()
                        .map(|declared| {
                            (
                                (declared.resource, None),
                                declared.usage.resolved(declared.resource.is_texture()),
                            )
                        })
                        .collect(),
                );
                self.declared_for_next_dispatch = true;
            }
            GpuCommand::ResourceBarrier(barriers) => {
                for barrier in barriers {
                    let is_texture = barrier.resource.is_texture();
                    self.events.push(BarrierEvent::Barrier {
                        resource: barrier.resource,
                        before: barrier.before.resolved(is_texture),
                        after: barrier.after.resolved(is_texture),
                    });
                }
            }
            GpuCommand::Dispatch { .. } | GpuCommand::DispatchBatch { .. } => {
                self.dispatch_uses(UseStage::Compute);
            }
            GpuCommand::DispatchIndirect { buffer: args, .. } => {
                self.push_uses(vec![(buffer(*args), Usage::INDIRECT_READ)]);
                self.dispatch_uses(UseStage::Compute);
            }
            GpuCommand::TraceRays { .. } => self.dispatch_uses(UseStage::RayTracing),
            GpuCommand::ClearBuffer { .. }
            | GpuCommand::WriteBuffer { .. }
            | GpuCommand::WriteTexture { .. }
            | GpuCommand::WriteTextureRegion { .. }
            | GpuCommand::CopyBuffer { .. }
            | GpuCommand::CopyTexture { .. }
            | GpuCommand::CopyTextureRegion { .. }
            | GpuCommand::CopyRenderTarget { .. }
            | GpuCommand::CopyBufferToTexture { .. }
            | GpuCommand::CopyTextureToReadback { .. }
            | GpuCommand::CopyToCpuReadableTwin { .. }
            | GpuCommand::BuildAccelerationStructure(_) => {
                self.gpu_transfer_command(command);
            }
        }
    }

    /// Transfer/copy/clear arms of [`Self::gpu_command`]: implicit-sync
    /// uses, split out only to keep each function within the line budget.
    /// Called exclusively with the variants delegated above; the remaining
    /// variants are listed so a new `GpuCommand` variant still fails to
    /// compile here until it is classified.
    fn gpu_transfer_command(&mut self, command: &GpuCommand) {
        let buffer = |handle| (BarrierResource::Buffer(handle), None);
        let texture = |handle| (BarrierResource::Texture(handle), None);
        match command {
            GpuCommand::ClearBuffer { buffer: target, .. }
            | GpuCommand::WriteBuffer { buffer: target, .. } => {
                self.push_implicit(buffer(*target), Usage::COPY_WRITE);
            }
            GpuCommand::WriteTexture {
                texture: target, ..
            } => {
                self.push_implicit(texture(*target), Usage::COPY_WRITE);
            }
            GpuCommand::WriteTextureRegion {
                texture: target,
                region,
                ..
            } => {
                self.push_implicit(
                    (BarrierResource::Texture(*target), Some(region.mip_level)),
                    Usage::COPY_WRITE,
                );
            }
            GpuCommand::CopyBuffer { src, dst, .. } => {
                self.push_implicit(buffer(*src), Usage::COPY_READ);
                self.push_implicit(buffer(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyTexture { src, dst } => {
                self.push_implicit(texture(*src), Usage::COPY_READ);
                self.push_implicit(texture(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyTextureRegion {
                src,
                src_region,
                dst,
                dst_region,
            } => {
                self.push_implicit(
                    (BarrierResource::Texture(*src), Some(src_region.mip_level)),
                    Usage::COPY_READ,
                );
                self.push_implicit(
                    (BarrierResource::Texture(*dst), Some(dst_region.mip_level)),
                    Usage::COPY_WRITE,
                );
            }
            GpuCommand::CopyRenderTarget { src, dst } => {
                #[cfg(feature = "graphics")]
                if let Some(attachment) = self
                    .snapshot
                    .render_targets
                    .get(src)
                    .and_then(|(textures, _)| textures.first())
                {
                    self.push_implicit(texture(*attachment), Usage::COPY_READ);
                }
                #[cfg(not(feature = "graphics"))]
                let _ = src;
                self.push_implicit(texture(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyBufferToTexture {
                src, dst, region, ..
            } => {
                self.push_implicit(buffer(*src), Usage::COPY_READ);
                self.push_implicit(
                    (BarrierResource::Texture(*dst), Some(region.mip_level)),
                    Usage::COPY_WRITE,
                );
            }
            GpuCommand::CopyTextureToReadback { src, dst, layout } => {
                self.push_implicit(
                    (BarrierResource::Texture(*src), Some(layout.mip_level)),
                    Usage::COPY_READ,
                );
                self.push_implicit(buffer(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyToCpuReadableTwin { src, .. } => {
                self.push_implicit(buffer(*src), Usage::COPY_READ);
            }
            GpuCommand::BuildAccelerationStructure(accel) => self.gpu_accel_command(accel),
            GpuCommand::SetPipeline(_)
            | GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::FrameTableStaging { .. }
            | GpuCommand::BindResourcesRaw { .. }
            | GpuCommand::DeclaredUses(_)
            | GpuCommand::ResourceBarrier(_)
            | GpuCommand::Dispatch { .. }
            | GpuCommand::DispatchBatch { .. }
            | GpuCommand::DispatchIndirect { .. }
            | GpuCommand::TraceRays { .. } => {}
        }
    }

    /// Acceleration-structure build arm of [`Self::gpu_transfer_command`].
    fn gpu_accel_command(&mut self, accel: &AccelBuildCommand) {
        if let AccelBuildCommand::BlasTriangles {
            vertex_buffer,
            index_buffer,
            ..
        } = accel
        {
            // Mirror the queue tracker's implicit AS-build read.
            let read = Usage {
                access: Access::Read,
                stage: Stage::ACCEL_BUILD,
            }
            .resolved(false);
            let buffer = |handle| (BarrierResource::Buffer(handle), None);
            self.push_implicit(buffer(*vertex_buffer), read);
            if let Some(index_buffer) = index_buffer {
                self.push_implicit(buffer(*index_buffer), read);
            }
        }
    }

    /// One render segment: attachments are implicit writes, then the
    /// segment's commands are walked with fresh binding state. A
    /// `DeclaredUses` marker immediately before the segment makes the
    /// declared uses authoritative for its draws.
    #[cfg(feature = "graphics")]
    fn render_segment(
        &mut self,
        target: RenderTargetHandle,
        attachments: &[TextureHandle],
        depth_attachment: Option<Usage>,
        commands: &[RenderCommand],
    ) {
        self.bindings.clear();
        self.declared_for_draws = std::mem::take(&mut self.declared_for_next_dispatch);
        self.vertex_buffers.clear();
        self.index_buffer = None;
        // Feedback loop: the marker right before this segment must not
        // declare a sampled/storage use of the segment's own attachments.
        for (resource, usage) in std::mem::take(&mut self.last_declared) {
            let own_attachment = match resource {
                BarrierResource::Texture(handle) => attachments.contains(&handle),
                BarrierResource::DepthAttachment(handle) => {
                    handle == target && depth_attachment.is_some()
                }
                BarrierResource::Buffer(_) => false,
            };
            if own_attachment && usage.access.intersects(Access::SAMPLED | Access::STORAGE) {
                self.events.push(BarrierEvent::FeedbackLoop(resource));
            }
        }
        for attachment in attachments {
            self.push_implicit(
                (BarrierResource::Texture(*attachment), None),
                Usage::COLOR_ATTACHMENT_WRITE,
            );
        }
        if let Some(usage) = depth_attachment {
            self.push_implicit((BarrierResource::DepthAttachment(target), None), usage);
        }
        for command in commands {
            self.render_command(command);
        }
        self.declared_for_draws = false;
        self.bindings.clear();
        self.vertex_buffers.clear();
        self.index_buffer = None;
    }

    #[cfg(feature = "graphics")]
    fn render_command(&mut self, command: &RenderCommand) {
        match command {
            RenderCommand::ClearDepth(_)
            | RenderCommand::SetPipeline(_)
            | RenderCommand::SetMeshPipeline(_) => {}
            RenderCommand::SetVertexBuffer { slot, buffer, .. } => {
                let slot = *slot as usize;
                if self.vertex_buffers.len() <= slot {
                    self.vertex_buffers.resize(slot + 1, None);
                }
                if let Some(entry) = self.vertex_buffers.get_mut(slot) {
                    *entry = Some(*buffer);
                }
            }
            RenderCommand::SetIndexBuffer { buffer, .. } => {
                self.index_buffer = Some(*buffer);
            }
            RenderCommand::BindResources { buffers } => {
                self.bindings
                    .extend(buffers.iter().map(|buffer| BoundRef::Buffer(*buffer)));
            }
            RenderCommand::BindResourcesRaw { indices, .. } => self.bind_indices(indices),
            RenderCommand::BindResourcesTyped { handles } => {
                use crate::types::ResourceCategory;
                for handle in handles {
                    let bound = match (
                        handle.category(),
                        self.snapshot.bindless.get(&handle.index()),
                    ) {
                        (ResourceCategory::Scattered, Some(BindlessRef::Buffer(buffer))) => {
                            Some(BoundRef::Buffer(*buffer))
                        }
                        (ResourceCategory::Broadcast, Some(BindlessRef::Buffer(buffer))) => {
                            Some(BoundRef::BufferUniform(*buffer))
                        }
                        (
                            ResourceCategory::StorageImage,
                            Some(BindlessRef::TextureStorage(texture, mip)),
                        ) => Some(BoundRef::TextureStorage(*texture, *mip)),
                        (ResourceCategory::Texture, Some(BindlessRef::TextureSampled(texture))) => {
                            Some(BoundRef::TextureSampled(*texture))
                        }
                        _ => None,
                    };
                    if let Some(bound) = bound {
                        self.bindings.push(bound);
                    }
                }
            }
            RenderCommand::Draw { .. } => self.draw_uses(false),
            RenderCommand::DrawIndexed { .. } => self.draw_uses(true),
            RenderCommand::DispatchMesh { .. } => self.dispatch_uses(UseStage::Mesh),
        }
    }

    /// Vertex (and optionally index) buffer reads plus inferred bound
    /// uses at a draw, merged so one buffer bound both ways is one use.
    #[cfg(feature = "graphics")]
    fn draw_uses(&mut self, indexed: bool) {
        let mut uses: Vec<(BarrierKey, Usage)> = self
            .vertex_buffers
            .iter()
            .flatten()
            .map(|buffer| {
                (
                    (BarrierResource::Buffer(*buffer), None),
                    Usage::VERTEX_FETCH,
                )
            })
            .collect();
        if indexed && let Some(index_buffer) = self.index_buffer {
            uses.push((
                (BarrierResource::Buffer(index_buffer), None),
                Usage::INDEX_FETCH,
            ));
        }
        let bindings = std::mem::take(&mut self.bindings);
        if !self.declared_for_draws {
            uses.extend(
                bindings
                    .into_iter()
                    .map(|bound| (bound.key(), bound.usage(UseStage::Fragment))),
            );
        }
        self.push_uses(uses);
    }
}

impl MockShared {
    fn context_arc(&self, ctx: ContextHandle) -> Result<Arc<Mutex<MockContextState>>> {
        self.tables
            .read()
            .contexts
            .get(&ctx)
            .map(Arc::clone)
            .context("invalid context handle")
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        Ok(self.context_arc(ctx)?.lock_unpoisoned().device)
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.context_arc(ctx)
            .map_or(0, |state| state.lock_unpoisoned().completed)
    }

    fn device_parts(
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

    fn check_device(&self, device: DeviceHandle) -> Result<()> {
        if self.tables.read().devices.contains_key(&device) {
            Ok(())
        } else {
            anyhow::bail!("Invalid device handle")
        }
    }

    fn scheduled_horizon(&self, device: DeviceHandle) -> u64 {
        self.tables.read().devices.get(&device).map_or(0, |dev| {
            dev.timeline_next.load(Ordering::Acquire).saturating_sub(1)
        })
    }

    /// Runtime-scoped idle: advance every context on `device` to the scheduled horizon.
    fn complete_device_seq_on_all_contexts(&self, device: DeviceHandle, seq: u64) {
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
    fn push_context_signal(&self, ctx: ContextHandle, signal: crate::signal::Signal) {
        if let Ok(state) = self.context_arc(ctx) {
            state.lock_unpoisoned().signal_queue.push(signal);
        }
    }

    fn pending_submit(&self, ctx: ContextHandle, tv: u64) -> Result<MockPendingSubmit> {
        Ok(MockPendingSubmit {
            tv,
            context_state: self.context_arc(ctx)?,
        })
    }

    /// Present-at-submit path: enqueue on the FIFO worker so ordering matches real backends.
    #[cfg(feature = "graphics")]
    fn enqueue_submit(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let (_, worker) = self.device_parts(device)?;
        worker.check_error()?;
        worker.enqueue(tv, Box::new(self.pending_submit(ctx, tv)?))
    }

    /// Compute/transfer path: run synchronously on the caller thread (no worker mutex wait).
    fn execute_submit_immediately(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let (_, worker) = self.device_parts(device)?;
        worker.execute_immediately(tv, Box::new(self.pending_submit(ctx, tv)?))
    }

    /// Block until the worker has executed a mock submit (uses condvar, not spin-wait).
    fn await_submit(&self, ctx: ContextHandle, tv: u64) -> Result<()> {
        let device = self.context_device(ctx)?;
        let (_, worker) = self.device_parts(device)?;
        worker.wait_submitted(tv)
    }

    fn finish_timeline_wait(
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

    fn forget_resource(&self, resource: BarrierResource) {
        self.barrier.lock_unpoisoned().forget(resource);
    }

    fn barrier_snapshot(&self) -> BarrierSnapshot {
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

    /// Validate a whole submit stream against a clone of the barrier
    /// state; commit the clone (with the submit boundary applied) only on
    /// success. Nothing is recorded before this returns `Ok`.
    fn validate_events(&self, events: &[BarrierEvent]) -> Result<()> {
        let enforce = self.barrier_validation.load(Ordering::Relaxed);
        let mut guard = self.barrier.lock_unpoisoned();
        let mut next = guard.clone();
        next.apply(events, enforce)?;
        next.submit_boundary();
        *guard = next;
        drop(guard);
        Ok(())
    }

    /// Test-hook rendezvous, reached with no locks held. See
    /// `MockShared::submit_rendezvous`.
    fn await_rendezvous(&self) {
        let hook = self.submit_rendezvous.lock_unpoisoned().clone();
        if let Some(hook) = hook {
            hook.wait();
        }
    }

    fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        {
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
        }
        // Host writes synchronize outside the barrier model.
        self.forget_resource(BarrierResource::Buffer(buffer));
        Ok(())
    }

    fn write_texture_region(
        &self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        {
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
        }
        self.forget_resource(BarrierResource::Texture(texture));
        Ok(())
    }

    fn record_submit_sync(&self, sync: Option<&SubmitSync>) -> Result<()> {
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

    fn execute_copy_buffer(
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

    fn execute_copy_texture_to_readback(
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
        // `level` and `dst_buf` borrow disjoint tables; stage through a
        // temporary so the row loop needs no split-borrow gymnastics.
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

    /// Execute a render segment (already barrier-validated by the caller).
    #[cfg(feature = "graphics")]
    fn render_to_target_execute(
        &self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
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
        self.log
            .lock_unpoisoned()
            .recorded_commands
            .push(commands.to_vec());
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

    /// Standalone render: validate its own stream, then execute.
    #[cfg(feature = "graphics")]
    fn render_to_target(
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
        // Standalone render carries no recorded depth usage and the bound
        // pipelines' depth-write state is not resolved here, so record the
        // conservative attachment write when the target has depth.
        let depth_attachment = has_depth.then_some(Usage::DEPTH_ATTACHMENT_WRITE);
        builder.render_segment(target, &attachments, depth_attachment, commands);
        self.validate_events(&builder.events)?;
        self.render_to_target_execute(device, target, colors, commands)
    }

    /// Execute one compute batch (already barrier-validated as part of its
    /// submit stream) and advance the context timeline.
    fn submit_standalone_execute(
        &self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self.context_device(ctx)?;
        self.check_device(device)?;
        self.record_submit_sync(sync)?;
        {
            let mut log = self.log.lock_unpoisoned();
            log.recorded_compute_commands.push(commands.to_vec());
            log.compute_dispatch_count += 1;
        }
        for command in commands {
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
                _ => {}
            }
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

    /// Top-level standalone submit: validate the stream once, rendezvous
    /// (test hook, lock-free), then record + execute.
    fn submit_standalone(
        &self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self.context_device(ctx)?;
        self.check_device(device)?;
        let mut builder = BarrierStreamBuilder::new(self.barrier_snapshot());
        for command in commands {
            builder.gpu_command(command);
        }
        self.validate_events(&builder.events)?;
        self.await_rendezvous();
        self.submit_standalone_execute(ctx, commands, sync)
    }

    /// Top-level graph submit: validate the whole stream once before any
    /// batch executes, rendezvous (test hook, lock-free), then execute
    /// batches. Shared by the `GpuBackendMut` path and submit sessions, so
    /// neither needs the global backend mutex.
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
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
        for command in commands {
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
                GraphCommand::Compute(gpu) => batch.push(gpu.clone()),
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
                                last_tv = self.submit_standalone_execute(ctx, &batch, sync)?;
                            }
                            batch.clear();
                        }
                        self.render_to_target_execute(device, *target, colors, render_commands)?;
                        last_tv = self.submit_standalone_execute(ctx, &[], sync)?;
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
            last_tv = self.submit_standalone_execute(ctx, &batch, sync)?;
        }
        Ok(last_tv)
    }
}

/// Per-context submit session cloned at context creation, like the
/// Vulkan/DX12 sessions: submits run on shared state without the global
/// backend mutex, so concurrent submits from different threads (or Queue
/// clones of different contexts) overlap.
struct MockSubmitSession {
    shared: Arc<MockShared>,
    ctx: ContextHandle,
}

impl crate::backend::ContextSubmitSession for MockSubmitSession {
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        debug_assert_eq!(
            ctx, self.ctx,
            "ContextSubmitSession invoked with wrong context handle"
        );
        self.shared.submit_graph(ctx, commands, sync)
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
        if self.shared.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let device = self.shared.context_device(ctx)?;
        let Ok((_, worker)) = self.shared.device_parts(device) else {
            return Ok(None);
        };
        let horizon = self.shared.scheduled_horizon(device);
        if value == 0 || value > horizon {
            return Ok(None);
        }
        Ok(Some(
            crate::backend::submission_worker::SubmissionEpochWait::new(worker, value, horizon),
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
        self.shared.finish_timeline_wait(ctx, value)
    }
}

#[cfg(feature = "graphics")]
impl crate::backend::GpuBackendPresentSplit for MockBackend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        _submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        let tex_handle = {
            let mut tables = self.tables_mut();
            let surface = tables
                .surfaces
                .get_mut(&frame.surface)
                .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
            let tex_handle = surface.current_texture_handle.take();
            drop(tables);
            tex_handle
        };
        if let Some(tex_handle) = tex_handle {
            self.tables_mut().textures.remove(&tex_handle);
            self.shared
                .forget_resource(BarrierResource::Texture(tex_handle));
        }
        Ok(Box::new(MockPresentGpuWork { frame }))
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        _submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self
            .tables()
            .surfaces
            .get(&finish.frame.surface)
            .map(|surface| surface.device_handle)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
        self.log_mut().surface_present_count += 1;
        let image_index = u32::try_from(finish.frame.image)?;
        self.shared.push_context_signal(
            finish.frame.context,
            crate::signal::Signal::SwapchainReturned { image_index },
        );
        if let Some(count) = self
            .tables_mut()
            .surface_pending_acquire
            .get_mut(&finish.frame.surface)
        {
            *count = count.saturating_sub(1);
        }
        let (timeline_next, _) = self.shared.device_parts(device)?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&timeline_next);
        {
            let state = self.shared.context_arc(finish.frame.context)?;
            let mut state = state.lock_unpoisoned();
            state.last_submitted_seq = state.last_submitted_seq.max(tv);
        }
        self.shared.enqueue_submit(finish.frame.context, tv)?;
        self.shared.await_submit(finish.frame.context, tv)?;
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
        ctx: ContextHandle,
        _backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        self.sync_barrier_validation();
        // Fail early on a bogus context, like the Vulkan/DX12 sessions.
        self.shared.context_arc(ctx)?;
        Ok(std::sync::Arc::new(MockSubmitSession {
            shared: Arc::clone(&self.shared),
            ctx,
        }))
    }
}

impl GpuBackendMut for MockBackend {
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Vulkan
    }

    fn validation(&self) -> crate::validation_env::Validation {
        crate::validation_env::Validation::from_env()
    }

    fn enumerate_adapters(&self) -> Vec<AdapterInfo> {
        self.tables_mut().adapters.clone()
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
        if adapter_id as usize >= self.tables_mut().adapters.len() {
            anyhow::bail!("Invalid adapter id: {adapter_id}");
        }

        let handle = self.tables_mut().next_device_handle;
        self.tables_mut().next_device_handle += 1;

        self.tables_mut().devices.insert(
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
        self.tables_mut()
            .device_retired_floor
            .insert(handle, Arc::new(std::sync::atomic::AtomicU64::new(0)));
        Ok(handle)
    }

    fn destroy_device(&mut self, device: DeviceHandle) {
        let (worker, forgotten) = {
            let mut tables = self.tables_mut();
            let worker = tables
                .devices
                .remove(&device)
                .map(|dev| Arc::clone(&dev.submission_worker));
            tables
                .contexts
                .retain(|_, c| c.lock_unpoisoned().device != device);
            tables.device_retired_floor.remove(&device);
            let mut forgotten: Vec<BarrierResource> = Vec::new();
            tables.buffers.retain(|handle, b| {
                let keep = b.device_handle != device;
                if !keep {
                    forgotten.push(BarrierResource::Buffer(*handle));
                }
                keep
            });
            tables.shaders.retain(|_, s| s.device_handle != device);
            #[cfg(feature = "graphics")]
            tables.pipelines.retain(|_, p| p.device_handle != device);
            tables
                .compute_pipelines
                .retain(|_, p| p.device_handle != device);
            #[cfg(feature = "graphics")]
            tables
                .render_targets
                .retain(|_, t| t.device_handle != device);
            tables.textures.retain(|handle, t| {
                let keep = t.device_handle != device;
                if !keep {
                    forgotten.push(BarrierResource::Texture(*handle));
                }
                keep
            });
            tables.samplers.retain(|_, s| s.device_handle != device);
            let removed = (worker, forgotten);
            drop(tables);
            removed
        };
        if let Some(worker) = worker {
            let _ = worker.flush();
        }
        for resource in forgotten {
            self.shared.forget_resource(resource);
        }
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        self.tables_mut().devices.contains_key(&device)
    }

    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()> {
        self.shared.check_device(device)?;
        let scheduled = self.shared.scheduled_horizon(device);
        if scheduled > 0 {
            let (_, worker) = self.shared.device_parts(device)?;
            worker.flush()?;
            worker.wait_submitted(scheduled)?;
            self.shared
                .complete_device_seq_on_all_contexts(device, scheduled);
        }
        Ok(())
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let mut tables = self.tables_mut();
        let id = tables.next_context_id;
        tables.next_context_id = tables.next_context_id.saturating_add(1);
        tables.contexts.insert(
            id,
            Arc::new(Mutex::new(MockContextState {
                device,
                completed: 0,
                last_submitted_seq: 0,
                signal_queue: crate::signal::SignalQueue::new(),
            })),
        );
        drop(tables);
        Ok(id)
    }

    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        let state = self.tables_mut().contexts.remove(&ctx)?;
        let (device, retired_horizon) = {
            let state = state.lock_unpoisoned();
            (state.device, state.completed.max(state.last_submitted_seq))
        };
        if let Some(floor) = self.tables().device_retired_floor.get(&device) {
            floor.fetch_max(retired_horizon, Ordering::Relaxed);
        }
        Some(Box::new(MockContextDestroyHandle) as Box<dyn crate::backend::ContextDestroyHandle>)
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
            state: self.shared.context_arc(ctx).ok()?,
        }))
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        self.shared.context_device(ctx)
    }

    fn create_buffer(
        &mut self,
        device: DeviceHandle,
        size: u64,
        _access: BufferKind,
        _element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_buffer_handle;
        self.tables_mut().next_buffer_handle += 1;

        let bindless_index = self.tables_mut().next_bindless_index;
        self.tables_mut().next_bindless_index += 1;

        self.tables_mut().buffers.insert(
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
        self.tables_mut().buffers.remove(&buffer);
        self.shared.forget_resource(BarrierResource::Buffer(buffer));
    }

    fn write_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.shared.write_buffer(buffer, offset, data)
    }

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.tables_mut()
            .buffers
            .get(&buffer)
            .map(|b| b.bindless_index)
    }

    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.tables_mut()
            .buffers
            .get(&buffer)
            .map(|b| b.bindless_index)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.tables_mut().next_buffer_handle;
        self.tables_mut().next_buffer_handle += 1;
        self.log_mut().readback_alloc_count += 1;
        self.tables_mut().buffers.insert(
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
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.tables_mut().next_buffer_handle;
        self.tables_mut().next_buffer_handle += 1;
        self.log_mut().readback_alloc_count += 1;
        self.tables_mut().buffers.insert(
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
        let tables = self.tables();
        let buf = tables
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
        drop(tables);
        Ok(())
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        let tables = self.tables();
        let buf = tables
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
        drop(tables);
        Ok(())
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        self.tables_mut().buffers.remove(&buffer);
        self.log_mut().readback_free_count += 1;
        self.shared.forget_resource(BarrierResource::Buffer(buffer));
    }

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        _search_paths: &[&str],
        _defines: &[(&str, &str)],
        _optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_shader_handle;
        self.tables_mut().next_shader_handle += 1;

        self.tables_mut().shaders.insert(
            handle,
            MockShader {
                device_handle: device,
                source: slang_source.to_string(),
            },
        );

        Ok(handle)
    }

    fn destroy_shader(&mut self, shader: ShaderHandle) {
        self.tables_mut().shaders.remove(&shader);
    }

    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &mut self,
        device: DeviceHandle,
        _vertex_shader: ShaderHandle,
        _fragment_shader: ShaderHandle,
        _raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_pipeline_handle;
        self.tables_mut().next_pipeline_handle += 1;

        self.tables_mut().pipelines.insert(
            handle,
            MockPipeline {
                device_handle: device,
            },
        );

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&mut self, pipeline: PipelineHandle) {
        self.tables_mut().pipelines.remove(&pipeline);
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
        if !self.tables_mut().devices.contains_key(&device) {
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

        let handle = self.tables_mut().next_render_target_handle;
        self.tables_mut().next_render_target_handle += 1;
        self.tables_mut().render_targets.insert(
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

        self.log_mut()
            .targets_created
            .push((width, height, first_format));
        self.log_mut()
            .targets_with_depth_created
            .push((width, height, first_format, spec.depth));
        self.log_mut()
            .target_format_lists_created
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
        self.tables_mut()
            .render_targets
            .get(&target)?
            .textures
            .get(index)
            .copied()
    }

    #[cfg(feature = "graphics")]
    fn destroy_render_target(&mut self, target: RenderTargetHandle) {
        let removed = {
            let mut tables = self.tables_mut();
            tables.render_targets.remove(&target).map(|render_target| {
                for texture in &render_target.textures {
                    tables.textures.remove(texture);
                }
                (render_target.textures, render_target.depth_format.is_some())
            })
        };
        if let Some((textures, has_depth)) = removed {
            for texture in textures {
                self.shared
                    .forget_resource(BarrierResource::Texture(texture));
            }
            if has_depth {
                self.shared
                    .forget_resource(BarrierResource::DepthAttachment(target));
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
        self.sync_barrier_validation();
        self.shared
            .render_to_target(device, target, colors, commands)
    }

    #[cfg(feature = "graphics")]
    fn create_surface(
        &mut self,
        device: DeviceHandle,
        _window: &dyn raw_window_handle::HasWindowHandle,
        _display: &dyn raw_window_handle::HasDisplayHandle,
        _config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_surface_handle;
        self.tables_mut().next_surface_handle += 1;

        self.tables_mut().surfaces.insert(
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
        self.tables_mut().surface_pending_acquire.insert(handle, 0);

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    fn destroy_surface(&mut self, surface: SurfaceHandle) {
        self.retire_surface_texture(surface);
        self.tables_mut().surfaces.remove(&surface);
        self.tables_mut().surface_pending_acquire.remove(&surface);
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
        // A fresh acquire retires any previous unpresented image.
        self.retire_surface_texture(surface);
        let (frame_slot, tex_handle, device_handle) = {
            let mut tables = self.tables_mut();
            let (frame_slot, width, height, format, device_handle) = {
                let surf = tables
                    .surfaces
                    .get_mut(&surface)
                    .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
                let frame_slot = u32::try_from(surf.next_image)?;
                surf.next_image =
                    ((frame_slot + 1) % MOCK_SWAPCHAIN_IMAGES) as SwapchainImageHandle;
                surf.pending_frame_compute.clear();
                (
                    frame_slot,
                    surf.width,
                    surf.height,
                    surf.format,
                    surf.device_handle,
                )
            };
            let tex_handle = tables.next_texture_handle;
            tables.next_texture_handle += 1;
            let bindless_index = tables.next_bindless_index;
            tables.next_bindless_index += 1;
            if let Some(surf) = tables.surfaces.get_mut(&surface) {
                surf.current_texture_handle = Some(tex_handle);
            }
            tables.textures.insert(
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
            *tables.surface_pending_acquire.entry(surface).or_insert(0) += 1;
            let frame = (frame_slot, tex_handle, device_handle);
            drop(tables);
            frame
        };
        let _ = device_handle;
        self.shared.push_context_signal(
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
        self.retire_surface_texture(surface);
        let mut tables = self.tables_mut();
        let surf = tables
            .surfaces
            .get_mut(&surface)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
        surf.width = width;
        surf.height = height;
        if let Some(count) = tables.surface_pending_acquire.get_mut(&surface) {
            *count = 0;
        }
        drop(tables);
        Ok(())
    }

    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(
        &mut self,
        surface: SurfaceHandle,
        _mode: crate::types::PresentMode,
    ) -> Result<()> {
        // The frontend invalidates the active frame on a present-mode
        // change; retire its image the same way resize does.
        self.retire_surface_texture(surface);
        Ok(())
    }

    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32) {
        self.tables_mut()
            .surfaces
            .get(&surface)
            .map_or((0, 0), |s| (s.width, s.height))
    }

    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        let format = self
            .tables()
            .surfaces
            .get(&surface)
            .map(|surf| surf.format)
            .context("Invalid surface handle")?;
        Ok(crate::types::SurfaceCapabilities {
            formats: vec![format],
            present_modes: vec![crate::types::PresentMode::Fifo],
            alpha_modes: vec![crate::types::SurfaceAlphaMode::Opaque],
        })
    }

    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat {
        self.tables_mut()
            .surfaces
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
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        extent.validate()?;

        let handle = self.tables_mut().next_texture_handle;
        self.tables_mut().next_texture_handle += 1;

        let mut next_slot = || {
            let slot = self.tables_mut().next_bindless_index;
            self.tables_mut().next_bindless_index += 1;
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

        self.tables_mut().textures.insert(
            handle,
            MockTexture::new(
                device,
                (extent, format),
                (storage_indices, sampled_bindless_index),
            ),
        );

        self.log_mut().textures_created += 1;
        Ok(handle)
    }

    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        self.shared.write_texture_region(texture, region, data)
    }

    fn destroy_texture(&mut self, texture: TextureHandle) {
        self.tables_mut().textures.remove(&texture);
        self.shared
            .forget_resource(BarrierResource::Texture(texture));
    }

    fn import_external_texture(
        &mut self,
        device: DeviceHandle,
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        if !self.tables_mut().devices.contains_key(&device) {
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
        let tables = self.tables();
        let tex = tables.textures.get(&texture)?;
        let storage = usize::try_from(mip_level)
            .ok()
            .and_then(|level| tex.storage_indices.get(level).copied());
        let index = storage.or(if mip_level == 0 {
            tex.sampled_bindless_index
        } else {
            None
        });
        drop(tables);
        index
    }

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32> {
        self.tables_mut()
            .textures
            .get(&texture)
            .and_then(|t| t.sampled_bindless_index)
    }

    fn create_sampler(
        &mut self,
        device: DeviceHandle,
        desc: &SamplerDesc,
    ) -> Result<SamplerHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_sampler_handle;
        self.tables_mut().next_sampler_handle += 1;

        let bindless_index = self.tables_mut().next_bindless_index;
        self.tables_mut().next_bindless_index += 1;

        self.tables_mut().samplers.insert(
            handle,
            MockSampler {
                device_handle: device,
                desc: desc.clone(),
                bindless_index,
            },
        );

        self.log_mut().samplers_created += 1;
        Ok(handle)
    }

    fn destroy_sampler(&mut self, sampler: SamplerHandle) {
        self.tables_mut().samplers.remove(&sampler);
    }

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32> {
        self.tables_mut()
            .samplers
            .get(&sampler)
            .map(|s| s.bindless_index)
    }

    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        _desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.tables_mut().next_accel_handle;
        self.tables_mut().next_accel_handle += 1;
        let bindless = self.tables_mut().next_bindless_index;
        self.tables_mut().next_bindless_index += 1;
        self.tables_mut().accels.insert(handle, bindless);
        Ok(handle)
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        self.tables_mut().accels.remove(&accel);
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        self.tables_mut().accels.get(&accel).copied()
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.shared.gpu_progress(ctx)
    }

    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        _progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        self.shared.context_arc(ctx).map_or_else(
            |_| Vec::new(),
            |state| crate::signal::drain_all_queued_signals(&state.lock_unpoisoned().signal_queue),
        )
    }

    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.sync_barrier_validation();
        self.shared.submit_standalone(ctx, commands, sync)
    }

    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.sync_barrier_validation();
        self.shared.submit_graph(ctx, commands, sync)
    }

    #[cfg(feature = "graphics")]
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        self.sync_barrier_validation();
        let (device, pending) = {
            let mut tables = self.tables_mut();
            let surf = tables
                .surfaces
                .get_mut(&frame.surface)
                .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
            let frame = (
                surf.device_handle,
                std::mem::take(&mut surf.pending_frame_compute),
            );
            drop(tables);
            frame
        };
        if !pending.is_empty() {
            let mut builder = BarrierStreamBuilder::new(self.shared.barrier_snapshot());
            for command in &pending {
                builder.gpu_command(command);
            }
            self.shared.validate_events(&builder.events)?;
            let mut log = self.log_mut();
            log.recorded_compute_commands.push(pending);
            log.compute_dispatch_count += 1;
        }
        let (timeline_next, _) = self.shared.device_parts(device)?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&timeline_next);
        {
            let state = self.shared.context_arc(frame.context)?;
            let mut state = state.lock_unpoisoned();
            state.last_submitted_seq = state.last_submitted_seq.max(tv);
        }
        self.shared.enqueue_submit(frame.context, tv)?;
        self.shared.await_submit(frame.context, tv)?;
        Ok(tv)
    }

    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        _compute_shader: ShaderHandle,
        _debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_compute_pipeline_handle;
        self.tables_mut().next_compute_pipeline_handle += 1;

        self.tables_mut().compute_pipelines.insert(
            handle,
            MockComputePipeline {
                device_handle: device,
            },
        );

        Ok(handle)
    }

    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle) {
        self.tables_mut().compute_pipelines.remove(&pipeline);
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
        assert_eq!(
            backend.target_format_lists_created(),
            vec![formats.to_vec()]
        );

        let ops = [ColorPassOps {
            index: 1,
            load: LoadOp::Clear(Color::RED),
            store: StoreOp::Store,
        }];
        backend.render_to_target(device, target, &ops, &[]).unwrap();
        assert!(
            backend
                .texture_level_data(first, 0)
                .iter()
                .all(|&byte| byte == 0)
        );
        assert_eq!(
            &backend.texture_level_data(second, 0)[..4],
            &[255, 0, 0, 255]
        );

        let out_of_range = [ColorPassOps { index: 2, ..ops[0] }];
        assert!(
            backend
                .render_to_target(device, target, &out_of_range, &[])
                .is_err()
        );

        backend.destroy_render_target(target);
        assert!(!backend.has_texture(first));
    }

    #[cfg(feature = "graphics")]
    fn mock_pending_acquire(backend: &MockBackend, surface: SurfaceHandle) -> u32 {
        backend
            .shared
            .tables
            .read()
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

        assert_eq!(backend.targets_created().len(), 1);
        assert_eq!(
            backend.targets_created()[0],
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

        assert_eq!(backend.recorded_commands().len(), 1);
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

        assert_eq!(backend.recorded_commands().len(), 3);

        assert_eq!(backend.targets_created().len(), 1);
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

        assert_eq!(backend.recorded_commands().len(), 1);
        assert_eq!(backend.recorded_commands()[0].len(), 2);

        match &backend.recorded_commands()[0][0] {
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

        match &backend.recorded_commands()[0][1] {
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

        match &backend.recorded_commands()[0][0] {
            RenderCommand::SetIndexBuffer { offset, format, .. } => {
                assert_eq!(*offset, 12);
                assert_eq!(*format, IndexFormat::Uint32);
            }
            _ => panic!("Expected SetIndexBuffer command"),
        }

        match &backend.recorded_commands()[0][1] {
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
        assert!(
            backend
                .texture_level_data(texture, 0)
                .iter()
                .all(|&byte| byte == 0)
        );
        assert!(
            backend
                .texture_level_data(texture, 1)
                .iter()
                .all(|&byte| byte == 7)
        );
        assert!(
            backend
                .texture_level_data(texture, 2)
                .iter()
                .all(|&byte| byte == 0)
        );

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

        assert_eq!(backend.recorded_commands().len(), 1);
        assert_eq!(backend.recorded_commands()[0].len(), 1);

        match &backend.recorded_commands()[0][0] {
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

        assert_eq!(backend.recorded_commands().len(), 1);
        assert_eq!(backend.recorded_commands()[0].len(), 1);

        match &backend.recorded_commands()[0][0] {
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

        assert_eq!(backend.recorded_compute_commands().len(), 1);
        assert_eq!(backend.recorded_compute_commands()[0].len(), 2);

        match &backend.recorded_compute_commands()[0][0] {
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
                attachments: vec![backend.render_target_texture(target, 0).unwrap()],
                depth_attachment: None,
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

        assert_eq!(backend.wait_until_count(), 0);
        let ctx = backend.create_context(device).unwrap();
        backend.submit_graph(ctx, &commands, None).unwrap();
        assert_eq!(
            backend.wait_until_count(),
            0,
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
            let state = backend.context_arc(ctx).expect("context exists");
            let mut state = state.lock_unpoisoned();
            state.completed = 7;
            state.last_submitted_seq = 10;
        }
        backend
            .shared
            .tables
            .read()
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

    // ---- Barrier state machine + parallel submit session ----

    fn barrier_setup() -> (MockBackend, DeviceHandle, ContextHandle, BufferHandle) {
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let ctx = backend.create_context(device).unwrap();
        let buffer = backend
            .create_buffer(
                device,
                64,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();
        (backend, device, ctx, buffer)
    }

    fn declared(buffer: BufferHandle, usage: Usage) -> GpuCommand {
        GpuCommand::DeclaredUses(vec![crate::backend::DeclaredUse {
            resource: BarrierResource::Buffer(buffer),
            usage,
        }])
    }

    fn barrier_cmd(buffer: BufferHandle, before: Usage, after: Usage) -> GpuCommand {
        GpuCommand::ResourceBarrier(vec![crate::backend::ResourceBarrier {
            resource: BarrierResource::Buffer(buffer),
            before,
            after,
        }])
    }

    fn dispatch() -> GpuCommand {
        GpuCommand::Dispatch {
            label: None,
            workgroups_x: 1,
            workgroups_y: 1,
            workgroups_z: 1,
        }
    }

    const WRITE: Usage = Usage::COMPUTE_STORAGE_WRITE;
    const READ: Usage = Usage::COMPUTE_STORAGE_READ;

    #[test]
    fn barrier_write_then_read_needs_barrier() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        let err = backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, WRITE),
                    dispatch(),
                    declared(buffer, READ),
                    dispatch(),
                ],
                None,
            )
            .expect_err("write -> read without barrier must fail");
        assert!(err.to_string().contains("barrier violation"), "{err}");
        // Nothing recorded, tracker not committed: the corrected stream
        // (same uses plus a barrier) succeeds on the same backend.
        assert_eq!(
            backend.recorded_compute_commands(),
            Vec::<Vec<GpuCommand>>::new()
        );
        backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, WRITE),
                    dispatch(),
                    barrier_cmd(buffer, WRITE, READ),
                    declared(buffer, READ),
                    dispatch(),
                ],
                None,
            )
            .expect("write -> barrier -> read");
    }

    #[test]
    fn barrier_write_then_write_needs_barrier() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, WRITE),
                    dispatch(),
                    declared(buffer, WRITE),
                    dispatch(),
                ],
                None,
            )
            .expect_err("write -> write without barrier must fail");
        backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, WRITE),
                    dispatch(),
                    barrier_cmd(buffer, WRITE, WRITE),
                    declared(buffer, WRITE),
                    dispatch(),
                ],
                None,
            )
            .expect("write -> barrier -> write");
    }

    #[test]
    fn barrier_read_then_write_needs_barrier() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, READ),
                    dispatch(),
                    declared(buffer, WRITE),
                    dispatch(),
                ],
                None,
            )
            .expect_err("read -> write without barrier must fail");
        backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, READ),
                    dispatch(),
                    barrier_cmd(buffer, READ, WRITE),
                    declared(buffer, WRITE),
                    dispatch(),
                ],
                None,
            )
            .expect("read -> barrier -> write");
    }

    #[test]
    fn barrier_read_then_read_is_ok() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, READ),
                    dispatch(),
                    declared(buffer, READ),
                    dispatch(),
                ],
                None,
            )
            .expect("read -> read in one submit");
        backend
            .submit_standalone(ctx, &[declared(buffer, READ), dispatch()], None)
            .expect("read -> read across submits");
    }

    #[test]
    fn barrier_before_mismatch_fails() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        let err = backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, WRITE),
                    dispatch(),
                    // `before` claims the prior use was a copy write; it was not.
                    barrier_cmd(buffer, Usage::COPY_WRITE, READ),
                    declared(buffer, READ),
                    dispatch(),
                ],
                None,
            )
            .expect_err("barrier before mismatch must fail");
        assert!(err.to_string().contains("BarrierBeforeMismatch"), "{err}");
    }

    #[test]
    fn barrier_copy_then_declared_read_needs_barrier() {
        let (mut backend, device, ctx, dst) = barrier_setup();
        let src = backend
            .create_buffer(
                device,
                64,
                BufferKind::Scattered,
                None,
                BufferFlags::empty(),
            )
            .unwrap();
        let copy = GpuCommand::CopyBuffer {
            src,
            src_offset: 0,
            dst,
            dst_offset: 0,
            size: 64,
        };
        backend
            .submit_standalone(ctx, &[copy.clone(), declared(dst, READ), dispatch()], None)
            .expect_err("copy write -> declared read without barrier must fail");
        backend
            .submit_standalone(
                ctx,
                &[
                    copy,
                    barrier_cmd(dst, Usage::COPY_WRITE, READ),
                    declared(dst, READ),
                    dispatch(),
                ],
                None,
            )
            .expect("copy -> barrier -> declared read");
    }

    #[test]
    fn barrier_cross_submit_synced_mismatch_fails() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        backend
            .submit_standalone(ctx, &[declared(buffer, WRITE), dispatch()], None)
            .expect("first submit writes");
        // The submit boundary syncs the write, but a differing next use
        // still needs a barrier.
        let err = backend
            .submit_standalone(ctx, &[declared(buffer, READ), dispatch()], None)
            .expect_err("synced write -> read without barrier must fail");
        assert!(err.to_string().contains("SyncedMismatch"), "{err}");
        backend
            .submit_standalone(
                ctx,
                &[
                    barrier_cmd(buffer, WRITE, READ),
                    declared(buffer, READ),
                    dispatch(),
                ],
                None,
            )
            .expect("barrier at the start of the next submit");
        backend
            .submit_standalone(ctx, &[declared(buffer, WRITE), dispatch()], None)
            .expect_err("synced read -> write without barrier must fail");
    }

    #[test]
    fn barrier_bindless_inference_is_conservative_for_buffers() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        let index = backend.buffer_bindless_index(buffer).unwrap();
        let bind = GpuCommand::BindResourcesRaw {
            indices: vec![index],
            user: Vec::new(),
            frame_table_base: 0,
        };
        // No DeclaredUses: the bound buffer is inferred as a storage
        // write, so a second dispatch binding it needs a barrier.
        backend
            .submit_standalone(ctx, &[bind.clone(), dispatch(), bind, dispatch()], None)
            .expect_err("inferred write -> inferred write must fail");
    }

    #[test]
    fn barrier_host_write_forgets_state() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        backend
            .submit_standalone(ctx, &[declared(buffer, WRITE), dispatch()], None)
            .unwrap();
        backend.write_buffer(buffer, 0, &[1, 2, 3, 4]).unwrap();
        backend
            .submit_standalone(ctx, &[declared(buffer, READ), dispatch()], None)
            .expect("host write forgets the synced write");
    }

    /// Destroy forgets barrier state, so a handle reused by a new resource
    /// starts clean: its first read needs no barrier against the old
    /// incarnation's synced write, and validation still catches the missing
    /// barrier for the new incarnation's own read->write transition. (Mock
    /// handles are monotonic, so reuse is simulated by resubmitting against
    /// the destroyed handle, which declared-use validation accepts.)
    #[test]
    fn barrier_destroy_forgets_state_for_reused_buffer_handle() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        backend
            .submit_standalone(ctx, &[declared(buffer, WRITE), dispatch()], None)
            .unwrap();
        backend.destroy_buffer(buffer);
        backend
            .submit_standalone(ctx, &[declared(buffer, READ), dispatch()], None)
            .expect("reused handle starts clean: read after old write");
        let err = backend
            .submit_standalone(ctx, &[declared(buffer, WRITE), dispatch()], None)
            .expect_err("new incarnation read->write without barrier must fail");
        assert!(err.to_string().contains("SyncedMismatch"), "{err}");
        backend
            .submit_standalone(
                ctx,
                &[
                    barrier_cmd(buffer, READ, WRITE),
                    declared(buffer, WRITE),
                    dispatch(),
                ],
                None,
            )
            .expect("barrier for the new incarnation's transition");
    }

    #[test]
    fn barrier_destroy_forgets_state_for_reused_texture_handle() {
        let (mut backend, device, ctx, _buffer) = barrier_setup();
        let texture = backend
            .create_texture(
                device,
                crate::backend::TextureExtent::single_level(4, 4),
                crate::types::TextureFormat::Rgba8Unorm,
                TextureKind::Direct,
                TextureFlags::empty(),
            )
            .unwrap();
        let declared_tex = |usage: Usage| {
            GpuCommand::DeclaredUses(vec![crate::backend::DeclaredUse {
                resource: BarrierResource::Texture(texture),
                usage,
            }])
        };
        backend
            .submit_standalone(ctx, &[declared_tex(WRITE), dispatch()], None)
            .unwrap();
        backend.destroy_texture(texture);
        backend
            .submit_standalone(ctx, &[declared_tex(READ), dispatch()], None)
            .expect("reused handle starts clean: read after old write");
        backend
            .submit_standalone(ctx, &[declared_tex(WRITE), dispatch()], None)
            .expect_err("new incarnation read->write without barrier must fail");
    }

    #[cfg(feature = "graphics")]
    fn declared_texture(texture: TextureHandle, usage: Usage) -> GpuCommand {
        GpuCommand::DeclaredUses(vec![crate::backend::DeclaredUse {
            resource: BarrierResource::Texture(texture),
            usage,
        }])
    }

    #[cfg(feature = "graphics")]
    fn barrier_texture_cmd(texture: TextureHandle, before: Usage, after: Usage) -> GpuCommand {
        GpuCommand::ResourceBarrier(vec![crate::backend::ResourceBarrier {
            resource: BarrierResource::Texture(texture),
            before,
            after,
        }])
    }

    #[cfg(feature = "graphics")]
    fn render_segment_cmd(
        target: RenderTargetHandle,
        attachment: TextureHandle,
        commands: Vec<RenderCommand>,
    ) -> GraphCommand {
        render_segment_depth_cmd(target, attachment, None, commands)
    }

    #[cfg(feature = "graphics")]
    fn render_segment_depth_cmd(
        target: RenderTargetHandle,
        attachment: TextureHandle,
        depth_attachment: Option<Usage>,
        commands: Vec<RenderCommand>,
    ) -> GraphCommand {
        GraphCommand::Render {
            target,
            colors: clear0(Color::RED).to_vec(),
            attachments: vec![attachment],
            depth_attachment,
            commands,
        }
    }

    #[cfg(feature = "graphics")]
    fn draw_cmd() -> RenderCommand {
        RenderCommand::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }
    }

    /// Render attachment write -> compute sampled read: the derived stream
    /// (attachment write, barrier, declared read) is accepted; without the
    /// barrier/declaration the hazard is rejected.
    #[cfg(feature = "graphics")]
    #[test]
    fn barrier_render_attachment_then_compute_sampled_read() {
        let (mut backend, device, ctx, _buffer) = barrier_setup();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(8, 8))
            .unwrap();
        let attachment = backend.render_target_texture(target, 0).unwrap();
        let segment = || render_segment_cmd(target, attachment, vec![draw_cmd()]);

        // No barrier before the declared sampled read: rejected, and the
        // tracker is not committed, so the corrected stream succeeds.
        backend
            .submit_graph(
                ctx,
                &[
                    segment(),
                    GraphCommand::Compute(declared_texture(
                        attachment,
                        Usage::COMPUTE_SAMPLED_READ,
                    )),
                    GraphCommand::Compute(dispatch()),
                ],
                None,
            )
            .expect_err("attachment write -> sampled read without barrier must fail");
        backend
            .submit_graph(
                ctx,
                &[
                    segment(),
                    GraphCommand::Compute(barrier_texture_cmd(
                        attachment,
                        Usage::COLOR_ATTACHMENT_WRITE,
                        Usage::COMPUTE_SAMPLED_READ,
                    )),
                    GraphCommand::Compute(declared_texture(
                        attachment,
                        Usage::COMPUTE_SAMPLED_READ,
                    )),
                    GraphCommand::Compute(dispatch()),
                ],
                None,
            )
            .expect("attachment write -> barrier -> declared sampled read");

        // Missing declaration: binding the attachment sampled in a dispatch
        // with neither declaration nor barrier is inferred and rejected.
        let sampled = backend.texture_bindless_sampled_index(attachment).unwrap();
        backend
            .submit_graph(
                ctx,
                &[
                    segment(),
                    GraphCommand::Compute(GpuCommand::BindResourcesRaw {
                        indices: vec![sampled],
                        user: Vec::new(),
                        frame_table_base: 0,
                    }),
                    GraphCommand::Compute(dispatch()),
                ],
                None,
            )
            .expect_err("undeclared sampled read after attachment write must fail");
    }

    /// Depth attachment write -> compute sampled read: without the barrier
    /// the hazard is rejected; with it the stream is accepted. A read-only
    /// depth pass needs no barrier before a sampled read. Declaring a
    /// sampled use of the segment's own depth attachment is a feedback
    /// loop and is rejected.
    #[cfg(feature = "graphics")]
    #[test]
    fn barrier_depth_attachment_then_compute_sampled_read() {
        let (mut backend, device, ctx, _buffer) = barrier_setup();
        let target = backend
            .create_render_target_with_depth(
                device,
                &RenderTargetSpec {
                    depth: Some(DepthFormat::Depth32Float),
                    ..rgba_target(8, 8)
                },
            )
            .unwrap();
        let attachment = backend.render_target_texture(target, 0).unwrap();
        let depth = BarrierResource::DepthAttachment(target);
        let segment =
            |usage| render_segment_depth_cmd(target, attachment, Some(usage), vec![draw_cmd()]);
        let declared_depth = |usage| {
            GraphCommand::Compute(GpuCommand::DeclaredUses(vec![
                crate::backend::DeclaredUse {
                    resource: depth,
                    usage,
                },
            ]))
        };

        backend
            .submit_graph(
                ctx,
                &[
                    segment(Usage::DEPTH_ATTACHMENT_WRITE),
                    declared_depth(Usage::COMPUTE_SAMPLED_READ),
                    GraphCommand::Compute(dispatch()),
                ],
                None,
            )
            .expect_err("depth write -> sampled read without barrier must fail");
        backend
            .submit_graph(
                ctx,
                &[
                    segment(Usage::DEPTH_ATTACHMENT_WRITE),
                    GraphCommand::Compute(GpuCommand::ResourceBarrier(vec![
                        crate::backend::ResourceBarrier {
                            resource: depth,
                            before: Usage::DEPTH_ATTACHMENT_WRITE,
                            after: Usage::COMPUTE_SAMPLED_READ,
                        },
                    ])),
                    declared_depth(Usage::COMPUTE_SAMPLED_READ),
                    GraphCommand::Compute(dispatch()),
                ],
                None,
            )
            .expect("depth write -> barrier -> declared sampled read");

        // Read-only depth pass -> sampled read: no barrier needed. (The
        // segment's implicit use also re-syncs the depth state left by the
        // previous submit.)
        backend
            .submit_graph(
                ctx,
                &[
                    segment(Usage::DEPTH_ATTACHMENT_READ),
                    declared_depth(Usage::COMPUTE_SAMPLED_READ),
                    GraphCommand::Compute(dispatch()),
                ],
                None,
            )
            .expect("depth read -> sampled read needs no barrier");

        // Feedback loop: sampled declaration of the own depth attachment.
        let render_read = Usage {
            access: Access::READ | Access::SAMPLED,
            stage: Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
        };
        backend
            .submit_graph(
                ctx,
                &[
                    declared_depth(render_read),
                    segment(Usage::DEPTH_ATTACHMENT_WRITE),
                ],
                None,
            )
            .expect_err("declaring own depth attachment sampled must fail");
    }

    /// Compute storage write -> render declared sampled read: the marker
    /// before the segment plus its derived barrier is accepted; a draw
    /// binding the texture without declaring is rejected. Declared uses are
    /// authoritative: bound-resource inference is skipped for the segment.
    #[cfg(feature = "graphics")]
    #[test]
    fn barrier_compute_write_then_render_declared_read() {
        let (mut backend, device, ctx, buffer) = barrier_setup();
        let target = backend
            .create_render_target_with_depth(device, &rgba_target(8, 8))
            .unwrap();
        let attachment = backend.render_target_texture(target, 0).unwrap();
        let texture = backend
            .create_texture(
                device,
                crate::backend::TextureExtent::single_level(8, 8),
                TextureFormat::Rgba8Unorm,
                TextureKind::DirectInterpolated,
                TextureFlags::empty(),
            )
            .unwrap();
        let render_read = Usage {
            access: Access::READ | Access::SAMPLED,
            stage: Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
        };
        let sampled = backend.texture_bindless_sampled_index(texture).unwrap();
        let segment = |indices: Vec<u32>| {
            render_segment_cmd(
                target,
                attachment,
                vec![
                    RenderCommand::BindResourcesRaw {
                        indices,
                        user: Vec::new(),
                        frame_table_base: 0,
                    },
                    draw_cmd(),
                ],
            )
        };

        // Draw binds the texture sampled but declares nothing: inferred
        // fragment sampled read against the pending compute write fails.
        backend
            .submit_graph(
                ctx,
                &[
                    GraphCommand::Compute(declared_texture(texture, Usage::COMPUTE_STORAGE_WRITE)),
                    GraphCommand::Compute(dispatch()),
                    segment(vec![sampled]),
                ],
                None,
            )
            .expect_err("undeclared draw read after compute write must fail");

        // Declared read with the derived barrier before the segment passes.
        // The segment also binds `buffer` while declaring it read: if
        // bindless inference (conservative storage write) ran on top of the
        // declared read, it would violate, so this also proves declared
        // uses are authoritative for the segment.
        let buffer_index = backend.buffer_bindless_index(buffer).unwrap();
        let render_buffer_read = Usage {
            access: Access::READ | Access::STORAGE | Access::UNIFORM,
            stage: Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
        };
        backend
            .submit_graph(
                ctx,
                &[
                    GraphCommand::Compute(declared_texture(texture, Usage::COMPUTE_STORAGE_WRITE)),
                    GraphCommand::Compute(dispatch()),
                    GraphCommand::Compute(barrier_texture_cmd(
                        texture,
                        Usage::COMPUTE_STORAGE_WRITE,
                        render_read,
                    )),
                    GraphCommand::Compute(GpuCommand::DeclaredUses(vec![
                        crate::backend::DeclaredUse {
                            resource: BarrierResource::Texture(texture),
                            usage: render_read,
                        },
                        crate::backend::DeclaredUse {
                            resource: BarrierResource::Buffer(buffer),
                            usage: render_buffer_read,
                        },
                    ])),
                    segment(vec![sampled, buffer_index]),
                ],
                None,
            )
            .expect("compute write -> barrier -> render declared read");

        // Read -> read across the segment boundary needs no barrier.
        backend
            .submit_graph(
                ctx,
                &[
                    GraphCommand::Compute(declared_texture(texture, Usage::COMPUTE_SAMPLED_READ)),
                    GraphCommand::Compute(dispatch()),
                ],
                None,
            )
            .expect("sampled read after render declared read");
    }

    #[test]
    fn barrier_validation_can_be_disabled() {
        let (mut backend, _device, ctx, buffer) = barrier_setup();
        backend.barrier_validation = false;
        backend
            .submit_standalone(
                ctx,
                &[
                    declared(buffer, WRITE),
                    dispatch(),
                    declared(buffer, READ),
                    dispatch(),
                ],
                None,
            )
            .expect("validation disabled absorbs the hazard");
    }

    /// Two submits on separate threads must overlap inside the submit path.
    ///
    /// The rendezvous hook sits after barrier validation, holding no locks:
    /// both submits have to arrive before either proceeds. Under the old
    /// `LockedSubmitSession` design the global backend mutex was held for
    /// the whole submit, so the second thread could never reach the hook
    /// and this test would time out by construction.
    #[test]
    fn parallel_submit_sessions_rendezvous() {
        use crate::backend::GpuBackendSubmitSession;
        let mut backend = MockBackend::new();
        let device = backend.create_device(0).unwrap();
        let ctx_a = backend.create_context(device).unwrap();
        let ctx_b = backend.create_context(device).unwrap();
        let dummy = || {
            Arc::new(Mutex::new(
                Box::new(MockBackend::new()) as Box<dyn GpuBackendMut>
            ))
        };
        let session_a = backend
            .clone_context_submit_session(ctx_a, dummy())
            .unwrap();
        let session_b = backend
            .clone_context_submit_session(ctx_b, dummy())
            .unwrap();
        backend.set_submit_rendezvous(Some(Arc::new(ThreadBarrier::new(2))));
        let (tx, rx) = std::sync::mpsc::channel();
        for (session, ctx) in [(session_a, ctx_a), (session_b, ctx_b)] {
            let tx = tx.clone();
            std::thread::spawn(move || {
                let commands = [GraphCommand::Compute(dispatch())];
                let result: Result<crate::timeline::TimelineValue, String> = session
                    .submit_graph(ctx, &commands, None)
                    .map_err(|err| err.to_string());
                let _ = tx.send(result);
            });
        }
        drop(tx);
        let first = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("first submit must complete (rendezvous reached by both)")
            .expect("first submit ok");
        let second = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("second submit must complete (rendezvous reached by both)")
            .expect("second submit ok");
        backend.set_submit_rendezvous(None);
        assert_ne!(first, second, "timeline values must be distinct");
    }
}

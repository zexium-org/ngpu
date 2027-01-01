use super::barrier_state::MockBarrierState;

use super::types_b::{MockBuffer, MockComputePipeline, MockSampler, MockShader, MockTexture};
#[cfg(feature = "graphics")]
use super::types_b::{MockPipeline, MockRenderTarget, MockSurface};
use super::{
    AccelerationStructureHandle, AdapterInfo, Arc, AtomicBool, BufferHandle, ComputePipelineHandle,
    ContextDestroyHandle, ContextHandle, DepthFormat, DeviceHandle, GpuCommand, HashMap, Mutex,
    MutexExt, RenderCommand, Result, SamplerHandle, ShaderHandle, SharedState, TextureFormat,
    TextureHandle, ThreadBarrier,
};
#[cfg(feature = "graphics")]
use super::{PipelineHandle, RenderTargetHandle, SurfaceHandle};

/// All mutable state lives in [`MockShared`] so per-context sessions submit without the
/// global backend mutex, mirroring Vulkan/DX12. `MockBackend` holds only test knobs.
pub struct MockBackend {
    pub(super) shared: Arc<MockShared>,
    /// Barrier validation on submit (default `true`), synced into shared state at session clone
    /// and on every direct submit; toggling after a clone, without a direct submit, does not
    /// affect that session.
    pub barrier_validation: bool,
    /// Validation categories reported to the runtime (default from env).
    pub validation: crate::validation_env::Validation,
    #[cfg(feature = "graphics")]
    pub default_surface_format: TextureFormat,
    /// Error returned by the next `begin_frame`, then cleared.
    #[cfg(feature = "graphics")]
    pub next_acquire_error: Option<crate::error::SurfaceError>,
    /// Fuse upload partitions with the following compute partition (Metal submit path tests).
    pub fuse_upload_with_compute_partitions: bool,
    pub subgroup_width: Option<std::num::NonZeroU32>,
}

/// Submits take this briefly (snapshot, then per-copy execution), never across a whole submit.
pub(super) struct MockTables {
    pub(super) adapters: Vec<AdapterInfo>,
    pub(super) devices: HashMap<DeviceHandle, MockDevice>,
    pub(super) next_device_handle: DeviceHandle,
    pub(super) buffers: HashMap<BufferHandle, MockBuffer>,
    pub(super) next_buffer_handle: BufferHandle,
    pub(super) shaders: HashMap<ShaderHandle, MockShader>,
    pub(super) next_shader_handle: ShaderHandle,
    #[cfg(feature = "graphics")]
    pub(super) pipelines: HashMap<PipelineHandle, MockPipeline>,
    #[cfg(feature = "graphics")]
    pub(super) next_pipeline_handle: PipelineHandle,
    pub(super) compute_pipelines: HashMap<ComputePipelineHandle, MockComputePipeline>,
    pub(super) next_compute_pipeline_handle: ComputePipelineHandle,
    #[cfg(feature = "graphics")]
    pub(super) render_targets: HashMap<RenderTargetHandle, MockRenderTarget>,
    #[cfg(feature = "graphics")]
    pub(super) next_render_target_handle: RenderTargetHandle,
    #[cfg(feature = "graphics")]
    pub(super) surfaces: HashMap<SurfaceHandle, MockSurface>,
    #[cfg(feature = "graphics")]
    pub(super) next_surface_handle: SurfaceHandle,
    pub(super) textures: HashMap<TextureHandle, MockTexture>,
    pub(super) next_texture_handle: TextureHandle,
    pub(super) samplers: HashMap<SamplerHandle, MockSampler>,
    pub(super) next_sampler_handle: SamplerHandle,
    pub(super) accels: HashMap<AccelerationStructureHandle, u32>,
    pub(super) next_accel_handle: AccelerationStructureHandle,
    /// Shared across buffers/textures/samplers; starts at 1 (0 is `video::UNUSED_PLANE_WORD`).
    pub(super) next_bindless_index: u32,
    /// Shared value space across contexts on one queue.
    pub(super) device_retired_floor: HashMap<DeviceHandle, Arc<std::sync::atomic::AtomicU64>>,
    #[cfg(feature = "graphics")]
    pub(super) surface_pending_acquire: HashMap<SurfaceHandle, u32>,
    pub(super) contexts: HashMap<ContextHandle, Arc<Mutex<MockContextState>>>,
    pub(super) next_context_id: ContextHandle,
}

/// Behind its own mutex, separate from the tables, so recording never needs the tables lock;
/// accessors clone out of the lock.
#[derive(Default)]
pub(super) struct MockLog {
    pub(super) recorded_commands: Vec<Vec<RenderCommand>>,
    pub(super) recorded_compute_commands: Vec<Vec<GpuCommand>>,
    pub(super) targets_created: Vec<(u32, u32, TextureFormat)>,
    pub(super) targets_with_depth_created: Vec<(u32, u32, TextureFormat, Option<DepthFormat>)>,
    pub(super) target_format_lists_created: Vec<Vec<TextureFormat>>,
    pub(super) surface_present_count: usize,
    pub(super) textures_created: usize,
    pub(super) samplers_created: usize,
    pub(super) compute_dispatch_count: usize,
    pub(super) recorded_waits: Vec<Vec<crate::timeline::Epoch>>,
    pub(super) recorded_host_observed_waits: Vec<Vec<crate::timeline::Epoch>>,
    pub(super) recorded_deferred_host_writes: Vec<Vec<crate::backend::DeferredHostWrite>>,
    /// `Some` suppresses the legacy blanket acquire in favor of the scoped prologue.
    pub(super) recorded_graph_syncs: Vec<bool>,
    pub(super) wait_until_count: usize,
    pub(super) readback_alloc_count: usize,
    pub(super) readback_free_count: usize,
}

pub(super) struct MockShared {
    pub(super) tables: SharedState<MockTables>,
    pub(super) log: Mutex<MockLog>,
    /// Locked only to clone-validate-commit a submit stream, never across recording/execution.
    pub(super) barrier: Mutex<MockBarrierState>,
    pub(super) barrier_validation: AtomicBool,
    /// Test hook: submits rendezvous here after validation, holding no locks. Two concurrent
    /// submits must both arrive; under a global-mutex design the second never could.
    pub(super) submit_rendezvous: Mutex<Option<Arc<ThreadBarrier>>>,
}

#[expect(dead_code)]
pub(super) struct MockDevice {
    pub(super) adapter_id: u32,
    /// Effective per-category bindless capacity (requested or default).
    pub(super) bindless_capacity: u32,
    pub(super) timeline_next: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(super) submission_worker:
        std::sync::Arc<crate::backend::submission_worker::SubmissionWorker>,
}

pub(super) struct MockPendingSubmit {
    pub(super) tv: u64,
    pub(super) context_state: std::sync::Arc<std::sync::Mutex<MockContextState>>,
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

pub(super) struct MockContextState {
    pub(super) device: DeviceHandle,
    pub(super) completed: u64,
    pub(super) last_submitted_seq: u64,
    pub(super) signal_queue: crate::signal::SignalQueue,
}

pub(super) struct MockContextDestroyHandle;

pub(super) struct MockContextGpuProgress {
    pub(super) state: std::sync::Arc<std::sync::Mutex<MockContextState>>,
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

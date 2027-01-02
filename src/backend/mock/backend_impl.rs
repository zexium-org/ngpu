#[cfg(test)]
use super::Result;
use super::barrier_state::MockBarrierState;
#[cfg(test)]
use super::types_a::MockContextState;
use super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, ContextHandle, DeviceHandle,
    SamplerHandle, ShaderHandle, TextureHandle,
};

use super::types_a::{MockBackend, MockLog, MockShared, MockTables};

use super::{
    AdapterInfo, Arc, AtomicBool, BackendType, BarrierResource, DepthFormat, DeviceType,
    GpuCommand, HashMap, Mutex, MutexExt, MutexGuard, Ordering, RenderCommand, RwLockReadGuard,
    RwLockWriteGuard, SharedState, TextureFormat, ThreadBarrier,
};
#[cfg(feature = "graphics")]
use super::{PipelineHandle, RenderTargetHandle, SurfaceHandle};

impl MockBackend {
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
                    next_device_handle: DeviceHandle::from_raw(1),
                    buffers: HashMap::new(),
                    next_buffer_handle: BufferHandle::from_raw(1),
                    shaders: HashMap::new(),
                    next_shader_handle: ShaderHandle::from_raw(1),
                    #[cfg(feature = "graphics")]
                    pipelines: HashMap::new(),
                    #[cfg(feature = "graphics")]
                    next_pipeline_handle: PipelineHandle::from_raw(1),
                    compute_pipelines: HashMap::new(),
                    next_compute_pipeline_handle: ComputePipelineHandle::from_raw(1),
                    #[cfg(feature = "graphics")]
                    render_targets: HashMap::new(),
                    #[cfg(feature = "graphics")]
                    next_render_target_handle: RenderTargetHandle::from_raw(1),
                    #[cfg(feature = "graphics")]
                    surfaces: HashMap::new(),
                    #[cfg(feature = "graphics")]
                    next_surface_handle: SurfaceHandle::from_raw(1),
                    textures: HashMap::new(),
                    next_texture_handle: TextureHandle::from_raw(1),
                    samplers: HashMap::new(),
                    next_sampler_handle: SamplerHandle::from_raw(1),
                    accels: HashMap::new(),
                    next_accel_handle: AccelerationStructureHandle::from_raw(1),
                    next_bindless_index: 1,
                    device_retired_floor: HashMap::new(),
                    #[cfg(feature = "graphics")]
                    surface_pending_acquire: HashMap::new(),
                    contexts: HashMap::new(),
                    next_context_id: ContextHandle::from_raw(1),
                }),
                log: Mutex::new(MockLog::default()),
                barrier: Mutex::new(MockBarrierState::default()),
                barrier_validation: AtomicBool::new(true),
                submit_rendezvous: Mutex::new(None),
            }),
            barrier_validation: true,
            validation: crate::validation_env::Validation::from_env(),
            #[cfg(feature = "graphics")]
            default_surface_format: TextureFormat::Bgra8UnormSrgb,
            #[cfg(feature = "graphics")]
            next_acquire_error: None,
            fuse_upload_with_compute_partitions: false,
            subgroup_width: None,
        }
    }

    pub(super) fn tables(&self) -> RwLockReadGuard<'_, MockTables> {
        self.shared.tables.read()
    }

    pub(super) fn tables_mut(&self) -> RwLockWriteGuard<'_, MockTables> {
        self.shared.tables.write()
    }

    pub(super) fn log_mut(&self) -> MutexGuard<'_, MockLog> {
        self.shared.log.lock_unpoisoned()
    }

    /// Retire the current frame image (texture + barrier state), as present does; resize,
    /// present-mode change, destruction, and fresh acquire all retire the previous image.
    #[cfg(feature = "graphics")]
    pub(super) fn retire_surface_texture(&self, surface: SurfaceHandle) {
        let texture = {
            let mut tables = self.tables_mut();
            let texture = tables.surfaces.get_mut(&surface).and_then(|surf| {
                surf.current_image = None;
                surf.current_texture_handle.take()
            });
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

    pub(super) fn sync_barrier_validation(&self) {
        self.shared
            .barrier_validation
            .store(self.barrier_validation, Ordering::Relaxed);
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "test hook"))]
    pub(crate) fn set_submit_rendezvous(&self, rendezvous: Option<Arc<ThreadBarrier>>) {
        *self.shared.submit_rendezvous.lock_unpoisoned() = rendezvous;
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn recorded_commands(&self) -> Vec<Vec<RenderCommand>> {
        self.log_mut().recorded_commands.clone()
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn recorded_compute_commands(&self) -> Vec<Vec<GpuCommand>> {
        self.log_mut().recorded_compute_commands.clone()
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn targets_created(&self) -> Vec<(u32, u32, TextureFormat)> {
        self.log_mut().targets_created.clone()
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn targets_with_depth_created(
        &self,
    ) -> Vec<(u32, u32, TextureFormat, Option<DepthFormat>)> {
        self.log_mut().targets_with_depth_created.clone()
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn target_format_lists_created(&self) -> Vec<Vec<TextureFormat>> {
        self.log_mut().target_format_lists_created.clone()
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn surface_present_count(&self) -> usize {
        self.log_mut().surface_present_count
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn textures_created(&self) -> usize {
        self.log_mut().textures_created
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn samplers_created(&self) -> usize {
        self.log_mut().samplers_created
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn compute_dispatch_count(&self) -> usize {
        self.log_mut().compute_dispatch_count
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_waits(&self) -> Vec<Vec<crate::timeline::Epoch>> {
        self.log_mut().recorded_waits.clone()
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_host_observed_waits(&self) -> Vec<Vec<crate::timeline::Epoch>> {
        self.log_mut().recorded_host_observed_waits.clone()
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_deferred_host_writes(&self) -> Vec<Vec<crate::backend::DeferredHostWrite>> {
        self.log_mut().recorded_deferred_host_writes.clone()
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn recorded_graph_syncs(&self) -> Vec<bool> {
        self.log_mut().recorded_graph_syncs.clone()
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "test verification accessor"))]
    pub fn wait_until_count(&self) -> usize {
        self.log_mut().wait_until_count
    }

    /// Direct-submit entry points for unit tests; production submits
    /// through `ContextSubmitSession`.
    #[cfg(test)]
    pub(crate) fn wait_until(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        self.shared.finish_timeline_wait(ctx, value)
    }

    #[cfg(test)]
    pub(crate) fn submit_standalone(
        &self,
        ctx: ContextHandle,
        commands: Vec<GpuCommand>,
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.submit_standalone_impl(ctx, commands, sync)
    }

    #[cfg(test)]
    pub(crate) fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: Vec<super::GraphCommand>,
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.submit_graph_impl(ctx, commands, sync)
    }

    #[cfg(all(test, feature = "graphics"))]
    pub(crate) fn render_to_target(
        &self,
        device: DeviceHandle,
        target: super::RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        self.render_to_target_impl(device, target, colors, commands)
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn readback_alloc_count(&self) -> usize {
        self.log_mut().readback_alloc_count
    }

    #[expect(dead_code, reason = "test verification accessor")]
    pub fn readback_free_count(&self) -> usize {
        self.log_mut().readback_free_count
    }

    #[cfg(test)]
    pub(crate) fn buffer_count(&self) -> usize {
        self.tables().buffers.len()
    }

    #[cfg(test)]
    pub(crate) fn texture_count(&self) -> usize {
        self.tables().textures.len()
    }

    #[cfg(test)]
    pub(super) fn context_arc(&self, ctx: ContextHandle) -> Result<Arc<Mutex<MockContextState>>> {
        self.shared.context_arc(ctx)
    }

    #[cfg(test)]
    pub(super) fn device_retired(&self, device: DeviceHandle) -> u64 {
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

    #[cfg(test)]
    pub(super) fn texture_level_data(&self, texture: TextureHandle, mip_level: u32) -> Vec<u8> {
        let tables = self.tables();
        tables
            .textures
            .get(&texture)
            .and_then(|tex| tex.levels.get(mip_level as usize))
            .map_or_default(|level| level.data.clone())
    }

    #[cfg(test)]
    pub(super) fn has_texture(&self, texture: TextureHandle) -> bool {
        self.tables().textures.contains_key(&texture)
    }

    #[cfg(test)]
    pub(super) fn execute_copy_texture_to_readback(
        &self,
        src: TextureHandle,
        dst: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<()> {
        self.shared
            .execute_copy_texture_to_readback(src, dst, layout)
    }
}

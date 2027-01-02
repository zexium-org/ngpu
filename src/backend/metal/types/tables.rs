use super::{
    AccelState, AccelerationStructureHandle, BufferHandle, BufferState, ComputePipelineHandle,
    ComputePipelineState, DeviceHandle, HashMap, MetalAdapterInfo, PipelineHandle, PipelineState,
    RenderTargetHandle, RenderTargetState, SamplerHandle, SamplerState_, ShaderHandle, ShaderState,
    SharedLogicalDevice, SharedMetalSubmissionContext, SurfaceHandle, SurfaceState, TextureHandle,
    TextureState,
};

pub(in crate::backend::metal) struct DeviceState {
    pub logical: HashMap<DeviceHandle, SharedLogicalDevice>,
    pub next_handle: DeviceHandle,
}

pub(in crate::backend::metal) struct ContextState {
    pub map: HashMap<super::super::ContextHandle, SharedMetalSubmissionContext>,
    pub next_id: super::super::ContextHandle,
}

pub(in crate::backend::metal) struct ResourceTables {
    pub buffers: crate::observer::ObservableTable<BufferHandle, BufferState, DeviceHandle>,
    pub next_buffer_handle: BufferHandle,
    pub shaders: HashMap<ShaderHandle, ShaderState>,
    pub next_shader_handle: ShaderHandle,
    pub pipelines: HashMap<PipelineHandle, PipelineState>,
    pub next_pipeline_handle: PipelineHandle,
    pub compute_pipelines: HashMap<ComputePipelineHandle, ComputePipelineState>,
    pub next_compute_pipeline_handle: ComputePipelineHandle,
    pub render_targets: HashMap<RenderTargetHandle, RenderTargetState>,
    pub next_render_target_handle: RenderTargetHandle,
    pub surfaces: HashMap<SurfaceHandle, SurfaceState>,
    pub next_surface_handle: SurfaceHandle,
    pub textures: crate::observer::ObservableTable<TextureHandle, TextureState, DeviceHandle>,
    pub next_texture_handle: TextureHandle,
    pub samplers: HashMap<SamplerHandle, SamplerState_>,
    pub next_sampler_handle: SamplerHandle,
    pub accels:
        crate::observer::ObservableTable<AccelerationStructureHandle, AccelState, DeviceHandle>,
    pub next_accel_handle: AccelerationStructureHandle,
}

impl ResourceTables {
    pub(in crate::backend::metal) fn new() -> Self {
        Self {
            buffers: crate::observer::ObservableTable::with_scope(|b| b.device_handle),
            next_buffer_handle: BufferHandle::from_raw(1),
            shaders: HashMap::new(),
            next_shader_handle: ShaderHandle::from_raw(1),
            pipelines: HashMap::new(),
            next_pipeline_handle: PipelineHandle::from_raw(1),
            compute_pipelines: HashMap::new(),
            next_compute_pipeline_handle: ComputePipelineHandle::from_raw(1),
            render_targets: HashMap::new(),
            next_render_target_handle: RenderTargetHandle::from_raw(1),
            surfaces: HashMap::new(),
            next_surface_handle: SurfaceHandle::from_raw(1),
            textures: crate::observer::ObservableTable::with_scope(|t| t.device_handle),
            next_texture_handle: TextureHandle::from_raw(1),
            samplers: HashMap::new(),
            next_sampler_handle: SamplerHandle::from_raw(1),
            accels: crate::observer::ObservableTable::with_scope(|a| a.device_handle),
            next_accel_handle: AccelerationStructureHandle::from_raw(1),
        }
    }
}

impl DeviceState {
    pub(in crate::backend::metal) fn new() -> Self {
        Self {
            logical: HashMap::new(),
            next_handle: DeviceHandle::from_raw(1),
        }
    }
}

impl ContextState {
    pub(in crate::backend::metal) fn new() -> Self {
        Self {
            map: HashMap::new(),
            next_id: super::super::ContextHandle::from_raw(1),
        }
    }
}

/// Shared by backend and submit sessions: sessions record under the read guard
/// in parallel, mutation takes the write guard. Per-device/context interior
/// locks and the recording-thread-owned command buffer make this sound; see
/// [`crate::sync::SharedState`].
pub(in crate::backend::metal) type MetalShared = crate::sync::SharedState<MetalState>;

pub(in crate::backend::metal) struct MetalState {
    pub adapters: Vec<MetalAdapterInfo>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    /// `None` after compiler release; re-created on demand.
    pub slang_compiler: Option<crate::slang::SlangCompiler>,
    pub validation: crate::validation_env::Validation,
}

impl MetalState {
    #[inline]
    pub(in crate::backend::metal) fn slang_compiler_mut_or_init(
        &mut self,
    ) -> anyhow::Result<&mut crate::slang::SlangCompiler> {
        use anyhow::Context;
        let compiler = match self.slang_compiler.take() {
            Some(compiler) => compiler,
            None => {
                crate::slang::SlangCompiler::new().context("Failed to create Slang compiler")?
            }
        };
        Ok(self.slang_compiler.insert(compiler))
    }
}

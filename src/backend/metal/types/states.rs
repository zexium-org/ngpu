use super::*;

#[derive(Clone)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub buffer: mtl::Buffer,
    /// API-visible size, not allocation size.
    pub size: u64,
    /// `true` if standalone `newBuffer` (jumbo), not heap.
    #[cfg(test)]
    pub is_device_allocated: bool,
    /// Resolved at allocation; `host_mapped()` checks `contents()`.
    pub placement: crate::backend::metal_storage::MetalBufferPlacement,
    pub arg_buffer_index: u32,
    pub flags: crate::types::BufferFlags,
    /// For stride validation.
    pub element_stride: Option<u32>,
    /// For re-encoding on resize.
    pub access: BufferKind,
    /// Shared, CPU-readable, no shader binding.
    pub is_withdraw_staging: bool,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    pub search_paths: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub optimization_level: crate::types::OptimizationLevel,
    pub vertex_library: Option<Library>,
    pub fragment_library: Option<Library>,
    pub compute_library: Option<Library>,
    /// Ray-tracing / mesh / amplification libraries.
    pub extra_libraries: HashMap<crate::slang::SlangStage, Library>,
    /// `ParameterBlock` layouts.
    pub reflection: Option<crate::slang::ShaderReflection>,
    /// Cleared after first successful compile.
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_libraries: HashMap<(u32, u64), Library>,
}

pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: RenderPipelineState,
    /// Always present; no-depth pipelines hold Always/no-write.
    pub depth_stencil: mtl::DepthStencilState,
    pub primitive_type: MTLPrimitiveType,
    /// Vertex stride for draw-range validation; 0 when no vertex layout.
    pub vertex_stride: u32,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
    /// Created from [`MTLMeshRenderPipelineDescriptor`].
    pub is_mesh: bool,
    /// `threadsPerObjectThreadgroup`; `0,0,0` without object shader.
    pub object_threadgroup: mtl::MTLSize,
    /// `threadsPerMeshThreadgroup` from `[numthreads]`.
    pub mesh_threadgroup: mtl::MTLSize,
}

pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: mtl::ComputePipelineState,
    /// From `[numthreads(x, y, z)]`.
    pub workgroup_size: [u32; 3],
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// Sampled textures in attachment order; owned, destroyed with target.
    pub colors: Vec<TextureHandle>,
    /// Resolved into `colors`; empty without MSAA.
    pub msaa: Vec<mtl::Texture>,
    pub depth_texture: Option<mtl::Texture>,
}

pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub texture: mtl::Texture,
    pub mip_levels: u32,
    /// Indexed by mip; empty for sampled-only.
    pub storage_arg_indices: Vec<u32>,
    /// Views when mipped; single-level encodes the texture itself.
    pub storage_views: Vec<mtl::Texture>,
    /// Covers all mip levels.
    pub sampled_arg_buffer_index: Option<u32>,
    /// Read/write residency.
    pub is_storage_image: bool,
    /// Slot owned externally (e.g. surface); not released on drop.
    pub slot_owned_externally: bool,
    /// Heap-resident: covered by `use_heap`, no per-resource declaration.
    #[cfg_attr(not(test), expect(dead_code))]
    pub is_heap_allocated: bool,
}

pub struct SamplerState_ {
    pub device_handle: DeviceHandle,
    /// Held only to keep the sampler alive for its encoded resource ID.
    pub sampler: SamplerState,
    pub arg_buffer_index: u32,
}

pub struct AccelState {
    pub device_handle: DeviceHandle,
    pub is_tlas: bool,
    pub accel: mtl::AccelerationStructure,
    pub scratch: mtl::Buffer,
    pub max_primitives: u32,
    pub max_vertices: u32,
    pub vertex_stride: u32,
    pub arg_buffer_index: u32,
    /// AS + scratch allocation bytes, for retained-pressure estimates.
    pub estimated_bytes: u64,
}

pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    /// Effective frame-ring depth resolved at creation; every slot
    /// vector below holds this many entries.
    pub frames_in_flight: std::num::NonZeroU32,
    /// `0..frames_in_flight`.
    pub current_frame: usize,
    /// Retained `CAMetalLayer` for objc interop; released exactly once on
    /// surface or device destroy.
    pub layer: *mut std::ffi::c_void,
    /// iOS sublayer case: must follow view bounds.
    #[cfg(target_os = "ios")]
    pub ios_hosted_as_sublayer: bool,
    /// Set on acquire, cleared on present.
    pub drawable_slots: Vec<Option<*mut std::ffi::c_void>>,
    pub drawable_texture_handles: Vec<Option<TextureHandle>>,
    /// For `frame_texture()`.
    pub current_texture_handle: Option<TextureHandle>,
    /// Rotating slots: CPU never re-encodes a slot the GPU still reads.
    /// Released on surface destroy.
    pub bindless_storage_slots: Vec<u32>,
    /// Last present per slot; `acquire` waits for it (the CPU can
    /// run a full ring ahead of the GPU).
    pub bindless_slot_last_use: Vec<TimelineValue>,
    pub present_mode: crate::types::PresentMode,
    pub frame_pending_gpu_commands: Vec<crate::backend::GpuCommand>,
    pub pending_acquire_count: u32,
    pub last_acquired_image_index: Option<u32>,
}

unsafe impl Send for SurfaceState {}
unsafe impl Sync for SurfaceState {}

/// The `MTLDevice` is both adapter and device.
pub struct MetalAdapterInfo {
    pub device: mtl::Device,
    pub adapter_id: u32,
}

/// Cloned out before the backend lock drops, for independent submit paths.
pub type SharedLogicalDevice = Arc<LogicalDevice>;

/// Lock only the submitting context, not all of `MetalState`.
pub type SharedMetalSubmissionContext = Arc<Mutex<MetalSubmissionContext>>;

use super::{
    AccelState, AccelerationStructureHandle, Arc, BufferHandle, BufferState, ComputePipelineHandle,
    ComputePipelineState, ContextFenceEntry, ContextHandle, DeviceHandle, Dxgi, DxgiAdapterInfo,
    HashMap, PipelineHandle, PipelineState, RayTracingPipelineHandle, RayTracingPipelineState,
    RenderTargetHandle, RenderTargetState, RwLock, SamplerHandle, SamplerState, ShaderHandle,
    ShaderState, SharedContextMap, SharedLogicalDevice, SurfaceHandle, SurfaceState, TextureHandle,
    TextureState,
};

macro_rules! handle_table {
    ($table:ident, $shared:ident, $handle:ty, $value:ty) => {
        #[derive(Default)]
        pub struct $table {
            pub entries: HashMap<$handle, $value>,
            pub next_handle: $handle,
        }

        impl $table {
            pub fn new() -> Self {
                Self {
                    entries: HashMap::new(),
                    next_handle: 1,
                }
            }

            pub const fn alloc_handle(&mut self) -> $handle {
                let h = self.next_handle;
                self.next_handle += 1;
                h
            }
        }

        pub type $shared = Arc<RwLock<$table>>;
    };
}

handle_table!(BufferTable, SharedBufferTable, BufferHandle, BufferState);
handle_table!(ShaderTable, SharedShaderTable, ShaderHandle, ShaderState);
handle_table!(
    PipelineTable,
    SharedPipelineTable,
    PipelineHandle,
    PipelineState
);
handle_table!(
    ComputePipelineTable,
    SharedComputePipelineTable,
    ComputePipelineHandle,
    ComputePipelineState
);
handle_table!(
    RenderTargetTable,
    SharedRenderTargetTable,
    RenderTargetHandle,
    RenderTargetState
);
handle_table!(
    TextureTable,
    SharedTextureTable,
    TextureHandle,
    TextureState
);
handle_table!(
    SamplerTable,
    SharedSamplerTable,
    SamplerHandle,
    SamplerState
);
handle_table!(
    AccelTable,
    SharedAccelTable,
    AccelerationStructureHandle,
    AccelState
);
handle_table!(
    RayTracingPipelineTable,
    SharedRayTracingPipelineTable,
    RayTracingPipelineHandle,
    RayTracingPipelineState
);

pub(in crate::backend::dx12) struct DeviceState {
    pub logical: HashMap<DeviceHandle, SharedLogicalDevice>,
    pub next_handle: DeviceHandle,
    pub owners: HashMap<DeviceHandle, super::super::ContextHandle>,
}

pub(in crate::backend::dx12) struct ContextState {
    pub map: SharedContextMap,
    pub next_id: super::super::ContextHandle,
    /// Kept in sync with `map`; lets drain paths query fences without per-context
    /// locks (avoids a descriptors-to-context lock-order hazard).
    pub fences: std::sync::Arc<std::sync::RwLock<HashMap<ContextHandle, ContextFenceEntry>>>,
}

pub(in crate::backend::dx12) struct ResourceTables {
    pub buffers: SharedBufferTable,
    pub shaders: SharedShaderTable,
    pub pipelines: SharedPipelineTable,
    pub compute_pipelines: SharedComputePipelineTable,
    pub rt_pipelines: SharedRayTracingPipelineTable,
    pub render_targets: SharedRenderTargetTable,
    pub surfaces: HashMap<SurfaceHandle, SurfaceState>,
    pub next_surface_handle: SurfaceHandle,
    pub textures: SharedTextureTable,
    pub samplers: SharedSamplerTable,
    pub accels: SharedAccelTable,
}

/// D3D12 specification limit for RTV and DSV descriptor heaps:
/// 65,536 descriptors each ("Descriptor heaps" in the D3D12
/// functional specification; `D3D12_MAX_RENDER_TARGET_DESCRIPTOR_HEAP_SIZE`
/// and `D3D12_MAX_DEPTH_STENCIL_DESCRIPTOR_HEAP_SIZE` in `d3d12.h`).
/// Both heaps are created at the full limit; slots are allocated
/// lazily from `HeapSlots`, so the heap size caps live render
/// targets/depth attachments, not an arbitrary smaller count.
pub const RTV_DSV_HEAP_CAPACITY: u32 = 65_536;

#[derive(Default)]
pub(super) struct HeapSlots {
    pub(super) next: u32,
    pub(super) free: Vec<u32>,
}

impl HeapSlots {
    pub(super) fn alloc(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next < RTV_DSV_HEAP_CAPACITY).then(|| {
                let slot = self.next;
                self.next += 1;
                slot
            })
        })
    }
}

#[derive(Default)]
pub(in crate::backend::dx12) struct RtvDsvSlots {
    pub(super) rtv: HeapSlots,
    pub(super) dsv: HeapSlots,
}

pub(in crate::backend::dx12) struct Dx12State {
    pub factory: Dxgi::IDXGIFactory4,
    pub allow_tearing: bool,
    pub adapters: Vec<DxgiAdapterInfo>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    pub slang_compiler: crate::slang::SlangCompiler,
    /// Polled lock-free by `is_device_lost`.
    pub device_removed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub validation: crate::validation_env::Validation,
}

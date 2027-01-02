use super::{
    Arc, AtomicI32, BufferHandle, DepthFormat, DeviceHandle, Direct3D12, Dxgi, HashMap, Ordering,
    SamplerDesc, SendSyncHandle, TextureFormat, TextureHandle,
};

#[derive(Clone)]
#[expect(dead_code)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub resource: Direct3D12::ID3D12Resource,
    pub size: u64,
    pub allocation_size: u64,
    pub bindless_offset: Option<u32>,
    pub bindless_srv_offset: Option<u32>,
    pub upload_buffer: Option<Direct3D12::ID3D12Resource>,
    pub element_stride: Option<u32>,
    pub coherent_readback: Option<Direct3D12::ID3D12Resource>,
    /// Persistent map address (`usize` for `Send`/`Sync`).
    pub coherent_readback_mapped: Option<usize>,
    pub cpu_writable_upload_mapped: Option<usize>,
    pub flags: crate::types::BufferFlags,
    pub traits: BufferTraits,
    pub parent_for_view: Option<BufferHandle>,
    pub view_byte_offset: Option<u64>,
    pub tile_byte_size: u32,
    pub reserved_tiles: Vec<Option<(Direct3D12::ID3D12Heap, u64)>>,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct BufferTraits: u8 {
        const STORAGE = 1 << 0;
        const VIEW = 1 << 1;
        const TRANSIENT_PLACED = 1 << 2;
        const RESERVED = 1 << 3;
        const WITHDRAW_STAGING = 1 << 4;
        /// Main resource lives on the UPLOAD heap (`GENERIC_READ` forever):
        /// it cannot transition and cannot be a copy/UAV destination.
        const UPLOAD_HEAP = 1 << 5;
    }
}

impl BufferState {
    pub const fn is_storage(&self) -> bool {
        self.traits.contains(BufferTraits::STORAGE)
    }

    pub const fn is_withdraw_staging(&self) -> bool {
        self.traits.contains(BufferTraits::WITHDRAW_STAGING)
    }

    pub const fn is_upload_heap(&self) -> bool {
        self.traits.contains(BufferTraits::UPLOAD_HEAP)
    }
}

pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    pub search_paths: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub optimization_level: crate::types::OptimizationLevel,
    pub vertex_bytecode: Option<Vec<u8>>,
    pub fragment_bytecode: Option<Vec<u8>>,
    pub compute_bytecode: Option<Vec<u8>>,
    pub extra_bytecode: HashMap<crate::slang::SlangStage, Vec<u8>>,
    pub reflection: Option<crate::slang::ShaderReflection>,
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_bytecode: HashMap<(u32, u64), Vec<u8>>,
}

#[expect(dead_code)]
pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pso: Direct3D12::ID3D12PipelineState,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    pub vertex_stride: u32,
    pub topology: crate::types::PrimitiveTopology,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Arc<[Option<crate::types::ResourceCategory>]>,
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
    pub is_mesh: bool,
}

#[expect(dead_code)]
pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline_state: Direct3D12::ID3D12PipelineState,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Arc<[Option<crate::types::ResourceCategory>]>,
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

pub struct RayTracingPipelineState {
    pub device_handle: DeviceHandle,
    pub state_object: Direct3D12::ID3D12StateObject,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    pub sbt: Direct3D12::ID3D12Resource,
    pub raygen_va: u64,
    pub raygen_size: u64,
    pub miss_va: u64,
    pub miss_size: u64,
    pub miss_stride: u64,
    pub hit_va: u64,
    pub hit_size: u64,
    pub hit_stride: u64,
    pub push_constant_categories: Arc<[Option<crate::types::ResourceCategory>]>,
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

#[expect(dead_code)]
pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// Owned by this render target, in attachment order.
    pub colors: Vec<TextureHandle>,
    pub rtv_offsets: Vec<u32>,
    /// Resolved into `colors`; rest in `COMMON` between passes, or
    /// `UNDEFINED` after a `StoreOp::Discard` pass.
    pub msaa: Vec<Direct3D12::ID3D12Resource>,
    /// Resting layout per `msaa` entry, parallel to it.
    pub msaa_last_layouts: Vec<AtomicI32>,
    pub depth_format: Option<DepthFormat>,
    pub depth_texture: Option<Direct3D12::ID3D12Resource>,
    pub dsv_offset: Option<u32>,
    /// Resting depth layout: `COMMON` at creation, `DEPTH_STENCIL_WRITE` after a
    /// pass, `DEPTH_STENCIL_READ` after the graph path. Atomic: updated under a
    /// read lock on the render-target table.
    pub depth_last_layout: AtomicI32,
    pub command_list: Direct3D12::ID3D12GraphicsCommandList7,
}

impl RenderTargetState {
    pub fn depth_layout(&self) -> Direct3D12::D3D12_BARRIER_LAYOUT {
        Direct3D12::D3D12_BARRIER_LAYOUT(self.depth_last_layout.load(Ordering::Relaxed))
    }

    pub fn set_depth_layout(&self, layout: Direct3D12::D3D12_BARRIER_LAYOUT) {
        self.depth_last_layout.store(layout.0, Ordering::Relaxed);
    }

    pub fn msaa_layout(&self, index: usize) -> Direct3D12::D3D12_BARRIER_LAYOUT {
        self.msaa_last_layouts
            .get(index)
            .map_or(Direct3D12::D3D12_BARRIER_LAYOUT_COMMON, |layout| {
                Direct3D12::D3D12_BARRIER_LAYOUT(layout.load(Ordering::Relaxed))
            })
    }

    pub fn set_msaa_layout(&self, index: usize, layout: Direct3D12::D3D12_BARRIER_LAYOUT) {
        if let Some(slot) = self.msaa_last_layouts.get(index) {
            slot.store(layout.0, Ordering::Relaxed);
        }
    }
}

/// Resting layout of one `ID3D12Resource`, shared by every texture state
/// naming that resource. External NV12/P010 planes are separate handles
/// over one resource, so per-handle layout copies diverge: the second
/// plane's barrier would name a stale `LayoutBefore`. Cloning shares.
#[derive(Clone)]
pub struct TextureLayoutState(Arc<AtomicI32>);

impl TextureLayoutState {
    pub fn new(layout: Direct3D12::D3D12_BARRIER_LAYOUT) -> Self {
        Self(Arc::new(AtomicI32::new(layout.0)))
    }

    pub fn get(&self) -> Direct3D12::D3D12_BARRIER_LAYOUT {
        Direct3D12::D3D12_BARRIER_LAYOUT(self.0.load(Ordering::Relaxed))
    }

    pub fn set(&self, layout: Direct3D12::D3D12_BARRIER_LAYOUT) {
        self.0.store(layout.0, Ordering::Relaxed);
    }
}

pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub resource: Direct3D12::ID3D12Resource,
    pub mip_levels: u32,
    pub sampled_offset: Option<u32>,
    pub storage_offsets: Vec<u32>,
    /// Resting layout for enhanced barriers, shared across handles naming
    /// the same resource (external planes). Device-global state: the record
    /// gate claims a texture exclusively before recording, so contexts
    /// never race it.
    pub last_layout: TextureLayoutState,
    pub is_storage: bool,
    pub transient_placed: bool,
    pub heap_slot: Option<crate::backend::slot_heaps::Slot>,
}

#[expect(dead_code)]
pub struct SamplerState {
    pub device_handle: DeviceHandle,
    pub sampler_offset: u32,
    pub desc: SamplerDesc<'static>,
    pub bindless_offset: Option<u32>,
}

pub struct AccelState {
    pub device_handle: DeviceHandle,
    pub is_tlas: bool,
    pub resource: Direct3D12::ID3D12Resource,
    pub gpu_va: u64,
    pub bindless_offset: Option<u32>,
    pub scratch: Direct3D12::ID3D12Resource,
    pub max_primitives: u32,
    pub max_vertices: u32,
    pub vertex_stride: u32,
    /// Rebuilds must use `AS_READ` before-state or DX12 can TDR.
    pub built: std::sync::atomic::AtomicBool,
    /// AS + scratch allocation bytes, for retained-pressure estimates.
    pub estimated_bytes: u64,
}

pub struct FrameSync {
    pub command_list: Direct3D12::ID3D12GraphicsCommandList7,
    pub command_allocator: Direct3D12::ID3D12CommandAllocator,
    pub fence_value: u64,
    /// When false, `present` copies the compute scratch texture.
    pub render_pass_submitted: bool,
}

/// DXGI flip-model `BufferCount` for a frame-ring depth. Flip-model
/// swapchains require 2..=16 buffers, so a single-frame ring still
/// gets two buffers (the ring and frame latency stay at one; only
/// the buffer pool is larger). Depths past 16 are rejected at
/// creation, where this is also the frame-latency limit.
pub fn swapchain_buffer_count(frames_in_flight: std::num::NonZeroU32) -> u32 {
    frames_in_flight.get().max(2)
}

pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub swapchain: Dxgi::IDXGISwapChain3,
    /// Swapchain backbuffers. No RTV/DSV/depth is allocated: present
    /// copies the compute scratch texture into the backbuffer, so views
    /// on it would never be bound.
    pub render_targets: Vec<Direct3D12::ID3D12Resource>,
    pub width: u32,
    pub height: u32,
    pub format: Dxgi::Common::DXGI_FORMAT,
    /// Effective frame-ring depth resolved at creation; `frame_sync`
    /// holds this many slots and frame latency is set to it.
    pub frames_in_flight: std::num::NonZeroU32,
    pub current_frame: usize,
    pub current_image_index: Option<u32>,
    pub frame_sync: Vec<FrameSync>,
    /// Transient UAV texture for the acquired back buffer.
    pub current_texture_handle: Option<super::super::TextureHandle>,
    /// Per-buffer scratch; copied to the back buffer in `present`.
    pub compute_scratch_textures: Vec<Option<super::super::TextureHandle>>,
    pub present_mode: crate::types::PresentMode,
    /// Frame-latency waitable; `acquire` waits on it to pace frames.
    pub frame_latency_waitable: Option<SendSyncHandle>,
    pub pending_frame_compute: Vec<crate::backend::GpuCommand>,
    pub pending_acquire_count: u32,
    pub pending_swapchain_returns: Vec<(u32, crate::timeline::TimelineValue)>,
    /// `SurfaceDesc::label`; reapplied to backbuffers after resize
    /// (the swapchain object itself survives `ResizeBuffers`).
    pub debug_name: Option<String>,
}

impl SurfaceState {
    /// DXGI flip-model buffer count for this surface.
    pub fn swapchain_buffer_count(&self) -> u32 {
        swapchain_buffer_count(self.frames_in_flight)
    }

    pub fn frame_sync(&self, slot: usize) -> anyhow::Result<&FrameSync> {
        self.frame_sync
            .get(slot)
            .ok_or_else(|| anyhow::anyhow!("frame sync slot {slot} out of range"))
    }

    pub fn frame_sync_mut(&mut self, slot: usize) -> anyhow::Result<&mut FrameSync> {
        self.frame_sync
            .get_mut(slot)
            .ok_or_else(|| anyhow::anyhow!("frame sync slot {slot} out of range"))
    }
}

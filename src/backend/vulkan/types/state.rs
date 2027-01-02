use super::super::super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, DeviceHandle, PipelineHandle,
    RayTracingPipelineHandle, RenderTargetHandle, SamplerHandle, ShaderHandle, SurfaceHandle,
    TextureHandle,
};
use super::device::{LogicalDevice, PhysicalDeviceInfo, SubmissionContext};
use super::resource_state::{
    AccelState, BufferState, ComputePipelineState, PipelineState, RayTracingPipelineState,
    RenderTargetState, SamplerState, ShaderState, TextureState,
};
use crate::backend::vulkan::sys;
use crate::types::{
    DepthFormat, PresentMode, SurfaceAlphaMode, SurfaceFormatPreference, TextureFormat,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

pub struct FrameSync {
    pub command_buffer: sys::CommandBuffer,
    /// Recorded fresh each present (`ONE_TIME_SUBMIT`) for the scratch copy.
    pub copy_command_buffer: sys::CommandBuffer,
    pub image_available_semaphore: sys::Semaphore,
    /// Graphics present path only.
    pub work_done_semaphore: sys::Semaphore,
    pub render_finished_semaphore: sys::Semaphore,
    pub in_flight_fence: sys::Fence,
    /// Only the render path submits this fence; check before waiting, or a slot
    /// last used by compute would hang `acquire`.
    pub fence_pending: bool,
    /// Set by the graphics path; compute presentation uses the scratch copy.
    pub render_pass_submitted: bool,
    /// Consumed when presenting.
    pub frame_timeline_value: Option<u64>,
    /// Not consumed when presenting.
    pub last_compute_timeline_value: u64,
    /// Gates scratch-slot reuse until the copy read completes.
    pub copy_timeline_value: Option<u64>,
}

/// Per-slot compute target, copied to the swapchain at present; decouples
/// rendering from WSI availability.
pub struct ScratchTextureSlot {
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    /// Equals the texture-table index, so shaders need no WSI knowledge.
    pub texture_handle: super::super::TextureHandle,
}

pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub surface: sys::Surface,
    pub swapchain: sys::Swapchain,
    pub swapchain_images: Vec<sys::Image>,
    pub swapchain_image_views: Vec<sys::ImageView>,
    /// `UNDEFINED` old layout discards prior contents; rebuilt on recreation.
    pub swapchain_prep_command_buffers: Vec<sys::CommandBuffer>,
    /// Second submit in the compute path, so the fence can fire first.
    pub swapchain_compute_present_command_buffers: Vec<sys::CommandBuffer>,
    /// Second submit in the graphics path.
    pub swapchain_render_present_command_buffers: Vec<sys::CommandBuffer>,
    /// Persistent per image, avoiding per-frame view/descriptor churn; rebuilt on resize.
    pub swapchain_texture_handles: Vec<super::super::TextureHandle>,
    pub width: u32,
    pub height: u32,
    pub format: sys::VkFormat,
    /// `format` as reported to callers; stored at selection so reporting
    /// never needs a fallback mapping.
    pub texture_format: TextureFormat,
    pub color_space: sys::VkColorSpaceKHR,
    pub composite_alpha: sys::CompositeAlpha,
    /// Creation requests, revalidated against fresh capabilities on resize.
    pub format_preference: SurfaceFormatPreference,
    pub alpha_mode: SurfaceAlphaMode,
    pub requested_present_mode: PresentMode,
    /// Cleared by `surface_take_suboptimal`.
    pub suboptimal: bool,
    /// Swapchain is stale (out-of-date/suboptimal present or acquire) or
    /// absent (zero-extent creation); the next resize recreates it even
    /// when extent/format/alpha/present-mode are unchanged. Cleared when
    /// a recreated (or emptied) swapchain is published.
    pub needs_recreate: bool,
    pub present_mode: sys::VkPresentModeKHR,
    /// Effective frame-ring depth resolved at creation; `frame_sync`
    /// and `scratch_texture_slots` each hold this many slots.
    pub frames_in_flight: std::num::NonZeroU32,
    pub depth_format: Option<DepthFormat>,
    pub depth_image: Option<sys::Image>,
    pub depth_memory: Option<sys::DeviceMemory>,
    pub depth_view: Option<sys::ImageView>,
    pub current_frame: usize,
    /// Acquired image not yet presented or abandoned; `acquired_frame_slot`
    /// is the `frame_sync` slot whose semaphores belong to it, and
    /// `present_attempted` marks that the present path took ownership of
    /// returning it (abandon then only settles bookkeeping).
    pub current_image_index: Option<u32>,
    pub acquired_frame_slot: Option<usize>,
    pub present_attempted: bool,
    pub frame_sync: Vec<FrameSync>,
    /// Lazily created on first acquire, reused every frame.
    pub scratch_texture_slots: Vec<Option<ScratchTextureSlot>>,
    /// Cleared at present; the slot persists.
    pub current_texture_handle: Option<super::super::TextureHandle>,
    pub frame_pending_gpu_commands: Vec<super::super::GpuCommand>,
    pub pending_acquire_count: u32,
    /// Waiting for GPU completion before `SwapchainReturned`.
    pub pending_swapchain_returns: Vec<(u32, crate::timeline::TimelineValue)>,
    /// `SurfaceDesc::label`, stored only when validation (and thus
    /// `VK_EXT_debug_utils`) is active; reapplied to each recreated
    /// swapchain. `None` also means naming is unavailable.
    pub debug_name: Option<String>,
}

#[derive(Clone)]
#[expect(dead_code)]
pub struct PendingBuffer {
    pub buffer: BufferHandle,
    pub slot: u32,
    pub offset: u64,
}

/// Released after the descriptor registry lock is dropped.
pub struct PendingBufferGpuRelease {
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    pub sparse_teardown: Option<SparseBufferTeardown>,
}

/// Unbind, recycle, and destroy after the timeline barrier.
#[expect(dead_code)]
pub struct SparseBufferTeardown {
    pub allocation_size: u64,
    pub block_size: u64,
    pub binds: Vec<(u64, sys::DeviceMemory, sys::VkDeviceSize)>,
}

/// Shared by every plane state; the last reference (after deferred deletion
/// retires) destroys the image and frees importer-side memory only.
pub struct ExternalImageOwner {
    device: sys::Device,
    image: sys::Image,
    memories: Vec<sys::DeviceMemory>,
    /// Per-plane tracked layout, shared with that plane's `TextureState`.
    /// Vulkan layouts are subresource (aspect) scoped, so planes track
    /// independently; the release barrier reads each cell for its
    /// `oldLayout` instead of assuming sampled-optimal.
    plane_layouts: Vec<(
        sys::ImageAspect,
        std::sync::Arc<std::sync::atomic::AtomicI32>,
    )>,
    /// `OWNER_ACTIVE` / `OWNER_RELEASED` / `OWNER_DISARMED`; guards the
    /// one-shot ownership release and suppresses Vulkan calls on drop
    /// after device loss.
    state: std::sync::atomic::AtomicU8,
}

const OWNER_ACTIVE: u8 = 0;
const OWNER_RELEASED: u8 = 1;
const OWNER_DISARMED: u8 = 2;

#[cfg(unix)]
impl ExternalImageOwner {
    /// Takes ownership of `image`; add memory via `push_memory`.
    ///
    /// # Safety
    /// `image` was created on `device` and is destroyed nowhere else.
    pub unsafe fn new(device: sys::Device, image: sys::Image, aspects: sys::ImageAspect) -> Self {
        // Acquire leaves every plane in sampled-optimal.
        let cell = || {
            std::sync::Arc::new(std::sync::atomic::AtomicI32::new(
                sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.to_raw(),
            ))
        };
        #[cfg(unix)]
        let plane_layouts = [
            sys::ImageAspect::COLOR,
            sys::ImageAspect::PLANE_0,
            sys::ImageAspect::PLANE_1,
            sys::ImageAspect::PLANE_2,
        ]
        .into_iter()
        .filter(|aspect| aspects.contains(*aspect))
        .map(|aspect| (aspect, cell()))
        .collect();
        #[cfg(not(unix))]
        let plane_layouts = vec![(sys::ImageAspect::COLOR, cell())];
        Self {
            device,
            image,
            memories: Vec::new(),
            plane_layouts,
            state: std::sync::atomic::AtomicU8::new(OWNER_ACTIVE),
        }
    }

    /// Takes ownership of `memory` (allocated on `device`).
    pub fn push_memory(&mut self, memory: sys::DeviceMemory) {
        self.memories.push(memory);
    }

    pub fn memories(&self) -> &[sys::DeviceMemory] {
        &self.memories
    }
}

impl ExternalImageOwner {
    pub const fn image(&self) -> sys::Image {
        self.image
    }

    /// Layout cell for one plane aspect, shared with its texture state.
    #[cfg(unix)]
    pub fn plane_layout(
        &self,
        aspect: sys::ImageAspect,
    ) -> std::sync::Arc<std::sync::atomic::AtomicI32> {
        self.plane_layouts
            .iter()
            .find(|(plane, _)| *plane == aspect)
            .map_or_else(
                || {
                    std::sync::Arc::new(std::sync::atomic::AtomicI32::new(
                        sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.to_raw(),
                    ))
                },
                |(_, cell)| std::sync::Arc::clone(cell),
            )
    }

    /// Every plane aspect with its tracked layout cell.
    pub fn plane_layouts(
        &self,
    ) -> &[(
        sys::ImageAspect,
        std::sync::Arc<std::sync::atomic::AtomicI32>,
    )] {
        &self.plane_layouts
    }

    /// Claims the one-shot ownership release; `false` when already
    /// released or disarmed, so callers must not release again.
    pub fn try_mark_released(&self) -> bool {
        self.state
            .compare_exchange(
                OWNER_ACTIVE,
                OWNER_RELEASED,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
    }

    /// Device lost: drop must not call into the driver.
    pub fn disarm(&self) {
        self.state
            .store(OWNER_DISARMED, std::sync::atomic::Ordering::Release);
    }
}

impl Drop for ExternalImageOwner {
    fn drop(&mut self) {
        if self.state.load(std::sync::atomic::Ordering::Acquire) == OWNER_DISARMED {
            return;
        }
        unsafe {
            self.device.destroy_image(self.image);
            for &memory in &self.memories {
                self.device.free_memory(memory);
            }
        }
    }
}

/// Cloned out before dropping the global backend lock.
pub type SharedLogicalDevice = Arc<LogicalDevice>;

/// Lets submit paths lock one context, not all state.
pub type SharedSubmissionContext = Arc<Mutex<SubmissionContext>>;

/// Kept alive until completion.
pub(in super::super) type ComputeFencePoolEntry =
    (DeviceHandle, sys::Fence, Option<sys::CommandBuffer>);

pub(in super::super) type ComputeFencePool = Mutex<HashMap<u64, ComputeFencePoolEntry>>;

/// Cloned into submit sessions.
pub(in super::super) type SharedComputeFencePool = Arc<ComputeFencePool>;

/// Read/written independently of the global backend mutex.
pub type SharedContextMap =
    Arc<RwLock<HashMap<super::super::ContextHandle, SharedSubmissionContext>>>;

/// Cloned into submit sessions at context creation.
pub type SharedContextFrameTable = Arc<super::super::frame_table::ContextFrameTable>;

/// `Arc<RwLock<_>>` so recording takes read guards without the global mutex.
macro_rules! handle_table {
    ($table:ident, $shared:ident, $handle:ty, $value:ty) => {
        pub struct $table {
            pub entries: HashMap<$handle, $value>,
            pub next_handle: $handle,
        }

        impl $table {
            pub fn new() -> Self {
                Self {
                    entries: HashMap::new(),
                    next_handle: <$handle>::from_raw(1),
                }
            }

            pub const fn alloc_handle(&mut self) -> $handle {
                <$handle>::alloc(&mut self.next_handle)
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

pub(in super::super) struct DeviceState {
    pub logical: HashMap<DeviceHandle, SharedLogicalDevice>,
    pub next_handle: DeviceHandle,
    pub owners: HashMap<DeviceHandle, super::super::ContextHandle>,
}

pub(in super::super) struct ContextState {
    pub map: SharedContextMap,
    pub next_id: super::super::ContextHandle,
}

pub(in super::super) struct ResourceTables {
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

pub(in super::super) struct StagingState {
    /// Command buffer kept alive until the fence signals (must not free pending).
    pub compute_fences: SharedComputeFencePool,
}

/// Bindless descriptors are per device.
pub(in super::super) struct VulkanState {
    pub validation: crate::validation_env::Validation,
    pub instance: sys::Instance,
    pub physical_devices: Vec<PhysicalDeviceInfo>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    pub staging: StagingState,
    /// Per-backend instance, avoiding global state in tests.
    pub slang_compiler: crate::slang::SlangCompiler,
    /// Guards debug naming so a null function pointer is never called.
    pub enable_validation: bool,
    pub debug_utils: Option<sys::ext::DebugUtils>,
    pub debug_messenger: sys::DebugUtilsMessenger,
    pub validation_sink: Option<std::sync::Arc<super::super::debug_utils::ValidationSink>>,
    /// Surface extensions were enabled.
    pub surface_extensions: bool,
}

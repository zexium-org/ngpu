use super::super::super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::types::{DepthFormat, TextureFormat};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BufferStateFlags: u8 {
        const STORAGE = 1 << 0;
        /// View: `VkBuffer`/memory belong to the parent, not freed on destroy.
        const VIEW = 1 << 1;
        /// Sub-allocated; `memory` is shared.
        const TRANSIENT_HEAP_SUBALLOC = 1 << 2;
        /// Sparse binding; no single `memory`.
        const SPARSE = 1 << 3;
        /// Host-visible, persistently mapped; no bindless slot.
        const WITHDRAW_STAGING = 1 << 4;
    }
}

impl BufferStateFlags {
    #[must_use]
    pub const fn owned(is_storage: bool) -> Self {
        if is_storage {
            Self::STORAGE
        } else {
            Self::empty()
        }
    }
}

#[derive(Clone)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    /// Logical size (descriptor range, bounds checks).
    pub size: u64,
    /// Reserved bytes, at least `size`.
    pub allocation_size: u64,
    pub bindless_index: Option<u32>,
    pub state: BufferStateFlags,
    /// Retained for future validation.
    pub element_stride: Option<u32>,
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    /// Persistent host mapping, stored as `usize` so the state stays `Send`/`Sync`.
    pub host_mapped: Option<usize>,
    pub flags: crate::types::BufferFlags,
    /// Sparse alignment; `0` otherwise.
    pub sparse_block_size: u64,
    /// Per page: backing, or `None` for an unbound tile.
    pub sparse_pages: Vec<Option<(sys::DeviceMemory, sys::VkDeviceSize)>>,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    pub search_paths: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub optimization_level: crate::types::OptimizationLevel,
    pub vertex_module: Option<sys::ShaderModule>,
    pub fragment_module: Option<sys::ShaderModule>,
    pub compute_module: Option<sys::ShaderModule>,
    pub extra_modules: HashMap<crate::slang::SlangStage, sys::ShaderModule>,
    pub reflection: Option<crate::slang::ShaderReflection>,
    /// Cleared after successful validation.
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_modules: HashMap<(u32, u64), sys::ShaderModule>,
}

#[expect(dead_code)]
pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    /// False when using the shared bindless layout.
    pub owns_layout: bool,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
    pub is_mesh: bool,
}

#[expect(dead_code)]
pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    /// False when using the shared bindless layout.
    pub owns_layout: bool,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

/// Includes the internally allocated shader-binding table.
pub struct RayTracingPipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    pub sbt_buffer: sys::Buffer,
    pub sbt_memory: sys::DeviceMemory,
    pub raygen: sys::VkStridedDeviceAddressRegionKHR,
    pub miss: sys::VkStridedDeviceAddressRegionKHR,
    pub hit: sys::VkStridedDeviceAddressRegionKHR,
    pub callable: sys::VkStridedDeviceAddressRegionKHR,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

/// Rests in `COLOR_ATTACHMENT_OPTIMAL` once initialized.
pub struct MsaaAttachment {
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    pub view: sys::ImageView,
    pub initialized: std::sync::atomic::AtomicBool,
}

pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// In attachment order; owned by and destroyed with this target.
    pub colors: Vec<TextureHandle>,
    /// Resolved into `colors`; empty without MSAA.
    pub msaa: Vec<MsaaAttachment>,
    pub depth_format: Option<DepthFormat>,
    pub depth_image: Option<sys::Image>,
    pub depth_memory: Option<sys::DeviceMemory>,
    pub depth_view: Option<sys::ImageView>,
    /// True once a pass left depth in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` with
    /// defined contents; false while it rests in `UNDEFINED`.
    pub depth_initialized: std::sync::atomic::AtomicBool,
    /// Legacy `render_to_target` path.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "read by the legacy render_to_target path")
    )]
    pub command_buffer: sys::CommandBuffer,
}

/// Created/destroyed as one unit so no view leaks. `sampled` covers all mips;
/// `storage[mip]` one mip, storage images only.
#[derive(Debug, Clone)]
pub struct TextureViews {
    pub sampled: sys::ImageView,
    pub storage: Vec<sys::ImageView>,
}

impl TextureViews {
    /// # Safety
    /// `device` created the views, no pending work references them, and `self` is
    /// not used afterwards.
    pub unsafe fn destroy_all(&self, device: &sys::Device) {
        unsafe {
            device.destroy_image_view(self.sampled);
            for &view in &self.storage {
                device.destroy_image_view(view);
            }
        }
    }
}

pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    pub views: TextureViews,
    pub mip_levels: u32,
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    /// UAV slots by mip level; empty for sampled-only textures.
    pub storage_indices: Vec<u32>,
    /// SRV slot covering all mips, if any.
    pub sampled_bindless_index: Option<u32>,
    /// One layout shared by every mip level.
    pub current_layout: AtomicI32,
    /// Storage images must never transition to `SHADER_READ_ONLY_OPTIMAL`
    /// (VUID-VkImageMemoryBarrier2-oldLayout-01211); they settle in `GENERAL`.
    pub is_storage_image: bool,
    /// Heap slot; `memory` is the shared heap block.
    pub heap_slot: Option<super::super::image_heap::Slot>,
    /// External owner; when set, this state does not destroy image/memory.
    pub external_owner: Option<std::sync::Arc<super::state::ExternalImageOwner>>,
    pub debug_name: Mutex<Option<String>>,
}

impl TextureState {
    /// All transitions use this range: the image keeps a single layout.
    pub const fn full_range() -> sys::VkImageSubresourceRange {
        sys::VkImageSubresourceRange {
            aspectMask: sys::ImageAspect::COLOR.bits(),
            baseMipLevel: 0,
            levelCount: sys::VK_REMAINING_MIP_LEVELS,
            baseArrayLayer: 0,
            layerCount: 1,
        }
    }

    pub fn mip_extent(&self, mip_level: u32) -> Option<(u32, u32)> {
        (mip_level < self.mip_levels).then(|| {
            (
                (self.width >> mip_level).max(1),
                (self.height >> mip_level).max(1),
            )
        })
    }

    /// UAV of that mip, or the SRV at mip 0 when there are no storage slots.
    pub fn bindless_slot(&self, mip_level: u32) -> Option<u32> {
        let storage = usize::try_from(mip_level)
            .ok()
            .and_then(|level| self.storage_indices.get(level).copied());
        storage.or(if mip_level == 0 {
            self.sampled_bindless_index
        } else {
            None
        })
    }

    /// Storage and dual-access images settle in `GENERAL` (sampled descriptor
    /// layout; `SHADER_READ_ONLY_OPTIMAL` would violate
    /// VUID-VkImageMemoryBarrier2-oldLayout-01211); sampled-only images settle in
    /// `SHADER_READ_ONLY_OPTIMAL`.
    pub const fn settled_shader_read_layout(&self) -> sys::VkImageLayout {
        if self.is_storage_image {
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        } else {
            sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        }
    }

    pub fn image_layout(&self) -> sys::VkImageLayout {
        sys::VkImageLayout::from_raw(self.current_layout.load(Ordering::Relaxed))
            .unwrap_or(sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED)
    }

    pub fn set_image_layout(&self, layout: sys::VkImageLayout) {
        self.current_layout.store(layout as i32, Ordering::Relaxed);
    }
}

pub struct SamplerState {
    pub device_handle: DeviceHandle,
    pub sampler: sys::Sampler,
    pub bindless_index: Option<u32>,
}

pub struct AccelState {
    pub device_handle: DeviceHandle,
    pub kind: sys::VkAccelerationStructureTypeKHR,
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    pub as_handle: sys::AccelerationStructureHandle,
    pub device_address: u64,
    pub bindless_index: Option<u32>,
    pub scratch: sys::Buffer,
    pub scratch_memory: sys::DeviceMemory,
    pub max_primitives: u32,
}

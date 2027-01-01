use super::super::super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::types::{DepthFormat, TextureFormat};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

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
    /// Task (amplification) stage present; mesh dispatch counts are
    /// task workgroups then, mesh workgroups otherwise, and the two
    /// have separate device ceilings.
    pub has_task: bool,
    /// Interleaved vertex stride of binding 0; `0` when the pipeline
    /// declares no vertex attributes (mesh pipelines included), so
    /// draw-range validation needs no vertex buffer then.
    pub vertex_stride: u32,
    /// Depth-format variants of a pipeline created without depth state.
    /// Dynamic rendering requires the pipeline depth/stencil formats to
    /// match the pass attachments, so a no-depth pipeline used over a
    /// depth target binds the variant for that format (test/write off)
    /// instead of the main pipeline (formats `UNDEFINED`).
    pub depth_variants: Vec<(DepthFormat, sys::Pipeline)>,
}

impl PipelineState {
    /// Pipeline compatible with a pass depth attachment of `format`.
    pub fn pipeline_for_depth(&self, format: Option<DepthFormat>) -> sys::Pipeline {
        format
            .and_then(|format| {
                self.depth_variants
                    .iter()
                    .find(|(variant, _)| *variant == format)
                    .map(|(_, pipeline)| *pipeline)
            })
            .unwrap_or(self.pipeline)
    }

    /// Destroys the main pipeline and every depth variant.
    ///
    /// # Safety
    /// No command buffer may still reference these pipelines.
    pub unsafe fn destroy_pipelines(&self, device: &sys::Device) {
        unsafe {
            if self.pipeline != sys::Pipeline::NULL {
                device.destroy_pipeline(self.pipeline);
            }
            for (_, variant) in &self.depth_variants {
                if *variant != sys::Pipeline::NULL {
                    device.destroy_pipeline(*variant);
                }
            }
        }
    }
}

/// Every depth format a render target can carry; no-depth pipelines get a
/// variant for each.
pub const ALL_DEPTH_FORMATS: [DepthFormat; 5] = [
    DepthFormat::Depth16Unorm,
    DepthFormat::Depth24Plus,
    DepthFormat::Depth24PlusStencil8,
    DepthFormat::Depth32Float,
    DepthFormat::Depth32FloatStencil8,
];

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
    /// Legacy `render_to_target` path; recycled on deferred destroy.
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
    /// One layout shared by every mip level. External planes each hold
    /// their own cell (layouts are aspect-scoped), shared with the owner
    /// so the release barrier names the real `oldLayout`.
    pub current_layout: Arc<AtomicI32>,
    /// Aspect this state addresses: `COLOR` normally, `PLANE_0/1/2` for an
    /// external multiplanar plane (barriers with `COLOR` are invalid there).
    pub aspect_mask: sys::ImageAspect,
    /// Storage images must never transition to `SHADER_READ_ONLY_OPTIMAL`
    /// (VUID-VkImageMemoryBarrier2-oldLayout-01211); they settle in `GENERAL`.
    pub is_storage_image: bool,
    /// Heap slot; `memory` is the shared heap block.
    pub heap_slot: Option<super::super::image_heap::Slot>,
    /// External owner; when set, this state does not destroy image/memory.
    pub external_owner: Option<std::sync::Arc<super::state::ExternalImageOwner>>,
    pub debug_name: Mutex<Option<String>>,
    /// Creation flags; `COPY_SRC` is what put `TRANSFER_SRC` in the
    /// image usage, so copy-source validation reads it from here.
    /// External planes and swapchain images carry `empty()` (their
    /// usage is not plumbed through / has no `TRANSFER_SRC`), which
    /// rejects them as copy sources.
    pub flags: crate::types::TextureFlags,
}

impl TextureState {
    /// Full range of a plain color image.
    pub const fn full_range() -> sys::VkImageSubresourceRange {
        Self::range_for_aspect(sys::ImageAspect::COLOR)
    }

    pub const fn range_for_aspect(aspect_mask: sys::ImageAspect) -> sys::VkImageSubresourceRange {
        sys::VkImageSubresourceRange {
            aspectMask: aspect_mask.bits(),
            baseMipLevel: 0,
            levelCount: sys::VK_REMAINING_MIP_LEVELS,
            baseArrayLayer: 0,
            layerCount: 1,
        }
    }

    /// Transition range for this state (plane aspect for external planes).
    pub const fn range(&self) -> sys::VkImageSubresourceRange {
        Self::range_for_aspect(self.aspect_mask)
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
    /// BLAS creation ceilings the build must stay within; `0` for a
    /// TLAS (its count ceiling is `max_primitives` = max instances).
    pub max_vertices: u32,
    pub vertex_stride: u32,
    /// AS + scratch allocation bytes, for retained-pressure estimates.
    pub estimated_bytes: u64,
}

//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{
    self, FrameSync, LogicalDevice, MAX_FRAMES_IN_FLIGHT, SharedTextureTable, SurfaceState,
};
use super::super::utils::{depth_aspect_mask, depth_format_to_vk, find_memory_type};
use super::super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use crate::types::{DepthFormat, SurfaceAlphaMode, SurfaceFormatPreference, TextureFormat};
use anyhow::{Context, Result};

use std::collections::HashMap;

use super::present::{
    alloc_and_record_compute_present_cbs, alloc_and_record_prep_cbs,
    alloc_and_record_render_present_cbs,
};
use super::registry::{register_surface_texture, unregister_swapchain_texture};

pub(super) struct PresentCommandBuffers {
    pub(super) prep: Vec<sys::CommandBuffer>,
    pub(super) compute_present: Vec<sys::CommandBuffer>,
    pub(super) render_present: Vec<sys::CommandBuffer>,
}

#[derive(Clone, Copy)]
pub(super) struct DepthAttachment {
    pub(super) image: sys::Image,
    pub(super) memory: sys::DeviceMemory,
    pub(super) view: sys::ImageView,
}

/// Immediate teardown of unpublished frame-sync objects (never submitted).
pub(super) fn destroy_frame_sync(logical_device: &LogicalDevice, frame_sync: Vec<FrameSync>) {
    for frame in frame_sync {
        logical_device
            .free_device_cmd_buffers_now(&[frame.command_buffer, frame.copy_command_buffer]);
        unsafe {
            logical_device
                .device
                .destroy_semaphore(frame.image_available_semaphore);
            logical_device
                .device
                .destroy_semaphore(frame.work_done_semaphore);
            logical_device
                .device
                .destroy_semaphore(frame.render_finished_semaphore);
            logical_device.device.destroy_fence(frame.in_flight_fence);
        }
    }
}

/// Immediate teardown of an unpublished depth attachment.
pub(super) fn destroy_depth_attachment(logical_device: &LogicalDevice, depth: DepthAttachment) {
    unsafe {
        logical_device.device.destroy_image_view(depth.view);
        logical_device.device.destroy_image(depth.image);
        logical_device.device.free_memory(depth.memory);
    }
}

pub(super) struct RecreatedSwapchain {
    pub(super) swapchain: sys::Swapchain,
    pub(super) images: Vec<sys::Image>,
    pub(super) image_views: Vec<sys::ImageView>,
    pub(super) command_buffers: PresentCommandBuffers,
    pub(super) texture_handles: Vec<TextureHandle>,
    pub(super) extent: sys::VkExtent2D,
    pub(super) depth: Option<DepthAttachment>,
}

impl RecreatedSwapchain {
    pub(super) fn apply_to(self, surface_state: &mut SurfaceState) {
        surface_state.swapchain = self.swapchain;
        surface_state.swapchain_images = self.images;
        surface_state.swapchain_image_views = self.image_views;
        surface_state.swapchain_prep_command_buffers = self.command_buffers.prep;
        surface_state.swapchain_compute_present_command_buffers =
            self.command_buffers.compute_present;
        surface_state.swapchain_render_present_command_buffers =
            self.command_buffers.render_present;
        surface_state.swapchain_texture_handles = self.texture_handles;
        surface_state.width = self.extent.width;
        surface_state.height = self.extent.height;
        surface_state.current_frame = 0;
        surface_state.current_image_index = None;
        surface_state.current_texture_handle = None;
        surface_state.depth_image = self.depth.map(|d| d.image);
        surface_state.depth_memory = self.depth.map(|d| d.memory);
        surface_state.depth_view = self.depth.map(|d| d.view);
        surface_state.present_mode_dirty = false;
        surface_state.pending_acquire_count = 0;
        surface_state.pending_swapchain_returns.clear();
    }
}

pub(super) fn matches_preference(
    candidate: sys::KnownSurfaceFormat,
    preference: SurfaceFormatPreference,
) -> bool {
    let srgb_encoded =
        candidate.color_space == sys::VkColorSpaceKHR::COLOR_SPACE_SRGB_NONLINEAR_KHR;
    match preference {
        SurfaceFormatPreference::Auto => matches!(
            candidate.format,
            sys::VkFormat::FORMAT_B8G8R8A8_SRGB
                | sys::VkFormat::FORMAT_B8G8R8A8_UNORM
                | sys::VkFormat::FORMAT_R8G8B8A8_SRGB
                | sys::VkFormat::FORMAT_R8G8B8A8_UNORM
        ),
        SurfaceFormatPreference::NonSrgb => {
            srgb_encoded
                && matches!(
                    candidate.format,
                    sys::VkFormat::FORMAT_B8G8R8A8_UNORM | sys::VkFormat::FORMAT_R8G8B8A8_UNORM
                )
        }
        SurfaceFormatPreference::Srgb => {
            srgb_encoded
                && matches!(
                    candidate.format,
                    sys::VkFormat::FORMAT_B8G8R8A8_SRGB | sys::VkFormat::FORMAT_R8G8B8A8_SRGB
                )
        }
        SurfaceFormatPreference::Hdr => {
            candidate.format == sys::VkFormat::FORMAT_R16G16B16A16_SFLOAT
                && candidate.color_space
                    == sys::VkColorSpaceKHR::COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
        }
    }
}

/// First preference match, then first 8-bit RGBA/BGRA, then first reported.
pub(super) fn select_surface_format(
    formats: &[sys::SurfaceFormat],
    preference: SurfaceFormatPreference,
) -> Result<sys::KnownSurfaceFormat> {
    let known = || formats.iter().filter_map(|f| f.known());
    known()
        .find(|f| matches_preference(*f, preference))
        .or_else(|| known().find(|f| matches_preference(*f, SurfaceFormatPreference::Auto)))
        .or_else(|| known().next())
        .context("No suitable surface format")
}

/// An explicit mode the surface lacks is an error.
pub(super) fn select_composite_alpha(
    supported: sys::CompositeAlpha,
    requested: SurfaceAlphaMode,
) -> Result<sys::CompositeAlpha> {
    let require = |flag: sys::CompositeAlpha| {
        supported
            .contains(flag)
            .then_some(flag)
            .with_context(|| format!("surface does not support {requested:?} composite alpha"))
    };
    match requested {
        SurfaceAlphaMode::Opaque => require(sys::CompositeAlpha::OPAQUE),
        SurfaceAlphaMode::PreMultiplied => require(sys::CompositeAlpha::PRE_MULTIPLIED),
        SurfaceAlphaMode::Auto => [
            sys::CompositeAlpha::OPAQUE,
            sys::CompositeAlpha::PRE_MULTIPLIED,
            sys::CompositeAlpha::POST_MULTIPLIED,
            sys::CompositeAlpha::INHERIT,
        ]
        .into_iter()
        .find(|flag| supported.contains(*flag))
        .context("surface reports no composite alpha mode"),
    }
}

/// Fixed extent, or 800x600 clamped to driver limits.
pub(super) fn initial_swapchain_extent(
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
) -> sys::VkExtent2D {
    if capabilities.currentExtent.width != u32::MAX {
        return capabilities.currentExtent;
    }
    sys::vk_plain!(sys::VkExtent2D {
        width: capabilities
            .minImageExtent
            .width
            .max(800)
            .min(capabilities.maxImageExtent.width),
        height: capabilities
            .minImageExtent
            .height
            .max(600)
            .min(capabilities.maxImageExtent.height)
    })
}

/// Above the driver minimum and the frame ring, within the driver maximum.
pub(super) fn swapchain_image_count(capabilities: &sys::VkSurfaceCapabilitiesKHR) -> u32 {
    let driver_max = if capabilities.maxImageCount > 0 {
        capabilities.maxImageCount
    } else {
        u32::MAX
    };
    (capabilities.minImageCount + 1)
        .max(sat_u32(MAX_FRAMES_IN_FLIGHT) + 1)
        .min(driver_max)
}

pub(super) fn swapchain_create_info(
    surface: sys::Surface,
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
    format: sys::KnownSurfaceFormat,
    extent: sys::VkExtent2D,
    present_mode: sys::VkPresentModeKHR,
    composite_alpha: sys::CompositeAlpha,
) -> sys::VkSwapchainCreateInfoKHR {
    sys::vk_struct!(sys::VkSwapchainCreateInfoKHR {
        surface: surface.raw(),
        minImageCount: swapchain_image_count(capabilities),
        imageFormat: format.format,
        imageColorSpace: format.color_space,
        imageExtent: extent,
        imageArrayLayers: 1,
        imageUsage: (sys::ImageUsage::COLOR_ATTACHMENT
            | sys::ImageUsage::STORAGE
            | sys::ImageUsage::TRANSFER_DST)
            .bits(),
        imageSharingMode: sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
        preTransform: capabilities.currentTransform,
        compositeAlpha: composite_alpha.bits(),
        presentMode: present_mode,
        clipped: 1
    })
}

pub(super) fn create_swapchain_image_views(
    device: &sys::Device,
    images: &[sys::Image],
    format: sys::VkFormat,
) -> Result<Vec<sys::ImageView>> {
    let mut views = Vec::with_capacity(images.len());
    for &image in images {
        let view_info = sys::vk_struct!(sys::VkImageViewCreateInfo {
            image: image.raw(),
            viewType: sys::VkImageViewType::IMAGE_VIEW_TYPE_2D,
            format: format,
            subresourceRange: sys::VkImageSubresourceRange {
                aspectMask: sys::ImageAspect::COLOR.bits(),
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1
            }
        });
        match unsafe { device.create_image_view(&view_info) } {
            Ok(view) => views.push(view),
            Err(error) => {
                for view in views {
                    unsafe { device.destroy_image_view(view) };
                }
                return Err(error).context("Failed to create swapchain image views");
            }
        }
    }
    Ok(views)
}

pub(super) fn create_frame_sync_slot(logical_device: &LogicalDevice) -> Result<FrameSync> {
    let semaphore_info = sys::vk_struct!(sys::VkSemaphoreCreateInfo {});
    let create_semaphore = |what: &'static str| {
        unsafe { logical_device.device.create_semaphore(&semaphore_info) }.context(what)
    };
    // Partial failure destroys the semaphores/fence created so far: the slot
    // is unpublished, so nothing can be submitted against them.
    let image_available_semaphore = create_semaphore("Failed to create image available semaphore")?;
    let render_finished_semaphore =
        match create_semaphore("Failed to create render finished semaphore") {
            Ok(semaphore) => semaphore,
            Err(error) => {
                unsafe {
                    logical_device
                        .device
                        .destroy_semaphore(image_available_semaphore);
                }
                return Err(error);
            }
        };
    let work_done_semaphore = match create_semaphore("Failed to create work-done semaphore") {
        Ok(semaphore) => semaphore,
        Err(error) => {
            unsafe {
                logical_device
                    .device
                    .destroy_semaphore(image_available_semaphore);
                logical_device
                    .device
                    .destroy_semaphore(render_finished_semaphore);
            }
            return Err(error);
        }
    };
    let destroy_semaphores = || unsafe {
        logical_device
            .device
            .destroy_semaphore(image_available_semaphore);
        logical_device
            .device
            .destroy_semaphore(render_finished_semaphore);
        logical_device.device.destroy_semaphore(work_done_semaphore);
    };

    let fence_info = sys::vk_struct!(sys::VkFenceCreateInfo {});
    let in_flight_fence = match unsafe { logical_device.device.create_fence(&fence_info) }
        .context("Failed to create in-flight fence")
    {
        Ok(fence) => fence,
        Err(error) => {
            destroy_semaphores();
            return Err(error);
        }
    };

    let command_buffers = match logical_device
        .allocate_device_cmd_buffers(2)
        .context("Failed to allocate command buffers")
    {
        Ok(command_buffers) => command_buffers,
        Err(error) => {
            unsafe { logical_device.device.destroy_fence(in_flight_fence) };
            destroy_semaphores();
            return Err(error);
        }
    };
    let pair = (|| -> Result<(sys::CommandBuffer, sys::CommandBuffer)> {
        Ok((*command_buffers.at(0)?, *command_buffers.at(1)?))
    })();
    let (command_buffer, copy_command_buffer) = match pair {
        Ok(pair) => pair,
        Err(error) => {
            logical_device.free_device_cmd_buffers_now(&command_buffers);
            unsafe { logical_device.device.destroy_fence(in_flight_fence) };
            destroy_semaphores();
            return Err(error);
        }
    };

    Ok(FrameSync {
        command_buffer,
        copy_command_buffer,
        image_available_semaphore,
        work_done_semaphore,
        render_finished_semaphore,
        in_flight_fence,
        fence_pending: false,
        render_pass_submitted: false,
        frame_timeline_value: None,
        last_compute_timeline_value: 0,
        copy_timeline_value: None,
    })
}

pub(super) fn create_frame_sync(logical_device: &LogicalDevice) -> Result<Vec<FrameSync>> {
    let mut frame_sync = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
    for _ in 0..MAX_FRAMES_IN_FLIGHT {
        match create_frame_sync_slot(logical_device) {
            Ok(slot) => frame_sync.push(slot),
            Err(error) => {
                destroy_frame_sync(logical_device, frame_sync);
                return Err(error);
            }
        }
    }
    Ok(frame_sync)
}

pub(super) fn create_depth_attachment(
    instance: &sys::Instance,
    logical_device: &LogicalDevice,
    depth_format: DepthFormat,
    extent: sys::VkExtent2D,
) -> Result<DepthAttachment> {
    let vk_depth_format = depth_format_to_vk(depth_format);
    let depth_info = sys::vk_struct!(sys::VkImageCreateInfo {
        imageType: sys::VkImageType::IMAGE_TYPE_2D,
        format: vk_depth_format,
        extent: sys::vk_plain!(sys::VkExtent3D {
            width: extent.width,
            height: extent.height,
            depth: 1
        }),
        mipLevels: 1,
        arrayLayers: 1,
        samples: sys::SampleCount::TYPE_1.bits(),
        tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
        usage: sys::ImageUsage::DEPTH_STENCIL_ATTACHMENT.bits(),
        sharingMode: sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
        initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
    });

    let image = unsafe { logical_device.device.create_image(&depth_info) }
        .context("Failed to create surface depth image")?;

    // Partial failure destroys the image (and frees bound memory): the
    // attachment is unpublished and never submitted against.
    let mem_reqs = unsafe { logical_device.device.get_image_memory_requirements(image) };
    let memory_type = match find_memory_type(
        instance,
        logical_device.physical_device,
        mem_reqs.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .context("Failed to find memory type for surface depth buffer")
    {
        Ok(memory_type) => memory_type,
        Err(error) => {
            unsafe { logical_device.device.destroy_image(image) };
            return Err(error);
        }
    };

    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_reqs.size,
        memoryTypeIndex: memory_type
    });
    let memory = match unsafe { logical_device.device.allocate_memory(&alloc_info) }
        .context("Failed to allocate surface depth memory")
    {
        Ok(memory) => memory,
        Err(error) => {
            unsafe { logical_device.device.destroy_image(image) };
            return Err(error);
        }
    };

    if let Err(error) = unsafe { logical_device.device.bind_image_memory(image, memory, 0) }
        .context("Failed to bind surface depth memory")
    {
        unsafe {
            logical_device.device.destroy_image(image);
            logical_device.device.free_memory(memory);
        }
        return Err(error);
    }

    let view_info = sys::vk_struct!(sys::VkImageViewCreateInfo {
        image: image.raw(),
        viewType: sys::VkImageViewType::IMAGE_VIEW_TYPE_2D,
        format: vk_depth_format,
        subresourceRange: sys::VkImageSubresourceRange {
            aspectMask: (depth_aspect_mask(depth_format)).bits(),
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1
        }
    });
    let view = match unsafe { logical_device.device.create_image_view(&view_info) }
        .context("Failed to create surface depth view")
    {
        Ok(view) => view,
        Err(error) => {
            unsafe {
                logical_device.device.destroy_image(image);
                logical_device.device.free_memory(memory);
            }
            return Err(error);
        }
    };

    Ok(DepthAttachment {
        image,
        memory,
        view,
    })
}

pub(super) fn alloc_present_command_buffers(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<PresentCommandBuffers> {
    // A later set failing frees the earlier unsubmitted sets.
    let prep = alloc_and_record_prep_cbs(logical_device, swapchain_images)?;
    let compute_present =
        match alloc_and_record_compute_present_cbs(logical_device, swapchain_images) {
            Ok(command_buffers) => command_buffers,
            Err(error) => {
                logical_device.free_device_cmd_buffers_now(&prep);
                return Err(error);
            }
        };
    let render_present = match alloc_and_record_render_present_cbs(logical_device, swapchain_images)
    {
        Ok(command_buffers) => command_buffers,
        Err(error) => {
            logical_device.free_device_cmd_buffers_now(&prep);
            logical_device.free_device_cmd_buffers_now(&compute_present);
            return Err(error);
        }
    };
    Ok(PresentCommandBuffers {
        prep,
        compute_present,
        render_present,
    })
}

pub(super) fn register_swapchain_textures(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    images: &[sys::Image],
    format: sys::VkFormat,
    extent: sys::VkExtent2D,
) -> Result<Vec<TextureHandle>> {
    let ngpu_format =
        super::super::utils::vk_to_format(format).unwrap_or(TextureFormat::Bgra8UnormSrgb);
    let mut handles = Vec::with_capacity(images.len());
    for &image in images {
        match register_surface_texture(
            devices,
            textures,
            device_handle,
            image,
            format,
            ngpu_format,
            extent.width,
            extent.height,
        ) {
            Ok(handle) => handles.push(handle),
            Err(error) => {
                // Entries registered so far must not orphan in the texture
                // table; unregistering destroys their views and reclaims
                // their bindless slots (the swapchain still owns the images).
                for handle in handles {
                    unregister_swapchain_texture(devices, textures, handle);
                }
                return Err(error);
            }
        }
    }
    Ok(handles)
}

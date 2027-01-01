//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, FrameSync, LogicalDevice, SharedTextureTable, SurfaceState};
use super::super::utils::{depth_aspect_mask, depth_format_to_vk, find_memory_type};
use super::super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::checked::CheckedAt;
use crate::types::{DepthFormat, PresentMode, TextureFormat};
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
    pub(super) format: sys::KnownSurfaceFormat,
    pub(super) texture_format: TextureFormat,
    pub(super) composite_alpha: sys::CompositeAlpha,
    pub(super) present_mode: sys::VkPresentModeKHR,
    pub(super) requested_present_mode: PresentMode,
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
        surface_state.format = self.format.format;
        surface_state.texture_format = self.texture_format;
        surface_state.color_space = self.format.color_space;
        surface_state.composite_alpha = self.composite_alpha;
        surface_state.present_mode = self.present_mode;
        surface_state.requested_present_mode = self.requested_present_mode;
        surface_state.current_frame = 0;
        surface_state.current_image_index = None;
        surface_state.acquired_frame_slot = None;
        surface_state.present_attempted = false;
        surface_state.current_texture_handle = None;
        surface_state.depth_image = self.depth.map(|d| d.image);
        surface_state.depth_memory = self.depth.map(|d| d.memory);
        surface_state.depth_view = self.depth.map(|d| d.view);
        surface_state.pending_acquire_count = 0;
        surface_state.pending_swapchain_returns.clear();
        surface_state.suboptimal = false;
        surface_state.needs_recreate = false;
    }
}

/// Fixed extent if the platform reports one; otherwise the caller's
/// `initial_extent` clamped to driver limits, or `(0, 0)` when the
/// caller specified none. No size is invented: a zero extent takes
/// the occluded path and the first non-zero resize creates the
/// swapchain.
pub(super) fn initial_swapchain_extent(
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
    initial_extent: Option<(std::num::NonZeroU32, std::num::NonZeroU32)>,
) -> sys::VkExtent2D {
    if capabilities.currentExtent.width != u32::MAX {
        return capabilities.currentExtent;
    }
    let Some((width, height)) = initial_extent else {
        return sys::vk_plain!(sys::VkExtent2D {
            width: 0,
            height: 0
        });
    };
    sys::vk_plain!(sys::VkExtent2D {
        width: width
            .get()
            .max(capabilities.minImageExtent.width)
            .min(capabilities.maxImageExtent.width),
        height: height
            .get()
            .max(capabilities.minImageExtent.height)
            .min(capabilities.maxImageExtent.height)
    })
}

/// Above the driver minimum and the frame ring, within the driver
/// maximum (`maxImageCount == 0` means no driver limit). The ring
/// itself is not clamped to the image count: acquire blocks on the
/// WSI when every image is out, whatever the ring depth.
pub(super) fn swapchain_image_count(
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
    frames_in_flight: std::num::NonZeroU32,
) -> u32 {
    let driver_max = if capabilities.maxImageCount > 0 {
        capabilities.maxImageCount
    } else {
        u32::MAX
    };
    capabilities
        .minImageCount
        .saturating_add(1)
        .max(frames_in_flight.get().saturating_add(1))
        .min(driver_max)
}

#[expect(clippy::too_many_arguments)]
pub(super) fn swapchain_create_info(
    surface: sys::Surface,
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
    format: sys::KnownSurfaceFormat,
    extent: sys::VkExtent2D,
    present_mode: sys::VkPresentModeKHR,
    composite_alpha: sys::CompositeAlpha,
    usage: sys::ImageUsage,
    old_swapchain: sys::Swapchain,
    frames_in_flight: std::num::NonZeroU32,
) -> sys::VkSwapchainCreateInfoKHR {
    sys::vk_struct!(sys::VkSwapchainCreateInfoKHR {
        surface: surface.raw(),
        minImageCount: swapchain_image_count(capabilities, frames_in_flight),
        imageFormat: format.format,
        imageColorSpace: format.color_space,
        imageExtent: extent,
        imageArrayLayers: 1,
        imageUsage: usage.bits(),
        imageSharingMode: sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
        preTransform: capabilities.currentTransform,
        compositeAlpha: composite_alpha.bits(),
        presentMode: present_mode,
        clipped: 1,
        oldSwapchain: old_swapchain.raw()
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

pub(super) fn create_frame_sync(
    logical_device: &LogicalDevice,
    frames_in_flight: std::num::NonZeroU32,
) -> Result<Vec<FrameSync>> {
    let count =
        usize::try_from(frames_in_flight.get()).context("frames_in_flight does not fit usize")?;
    let mut frame_sync = Vec::new();
    frame_sync
        .try_reserve_exact(count)
        .context("frames_in_flight too large for the frame ring")?;
    for _ in 0..count {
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

/// Registers swapchain images as storage textures, but only when the
/// swapchain was actually created with `STORAGE` usage; otherwise returns
/// no handles (the scratch texture is the compute write target either way).
#[expect(clippy::too_many_arguments)]
pub(super) fn register_swapchain_textures(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    images: &[sys::Image],
    format: sys::VkFormat,
    ngpu_format: TextureFormat,
    extent: sys::VkExtent2D,
    usage: sys::ImageUsage,
) -> Result<Vec<TextureHandle>> {
    if !usage.contains(sys::ImageUsage::STORAGE) {
        return Ok(Vec::new());
    }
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

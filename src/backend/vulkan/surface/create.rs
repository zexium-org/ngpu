//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, MAX_FRAMES_IN_FLIGHT, SharedTextureTable, SurfaceState};
use super::super::{DeviceHandle, SurfaceHandle};
use crate::backend::vulkan::sys;
use crate::types::SurfaceConfig;
use anyhow::{Context, Result};

use std::collections::HashMap;

use super::platform::create_platform_surface;
use super::swapchain::{
    alloc_present_command_buffers, create_depth_attachment, create_frame_sync,
    create_swapchain_image_views, initial_swapchain_extent, register_swapchain_textures,
    select_composite_alpha, select_surface_format, swapchain_create_info,
};

#[expect(clippy::too_many_arguments)]
pub(in crate::backend::vulkan) fn create(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    next_surface_handle: &mut SurfaceHandle,
    device_handle: DeviceHandle,
    window: &dyn raw_window_handle::HasWindowHandle,
    display: &dyn raw_window_handle::HasDisplayHandle,
    config: &SurfaceConfig,
) -> Result<SurfaceHandle> {
    let depth_format = config.depth_format;
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let physical_device = logical_device.physical_device;

    let surface = create_platform_surface(instance, window, display)?;

    let surface_loader = instance.clone();
    let capabilities = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
    }
    .context("Failed to get surface capabilities")?;
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
            .context("Failed to get surface formats")?;

    let format = select_surface_format(&formats, config.format_preference)?;
    let composite_alpha = select_composite_alpha(
        sys::CompositeAlpha::from_raw(capabilities.supportedCompositeAlpha),
        config.alpha_mode,
    )?;
    let present_mode = sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR;
    let extent = initial_swapchain_extent(&capabilities);
    let swapchain_info = swapchain_create_info(
        surface,
        &capabilities,
        format,
        extent,
        present_mode,
        composite_alpha,
    );

    let swapchain_loader = logical_device.device.clone();
    let swapchain = unsafe { swapchain_loader.create_swapchain(&swapchain_info) }
        .context("Failed to create swapchain")?;
    let swapchain_images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }
        .context("Failed to get swapchain images")?;
    let swapchain_image_views =
        create_swapchain_image_views(&logical_device.device, &swapchain_images, format.format)?;

    let frame_sync = create_frame_sync(logical_device)?;
    let depth = depth_format
        .map(|df| create_depth_attachment(instance, logical_device, df, extent))
        .transpose()?;

    let handle = *next_surface_handle;
    *next_surface_handle += 1;

    let command_buffers = alloc_present_command_buffers(logical_device, &swapchain_images)?;
    let swapchain_texture_handles = register_swapchain_textures(
        devices,
        textures,
        device_handle,
        &swapchain_images,
        format.format,
        extent,
    )?;

    surfaces.insert(
        handle,
        SurfaceState {
            device_handle,
            surface,
            swapchain,
            swapchain_images,
            swapchain_image_views,
            swapchain_prep_command_buffers: command_buffers.prep,
            swapchain_compute_present_command_buffers: command_buffers.compute_present,
            swapchain_render_present_command_buffers: command_buffers.render_present,
            swapchain_texture_handles,
            width: extent.width,
            height: extent.height,
            format: format.format,
            color_space: format.color_space,
            composite_alpha,
            suboptimal: false,
            present_mode,
            present_mode_dirty: false,
            current_frame: 0,
            current_image_index: None,
            frame_sync,
            depth_format,
            depth_image: depth.map(|d| d.image),
            depth_memory: depth.map(|d| d.memory),
            depth_view: depth.map(|d| d.view),
            scratch_texture_slots: (0..MAX_FRAMES_IN_FLIGHT).map(|_| None).collect(),
            current_texture_handle: None,
            frame_pending_gpu_commands: Vec::new(),
            pending_acquire_count: 0,
            pending_swapchain_returns: Vec::new(),
        },
    );

    tracing::info!(
        "Created surface {}x{} with {} images",
        extent.width,
        extent.height,
        swapchain_info.minImageCount
    );
    Ok(handle)
}

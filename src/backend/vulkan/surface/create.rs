//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{
    self, FrameSync, MAX_FRAMES_IN_FLIGHT, SharedTextureTable, SurfaceState,
};
use super::super::{DeviceHandle, SurfaceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::types::SurfaceConfig;
use anyhow::{Context, Result};

use std::collections::HashMap;

use super::platform::create_platform_surface;
use super::registry::unregister_swapchain_texture_with_device;
use super::swapchain::{
    DepthAttachment, alloc_present_command_buffers, create_depth_attachment, create_frame_sync,
    create_swapchain_image_views, destroy_depth_attachment, destroy_frame_sync,
    initial_swapchain_extent, register_swapchain_textures, select_composite_alpha,
    select_surface_format, swapchain_create_info,
};

/// Everything created so far for an unpublished surface. Any early return
/// tears it down in reverse order; the objects were never submitted against,
/// so immediate destruction is safe. Disarmed once `SurfaceState` owns them.
struct PartialSurface<'a> {
    armed: bool,
    instance: &'a sys::Instance,
    logical_device: &'a types::LogicalDevice,
    textures: &'a SharedTextureTable,
    surface: sys::Surface,
    swapchain: sys::Swapchain,
    image_views: Vec<sys::ImageView>,
    frame_sync: Vec<FrameSync>,
    depth: Option<DepthAttachment>,
    prep_command_buffers: Vec<sys::CommandBuffer>,
    compute_present_command_buffers: Vec<sys::CommandBuffer>,
    render_present_command_buffers: Vec<sys::CommandBuffer>,
    texture_handles: Vec<TextureHandle>,
}

impl Drop for PartialSurface<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for handle in std::mem::take(&mut self.texture_handles) {
            unregister_swapchain_texture_with_device(self.logical_device, self.textures, handle);
        }
        for command_buffers in [
            std::mem::take(&mut self.prep_command_buffers),
            std::mem::take(&mut self.compute_present_command_buffers),
            std::mem::take(&mut self.render_present_command_buffers),
        ] {
            self.logical_device
                .free_device_cmd_buffers_now(&command_buffers);
        }
        if let Some(depth) = self.depth.take() {
            destroy_depth_attachment(self.logical_device, depth);
        }
        destroy_frame_sync(self.logical_device, std::mem::take(&mut self.frame_sync));
        for view in std::mem::take(&mut self.image_views) {
            unsafe { self.logical_device.device.destroy_image_view(view) };
        }
        if !self.swapchain.is_null() {
            crate::backend::vulkan::utils::log_failed(
                unsafe { self.logical_device.device.destroy_swapchain(self.swapchain) },
                "destroy_swapchain",
            );
        }
        crate::backend::vulkan::utils::log_failed(
            unsafe { self.instance.destroy_surface(self.surface) },
            "destroy_surface",
        );
    }
}

impl<'a> PartialSurface<'a> {
    const fn new(
        instance: &'a sys::Instance,
        logical_device: &'a types::LogicalDevice,
        textures: &'a SharedTextureTable,
        surface: sys::Surface,
    ) -> Self {
        Self {
            armed: true,
            instance,
            logical_device,
            textures,
            surface,
            swapchain: sys::Swapchain::NULL,
            image_views: Vec::new(),
            frame_sync: Vec::new(),
            depth: None,
            prep_command_buffers: Vec::new(),
            compute_present_command_buffers: Vec::new(),
            render_present_command_buffers: Vec::new(),
            texture_handles: Vec::new(),
        }
    }
}

/// Returns `(capabilities, format, composite_alpha, extent)`.
fn query_swapchain_config(
    instance: &sys::Instance,
    physical_device: sys::PhysicalDevice,
    surface: sys::Surface,
    config: &SurfaceConfig,
) -> Result<(
    sys::VkSurfaceCapabilitiesKHR,
    sys::KnownSurfaceFormat,
    sys::CompositeAlpha,
    sys::VkExtent2D,
)> {
    let capabilities =
        unsafe { instance.get_physical_device_surface_capabilities(physical_device, surface) }
            .context("Failed to get surface capabilities")?;
    let formats = unsafe { instance.get_physical_device_surface_formats(physical_device, surface) }
        .context("Failed to get surface formats")?;
    let format = select_surface_format(&formats, config.format_preference)?;
    let composite_alpha = select_composite_alpha(
        sys::CompositeAlpha::from_raw(capabilities.supportedCompositeAlpha),
        config.alpha_mode,
    )?;
    let extent = initial_swapchain_extent(&capabilities);
    Ok((capabilities, format, composite_alpha, extent))
}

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
    let mut partial = PartialSurface::new(instance, logical_device, textures, surface);

    let (capabilities, format, composite_alpha, extent) =
        query_swapchain_config(instance, physical_device, surface, config)?;
    let present_mode = sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR;
    let swapchain_info = swapchain_create_info(
        surface,
        &capabilities,
        format,
        extent,
        present_mode,
        composite_alpha,
    );

    let swapchain_loader = logical_device.device.clone();
    partial.swapchain = unsafe { swapchain_loader.create_swapchain(&swapchain_info) }
        .context("Failed to create swapchain")?;
    let swapchain_images = unsafe { swapchain_loader.get_swapchain_images(partial.swapchain) }
        .context("Failed to get swapchain images")?;
    partial.image_views =
        create_swapchain_image_views(&logical_device.device, &swapchain_images, format.format)?;

    partial.frame_sync = create_frame_sync(logical_device)?;
    partial.depth = depth_format
        .map(|df| create_depth_attachment(instance, logical_device, df, extent))
        .transpose()?;

    let command_buffers = alloc_present_command_buffers(logical_device, &swapchain_images)?;
    partial.prep_command_buffers = command_buffers.prep;
    partial.compute_present_command_buffers = command_buffers.compute_present;
    partial.render_present_command_buffers = command_buffers.render_present;
    partial.texture_handles = register_swapchain_textures(
        devices,
        textures,
        device_handle,
        &swapchain_images,
        format.format,
        extent,
    )?;

    // Nothing fallible remains; move ownership into the published state.
    let handle = *next_surface_handle;
    *next_surface_handle += 1;
    let depth = partial.depth;
    let surface_state = SurfaceState {
        device_handle,
        surface: partial.surface,
        swapchain: partial.swapchain,
        swapchain_images,
        swapchain_image_views: std::mem::take(&mut partial.image_views),
        swapchain_prep_command_buffers: std::mem::take(&mut partial.prep_command_buffers),
        swapchain_compute_present_command_buffers: std::mem::take(
            &mut partial.compute_present_command_buffers,
        ),
        swapchain_render_present_command_buffers: std::mem::take(
            &mut partial.render_present_command_buffers,
        ),
        swapchain_texture_handles: std::mem::take(&mut partial.texture_handles),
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
        frame_sync: std::mem::take(&mut partial.frame_sync),
        depth_format,
        depth_image: depth.map(|d| d.image),
        depth_memory: depth.map(|d| d.memory),
        depth_view: depth.map(|d| d.view),
        scratch_texture_slots: (0..MAX_FRAMES_IN_FLIGHT).map(|_| None).collect(),
        current_texture_handle: None,
        frame_pending_gpu_commands: Vec::new(),
        pending_acquire_count: 0,
        pending_swapchain_returns: Vec::new(),
    };
    partial.armed = false;
    surfaces.insert(handle, surface_state);

    tracing::info!(
        "Created surface {}x{} with {} images",
        extent.width,
        extent.height,
        swapchain_info.minImageCount
    );
    Ok(handle)
}

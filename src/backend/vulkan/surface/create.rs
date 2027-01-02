//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, FrameSync, SharedTextureTable, SurfaceState};
use super::super::{DeviceHandle, SurfaceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::types::SurfaceDesc;
use anyhow::{Context, Result};

use std::collections::HashMap;

use super::platform::create_platform_surface;
use super::registry::unregister_swapchain_texture_with_device;
use super::select::{
    pick_vk_present_mode, select_composite_alpha, select_surface_format, selectable_texture_format,
    swapchain_usage,
};
use super::swapchain::{
    DepthAttachment, alloc_present_command_buffers, create_depth_attachment, create_frame_sync,
    create_swapchain_image_views, destroy_depth_attachment, destroy_frame_sync,
    initial_swapchain_extent, register_swapchain_textures, swapchain_create_info,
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

struct SwapchainConfig {
    capabilities: sys::VkSurfaceCapabilitiesKHR,
    format: sys::KnownSurfaceFormat,
    texture_format: crate::types::TextureFormat,
    composite_alpha: sys::CompositeAlpha,
    extent: sys::VkExtent2D,
    present_mode: sys::VkPresentModeKHR,
    usage: sys::ImageUsage,
}

/// Resolves the creation config against reported capabilities, including
/// the initial present mode (`Mailbox`/`Auto` fall back to FIFO,
/// `Immediate` unsupported is an error here, not a later recreation).
fn query_swapchain_config(
    instance: &sys::Instance,
    physical_device: sys::PhysicalDevice,
    surface: sys::Surface,
    config: &SurfaceDesc<'_>,
) -> Result<SwapchainConfig> {
    let capabilities =
        unsafe { instance.get_physical_device_surface_capabilities(physical_device, surface) }
            .context("Failed to get surface capabilities")?;
    let formats = unsafe { instance.get_physical_device_surface_formats(physical_device, surface) }
        .context("Failed to get surface formats")?;
    let present_modes =
        unsafe { instance.get_physical_device_surface_present_modes(physical_device, surface) }
            .context("Failed to get present modes")?;
    let format = select_surface_format(&formats, config.format_preference)?;
    let texture_format = selectable_texture_format(format)
        .context("selected surface format is not representable as a TextureFormat")?;
    let composite_alpha = select_composite_alpha(
        sys::CompositeAlpha::from_raw(capabilities.supportedCompositeAlpha),
        config.alpha_mode,
    )?;
    Ok(SwapchainConfig {
        extent: initial_swapchain_extent(&capabilities, config.initial_extent),
        present_mode: pick_vk_present_mode(config.present_mode, &present_modes)?,
        usage: swapchain_usage(&capabilities)?,
        capabilities,
        format,
        texture_format,
        composite_alpha,
    })
}

/// Present runs on the graphics queue; if its family cannot present to
/// this surface, fail explicitly at creation (the caller's guard destroys
/// the surface) instead of at the first queue-present. A dedicated
/// present queue family is the next step if such devices must work.
fn check_present_support(
    instance: &sys::Instance,
    logical_device: &types::LogicalDevice,
    surface: sys::Surface,
) -> Result<()> {
    let present_supported = unsafe {
        instance.get_physical_device_surface_support(
            logical_device.physical_device,
            logical_device.queue_family,
            surface,
        )
    }
    .context("Failed to query surface present support")?;
    anyhow::ensure!(
        present_supported,
        "graphics queue family {} cannot present to this surface; \
         a dedicated present queue is not yet supported",
        logical_device.queue_family
    );
    Ok(())
}

/// Creates the swapchain and its image views under the partial guard.
fn create_initial_swapchain(
    partial: &mut PartialSurface<'_>,
    logical_device: &types::LogicalDevice,
    swapchain_info: &sys::VkSwapchainCreateInfoKHR,
    format: sys::VkFormat,
) -> Result<Vec<sys::Image>> {
    let swapchain_loader = logical_device.device.clone();
    partial.swapchain = unsafe { swapchain_loader.create_swapchain(swapchain_info) }
        .context("Failed to create swapchain")?;
    let swapchain_images = unsafe { swapchain_loader.get_swapchain_images(partial.swapchain) }
        .context("Failed to get swapchain images")?;
    partial.image_views =
        create_swapchain_image_views(&logical_device.device, &swapchain_images, format)?;
    Ok(swapchain_images)
}

/// Creates the initial swapchain unless the extent is zero (minimized /
/// not yet sized): `vkCreateSwapchainKHR` rejects zero extents, so an
/// occluded surface publishes without one and the first non-zero resize
/// creates it (`oldSwapchain` null). Returns whether occluded, the
/// swapchain images, and the requested minimum image count.
fn create_swapchain_unless_occluded(
    partial: &mut PartialSurface<'_>,
    logical_device: &types::LogicalDevice,
    surface: sys::Surface,
    resolved: &SwapchainConfig,
    frames_in_flight: std::num::NonZeroU32,
) -> Result<(bool, Vec<sys::Image>, u32)> {
    let swapchain_info = swapchain_create_info(
        surface,
        &resolved.capabilities,
        resolved.format,
        resolved.extent,
        resolved.present_mode,
        resolved.composite_alpha,
        resolved.usage,
        sys::Swapchain::NULL,
        frames_in_flight,
    );
    let occluded = resolved.extent.width == 0 || resolved.extent.height == 0;
    let swapchain_images = if occluded {
        Vec::new()
    } else {
        create_initial_swapchain(
            partial,
            logical_device,
            &swapchain_info,
            resolved.format.format,
        )?
    };
    Ok((occluded, swapchain_images, swapchain_info.minImageCount))
}

/// One empty scratch-texture slot per frame in flight.
fn scratch_texture_slots(
    frames_in_flight: std::num::NonZeroU32,
) -> Result<Vec<Option<types::ScratchTextureSlot>>> {
    let count =
        usize::try_from(frames_in_flight.get()).context("frames_in_flight does not fit usize")?;
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(count)
        .context("frames_in_flight too large for the scratch ring")?;
    slots.resize_with(count, || None);
    Ok(slots)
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
    config: &SurfaceDesc<'_>,
) -> Result<SurfaceHandle> {
    let depth_format = config.depth_format;
    let frames_in_flight = config.resolved_frames_in_flight();
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let physical_device = logical_device.physical_device;

    let surface = create_platform_surface(instance, window, display)?;
    let mut partial = PartialSurface::new(instance, logical_device, textures, surface);

    check_present_support(instance, logical_device, surface)?;

    let resolved = query_swapchain_config(instance, physical_device, surface, config)?;
    let (format, extent) = (resolved.format, resolved.extent);
    // `surface_size` reports a zero extent, so the API starts occluded;
    // only frame sync exists until the first non-zero resize.
    let (occluded, swapchain_images, min_image_count) = create_swapchain_unless_occluded(
        &mut partial,
        logical_device,
        surface,
        &resolved,
        frames_in_flight,
    )?;

    partial.frame_sync = create_frame_sync(logical_device, frames_in_flight)?;
    if !occluded {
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
            resolved.texture_format,
            extent,
            resolved.usage,
        )?;
    }

    let scratch_texture_slots = scratch_texture_slots(frames_in_flight)?;

    // Nothing fallible remains; move ownership into the published state.
    let handle = SurfaceHandle::alloc(next_surface_handle);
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
        texture_format: resolved.texture_format,
        color_space: format.color_space,
        composite_alpha: resolved.composite_alpha,
        format_preference: config.format_preference,
        alpha_mode: config.alpha_mode,
        requested_present_mode: config.present_mode,
        suboptimal: false,
        needs_recreate: occluded,
        present_mode: resolved.present_mode,
        frames_in_flight,
        current_frame: 0,
        current_image_index: None,
        acquired_frame_slot: None,
        present_attempted: false,
        frame_sync: std::mem::take(&mut partial.frame_sync),
        depth_format,
        depth_image: depth.map(|d| d.image),
        depth_memory: depth.map(|d| d.memory),
        depth_view: depth.map(|d| d.view),
        scratch_texture_slots,
        current_texture_handle: None,
        frame_pending_gpu_commands: Vec::new(),
        pending_acquire_count: 0,
        pending_swapchain_returns: Vec::new(),
        debug_name: None,
    };
    partial.armed = false;
    surfaces.insert(handle, surface_state);

    tracing::info!(
        "Created surface {}x{} with {} images",
        extent.width,
        extent.height,
        min_image_count
    );
    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::{initial_swapchain_extent, sys};
    use std::num::NonZeroU32;

    fn capabilities(
        current: (u32, u32),
        min: (u32, u32),
        max: (u32, u32),
    ) -> sys::VkSurfaceCapabilitiesKHR {
        sys::VkSurfaceCapabilitiesKHR {
            currentExtent: sys::vk_plain!(sys::VkExtent2D {
                width: current.0,
                height: current.1
            }),
            minImageExtent: sys::vk_plain!(sys::VkExtent2D {
                width: min.0,
                height: min.1
            }),
            maxImageExtent: sys::vk_plain!(sys::VkExtent2D {
                width: max.0,
                height: max.1
            }),
            ..Default::default()
        }
    }

    fn extent(caps: &sys::VkSurfaceCapabilitiesKHR, initial: Option<(u32, u32)>) -> (u32, u32) {
        let initial = initial.map(|(w, h)| {
            (
                NonZeroU32::new(w).expect("non-zero width"),
                NonZeroU32::new(h).expect("non-zero height"),
            )
        });
        let extent = initial_swapchain_extent(caps, initial);
        (extent.width, extent.height)
    }

    #[test]
    fn initial_extent_fixed_current_wins() {
        let caps = capabilities((1024, 768), (1, 1), (4096, 4096));
        assert_eq!(extent(&caps, None), (1024, 768));
        assert_eq!(extent(&caps, Some((800, 600))), (1024, 768));
        // A fixed zero extent stays zero (occluded), never invented.
        let caps = capabilities((0, 0), (1, 1), (4096, 4096));
        assert_eq!(extent(&caps, Some((800, 600))), (0, 0));
    }

    #[test]
    fn initial_extent_unspecified_is_zero() {
        let caps = capabilities((u32::MAX, u32::MAX), (1, 1), (4096, 4096));
        assert_eq!(extent(&caps, None), (0, 0));
    }

    #[test]
    fn initial_extent_specified_is_clamped() {
        let caps = capabilities((u32::MAX, u32::MAX), (320, 200), (1920, 1080));
        assert_eq!(extent(&caps, Some((800, 600))), (800, 600));
        assert_eq!(extent(&caps, Some((100, 50))), (320, 200));
        assert_eq!(extent(&caps, Some((4000, 3000))), (1920, 1080));
    }
}

//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, SharedTextureTable, SurfaceState};
use super::super::{DeviceHandle, SurfaceHandle};
use crate::backend::vulkan::sys;
use crate::handle_map::HandleMapExt;
use crate::types::{PresentMode, TextureFormat};
use anyhow::{Context, Result};

use std::collections::HashMap;

use super::registry::unregister_swapchain_texture;
use super::select::{
    pick_vk_present_mode, select_composite_alpha, select_surface_format, selectable_texture_format,
    swapchain_usage,
};
use super::swapchain::{
    DepthAttachment, PresentCommandBuffers, RecreatedSwapchain, alloc_present_command_buffers,
    create_depth_attachment, create_swapchain_image_views, destroy_depth_attachment,
    register_swapchain_textures, swapchain_create_info,
};

pub(super) fn clamp_swapchain_extent(
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
    width: u32,
    height: u32,
) -> sys::VkExtent2D {
    sys::vk_plain!(sys::VkExtent2D {
        width: width.clamp(
            capabilities.minImageExtent.width,
            capabilities.maxImageExtent.width,
        ),
        height: height.clamp(
            capabilities.minImageExtent.height,
            capabilities.maxImageExtent.height,
        )
    })
}

/// Caller must have waited for the device to be idle.
fn release_swapchain_resources(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    surface_state: &mut SurfaceState,
    logical_device: &types::LogicalDevice,
) {
    unsafe {
        if let Some(depth_view) = surface_state.depth_view.take() {
            logical_device.device.destroy_image_view(depth_view);
        }
        if let Some(depth_image) = surface_state.depth_image.take() {
            logical_device.device.destroy_image(depth_image);
        }
        if let Some(depth_memory) = surface_state.depth_memory.take() {
            logical_device.device.free_memory(depth_memory);
        }
    }

    surface_state.current_texture_handle = None;
    for cbs in [
        std::mem::take(&mut surface_state.swapchain_prep_command_buffers),
        std::mem::take(&mut surface_state.swapchain_compute_present_command_buffers),
        std::mem::take(&mut surface_state.swapchain_render_present_command_buffers),
    ] {
        logical_device.free_device_cmd_buffers_now(&cbs);
    }
    for texture_handle in std::mem::take(&mut surface_state.swapchain_texture_handles) {
        unregister_swapchain_texture(devices, textures, texture_handle);
    }

    let empty_slots = (0..surface_state.frames_in_flight.get())
        .map(|_| None)
        .collect();
    for slot in std::mem::replace(&mut surface_state.scratch_texture_slots, empty_slots)
        .into_iter()
        .flatten()
    {
        unregister_swapchain_texture(devices, textures, slot.texture_handle);
        unsafe {
            logical_device.device.destroy_image(slot.image);
            logical_device.device.free_memory(slot.memory);
        }
    }

    for view in surface_state.swapchain_image_views.drain(..) {
        unsafe { logical_device.device.destroy_image_view(view) };
    }
}

/// New swapchain resources built beside the live ones. Any failure before
/// the swap destroys only these; the published surface keeps its old
/// resources. (Creating the new swapchain retires the old one at the WSI
/// level, so a failure after that point leaves the old state intact for a
/// retry but its images can no longer be acquired.)
struct NewSwapchain<'a> {
    armed: bool,
    logical_device: &'a types::LogicalDevice,
    devices: &'a HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &'a SharedTextureTable,
    swapchain: sys::Swapchain,
    images: Vec<sys::Image>,
    image_views: Vec<sys::ImageView>,
    command_buffers: Option<PresentCommandBuffers>,
    texture_handles: Vec<super::super::TextureHandle>,
    depth: Option<DepthAttachment>,
}

impl Drop for NewSwapchain<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for handle in std::mem::take(&mut self.texture_handles) {
            unregister_swapchain_texture(self.devices, self.textures, handle);
        }
        if let Some(command_buffers) = self.command_buffers.take() {
            for cbs in [
                command_buffers.prep,
                command_buffers.compute_present,
                command_buffers.render_present,
            ] {
                self.logical_device.free_device_cmd_buffers_now(&cbs);
            }
        }
        if let Some(depth) = self.depth.take() {
            destroy_depth_attachment(self.logical_device, depth);
        }
        for view in std::mem::take(&mut self.image_views) {
            unsafe { self.logical_device.device.destroy_image_view(view) };
        }
        if !self.swapchain.is_null() {
            crate::backend::vulkan::utils::log_failed(
                unsafe { self.logical_device.device.destroy_swapchain(self.swapchain) },
                "destroy_swapchain",
            );
        }
    }
}

struct ResizeTarget {
    capabilities: sys::VkSurfaceCapabilitiesKHR,
    device_handle: DeviceHandle,
    surface: sys::Surface,
    old_swapchain: sys::Swapchain,
    depth_format: Option<crate::types::DepthFormat>,
    extent: sys::VkExtent2D,
    format: sys::KnownSurfaceFormat,
    texture_format: TextureFormat,
    composite_alpha: sys::CompositeAlpha,
    present_mode: sys::VkPresentModeKHR,
    requested_present_mode: PresentMode,
    usage: sys::ImageUsage,
    frames_in_flight: std::num::NonZeroU32,
    unchanged: bool,
}

/// Revalidates format/alpha/present-mode against fresh capabilities;
/// `present_mode` overrides the stored request (present-mode change).
fn resolve_resize_target(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
    width: u32,
    height: u32,
    present_mode: Option<PresentMode>,
) -> Result<ResizeTarget> {
    let surface_state = surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let logical_device = devices
        .get(&surface_state.device_handle)
        .context("Surface's device is invalid")?;
    let surface = surface_state.surface;
    let capabilities = unsafe {
        instance.get_physical_device_surface_capabilities(logical_device.physical_device, surface)
    }
    .context("Failed to get surface capabilities")?;
    let formats = unsafe {
        instance.get_physical_device_surface_formats(logical_device.physical_device, surface)
    }
    .context("Failed to get surface formats")?;
    let present_modes = unsafe {
        instance.get_physical_device_surface_present_modes(logical_device.physical_device, surface)
    }
    .context("Failed to get present modes")?;

    let format = select_surface_format(&formats, surface_state.format_preference)?;
    let texture_format = selectable_texture_format(format)
        .context("selected surface format is not representable as a TextureFormat")?;
    let composite_alpha = select_composite_alpha(
        sys::CompositeAlpha::from_raw(capabilities.supportedCompositeAlpha),
        surface_state.alpha_mode,
    )?;
    let requested_present_mode = present_mode.unwrap_or(surface_state.requested_present_mode);
    let vk_present_mode = pick_vk_present_mode(requested_present_mode, &present_modes)?;
    let extent = clamp_swapchain_extent(&capabilities, width, height);
    // A stale/absent swapchain recreates even at the same extent: an
    // out-of-date present at an unchanged size must still recover.
    let unchanged = !surface_state.needs_recreate
        && surface_state.width == extent.width
        && surface_state.height == extent.height
        && surface_state.format == format.format
        && surface_state.color_space == format.color_space
        && surface_state.composite_alpha == composite_alpha
        && surface_state.present_mode == vk_present_mode;
    Ok(ResizeTarget {
        capabilities,
        device_handle: surface_state.device_handle,
        surface,
        old_swapchain: surface_state.swapchain,
        depth_format: surface_state.depth_format,
        extent,
        format,
        texture_format,
        composite_alpha,
        present_mode: vk_present_mode,
        requested_present_mode,
        usage: swapchain_usage(&capabilities)?,
        frames_in_flight: surface_state.frames_in_flight,
        unchanged,
    })
}

/// Builds every replacement resource under the guard; nothing published
/// is touched.
fn build_new_swapchain<'a>(
    instance: &sys::Instance,
    devices: &'a HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &'a SharedTextureTable,
    logical_device: &'a types::LogicalDevice,
    target: &ResizeTarget,
) -> Result<NewSwapchain<'a>> {
    let swapchain_info = swapchain_create_info(
        target.surface,
        &target.capabilities,
        target.format,
        target.extent,
        target.present_mode,
        target.composite_alpha,
        target.usage,
        target.old_swapchain,
        target.frames_in_flight,
    );
    let mut new = NewSwapchain {
        armed: true,
        logical_device,
        devices,
        textures,
        swapchain: sys::Swapchain::NULL,
        images: Vec::new(),
        image_views: Vec::new(),
        command_buffers: None,
        texture_handles: Vec::new(),
        depth: None,
    };
    new.swapchain = unsafe { logical_device.device.create_swapchain(&swapchain_info) }
        .context("Failed to recreate swapchain")?;
    new.images = unsafe { logical_device.device.get_swapchain_images(new.swapchain) }
        .context("Failed to get swapchain images")?;
    new.image_views =
        create_swapchain_image_views(&logical_device.device, &new.images, target.format.format)?;
    new.depth = target
        .depth_format
        .map(|df| create_depth_attachment(instance, logical_device, df, target.extent))
        .transpose()
        .context("Failed to create surface depth attachment on resize")?;
    new.command_buffers = Some(alloc_present_command_buffers(logical_device, &new.images)?);
    new.texture_handles = register_swapchain_textures(
        devices,
        textures,
        target.device_handle,
        &new.images,
        target.format.format,
        target.texture_format,
        target.extent,
        target.usage,
    )?;
    Ok(new)
}

/// Build-new-then-swap: the replacement swapchain (with `oldSwapchain`),
/// views, depth, command buffers, and texture registrations are built
/// under a guard first; only after every fallible step succeeds does the
/// device wait idle, release the old resources, publish the new state, and
/// destroy the old swapchain. Failure leaves the old surface in place.
#[expect(clippy::too_many_arguments)]
pub(in crate::backend::vulkan) fn resize(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    surface_handle: SurfaceHandle,
    width: u32,
    height: u32,
    present_mode: Option<PresentMode>,
) -> Result<()> {
    let target = resolve_resize_target(
        instance,
        devices,
        surfaces,
        surface_handle,
        width,
        height,
        present_mode,
    )?;
    if target.unchanged {
        // Still record a changed request (e.g. Mailbox -> Auto resolving to
        // the same mode) so later resizes revalidate the latest intent.
        if let Some(surface_state) = surfaces.get_mut(&surface_handle) {
            surface_state.requested_present_mode = target.requested_present_mode;
        }
        return Ok(());
    }
    let logical_device = devices
        .get(&target.device_handle)
        .context("Surface's device is invalid")?;

    if target.extent.width == 0 || target.extent.height == 0 {
        // Occluded: publish the empty state (no swapchain) instead of
        // creating a zero-extent swapchain, which the WSI rejects. A
        // later non-zero resize creates one with `oldSwapchain = NULL`.
        logical_device.synchronized_device_wait_idle()?;
        let surface_state = surfaces.require_mut(&surface_handle)?;
        release_swapchain_resources(devices, textures, surface_state, logical_device);
        surface_state.swapchain = sys::Swapchain::NULL;
        surface_state.swapchain_images.clear();
        surface_state.width = target.extent.width;
        surface_state.height = target.extent.height;
        surface_state.format = target.format.format;
        surface_state.texture_format = target.texture_format;
        surface_state.color_space = target.format.color_space;
        surface_state.composite_alpha = target.composite_alpha;
        surface_state.present_mode = target.present_mode;
        surface_state.requested_present_mode = target.requested_present_mode;
        surface_state.current_frame = 0;
        surface_state.current_image_index = None;
        surface_state.acquired_frame_slot = None;
        surface_state.present_attempted = false;
        surface_state.current_texture_handle = None;
        surface_state.pending_acquire_count = 0;
        surface_state.pending_swapchain_returns.clear();
        surface_state.suboptimal = false;
        surface_state.needs_recreate = false;
        crate::backend::vulkan::utils::log_failed(
            unsafe {
                logical_device
                    .device
                    .destroy_swapchain(target.old_swapchain)
            },
            "destroy_swapchain",
        );
        return Ok(());
    }

    let mut new = build_new_swapchain(instance, devices, textures, logical_device, &target)?;

    // Nothing fallible remains except the idle wait; on its failure the
    // guard destroys the new resources and the old surface stays published.
    logical_device.synchronized_device_wait_idle()?;
    let surface_state = surfaces.require_mut(&surface_handle)?;
    release_swapchain_resources(devices, textures, surface_state, logical_device);
    let command_buffers = new
        .command_buffers
        .take()
        .context("new swapchain command buffers missing")?;
    RecreatedSwapchain {
        swapchain: new.swapchain,
        images: std::mem::take(&mut new.images),
        image_views: std::mem::take(&mut new.image_views),
        command_buffers,
        texture_handles: std::mem::take(&mut new.texture_handles),
        extent: target.extent,
        depth: new.depth.take(),
        format: target.format,
        texture_format: target.texture_format,
        composite_alpha: target.composite_alpha,
        present_mode: target.present_mode,
        requested_present_mode: target.requested_present_mode,
    }
    .apply_to(surface_state);
    // The recreated swapchain is a new object; reapply the stored
    // label. `debug_name` is only stored when debug-utils naming is
    // active, so this cannot call an unenabled extension.
    if let Some(name) = surface_state.debug_name.clone() {
        super::super::debug_utils::set_object_name(
            instance,
            logical_device,
            sys::VkObjectType::OBJECT_TYPE_SWAPCHAIN_KHR,
            surface_state.swapchain.raw(),
            &name,
        );
    }
    new.armed = false;
    drop(new);
    crate::backend::vulkan::utils::log_failed(
        unsafe {
            logical_device
                .device
                .destroy_swapchain(target.old_swapchain)
        },
        "destroy_swapchain",
    );

    tracing::debug!(
        width = target.extent.width,
        height = target.extent.height,
        present_mode = ?target.present_mode,
        "Resized surface"
    );
    Ok(())
}

/// Recreates the swapchain when the mode changes; the requested mode is
/// resolved against fresh capabilities inside the atomic resize, so a
/// failure leaves the previous mode and swapchain published.
pub(in crate::backend::vulkan) fn set_present_mode(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    mode: PresentMode,
) -> Result<()> {
    let (width, height) = {
        let surface_state = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        (surface_state.width, surface_state.height)
    };
    resize(
        &state.instance,
        &state.devices.logical,
        &mut state.resources.surfaces,
        &state.resources.textures,
        surface_handle,
        width,
        height,
        Some(mode),
    )
}

pub(in crate::backend::vulkan) fn size(
    surfaces: &HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> (u32, u32) {
    surfaces
        .get(&surface_handle)
        .map_or((0, 0), |s| (s.width, s.height))
}

pub(in crate::backend::vulkan) fn format(
    surfaces: &HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> TextureFormat {
    // Stored at selection; the fallback only covers an unknown handle.
    surfaces
        .get(&surface_handle)
        .map_or(TextureFormat::Bgra8Unorm, |s| s.texture_format)
}

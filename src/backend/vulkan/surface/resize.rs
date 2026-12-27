//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, MAX_FRAMES_IN_FLIGHT, SharedTextureTable, SurfaceState};
use super::super::{DeviceHandle, SurfaceHandle};
use crate::backend::vulkan::sys;
use crate::handle_map::HandleMapExt;
use crate::types::TextureFormat;
use anyhow::{Context, Result};

use std::collections::HashMap;

use super::registry::unregister_swapchain_texture;
use super::swapchain::{
    RecreatedSwapchain, alloc_present_command_buffers, create_depth_attachment,
    create_swapchain_image_views, register_swapchain_textures, swapchain_create_info,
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
pub(super) fn release_swapchain_resources(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
) -> Result<()> {
    let logical_device = devices
        .get(&device_handle)
        .context("Surface's device is invalid")?;
    let surface_state = surfaces.require_mut(&surface_handle)?;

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

    let empty_slots = (0..MAX_FRAMES_IN_FLIGHT).map(|_| None).collect();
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
    Ok(())
}

pub(in crate::backend::vulkan) fn resize(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    surface_handle: SurfaceHandle,
    width: u32,
    height: u32,
) -> Result<()> {
    let (
        device_handle,
        surface,
        old_swapchain,
        format,
        depth_fmt,
        stored_present_mode,
        color_space,
        composite_alpha,
    ) = {
        let surface_state = surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        (
            surface_state.device_handle,
            surface_state.surface,
            surface_state.swapchain,
            surface_state.format,
            surface_state.depth_format,
            surface_state.present_mode,
            surface_state.color_space,
            surface_state.composite_alpha,
        )
    };

    let logical_device = devices
        .get(&device_handle)
        .context("Surface's device is invalid")?;

    let surface_loader = instance.clone();
    let capabilities = unsafe {
        surface_loader
            .get_physical_device_surface_capabilities(logical_device.physical_device, surface)
    }
    .context("Failed to get surface capabilities")?;

    let extent = clamp_swapchain_extent(&capabilities, width, height);

    let surface_state = surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    if surface_state.width == extent.width
        && surface_state.height == extent.height
        && !surface_state.present_mode_dirty
    {
        return Ok(());
    }

    logical_device.synchronized_device_wait_idle()?;
    release_swapchain_resources(devices, textures, surfaces, surface_handle, device_handle)?;

    let surface_format = sys::KnownSurfaceFormat {
        format,
        color_space,
    };
    let mut swapchain_info = swapchain_create_info(
        surface,
        &capabilities,
        surface_format,
        extent,
        stored_present_mode,
        composite_alpha,
    );
    swapchain_info.oldSwapchain = old_swapchain.raw();

    let swapchain_loader = logical_device.device.clone();
    let new_swapchain = unsafe { swapchain_loader.create_swapchain(&swapchain_info) }
        .context("Failed to recreate swapchain")?;
    unsafe { swapchain_loader.destroy_swapchain(old_swapchain)? };

    let images = unsafe { swapchain_loader.get_swapchain_images(new_swapchain) }
        .context("Failed to get swapchain images")?;
    let image_views = create_swapchain_image_views(&logical_device.device, &images, format)?;
    let depth = depth_fmt
        .map(|df| create_depth_attachment(instance, logical_device, df, extent))
        .transpose()
        .context("Failed to create surface depth attachment on resize")?;
    let command_buffers = alloc_present_command_buffers(logical_device, &images)?;
    let texture_handles =
        register_swapchain_textures(devices, textures, device_handle, &images, format, extent)?;

    if let Some(surface_state) = surfaces.get_mut(&surface_handle) {
        RecreatedSwapchain {
            swapchain: new_swapchain,
            images,
            image_views,
            command_buffers,
            texture_handles,
            extent,
            depth,
        }
        .apply_to(surface_state);
    }

    tracing::debug!(
        width = extent.width,
        height = extent.height,
        present_mode = ?stored_present_mode,
        "Resized surface"
    );

    Ok(())
}

/// Recreates the swapchain when the mode changes.
pub(in crate::backend::vulkan) fn set_present_mode(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
    mode: crate::types::PresentMode,
) -> Result<()> {
    let (w, h, current_vk) = {
        let s = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        (s.width, s.height, s.present_mode)
    };

    let (physical_device, vk_surface) = {
        let surface_state = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        let pd = state
            .devices
            .logical
            .get(&surface_state.device_handle)
            .context("Surface's device is invalid")?
            .physical_device;
        (pd, surface_state.surface)
    };

    let surface_loader = state.instance.clone();
    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, vk_surface)
    }
    .context("Failed to get present modes")?;

    let vk_mode = pick_vk_present_mode(mode, &present_modes)?;
    if vk_mode == current_vk {
        return Ok(());
    }

    {
        let surface_state = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        surface_state.present_mode = vk_mode;
        surface_state.present_mode_dirty = true;
    }

    resize(
        &state.instance,
        &state.devices.logical,
        &mut state.resources.surfaces,
        &state.resources.textures,
        surface_handle,
        w,
        h,
    )
}

pub(super) fn pick_vk_present_mode(
    requested: crate::types::PresentMode,
    present_modes: &[sys::Reported<sys::VkPresentModeKHR>],
) -> Result<sys::VkPresentModeKHR> {
    use crate::types::PresentMode;
    let vk_target = match requested {
        PresentMode::Fifo => sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR,
        PresentMode::Mailbox => sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR,
        PresentMode::Immediate => sys::VkPresentModeKHR::PRESENT_MODE_IMMEDIATE_KHR,
        PresentMode::Auto => {
            if present_modes.contains(&sys::Reported::Known(
                sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR,
            )) {
                sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR
            } else {
                sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR
            }
        }
    };
    if !present_modes.contains(&sys::Reported::Known(vk_target)) {
        anyhow::bail!("Requested present mode {requested:?} is not supported by this surface");
    }
    Ok(vk_target)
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
    surfaces
        .get(&surface_handle)
        .and_then(|s| super::super::utils::vk_to_format(s.format))
        .unwrap_or(TextureFormat::Bgra8UnormSrgb)
}

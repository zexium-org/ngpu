//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::SurfaceState;
use super::super::{SurfaceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::types::{PresentMode, SurfaceAlphaMode, SurfaceCapabilities};
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::atomic::Ordering;

pub(in crate::backend::vulkan) fn capabilities(
    state: &super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
) -> Result<SurfaceCapabilities> {
    let surface_state = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let physical_device = state
        .devices
        .logical
        .get(&surface_state.device_handle)
        .context("Surface's device is invalid")?
        .physical_device;
    let loader = state.instance.clone();
    let (vk_formats, vk_modes, vk_capabilities) = unsafe {
        (
            loader.get_physical_device_surface_formats(physical_device, surface_state.surface),
            loader
                .get_physical_device_surface_present_modes(physical_device, surface_state.surface),
            loader.get_physical_device_surface_capabilities(physical_device, surface_state.surface),
        )
    };
    let (vk_formats, vk_modes, vk_capabilities) = (
        vk_formats.context("Failed to get surface formats")?,
        vk_modes.context("Failed to get present modes")?,
        vk_capabilities.context("Failed to get surface capabilities")?,
    );

    // Exactly the selectable set (see `select`): sRGB formats are never
    // chosen, so they are not advertised either.
    let mut formats = Vec::new();
    for format in vk_formats
        .iter()
        .filter_map(|f| f.known().and_then(super::select::selectable_texture_format))
    {
        if !formats.contains(&format) {
            formats.push(format);
        }
    }
    let present_modes = vk_modes
        .iter()
        .filter_map(|mode| match mode.known()? {
            sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR => Some(PresentMode::Fifo),
            sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR => Some(PresentMode::Mailbox),
            sys::VkPresentModeKHR::PRESENT_MODE_IMMEDIATE_KHR => Some(PresentMode::Immediate),
            _ => None,
        })
        .collect();
    let alpha_modes = [
        (sys::CompositeAlpha::OPAQUE, SurfaceAlphaMode::Opaque),
        (
            sys::CompositeAlpha::PRE_MULTIPLIED,
            SurfaceAlphaMode::PreMultiplied,
        ),
    ]
    .into_iter()
    .filter(|(flag, _)| {
        sys::CompositeAlpha::from_raw(vk_capabilities.supportedCompositeAlpha).contains(*flag)
    })
    .map(|(_, mode)| mode)
    .collect();
    Ok(SurfaceCapabilities {
        formats,
        present_modes,
        alpha_modes,
    })
}

/// Clears the flag.
pub(in crate::backend::vulkan) fn take_suboptimal(
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> bool {
    surfaces
        .get_mut(&surface_handle)
        .is_some_and(|surface_state| std::mem::take(&mut surface_state.suboptimal))
}

pub(in crate::backend::vulkan) fn frame_texture(
    surfaces: &HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> Option<TextureHandle> {
    surfaces
        .get(&surface_handle)
        .and_then(|s| s.current_texture_handle)
}

pub(in crate::backend::vulkan) fn submit_frame(
    state: &mut super::super::types::VulkanState,
    frame: &crate::backend::FrameToken,
) -> Result<crate::timeline::TimelineValue> {
    let dh = state
        .resources
        .surfaces
        .get(&frame.surface)
        .context("Invalid surface handle")?
        .device_handle;

    let pending = {
        let surf = state
            .resources
            .surfaces
            .get_mut(&frame.surface)
            .context("Invalid surface handle")?;
        std::mem::take(&mut surf.frame_pending_gpu_commands)
    };

    if !pending.is_empty() {
        return super::super::compute::submit(state, frame.context, &pending, None);
    }

    let ld = state
        .devices
        .logical
        .get(&dh)
        .context("Surface's device is invalid")?;
    Ok(ld.timeline_next.load(Ordering::Relaxed).saturating_sub(1))
}

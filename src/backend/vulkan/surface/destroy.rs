//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use super::super::types::{self, SharedTextureTable, SurfaceState};
use super::super::{DeviceHandle, SurfaceHandle};
use crate::backend::vulkan::sys;

use std::collections::HashMap;

use super::registry::unregister_swapchain_texture_with_device;

#[derive(Clone, Copy)]

pub(super) enum DestroyDeviceRef<'a> {
    Owned(&'a types::LogicalDevice),
    Map(&'a HashMap<DeviceHandle, types::SharedLogicalDevice>),
}

impl DestroyDeviceRef<'_> {
    pub(super) fn get_ld(&self, device_handle: DeviceHandle) -> Option<&types::LogicalDevice> {
        match self {
            Self::Owned(ld) => Some(ld),
            Self::Map(map) => map.get(&device_handle).map(std::convert::AsRef::as_ref),
        }
    }
}

/// Waits only for this surface's work; `device_wait_idle` would stall other windows.
pub(super) fn wait_surface_gpu_idle(
    state: &super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
) {
    let Some(surface_state) = state.resources.surfaces.get(&surface_handle) else {
        return;
    };
    let device_handle = surface_state.device_handle;
    let Some(ld) = state.devices.logical.get(&device_handle) else {
        return;
    };

    for frame in &surface_state.frame_sync {
        if frame.fence_pending {
            let _ = ld.wait_fences_sliced(&[frame.in_flight_fence]);
        }
    }

    let max_copy_timeline = surface_state
        .frame_sync
        .iter()
        .filter_map(|f| f.copy_timeline_value)
        .max()
        .unwrap_or(0);
    let max_compute_timeline = surface_state
        .frame_sync
        .iter()
        .filter_map(|f| f.frame_timeline_value)
        .chain(
            surface_state
                .frame_sync
                .iter()
                .map(|f| f.last_compute_timeline_value),
        )
        .max()
        .unwrap_or(0);

    // Destroy is trait-void: a failed timeline wait is logged and
    // the queue-idle backstop below still runs, so teardown never
    // frees resources the GPU may still reference.
    if max_copy_timeline > 0
        && let Err(error) = super::super::context::wait_until_owner_seq_at_least(
            state,
            device_handle,
            max_copy_timeline,
        )
    {
        tracing::warn!("surface destroy owner timeline wait failed: {error}");
    }
    if max_compute_timeline > 0
        && let Err(error) = super::super::context::wait_until_device_seq_at_least(
            state,
            device_handle,
            max_compute_timeline,
        )
    {
        tracing::warn!("surface destroy compute timeline wait failed: {error}");
    }

    if let Some(ld) = state.devices.logical.get(&device_handle) {
        let _ = ld.queues_wait_idle_locked();
    }
}

pub(in crate::backend::vulkan) fn destroy(
    state: &mut super::super::types::VulkanState,
    surface_handle: SurfaceHandle,
) {
    wait_surface_gpu_idle(state, surface_handle);
    destroy_impl(
        &state.instance,
        DestroyDeviceRef::Map(&state.devices.logical),
        &mut state.resources.surfaces,
        &state.resources.textures,
        surface_handle,
    );
}

/// For `device::destroy`, which removes the device before tearing down surfaces.
pub(in crate::backend::vulkan) fn destroy_with_logical_device(
    instance: &sys::Instance,
    logical_device: &types::LogicalDevice,
    _devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    surface_handle: SurfaceHandle,
    gpu_already_idle: bool,
) {
    if !gpu_already_idle {
        tracing::warn!(
            "destroy_with_logical_device called without gpu_already_idle during live teardown"
        );
    }
    destroy_impl(
        instance,
        DestroyDeviceRef::Owned(logical_device),
        surfaces,
        textures,
        surface_handle,
    );
}

pub(super) fn destroy_impl(
    instance: &sys::Instance,
    device_ref: DestroyDeviceRef<'_>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    surface_handle: SurfaceHandle,
) {
    if let Some(s) = surfaces.get_mut(&surface_handle) {
        s.current_texture_handle = None;
    }
    let device_handle = surfaces.get(&surface_handle).map(|s| s.device_handle);
    if let Some(handles) = surfaces
        .get_mut(&surface_handle)
        .map(|s| std::mem::take(&mut s.swapchain_texture_handles))
    {
        for th in handles {
            if let Some(logical_device) = device_handle.and_then(|h| device_ref.get_ld(h)) {
                unregister_swapchain_texture_with_device(logical_device, textures, th);
            }
        }
    }
    let scratch_image_resources: Vec<(sys::Image, sys::DeviceMemory)> = surfaces
        .get_mut(&surface_handle)
        .map_or_default(|s| std::mem::take(&mut s.scratch_texture_slots))
        .into_iter()
        .flatten()
        .map(|slot| {
            if let Some(logical_device) = device_handle.and_then(|h| device_ref.get_ld(h)) {
                unregister_swapchain_texture_with_device(
                    logical_device,
                    textures,
                    slot.texture_handle,
                );
            }
            (slot.image, slot.memory)
        })
        .collect();

    if let Some(mut surface_state) = surfaces.remove(&surface_handle)
        && let Some(logical_device) = device_ref.get_ld(surface_state.device_handle)
    {
        unsafe {
            for frame in &mut surface_state.frame_sync {
                frame.frame_timeline_value = None;
                frame.copy_timeline_value = None;
            }

            for cbs in [
                &surface_state.swapchain_prep_command_buffers,
                &surface_state.swapchain_compute_present_command_buffers,
                &surface_state.swapchain_render_present_command_buffers,
            ] {
                logical_device.free_device_cmd_buffers_now(cbs);
            }

            for frame in surface_state.frame_sync {
                logical_device.free_device_cmd_buffers_now(&[
                    frame.command_buffer,
                    frame.copy_command_buffer,
                ]);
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

            for view in surface_state.swapchain_image_views {
                logical_device.device.destroy_image_view(view);
            }

            for (image, memory) in scratch_image_resources {
                logical_device.device.destroy_image(image);
                logical_device.device.free_memory(memory);
            }

            if let Some(depth_view) = surface_state.depth_view {
                logical_device.device.destroy_image_view(depth_view);
            }
            if let Some(depth_image) = surface_state.depth_image {
                logical_device.device.destroy_image(depth_image);
            }
            if let Some(depth_memory) = surface_state.depth_memory {
                logical_device.device.free_memory(depth_memory);
            }

            let swapchain_loader = logical_device.device.clone();
            crate::backend::vulkan::utils::log_failed(
                swapchain_loader.destroy_swapchain(surface_state.swapchain),
                "destroy_swapchain",
            );

            let surface_loader = instance.clone();
            crate::backend::vulkan::utils::log_failed(
                surface_loader.destroy_surface(surface_state.surface),
                "destroy_surface",
            );
        }
    }
}

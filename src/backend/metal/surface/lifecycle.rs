use super::super::super::{DeviceHandle, SurfaceHandle};
use super::super::objc_id::id;
use super::super::types::{MAX_FRAMES_IN_FLIGHT, MetalState, SurfaceState};
use crate::checked::sat_u32_from_f64;
use crate::sync::MutexExt;
use crate::types::{PresentMode, TextureFormat};
use anyhow::{Context, Result};
use objc2::msg_send;
use objc2_foundation::NSSize;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

/// Pixel format follows the device; `PreMultiplied` makes the layer non-opaque.
/// Depth buffer created when `config.depth_format` is `Some`.
pub(in crate::backend::metal) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    window: &dyn HasWindowHandle,
    _display: &dyn HasDisplayHandle,
    config: &crate::types::SurfaceConfig,
) -> Result<SurfaceHandle> {
    let depth_format = config.depth_format;
    super::super::drain_slot_reclamations(state, device_handle);
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let view = super::layer::native_view(window)?;

    let (installed, width, height) = unsafe {
        let installed = super::layer::install_layer(view, logical_device, config.alpha_mode);
        let (fw, fh) = super::layer::view_pixel_size(view);
        let () = msg_send![installed.layer, setDrawableSize: NSSize::new(fw, fh)];
        (
            installed,
            sat_u32_from_f64(fw).max(1),
            sat_u32_from_f64(fh).max(1),
        )
    };
    let layer = installed.layer;
    let depth_texture = depth_format
        .map(|df| super::layer::new_depth_texture(&logical_device.device, df, width, height))
        .transpose()?;

    // Partial reservation failure returns the slots taken so far (never
    // encoded or bound); the depth texture drops with the error.
    let mut reserved: Vec<u32> = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
    for _ in 0..MAX_FRAMES_IN_FLIGHT {
        match logical_device
            .resource_registry
            .reserve_storage_image_slot()
        {
            Ok(local) => reserved.push(local),
            Err(error) => {
                for local in reserved {
                    logical_device
                        .resource_registry
                        .free_slot(super::super::types::MetalSlotKey::StorageImage(local));
                }
                return Err(error);
            }
        }
    }
    let bindless_storage_slots: [u32; MAX_FRAMES_IN_FLIGHT] = reserved
        .try_into()
        .map_err(|_| anyhow::anyhow!("surface slot reservation count mismatch"))?;

    let handle = state.resources.next_surface_handle;
    state.resources.next_surface_handle += 1;

    state.resources.surfaces.insert(
        handle,
        SurfaceState {
            device_handle,
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            depth_format,
            depth_texture,
            current_frame: 0,
            layer: layer.cast::<std::ffi::c_void>(),
            #[cfg(target_os = "ios")]
            ios_hosted_as_sublayer: installed.hosted_as_sublayer,
            drawable_slots: std::array::from_fn(|_| None),
            drawable_texture_handles: std::array::from_fn(|_| None),
            current_texture_handle: None,
            bindless_storage_slots,
            bindless_slot_last_use: [0; MAX_FRAMES_IN_FLIGHT],
            present_mode: PresentMode::Auto,
            frame_pending_gpu_commands: Vec::new(),
            pending_acquire_count: 0,
            last_acquired_image_index: None,
        },
    );
    tracing::info!(
        "Created Metal surface {} (bindless storage slots={:?})",
        handle,
        bindless_storage_slots
    );
    Ok(handle)
}

pub(in crate::backend::metal) fn destroy(state: &mut MetalState, surface: SurfaceHandle) {
    let (device_handle, slots, drawable_texture_handles, drawable_slots, current_texture_handle) =
        state.resources.surfaces.get(&surface).map_or(
            (
                None,
                None,
                [None; MAX_FRAMES_IN_FLIGHT],
                [None; MAX_FRAMES_IN_FLIGHT],
                None,
            ),
            |s| {
                (
                    Some(s.device_handle),
                    Some(s.bindless_storage_slots),
                    s.drawable_texture_handles,
                    s.drawable_slots,
                    s.current_texture_handle,
                )
            },
        );

    for (tex_handle, drawable) in drawable_texture_handles.into_iter().zip(drawable_slots) {
        if let Some(tex_handle) = tex_handle {
            super::registry::unregister_surface_texture(state, tex_handle);
        }
        if let Some(d) = drawable {
            unsafe {
                let (): () = msg_send![d as id, release];
            }
        }
    }
    if let Some(tex_handle) = current_texture_handle {
        super::registry::unregister_surface_texture(state, tex_handle);
    }

    if let (Some(dev), Some(slot_arr)) = (device_handle, slots)
        && let Some(logical_device) = state.devices.logical.get(&dev)
    {
        let mut registry = logical_device.descriptors.lock_unpoisoned();
        for &local in &slot_arr {
            registry.release_storage_image_slot(local);
        }
    }

    state.resources.surfaces.remove(&surface);
}

use super::super::super::{DeviceHandle, SurfaceHandle};
use super::super::objc_id::id;
use super::super::types::{MetalState, SurfaceState};
use crate::checked::sat_u32_from_f64;
use crate::sync::MutexExt;
use crate::types::PresentMode;
use anyhow::{Context, Result};
use objc2::msg_send;
use objc2_foundation::NSSize;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

/// Pixel format follows `config.format_preference`; `PreMultiplied` makes
/// the layer non-opaque. A depth buffer is rejected: the frame texture is
/// the drawable, so a surface depth attachment would never be bound.
pub(in crate::backend::metal) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    window: &dyn HasWindowHandle,
    _display: &dyn HasDisplayHandle,
    config: &crate::types::SurfaceConfig,
) -> Result<SurfaceHandle> {
    anyhow::ensure!(
        config.depth_format.is_none(),
        "Metal surfaces do not support a depth buffer"
    );
    let frames_in_flight = config.resolved_frames_in_flight();
    // CAMetalLayer's drawable pool holds at most three drawables
    // (maximumDrawableCount is 2..=3); a deeper ring could never
    // have that many frames out, so reject instead of clamping.
    anyhow::ensure!(
        frames_in_flight.get() <= 3,
        "Metal frames_in_flight {} exceeds the CAMetalLayer drawable limit of 3",
        frames_in_flight.get()
    );
    let slot_count = frames_in_flight.get() as usize;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let view = super::layer::native_view(window)?;

    let (format, _) = super::layer::surface_format(config.format_preference);
    // Zero area is kept as (0, 0): the API layer reports Occluded until a
    // nonzero resize, and acquire refuses before touching nextDrawable.
    let (installed, width, height) = unsafe {
        let installed = super::layer::install_layer(
            view,
            logical_device,
            config.alpha_mode,
            config.format_preference,
            // One-frame rings still need the two-drawable
            // minimum pool; the slot wait enforces the depth.
            slot_count.max(2),
        );
        let (fw, fh) = super::layer::view_pixel_size(view);
        if fw > 0.0 && fh > 0.0 {
            let () = msg_send![installed.layer, setDrawableSize: NSSize::new(fw, fh)];
        }
        (installed, sat_u32_from_f64(fw), sat_u32_from_f64(fh))
    };
    let layer = installed.layer;

    // Partial reservation failure returns the slots taken so far (never
    // encoded or bound) and the layer retain from install.
    let mut reserved: Vec<u32> = Vec::with_capacity(slot_count);
    for _ in 0..slot_count {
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
                unsafe {
                    let (): () = msg_send![layer, release];
                }
                return Err(error);
            }
        }
    }
    let bindless_storage_slots = reserved;

    let handle = state.resources.next_surface_handle;
    state.resources.next_surface_handle += 1;

    state.resources.surfaces.insert(
        handle,
        SurfaceState {
            device_handle,
            width,
            height,
            format,
            frames_in_flight,
            current_frame: 0,
            layer: layer.cast::<std::ffi::c_void>(),
            #[cfg(target_os = "ios")]
            ios_hosted_as_sublayer: installed.hosted_as_sublayer,
            drawable_slots: vec![None; slot_count],
            drawable_texture_handles: vec![None; slot_count],
            current_texture_handle: None,
            bindless_storage_slots: bindless_storage_slots.clone(),
            bindless_slot_last_use: vec![0; slot_count],
            present_mode: PresentMode::Auto,
            frame_pending_gpu_commands: Vec::new(),
            pending_acquire_count: 0,
            last_acquired_image_index: None,
        },
    );
    // The creation config's present mode applies from the start (the API
    // layer no longer re-applies it); on failure the surface is destroyed
    // rather than published with the wrong mode.
    if let Err(error) = super::config::set_present_mode(state, handle, config.present_mode) {
        destroy(state, handle);
        return Err(error);
    }
    tracing::info!(
        "Created Metal surface {} (bindless storage slots={:?})",
        handle,
        bindless_storage_slots
    );
    Ok(handle)
}

pub(in crate::backend::metal) fn destroy(state: &mut MetalState, surface: SurfaceHandle) {
    let (
        device_handle,
        slots,
        drawable_texture_handles,
        drawable_slots,
        current_texture_handle,
        layer,
    ) = state.resources.surfaces.get(&surface).map_or(
        (None, None, Vec::new(), Vec::new(), None, None),
        |s| {
            (
                Some(s.device_handle),
                Some(s.bindless_storage_slots.clone()),
                s.drawable_texture_handles.clone(),
                s.drawable_slots.clone(),
                s.current_texture_handle,
                Some(s.layer),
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
        // Cross-context submissions may still read these slots through
        // unrecorded paths; gate reuse on every context's last submission.
        let fallback = super::super::context::snapshot_context_submitted_values(state, dev);
        let mut registry = logical_device.descriptors.lock_unpoisoned();
        for &local in &slot_arr {
            registry.release_storage_image_slot(local, &fallback);
        }
    }

    // The retain taken at install; the view's own reference (if it still
    // hosts the layer) is unaffected.
    if let Some(layer) = layer {
        unsafe {
            let (): () = msg_send![layer as id, release];
        }
    }

    state.resources.surfaces.remove(&surface);
}

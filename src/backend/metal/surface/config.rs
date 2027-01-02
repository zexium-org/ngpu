use super::super::super::SurfaceHandle;
use super::super::objc_id::id;
#[cfg(target_os = "ios")]
use super::super::objc_id::nil;
use super::super::types::MetalState;
use crate::sync::MutexExt;
use crate::types::{PresentMode, TextureFormat};
use anyhow::{Context, Result};
use objc2::msg_send;
use objc2_foundation::{NSRect, NSSize};

pub(in crate::backend::metal) fn capabilities(
    state: &MetalState,
    surface: SurfaceHandle,
) -> Result<crate::types::SurfaceCapabilities> {
    use crate::types::{SurfaceAlphaMode, SurfaceCapabilities};
    state
        .resources
        .surfaces
        .get(&surface)
        .context("Invalid surface handle")?;
    Ok(SurfaceCapabilities {
        // The formats CAMetalLayer accepts and create() can install.
        formats: vec![
            TextureFormat::Bgra8Unorm,
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Rgba16Float,
        ],
        // displaySyncEnabled is macOS-only; iOS presents vsynced.
        #[cfg(target_os = "macos")]
        present_modes: vec![PresentMode::Fifo, PresentMode::Immediate],
        #[cfg(target_os = "ios")]
        present_modes: vec![PresentMode::Fifo],
        alpha_modes: vec![SurfaceAlphaMode::Opaque, SurfaceAlphaMode::PreMultiplied],
    })
}

/// Name the `CAMetalLayer` (`CALayer.name`) for GPU capture tools.
/// The layer object survives resize, so no reapplication is needed.
pub(in crate::backend::metal) fn set_debug_name(
    state: &MetalState,
    surface: SurfaceHandle,
    name: &str,
) {
    let Some(surface_state) = state.resources.surfaces.get(&surface) else {
        return;
    };
    let layer = surface_state.layer as id;
    let name = objc2_foundation::NSString::from_str(name);
    unsafe {
        let () = msg_send![layer, setName: &*name];
    }
}

pub(in crate::backend::metal) fn set_present_mode(
    state: &mut MetalState,
    surface: SurfaceHandle,
    mode: PresentMode,
) -> Result<()> {
    // setDisplaySyncEnabled: does not exist on iOS; sending it there is an
    // unrecognized-selector exception. Mailbox falls back to Fifo (its
    // documented behavior) on both platforms.
    #[cfg(target_os = "ios")]
    anyhow::ensure!(
        mode != PresentMode::Immediate,
        "Metal surfaces on iOS do not support Immediate present"
    );
    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;

    #[cfg(target_os = "macos")]
    {
        let layer = surface_state.layer as id;
        let sync_enabled = mode != PresentMode::Immediate;
        unsafe {
            let () = msg_send![layer, setDisplaySyncEnabled: sync_enabled];
        }
        tracing::debug!(
            "Set surface {} present mode to {:?} (displaySyncEnabled={})",
            surface,
            mode,
            sync_enabled
        );
    }
    surface_state.present_mode = mode;
    Ok(())
}

pub(in crate::backend::metal) fn resize(
    state: &mut MetalState,
    surface: SurfaceHandle,
    width: u32,
    height: u32,
) -> Result<()> {
    anyhow::ensure!(
        width > 0 && height > 0,
        "Metal surface resize requires a nonzero size (zero area is Occluded at the API layer)"
    );
    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;

    // Touch the layer first; nothing below can fail, so the recorded size
    // never diverges from the drawable size.
    let layer = surface_state.layer as id;
    let size = NSSize::new(f64::from(width), f64::from(height));
    unsafe {
        #[cfg(target_os = "ios")]
        if surface_state.ios_hosted_as_sublayer {
            let superlayer: id = msg_send![layer, superlayer];
            if superlayer != nil {
                let bounds: NSRect = msg_send![superlayer, bounds];
                let () = msg_send![layer, setFrame: bounds];
            }
        }
        // Re-derive contentsScale from pixels-per-point so a move to a
        // display with a different backing scale (reported as a resize)
        // stays Retina-sharp.
        let bounds: NSRect = msg_send![layer, bounds];
        if bounds.size.width > 0.0 && bounds.size.height > 0.0 {
            let scale = f64::from(width) / bounds.size.width;
            if scale > 0.0 {
                let () = msg_send![layer, setContentsScale: scale];
            }
        }
        let () = msg_send![layer, setDrawableSize: size];
    }

    surface_state.width = width;
    surface_state.height = height;
    surface_state.pending_acquire_count = 0;
    let device_handle = surface_state.device_handle;
    for sc_arc in state.contexts.map.values() {
        let sc = sc_arc.lock_unpoisoned();
        if sc.device == device_handle {
            sc.pending_swapchain_returns.lock_unpoisoned().clear();
        }
    }

    tracing::debug!("Resized surface {} to {}x{}", surface, width, height);
    Ok(())
}

pub(in crate::backend::metal) fn size(state: &MetalState, surface: SurfaceHandle) -> (u32, u32) {
    state
        .resources
        .surfaces
        .get(&surface)
        .map_or((0, 0), |s| (s.width, s.height))
}

pub(in crate::backend::metal) fn format(
    state: &MetalState,
    surface: SurfaceHandle,
) -> TextureFormat {
    state
        .resources
        .surfaces
        .get(&surface)
        .map_or(TextureFormat::Bgra8Unorm, |s| s.format)
}

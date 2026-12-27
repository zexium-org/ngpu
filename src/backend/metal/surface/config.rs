#![allow(deprecated)]

use super::super::super::SurfaceHandle;
use super::super::mtl;
use super::super::objc_id::id;
#[cfg(target_os = "ios")]
use super::super::objc_id::nil;
use super::super::types::MetalState;
use super::super::utils::depth_format_to_mtl;
use crate::sync::MutexExt;
use crate::types::{PresentMode, TextureFormat};
use anyhow::{Context, Result};
use mtl::{MTLDevice as _, MTLStorageMode, MTLTextureUsage};
use objc2::msg_send;
#[cfg(target_os = "ios")]
use objc2_foundation::NSRect;
use objc2_foundation::NSSize;

pub(in crate::backend::metal) fn capabilities(
    state: &MetalState,
    surface: SurfaceHandle,
) -> Result<crate::types::SurfaceCapabilities> {
    use crate::types::{SurfaceAlphaMode, SurfaceCapabilities};
    let surface_state = state
        .resources
        .surfaces
        .get(&surface)
        .context("Invalid surface handle")?;
    Ok(SurfaceCapabilities {
        formats: vec![surface_state.format],
        present_modes: vec![PresentMode::Fifo, PresentMode::Immediate],
        alpha_modes: vec![SurfaceAlphaMode::Opaque, SurfaceAlphaMode::PreMultiplied],
    })
}

pub(in crate::backend::metal) fn set_present_mode(
    state: &mut MetalState,
    surface: SurfaceHandle,
    mode: PresentMode,
) -> Result<()> {
    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;

    let layer = surface_state.layer as id;
    let sync_enabled = match mode {
        PresentMode::Immediate => false,
        PresentMode::Fifo | PresentMode::Mailbox | PresentMode::Auto => true,
    };
    unsafe {
        let () = msg_send![layer, setDisplaySyncEnabled: sync_enabled];
    }
    surface_state.present_mode = mode;
    tracing::debug!(
        "Set surface {} present mode to {:?} (displaySyncEnabled={})",
        surface,
        mode,
        sync_enabled
    );
    Ok(())
}

pub(in crate::backend::metal) fn resize(
    state: &mut MetalState,
    surface: SurfaceHandle,
    width: u32,
    height: u32,
) -> Result<()> {
    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;

    surface_state.width = width;
    surface_state.height = height;

    if let Some(df) = surface_state.depth_format {
        let logical_device = state
            .devices
            .logical
            .get(&surface_state.device_handle)
            .context("Runtime no longer valid")?;

        let w = width.max(1);
        let h = height.max(1);
        let depth_desc = mtl::MTLTextureDescriptor::new();
        unsafe {
            depth_desc.setWidth(mtl::ns_uint(w));
            depth_desc.setHeight(mtl::ns_uint(h));
        }
        depth_desc.setPixelFormat(depth_format_to_mtl(df));
        depth_desc.setUsage(MTLTextureUsage::RenderTarget);
        depth_desc.setStorageMode(MTLStorageMode::Private);
        surface_state.depth_texture = Some(
            logical_device
                .device
                .newTextureWithDescriptor(&depth_desc)
                .map(mtl::Texture::from)
                .ok_or_else(|| anyhow::anyhow!("newTextureWithDescriptor returned nil"))?,
        );
    }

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
        let () = msg_send![layer, setDrawableSize: size];
    }

    surface_state.pending_acquire_count = 0;
    if let Some(device_handle) = state
        .resources
        .surfaces
        .get(&surface)
        .map(|s| s.device_handle)
    {
        for sc_arc in state.contexts.map.values() {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device == device_handle {
                sc.pending_swapchain_returns.lock_unpoisoned().clear();
            }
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
        .map_or(TextureFormat::Rgba8Unorm, |s| s.format)
}

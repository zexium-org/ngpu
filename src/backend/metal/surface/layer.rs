#![allow(deprecated)]

use super::super::mtl;
use super::super::objc_id::{NO, YES, id};
use super::super::utils::depth_format_to_mtl;
use anyhow::{Context, Result};
use mtl::{MTLDevice as _, MTLPixelFormat, MTLStorageMode, MTLTextureUsage};
use objc2::{class, msg_send};
use objc2_foundation::NSRect;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

pub(super) struct InstalledLayer {
    pub(super) layer: id,
    /// The view already hosted a non-Metal layer, so the new layer was added as a sublayer.
    #[cfg(target_os = "ios")]
    pub(super) hosted_as_sublayer: bool,
}

pub(super) fn native_view(window: &dyn HasWindowHandle) -> Result<id> {
    let window_handle = window
        .window_handle()
        .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e:?}"))?;
    match window_handle.as_raw() {
        #[cfg(target_os = "macos")]
        RawWindowHandle::AppKit(handle) => Ok(handle.ns_view.as_ptr() as id),
        #[cfg(target_os = "ios")]
        RawWindowHandle::UiKit(handle) => Ok(handle.ui_view.as_ptr() as id),
        other => anyhow::bail!("expected AppKit/UiKit window handle, got {other:?}"),
    }
}

/// Point `layer` at the device; apply presentation settings.
///
/// # Safety
/// `layer` must be a live `CAMetalLayer`.
unsafe fn configure_layer(
    layer: id,
    logical_device: &super::super::types::LogicalDevice,
    alpha_mode: crate::types::SurfaceAlphaMode,
) {
    let pixel_format = if logical_device.memory.discrete {
        MTLPixelFormat::BGRA8Unorm
    } else {
        MTLPixelFormat::RGBA8Unorm
    };
    let opaque = if alpha_mode == crate::types::SurfaceAlphaMode::PreMultiplied {
        NO
    } else {
        YES
    };
    unsafe {
        let () = msg_send![layer, setDevice: objc2::rc::Retained::as_ptr(&logical_device.device)];
        let () = msg_send![layer, setPixelFormat: pixel_format];
        let () = msg_send![layer, setFramebufferOnly: NO];
        let () = msg_send![layer, setOpaque: opaque];
    }
}

/// Attach a new `CAMetalLayer` to `view`.
///
/// # Safety
/// `view` must be a live `NSView`/`UIView` outliving this call.
pub(super) unsafe fn install_layer(
    view: id,
    logical_device: &super::super::types::LogicalDevice,
    alpha_mode: crate::types::SurfaceAlphaMode,
) -> InstalledLayer {
    unsafe {
        let layer: id = msg_send![class!(CAMetalLayer), layer];
        #[cfg(target_os = "macos")]
        {
            configure_layer(layer, logical_device, alpha_mode);
            let () = msg_send![view, setWantsLayer: YES];
            let () = msg_send![view, setLayer: layer];
            InstalledLayer { layer }
        }
        #[cfg(target_os = "ios")]
        {
            let scale: f64 = msg_send![view, contentScaleFactor];
            let existing: id = msg_send![view, layer];
            let is_metal: objc2::runtime::Bool =
                msg_send![existing, isKindOfClass: class!(CAMetalLayer)];
            let hosted_as_sublayer = is_metal == NO;
            let layer = if hosted_as_sublayer {
                let bounds: NSRect = msg_send![view, bounds];
                let () = msg_send![layer, setFrame: bounds];
                let mask: usize = 18;
                let () = msg_send![layer, setAutoresizingMask: mask];
                let () = msg_send![existing, addSublayer: layer];
                layer
            } else {
                existing
            };
            configure_layer(layer, logical_device, alpha_mode);
            let () = msg_send![layer, setContentsScale: scale];
            InstalledLayer {
                layer,
                hosted_as_sublayer,
            }
        }
    }
}

/// Drawable size of `view` in pixels.
///
/// # Safety
/// `view` must be a live `NSView`/`UIView`.
pub(super) unsafe fn view_pixel_size(view: id) -> (f64, f64) {
    unsafe {
        #[cfg(target_os = "macos")]
        {
            let r: NSRect = msg_send![view, frame];
            (r.size.width, r.size.height)
        }
        #[cfg(target_os = "ios")]
        {
            let r: NSRect = msg_send![view, bounds];
            let scale: f64 = msg_send![view, contentScaleFactor];
            (r.size.width * scale, r.size.height * scale)
        }
    }
}

pub(super) fn new_depth_texture(
    device: &mtl::DeviceRef,
    format: crate::types::DepthFormat,
    width: u32,
    height: u32,
) -> Result<mtl::Texture> {
    let depth_desc = mtl::MTLTextureDescriptor::new();
    unsafe {
        depth_desc.setWidth(mtl::ns_uint(width));
        depth_desc.setHeight(mtl::ns_uint(height));
    }
    depth_desc.setPixelFormat(depth_format_to_mtl(format));
    depth_desc.setUsage(MTLTextureUsage::RenderTarget);
    depth_desc.setStorageMode(MTLStorageMode::Private);
    device
        .newTextureWithDescriptor(&depth_desc)
        .map(mtl::Texture::from)
        .context("newTextureWithDescriptor returned nil for depth texture")
}

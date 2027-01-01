use super::super::mtl;
#[cfg(target_os = "macos")]
use super::super::objc_id::nil;
use super::super::objc_id::{NO, YES, id};
use crate::types::{SurfaceFormatPreference, TextureFormat};
use anyhow::Result;
use mtl::MTLPixelFormat;
use objc2::{class, msg_send, sel};
use objc2_foundation::NSRect;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

pub(super) struct InstalledLayer {
    /// Retained for the surface's lifetime; released on destroy (and on
    /// create failure after install), so the layer cannot dangle when the
    /// view drops or replaces it.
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

/// The drawable format for a preference. `CAMetalLayer` accepts only
/// `BGRA8Unorm`, `BGRA8Unorm_sRGB`, and `RGBA16Float` (among 8/16-bit
/// formats); `RGBA8Unorm` is not a valid layer format, so the reported
/// format is the BGRA one actually installed, on discrete and integrated
/// devices alike.
pub(super) const fn surface_format(
    preference: SurfaceFormatPreference,
) -> (TextureFormat, MTLPixelFormat) {
    match preference {
        SurfaceFormatPreference::Auto | SurfaceFormatPreference::NonSrgb => {
            (TextureFormat::Bgra8Unorm, MTLPixelFormat::BGRA8Unorm)
        }
        SurfaceFormatPreference::Srgb => (
            TextureFormat::Bgra8UnormSrgb,
            MTLPixelFormat::BGRA8Unorm_sRGB,
        ),
        SurfaceFormatPreference::Hdr => (TextureFormat::Rgba16Float, MTLPixelFormat::RGBA16Float),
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
    preference: SurfaceFormatPreference,
    maximum_drawable_count: usize,
) {
    let (_, pixel_format) = surface_format(preference);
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
        // `maximumDrawableCount` accepts only 2..=3 (the caller maps
        // a one-frame ring to the two-drawable minimum pool and
        // rejects deeper rings); the selector is absent on older
        // systems, where the default pool stands and the slot ring
        // alone enforces the depth.
        let responds: objc2::runtime::Bool =
            msg_send![layer, respondsToSelector: sel!(setMaximumDrawableCount:)];
        if responds == YES {
            let () = msg_send![layer, setMaximumDrawableCount: maximum_drawable_count];
        }
        if preference == SurfaceFormatPreference::Hdr {
            // Extended-range presentation where the OS supports it; the
            // selector is absent on older systems, hence the guard.
            let responds: objc2::runtime::Bool =
                msg_send![layer, respondsToSelector: sel!(setWantsExtendedDynamicRangeContent:)];
            if responds == YES {
                let () = msg_send![layer, setWantsExtendedDynamicRangeContent: YES];
            }
        }
    }
}

/// Backing scale of `view`'s window; 1 when the view is not in a window
/// yet (a later resize re-derives `contentsScale` from the pixel size).
///
/// # Safety
/// `view` must be a live `NSView`.
#[cfg(target_os = "macos")]
unsafe fn backing_scale(view: id) -> f64 {
    unsafe {
        let window: id = msg_send![view, window];
        if window == nil {
            return 1.0;
        }
        let scale: f64 = msg_send![window, backingScaleFactor];
        if scale > 0.0 { scale } else { 1.0 }
    }
}

/// Attach a new `CAMetalLayer` to `view`, retained for the caller.
///
/// # Safety
/// `view` must be a live `NSView`/`UIView` outliving this call. The caller
/// owns one retain on the returned layer and must release it exactly once.
pub(super) unsafe fn install_layer(
    view: id,
    logical_device: &super::super::types::LogicalDevice,
    alpha_mode: crate::types::SurfaceAlphaMode,
    preference: SurfaceFormatPreference,
    maximum_drawable_count: usize,
) -> InstalledLayer {
    unsafe {
        let layer: id = msg_send![class!(CAMetalLayer), layer];
        #[cfg(target_os = "macos")]
        {
            configure_layer(
                layer,
                logical_device,
                alpha_mode,
                preference,
                maximum_drawable_count,
            );
            // Retina: without contentsScale the drawable is composited at
            // 1x even when drawableSize is in pixels.
            let () = msg_send![layer, setContentsScale: backing_scale(view)];
            let () = msg_send![view, setWantsLayer: YES];
            let () = msg_send![view, setLayer: layer];
            let () = msg_send![layer, retain];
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
            configure_layer(
                layer,
                logical_device,
                alpha_mode,
                preference,
                maximum_drawable_count,
            );
            let () = msg_send![layer, setContentsScale: scale];
            let () = msg_send![layer, retain];
            InstalledLayer {
                layer,
                hosted_as_sublayer,
            }
        }
    }
}

/// Drawable size of `view` in pixels (points × backing scale).
///
/// # Safety
/// `view` must be a live `NSView`/`UIView`.
pub(super) unsafe fn view_pixel_size(view: id) -> (f64, f64) {
    unsafe {
        #[cfg(target_os = "macos")]
        {
            let r: NSRect = msg_send![view, frame];
            let scale = backing_scale(view);
            (r.size.width * scale, r.size.height * scale)
        }
        #[cfg(target_os = "ios")]
        {
            let r: NSRect = msg_send![view, bounds];
            let scale: f64 = msg_send![view, contentScaleFactor];
            (r.size.width * scale, r.size.height * scale)
        }
    }
}

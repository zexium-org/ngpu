//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

use crate::backend::vulkan::sys;
#[cfg(any(target_os = "windows", target_os = "linux", target_os = "android"))]
use anyhow::Context;
use anyhow::Result;

#[cfg(any(target_os = "windows", target_os = "linux", target_os = "android"))]
use raw_window_handle::RawWindowHandle;

#[cfg(target_os = "linux")]
use raw_window_handle::RawDisplayHandle;

pub(super) fn create_platform_surface(
    instance: &sys::Instance,
    window: &dyn raw_window_handle::HasWindowHandle,
    display: &dyn raw_window_handle::HasDisplayHandle,
) -> Result<sys::Surface> {
    #[cfg(any(target_os = "windows", target_os = "linux", target_os = "android"))]
    let window_handle = window
        .window_handle()
        .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e:?}"))?;

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    let _ = window;

    #[cfg(not(target_os = "linux"))]
    let _ = display;

    #[cfg(target_os = "windows")]
    {
        match window_handle.as_raw() {
            RawWindowHandle::Win32(h) => {
                let create_info = sys::vk_struct!(sys::VkWin32SurfaceCreateInfoKHR {
                    hwnd: h.hwnd.get() as *mut std::ffi::c_void,
                    hinstance: h
                        .hinstance
                        .map_or(std::ptr::null_mut(), |i| i.get() as *mut std::ffi::c_void)
                });

                let win32_surface = instance.clone();
                unsafe { win32_surface.create_win32_surface(&create_info) }
                    .context("Failed to create Win32 surface")
            }
            _ => anyhow::bail!("Expected Win32 window handle on Windows"),
        }
    }

    #[cfg(target_os = "linux")]
    {
        let display_handle = display
            .display_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get display handle: {e:?}"))?;

        match (window_handle.as_raw(), display_handle.as_raw()) {
            (RawWindowHandle::Wayland(w), RawDisplayHandle::Wayland(d)) => {
                let create_info = sys::vk_struct!(sys::VkWaylandSurfaceCreateInfoKHR {
                    display: d.display.as_ptr().cast(),
                    surface: w.surface.as_ptr().cast()
                });

                let wayland_surface = instance.clone();
                unsafe { wayland_surface.create_wayland_surface(&create_info) }
                    .context("Failed to create Wayland surface")
            }
            _ => anyhow::bail!(
                "Expected Wayland window/display handles on Linux (X11 not supported)"
            ),
        }
    }

    #[cfg(target_os = "android")]
    {
        match window_handle.as_raw() {
            RawWindowHandle::AndroidNdk(h) => {
                let create_info = sys::vk_struct!(sys::VkAndroidSurfaceCreateInfoKHR {
                    window: h.a_native_window.as_ptr().cast()
                });
                let android_surface = instance.clone();
                unsafe { android_surface.create_android_surface(&create_info, None) }
                    .context("Failed to create Android surface")
            }
            _ => anyhow::bail!("Expected Android NDK window handle (ANativeWindow)"),
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    {
        let _ = instance;
        anyhow::bail!(
            "Surface creation not supported on this platform - use Metal backend on macOS"
        )
    }
}

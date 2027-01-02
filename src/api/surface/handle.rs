use super::super::brand::Brand;
use super::super::device::Device;
use super::super::device::Queue;
use super::super::error::Result;
use super::super::resource::Texture;
use super::super::resource_impl::backend_of;
use super::super::surface::{SurfaceFrame, SurfaceTexture};
use super::inner::{SurfaceInner, SurfaceState};
use crate::error::{NgpuError, SurfaceError};
use crate::sync::MutexExt;
use crate::types::{PresentMode, SurfaceCapabilities, SurfaceDesc};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

/// GPU surface presenting directly to a window, tied to `queue`'s timeline.
///
/// `'w` is the window borrow: the window must outlive the surface (and any
/// frame from it), as in wgpu. `config.present_mode` applies from creation
/// (`Mailbox` falls back to `Fifo` where unsupported; unsupported
/// `Immediate` fails creation).
///
/// The window borrow cannot be escaped: a surface cannot outlive its window.
///
/// ```no_run
/// use ngpu::api::surface::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
/// use ngpu::api::device::{Device, Queue};
/// use ngpu::api::surface::{Surface, SurfaceDesc};
/// fn keep<'d, 'w, W: HasWindowHandle + HasDisplayHandle>(
///     device: &Device<'d>, queue: &Queue<'d>, window: &'w W, config: &SurfaceDesc<'_>,
/// ) -> Surface<'d, 'w> {
///     Surface::new(device, queue, window, config).expect("surface")
/// }
/// ```
///
/// ```compile_fail
/// use ngpu::api::surface::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
/// use ngpu::api::device::{Device, Queue};
/// use ngpu::api::surface::{Surface, SurfaceDesc};
/// fn escape<'d, 'w, W: HasWindowHandle + HasDisplayHandle>(
///     device: &Device<'d>, queue: &Queue<'d>, window: &'w W, config: &SurfaceDesc<'_>,
/// ) -> Surface<'d, 'static> {
///     Surface::new(device, queue, window, config).expect("surface")
/// }
/// ```
pub struct Surface<'d, 'w> {
    inner: Arc<SurfaceInner>,
    _window: PhantomData<&'w ()>,
    _brand: Brand<'d>,
}

impl<'d, 'w> Surface<'d, 'w> {
    /// Create a surface for `window`; submit and wait on the same `queue`.
    ///
    /// Where the platform does not fix an extent (Vulkan
    /// `currentExtent == u32::MAX`) and `config.initial_extent` is
    /// `None`, the surface starts at `(0, 0)` occluded; the first
    /// non-zero [`Self::resize`] creates the swapchain. No size is
    /// invented.
    ///
    /// # Errors
    /// Backend cannot create the surface.
    pub fn new<W>(
        device: &Device<'d>,
        queue: &Queue<'d>,
        window: &'w W,
        config: &SurfaceDesc<'_>,
    ) -> Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle,
    {
        // Device/queue identity is proven by the shared brand.
        let runtime = device.runtime().clone();
        let handle = {
            let backend = backend_of(&runtime);
            backend.create_surface(runtime.inner.handle, window, window, config)
        }
        .map_err(crate::error::NgpuError::from_backend)?;
        if let Some(label) = config.label {
            backend_of(&runtime).set_surface_debug_name(handle, label);
        }
        // A window created at zero area starts occluded, matching
        // zero-area resize, until a nonzero resize restores it.
        let (width, height) = backend_of(&runtime).surface_size(handle);
        Ok(Self {
            inner: Arc::new(SurfaceInner {
                runtime,
                context: queue.context().clone(),
                handle,
                lifecycle: Mutex::new(SurfaceState {
                    occluded: width == 0 || height == 0,
                    ..SurfaceState::default()
                }),
            }),
            _window: PhantomData,
            _brand: Brand::new(),
        })
    }

    /// Acquire the next swapchain image and open a frame.
    ///
    /// The frame borrows the surface mutably: a second `begin_frame`,
    /// `resize`, `set_present_mode`, or dropping the surface while a
    /// frame is alive does not compile.
    ///
    /// ```compile_fail
    /// use ngpu::api::surface::{Surface, SurfaceFrame};
    /// fn twice(surface: &mut Surface<'_, '_>) {
    ///     let _frame = surface.begin_frame();
    ///     let _again = surface.begin_frame();
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use ngpu::api::surface::Surface;
    /// fn resize_during_frame(surface: &mut Surface<'_, '_>) {
    ///     let _frame = surface.begin_frame();
    ///     let _ = surface.resize(640, 480);
    /// }
    /// ```
    ///
    /// # Errors
    /// Recoverable failures are [`NgpuError::Surface`]: retry after `resize`
    /// on [`SurfaceError::Outdated`], recreate on [`SurfaceError::Lost`], skip
    /// the frame on [`SurfaceError::Timeout`] / [`SurfaceError::Occluded`].
    pub fn begin_frame(&mut self) -> Result<SurfaceFrame<'d, 'w, '_>> {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        if state.occluded {
            return Err(SurfaceError::Occluded.into());
        }
        // No frame can be alive here (it would hold the mutable
        // borrow); this retires a forgotten frame, if any.
        self.inner.invalidate_active(&mut state);
        let backend = backend_of(&self.inner.runtime);
        let (token, texture_handle) = backend
            .begin_frame(self.inner.handle, self.inner.context.backend_handle())
            .map_err(NgpuError::from_backend)?;
        let suboptimal = backend.surface_take_suboptimal(self.inner.handle);
        let (width, height) = backend.surface_size(self.inner.handle);
        let format = backend.surface_format(self.inner.handle);
        state.active_texture = Some(texture_handle);
        drop(state);
        let texture = Texture::<'d, super::super::resource::InterpolatedKind>::borrowed_direct(
            &self.inner.runtime,
            texture_handle,
            (width, height, format),
            Some(Arc::clone(&self.inner) as super::super::encoder_impl::Keepalive),
        );
        Ok(SurfaceFrame {
            inner: Arc::clone(&self.inner),
            token,
            texture: SurfaceTexture::new(texture),
            suboptimal,
            presented: false,
            _surface: PhantomData,
        })
    }

    /// Recreate the swapchain. At zero width or height, does not recreate
    /// and `begin_frame` returns [`SurfaceError::Occluded`].
    ///
    /// # Errors
    /// Recreation fails.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        self.inner.invalidate_active(&mut state);
        if width == 0 || height == 0 {
            state.occluded = true;
            return Ok(());
        }
        let backend = backend_of(&self.inner.runtime);
        let result = backend
            .surface_resize(self.inner.handle, width, height)
            .map_err(crate::error::NgpuError::from_backend);
        // Occlusion only changes on success: a failed resize leaves the
        // previous swapchain (and occlusion state) usable.
        if result.is_ok() {
            state.occluded = false;
        }
        drop(state);
        result
    }

    /// Current pixel size.
    ///
    /// # Errors
    /// Backend lock fails.
    pub fn size(&self) -> Result<(u32, u32)> {
        Ok(backend_of(&self.inner.runtime).surface_size(self.inner.handle))
    }

    /// Swapchain pixel format; match pipeline `target_format` to it.
    /// On Vulkan this is never an sRGB format: the scratch image shares
    /// the swapchain format, so an `Srgb` preference reports the UNORM
    /// format actually selected (e.g. `Bgra8Unorm`).
    ///
    /// # Errors
    /// Backend lock fails.
    pub fn format(&self) -> Result<crate::types::RenderFormat> {
        let format = backend_of(&self.inner.runtime).surface_format(self.inner.handle);
        crate::types::RenderFormat::from_texture_format(format).ok_or_else(|| {
            crate::error::NgpuError::Validation(format!(
                "surface format {format:?} is not a render format"
            ))
        })
    }

    /// Supported formats, present modes, and alpha modes.
    ///
    /// # Errors
    /// Backend query fails.
    pub fn capabilities(&self) -> Result<SurfaceCapabilities> {
        backend_of(&self.inner.runtime)
            .surface_capabilities(self.inner.handle)
            .map_err(crate::error::NgpuError::from_backend)
    }

    /// Change the present mode.
    ///
    /// # Errors
    /// Backend does not support `mode`.
    pub fn set_present_mode(&mut self, mode: PresentMode) -> Result<()> {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        self.inner.invalidate_active(&mut state);
        let backend = backend_of(&self.inner.runtime);
        let result = backend
            .surface_set_present_mode(self.inner.handle, mode)
            .map_err(crate::error::NgpuError::from_backend);
        drop(state);
        result
    }
}

impl Drop for Surface<'_, '_> {
    fn drop(&mut self) {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        self.inner.invalidate_active(&mut state);
        drop(state);
    }
}

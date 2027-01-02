use super::super::resource::{TextureLease, backend_of};
use crate::backend::BarrierResource;
use crate::context::Context;
use crate::handles::{SurfaceHandle, TextureHandle};
use crate::runtime::Runtime;
use std::sync::{Mutex, Weak};

pub(super) struct SurfaceInner {
    pub(super) runtime: Runtime,
    pub(super) context: Context,
    pub(super) handle: SurfaceHandle,
    /// Serializes lifecycle changes so a frame lease is never handed out
    /// or retired concurrently with another change.
    pub(super) lifecycle: Mutex<SurfaceState>,
}

#[derive(Default)]
pub(super) struct SurfaceState {
    /// Set at zero window area; `begin_frame` reports [`crate::error::SurfaceError::Occluded`].
    pub(super) occluded: bool,
    /// Lease of the open frame. The frame borrows the surface mutably,
    /// so this is only still set at `resize`/`set_present_mode`/drop
    /// when the frame was forgotten (`mem::forget`); invalidating it
    /// then retires the leaked frame and expires texture clones.
    pub(super) active_lease: Option<Weak<TextureLease>>,
    /// Active frame image handle, forgotten from usage trackers when the
    /// frame retires, before the swapchain can reuse the handle.
    pub(super) active_texture: Option<TextureHandle>,
}

impl SurfaceInner {
    /// Invalidate the active lease, forget its image handle, and return
    /// the acquired image to the backend (discard present on Vulkan).
    /// Backend abandon is idempotent, so calling it with no frame
    /// outstanding (or after a present) is a no-op.
    ///
    /// Lease invalidation releases its lock before tracker locks are taken,
    /// avoiding a lock-order cycle with `Queue::submit` (lease -> tracker);
    /// afterwards no new use can be recorded or submitted.
    pub(super) fn invalidate_active(&self, state: &mut SurfaceState) {
        if let Some(lease) = state.active_lease.take().and_then(|lease| lease.upgrade()) {
            lease.invalidate();
        }
        if let Some(texture) = state.active_texture.take() {
            self.runtime
                .forget_barrier_resource(BarrierResource::Texture(texture));
        }
        if let Err(error) =
            backend_of(&self.runtime).abandon_frame(self.handle, self.context.backend_handle())
        {
            tracing::warn!(?error, "abandoning the acquired surface image failed");
        }
    }
}

impl Drop for SurfaceInner {
    fn drop(&mut self) {
        self.runtime.inner.backend.destroy_surface(self.handle);
    }
}

use super::super::resource::TextureLease;
use crate::backend::BarrierResource;
use crate::context::Context;
use crate::runtime::Runtime;
use std::sync::{Mutex, Weak};

pub(super) struct SurfaceInner {
    pub(super) runtime: Runtime,
    pub(super) context: Context,
    pub(super) handle: u64,
    /// Serializes lifecycle changes so a frame lease is never handed out
    /// or retired concurrently with another change.
    pub(super) lifecycle: Mutex<SurfaceState>,
}

#[derive(Default)]
pub(super) struct SurfaceState {
    /// Set at zero window area; `begin_frame` reports [`crate::error::SurfaceError::Occluded`].
    pub(super) occluded: bool,
    pub(super) destroyed: bool,
    pub(super) active_lease: Option<Weak<TextureLease>>,
    /// Active frame image handle, forgotten from usage trackers when the
    /// frame retires, before the swapchain can reuse the handle.
    pub(super) active_texture: Option<u64>,
}

impl SurfaceInner {
    /// Invalidate the active lease, then forget its image handle.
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
    }
}

impl Drop for SurfaceInner {
    fn drop(&mut self) {
        self.runtime.inner.backend.destroy_surface(self.handle);
    }
}

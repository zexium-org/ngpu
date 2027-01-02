use super::super::resource_impl::backend_of;
use crate::backend::BarrierResource;
use crate::context::Context;
use crate::handles::{SurfaceHandle, TextureHandle};
use crate::runtime::Runtime;
use std::sync::Mutex;

pub(super) struct SurfaceInner {
    pub(super) runtime: Runtime,
    pub(super) context: Context,
    pub(super) handle: SurfaceHandle,
    /// Serializes lifecycle changes so a frame is never handed out
    /// or retired concurrently with another change.
    pub(super) lifecycle: Mutex<SurfaceState>,
}

#[derive(Default)]
pub(super) struct SurfaceState {
    /// Set at zero window area; `begin_frame` reports [`crate::error::SurfaceError::Occluded`].
    pub(super) occluded: bool,
    /// Active frame image handle, forgotten from usage trackers when the
    /// frame retires, before the swapchain can reuse the handle.
    /// Still set at `resize`/`set_present_mode`/drop only when the
    /// frame was forgotten (`mem::forget`); abandoning it then
    /// retires the leaked frame. Borrowed ids/encoders of a
    /// forgotten frame cannot be used afterwards: forgetting moves
    /// the frame, which conflicts with their live borrow.
    pub(super) active_texture: Option<TextureHandle>,
}

impl SurfaceInner {
    /// Forget the active image handle and return the acquired
    /// image to the backend (discard present on Vulkan). Backend
    /// abandon is idempotent, so calling it with no frame
    /// outstanding (or after a present) is a no-op.
    pub(super) fn invalidate_active(&self, state: &mut SurfaceState) {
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

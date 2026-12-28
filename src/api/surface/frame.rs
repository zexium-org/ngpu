use super::super::Result;
use super::super::queue::SubmissionIndex;
use super::super::resource::{Texture, TextureLease, backend_of};
use super::inner::SurfaceInner;
use crate::backend::{BarrierResource, FrameToken};
use crate::error::NgpuError;
use crate::sync::MutexExt;
use std::sync::{Arc, Weak};

/// Acquired swapchain image; presents via [`Self::present`], or on drop if not yet presented.
pub struct SurfaceFrame {
    pub(super) inner: Arc<SurfaceInner>,
    pub(super) lease: Arc<TextureLease>,
    pub(super) token: FrameToken,
    pub(super) texture: Texture,
    pub(super) suboptimal: bool,
    pub(super) presented: bool,
}

impl SurfaceFrame {
    /// Swapchain was suboptimal at acquire; `resize` before the next frame.
    #[must_use]
    pub const fn suboptimal(&self) -> bool {
        self.suboptimal
    }

    /// Write target for this frame (`Direct`, UAV-writable); copied to the swapchain at present.
    #[must_use]
    pub const fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Present. `after` is the last submission containing this frame's
    /// rendering; `None` submits a frame-closing submission.
    ///
    /// # Errors
    /// Copy or present fails.
    pub fn present(mut self, after: Option<SubmissionIndex>) -> Result<SubmissionIndex> {
        self.present_inner(after)
    }

    fn present_inner(&mut self, after: Option<SubmissionIndex>) -> Result<SubmissionIndex> {
        self.presented = true;
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        if let Some(index) = after
            && !index.belongs_to(self.inner.context.id())
        {
            return Err(NgpuError::Validation(
                "submission index belongs to a different queue".to_owned(),
            ));
        }
        if state.destroyed || !self.lease.is_valid() {
            return Err(NgpuError::Validation(
                "surface frame is no longer valid after resize or surface destruction".to_owned(),
            ));
        }
        self.lease.invalidate();
        if state
            .active_lease
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|lease| Arc::ptr_eq(&lease, &self.lease))
        {
            state.active_lease = None;
            state.active_texture = None;
        }
        // Forget the handle before backend present so the next frame reusing
        // it cannot inherit synced usage; the lease is already invalid.
        self.inner
            .runtime
            .forget_barrier_resource(BarrierResource::Texture(self.texture.raw()));
        let runtime = &self.inner.runtime;
        let submit_value = match after {
            Some(index) => index.value(),
            None => backend_of(runtime)
                .submit_frame(&self.token)
                .map_err(crate::error::NgpuError::from_backend)?,
        };
        let work = backend_of(runtime)
            .take_present_gpu_work(self.token, submit_value)
            .map_err(crate::error::NgpuError::from_backend)?;
        let finish = work.run().map_err(crate::error::NgpuError::from_backend)?;
        let present_value = backend_of(runtime)
            .finish_present(finish, submit_value)
            .map_err(crate::error::NgpuError::from_backend)?;
        self.inner
            .context
            .advance_high_water_timeline(present_value);
        drop(state);
        Ok(SubmissionIndex::new(self.inner.context.id(), present_value))
    }
}

impl Drop for SurfaceFrame {
    fn drop(&mut self) {
        if !self.presented
            && let Err(error) = self.present_inner(None)
        {
            tracing::warn!(?error, "implicit present of an abandoned frame failed");
        }
    }
}

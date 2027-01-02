use super::super::Result;
use super::super::queue::SubmissionIndex;
use super::super::resource::{
    BindlessId, DirectKind, ReadWriteAccess, StorageImageCategory, Texture, TextureLease,
    WriteAccess, backend_of,
};
use super::handle::Surface;
use super::inner::SurfaceInner;
use crate::backend::{BarrierResource, FrameToken};
use crate::error::NgpuError;
use crate::sync::MutexExt;
use std::marker::PhantomData;
use std::sync::{Arc, Weak};

/// Swapchain image of one acquired frame.
///
/// Deliberately not `Clone` and with no `Texture` escape: the image
/// cannot outlive its frame through this type, so no lease check is
/// needed while the frame is alive. Two escapes remain, both
/// lease-checked at record/submit time: [`Self::bindless_id`] (the
/// id expires with the frame) and a recorded
/// [`CommandBuffer`](super::super::CommandBuffer) submitted after
/// present (its held lease is revalidated at submit).
///
/// `'f` is the frame borrow; `'d` is the device brand.
pub struct SurfaceTexture<'f, 'd> {
    texture: Texture<'d, DirectKind>,
    lease: Arc<TextureLease>,
    _frame: PhantomData<&'f ()>,
}

impl<'d> SurfaceTexture<'_, 'd> {
    pub(super) const fn new(texture: Texture<'d, DirectKind>, lease: Arc<TextureLease>) -> Self {
        Self {
            texture,
            lease,
            _frame: PhantomData,
        }
    }

    #[cfg(test)]
    pub(crate) fn raw(&self) -> crate::handles::TextureHandle {
        self.texture.raw()
    }

    pub(in super::super) const fn texture(&self) -> &Texture<'d, DirectKind> {
        &self.texture
    }

    pub(in super::super) fn lease(&self) -> Arc<TextureLease> {
        Arc::clone(&self.lease)
    }

    #[must_use]
    pub fn width(&self) -> u32 {
        self.texture.width()
    }

    #[must_use]
    pub fn height(&self) -> u32 {
        self.texture.height()
    }

    #[must_use]
    pub fn format(&self) -> crate::types::TextureFormat {
        self.texture.format()
    }

    #[must_use]
    pub fn mip_levels(&self) -> u32 {
        self.texture.mip_levels()
    }

    #[must_use]
    pub fn kind(&self) -> crate::types::TextureKind {
        self.texture.kind()
    }

    #[must_use]
    pub fn flags(&self) -> crate::types::TextureFlags {
        self.texture.flags()
    }

    /// Bindless id for `access` at `mip_level`; `None` if invalid
    /// or the frame already presented. The id carries the frame
    /// lease: using it after present is a record/submit-time
    /// validation error, never a silent alias of the next frame.
    #[must_use]
    pub fn bindless_id(
        &self,
        access: crate::types::ResourceAccess,
        mip_level: u32,
    ) -> Option<BindlessId<'d>> {
        self.texture
            .bindless_id_leased(access, mip_level, Some(&self.lease))
    }

    /// Storage UAV write id for `mip_level`.
    #[must_use]
    pub fn write_id(
        &self,
        mip_level: u32,
    ) -> Option<BindlessId<'d, StorageImageCategory, WriteAccess>> {
        self.bindless_id(crate::types::ResourceAccess::Write, mip_level)
            .map(BindlessId::retype)
    }

    /// Storage UAV read-write id for `mip_level`.
    #[must_use]
    pub fn read_write_id(
        &self,
        mip_level: u32,
    ) -> Option<BindlessId<'d, StorageImageCategory, ReadWriteAccess>> {
        self.bindless_id(crate::types::ResourceAccess::ReadWrite, mip_level)
            .map(BindlessId::retype)
    }
}

/// Acquired swapchain image.
///
/// Presents via [`Self::present`], or on drop if not yet presented.
/// `'w` is the surface's window borrow; `'s` is the mutable borrow of
/// the surface itself, so no second frame, resize, or present-mode
/// change can start while this frame is alive. `'d` is the device
/// brand.
#[must_use = "bind the frame to a variable; dropping it presents immediately"]
pub struct SurfaceFrame<'w, 's, 'd> {
    pub(super) inner: Arc<SurfaceInner>,
    pub(super) token: FrameToken,
    pub(super) texture: SurfaceTexture<'s, 'd>,
    pub(super) suboptimal: bool,
    pub(super) presented: bool,
    pub(super) _surface: PhantomData<&'s mut Surface<'w, 'd>>,
}

impl<'d> SurfaceFrame<'_, '_, 'd> {
    /// Swapchain was suboptimal at acquire; `resize` before the next frame.
    #[must_use]
    pub const fn suboptimal(&self) -> bool {
        self.suboptimal
    }

    /// Write target for this frame (`Direct`, UAV-writable); copied to the swapchain at present.
    #[must_use]
    pub const fn texture(&self) -> &SurfaceTexture<'_, 'd> {
        &self.texture
    }

    /// Present. `after` is the last submission containing this frame's
    /// rendering; `None` submits a frame-closing submission.
    ///
    /// Consumes the frame; presenting twice does not compile.
    ///
    /// ```no_run
    /// use ngpu::api::SurfaceFrame;
    /// fn once(frame: SurfaceFrame<'_, '_, '_>) { let _ = frame.present(None); }
    /// ```
    ///
    /// ```compile_fail
    /// use ngpu::api::SurfaceFrame;
    /// fn twice(frame: SurfaceFrame<'_, '_, '_>) {
    ///     let _ = frame.present(None);
    ///     let _ = frame.present(None);
    /// }
    /// ```
    ///
    /// # Errors
    /// Copy or present fails, or `after` belongs to a different queue. On a
    /// backend failure the acquired image is returned (discard present)
    /// before the error is reported, so the next `begin_frame` can proceed.
    /// A wrong-queue `after` leaves the frame unpresented, so dropping it
    /// presents implicitly with no `after`.
    pub fn present(mut self, after: Option<SubmissionIndex<'d>>) -> Result<SubmissionIndex<'d>> {
        self.present_inner(after)
    }

    fn present_inner(&mut self, after: Option<SubmissionIndex<'d>>) -> Result<SubmissionIndex<'d>> {
        // Queue validation first: on failure the frame stays unpresented
        // and drop presents it implicitly instead of stranding the image.
        if let Some(index) = after
            && !index.belongs_to(self.inner.context.id())
        {
            return Err(NgpuError::Validation(
                "submission index belongs to a different queue".to_owned(),
            ));
        }
        self.presented = true;
        // Retained-budget relief is flush-only here: present must not
        // wait, and the lifecycle lock below must never be held across
        // a wait. The waiting form runs at `Queue::submit`.
        self.inner.context.flush_retained_if_over_budget();
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        if !self.texture.lease.is_valid() {
            return Err(NgpuError::Validation(
                "surface frame is no longer valid".to_owned(),
            ));
        }
        self.texture.lease.invalidate();
        if state
            .active_lease
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|lease| Arc::ptr_eq(&lease, &self.texture.lease))
        {
            state.active_lease = None;
            state.active_texture = None;
        }
        // Forget the handle before backend present so the next frame reusing
        // it cannot inherit synced usage; the lease is already invalid.
        self.inner
            .runtime
            .forget_barrier_resource(BarrierResource::Texture(self.texture.texture().raw()));
        let runtime = &self.inner.runtime;
        let result = (|| -> Result<SubmissionIndex<'d>> {
            let submit_value = match after {
                Some(index) => index.value(),
                None => backend_of(runtime)
                    .submit_frame(&self.token)
                    .map_err(NgpuError::from_backend)?,
            };
            let work = backend_of(runtime)
                .take_present_gpu_work(self.token, submit_value)
                .map_err(NgpuError::from_backend)?;
            let finish = work.run().map_err(NgpuError::from_backend)?;
            let present_value = backend_of(runtime)
                .finish_present(finish, submit_value)
                .map_err(NgpuError::from_backend)?;
            self.inner
                .context
                .advance_high_water_timeline(present_value);
            Ok(SubmissionIndex::new(self.inner.context.id(), present_value))
        })();
        if result.is_err()
            && let Err(error) =
                backend_of(runtime).abandon_frame(self.inner.handle, self.token.context)
        {
            tracing::warn!(
                ?error,
                "abandoning the acquired surface image after present failure failed"
            );
        }
        drop(state);
        result
    }
}

impl Drop for SurfaceFrame<'_, '_, '_> {
    fn drop(&mut self) {
        if !self.presented
            && let Err(error) = self.present_inner(None)
        {
            tracing::warn!(?error, "implicit present of an abandoned frame failed");
        }
    }
}

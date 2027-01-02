use super::super::device::SubmissionIndex;
use super::super::error::Result;
use super::super::resource::{
    AnyAccess, AnyCategory, DirectKind, FrameBindlessId, ReadWriteAccess, StorageImageCategory,
    Texture, WriteAccess,
};
use super::super::resource_impl::backend_of;
use super::handle::Surface;
use super::inner::SurfaceInner;
use crate::backend::{BarrierResource, FrameToken};
use crate::error::NgpuError;
use crate::sync::MutexExt;
use std::marker::PhantomData;
use std::sync::Arc;

/// Swapchain image of one acquired frame.
///
/// Deliberately not `Clone` and with no `Texture` escape. The two
/// former lease escapes are closed by lifetimes instead:
/// [`Self::bindless_id`] carries the borrow of this texture, so it
/// can only be recorded into a frame-borrowed encoder, and that
/// encoder's [`CommandBuffer`](super::super::encoder::CommandBuffer) must
/// be submitted before the frame can present (presenting moves
/// the frame while the borrow is live). No lease, generation, or
/// expiry check remains.
///
/// `'d` is the device brand; `'f` is the surface borrow.
pub struct SurfaceTexture<'d, 'f> {
    texture: Texture<'d, DirectKind>,
    _frame: PhantomData<&'f ()>,
}

impl<'d> SurfaceTexture<'d, '_> {
    pub(super) const fn new(texture: Texture<'d, DirectKind>) -> Self {
        Self {
            texture,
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

    #[must_use]
    /// Frame width.
    pub fn width(&self) -> u32 {
        self.texture.width()
    }

    #[must_use]
    /// Frame height.
    pub fn height(&self) -> u32 {
        self.texture.height()
    }

    #[must_use]
    /// Frame format.
    pub fn format(&self) -> crate::types::TextureFormat {
        self.texture.format()
    }

    #[must_use]
    /// Mip level count (always 1 for a swapchain image).
    pub fn mip_levels(&self) -> u32 {
        self.texture.mip_levels()
    }

    #[must_use]
    /// Texture kind of the frame image.
    pub fn kind(&self) -> crate::types::TextureKind {
        self.texture.kind()
    }

    #[must_use]
    /// Usage flags of the frame image.
    pub fn flags(&self) -> crate::types::TextureFlags {
        self.texture.flags()
    }

    /// Bindless id for `access` at `mip_level`; `None` if invalid.
    /// The id carries the borrow of this texture: it can only be
    /// recorded into an encoder from
    /// [`SurfaceFrame::encoder`], and that recording must
    /// submit before present. Using it after present does not
    /// compile, so it can never alias the next frame.
    #[must_use]
    pub fn bindless_id(
        &self,
        access: crate::types::ResourceAccess,
        mip_level: u32,
    ) -> Option<FrameBindlessId<'d, '_, AnyCategory, AnyAccess>> {
        self.texture.bindless_id_frame(access, mip_level)
    }

    /// Storage UAV write id for `mip_level`.
    #[must_use]
    pub fn write_id(
        &self,
        mip_level: u32,
    ) -> Option<FrameBindlessId<'d, '_, StorageImageCategory, WriteAccess>> {
        self.bindless_id(crate::types::ResourceAccess::Write, mip_level)
            .map(FrameBindlessId::retype)
    }

    /// Storage UAV read-write id for `mip_level`.
    #[must_use]
    pub fn read_write_id(
        &self,
        mip_level: u32,
    ) -> Option<FrameBindlessId<'d, '_, StorageImageCategory, ReadWriteAccess>> {
        self.bindless_id(crate::types::ResourceAccess::ReadWrite, mip_level)
            .map(FrameBindlessId::retype)
    }
}

/// Acquired swapchain image.
///
/// Presents via [`Self::present`], or on drop if not yet presented.
/// `'d` is the device brand; `'w` is the surface's window borrow;
/// `'s` is the mutable borrow of the surface itself, so no second
/// frame, resize, or present-mode change can start while this
/// frame is alive.
#[must_use = "bind the frame to a variable; dropping it presents immediately"]
pub struct SurfaceFrame<'d, 'w, 's> {
    pub(super) inner: Arc<SurfaceInner>,
    pub(super) token: FrameToken,
    pub(super) texture: SurfaceTexture<'d, 's>,
    pub(super) suboptimal: bool,
    pub(super) presented: bool,
    pub(super) _surface: PhantomData<&'s mut Surface<'d, 'w>>,
}

impl<'d> SurfaceFrame<'d, '_, '_> {
    /// Swapchain was suboptimal at acquire; `resize` before the next frame.
    #[must_use]
    pub const fn suboptimal(&self) -> bool {
        self.suboptimal
    }

    /// Write target for this frame (`Direct`, UAV-writable); copied to the swapchain at present.
    #[must_use]
    pub const fn texture(&self) -> &SurfaceTexture<'d, '_> {
        &self.texture
    }

    /// Create an encoder borrowing this frame: the only encoder
    /// that can record this frame's surface image (bindless ids,
    /// barriers, declared uses, copies). Its command buffer must
    /// be submitted before [`Self::present`], because presenting
    /// moves the frame while the borrow is live. Ordinary
    /// encoders from `Device::create_command_encoder` cannot
    /// record surface work at all:
    ///
    /// ```compile_fail
    /// use ngpu::api::encoder::{CommandEncoder, TextureUse};
    /// use ngpu::api::surface::SurfaceTexture;
    /// fn ordinary<'d>(
    ///     encoder: &mut CommandEncoder<'d>,
    ///     texture: &SurfaceTexture<'d, '_>,
    /// ) {
    ///     encoder.barrier_surface(
    ///         texture,
    ///         TextureUse::COMPUTE_STORAGE_WRITE,
    ///         TextureUse::COMPUTE_SHADER_READ,
    ///     );
    /// }
    /// ```
    ///
    /// Presenting before submitting a frame recording does not
    /// compile:
    ///
    /// ```compile_fail
    /// use ngpu::api::device::Device;
    /// use ngpu::api::surface::SurfaceFrame;
    /// fn early<'d>(frame: SurfaceFrame<'_, '_, 'd>, device: &Device<'d>) {
    ///     let encoder = frame.encoder(device);
    ///     let buffer = encoder.finish().unwrap();
    ///     let _ = frame.present(None);
    ///     drop(buffer);
    /// }
    /// ```
    ///
    /// A surface bindless id cannot be stored as an ordinary
    /// (frame-less) id for use after present:
    ///
    /// ```compile_fail
    /// use ngpu::api::resource::{BindlessId, ResourceAccess};
    /// use ngpu::api::surface::SurfaceFrame;
    /// fn stash<'d>(frame: &SurfaceFrame<'d, '_, '_>) -> BindlessId<'d, ngpu::api::resource::AnyCategory, ngpu::api::resource::AnyAccess> {
    ///     frame.texture().bindless_id(ResourceAccess::Write, 0).unwrap()
    /// }
    /// ```
    pub fn encoder(
        &self,
        device: &super::super::device::Device<'d>,
    ) -> super::super::encoder::FrameCommandEncoder<'d, '_> {
        device.create_command_encoder_for_frame()
    }

    /// Present. `after` is the last submission containing this frame's
    /// rendering; `None` submits a frame-closing submission.
    ///
    /// Consumes the frame; presenting twice does not compile.
    ///
    /// ```no_run
    /// use ngpu::api::surface::SurfaceFrame;
    /// fn once(frame: SurfaceFrame<'_, '_, '_>) { let _ = frame.present(None); }
    /// ```
    ///
    /// ```compile_fail
    /// use ngpu::api::surface::SurfaceFrame;
    /// fn twice(frame: SurfaceFrame<'_, '_, '_>) {
    ///     let _ = frame.present(None);
    ///     let _ = frame.present(None);
    /// }
    /// ```
    ///
    /// # Errors
    /// Copy or present fails. On a backend failure the acquired
    /// image is returned (discard present) before the error is
    /// reported, so the next `begin_frame` can proceed. An `after`
    /// from another queue cannot be expressed: the brand proves
    /// identity.
    pub fn present(mut self, after: Option<SubmissionIndex<'d>>) -> Result<SubmissionIndex<'d>> {
        self.present_inner(after)
    }

    fn present_inner(&mut self, after: Option<SubmissionIndex<'d>>) -> Result<SubmissionIndex<'d>> {
        self.presented = true;
        // Retained-budget relief is flush-only here: present must not
        // wait, and the lifecycle lock below must never be held across
        // a wait. The waiting form runs at `Queue::submit`.
        self.inner.context.flush_retained_if_over_budget();
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        state.active_texture = None;
        // Forget the handle before backend present so the next frame reusing
        // it cannot inherit synced usage.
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

//! ウィンドウ表示: スワップチェーン取得 → 提出 → present。

use super::queue::{Queue, SubmissionIndex};
use super::resource::{Texture, TextureLease, backend_of};
use super::{Device, Result};
use crate::backend::FrameToken;
use crate::context::Context;
use crate::error::{NgpuError, SurfaceError};
use crate::runtime::Runtime;
use crate::sync::MutexExt;
use crate::types::{
    PresentMode, SurfaceCapabilities, SurfaceConfig, TextureFlags, TextureFormat, TextureKind,
};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::sync::{Arc, Mutex, Weak};

struct SurfaceInner {
    runtime: Runtime,
    context: Context,
    handle: u64,
    /// Serializes begin / present / resize / destruction so a frame lease is
    /// never handed out or retired concurrently with another lifecycle change.
    lifecycle: Mutex<SurfaceState>,
}

#[derive(Default)]
struct SurfaceState {
    /// Set while the window has zero area; `begin_frame` reports [`SurfaceError::Occluded`].
    occluded: bool,
    destroyed: bool,
    active_lease: Option<Weak<TextureLease>>,
}

impl SurfaceInner {
    fn invalidate_active(state: &mut SurfaceState) {
        if let Some(lease) = state.active_lease.take().and_then(|lease| lease.upgrade()) {
            lease.invalidate();
        }
    }
}

impl Drop for SurfaceInner {
    fn drop(&mut self) {
        // Cloned frame textures keep this alive, so backend destruction is
        // deferred until the surface, frame, and every clone are gone. The
        // lease was already invalidated when the `Surface` wrapper dropped,
        // so deferred destruction does not make a stale texture usable.
        self.runtime.inner.backend.destroy_surface(self.handle);
    }
}

/// ウィンドウへ直接表示する GPU サーフェス。`queue` の提出タイムラインに紐付く。
pub struct Surface {
    inner: Arc<SurfaceInner>,
}

impl Surface {
    /// `window` 用サーフェスを作る。フレームの提出と待機には同じ `queue` を使うこと。
    ///
    /// # Errors
    /// バックエンドがサーフェスを作れない場合。
    pub fn new<W>(
        device: &Device,
        queue: &Queue,
        window: &W,
        config: &SurfaceConfig,
    ) -> Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle,
    {
        if !std::sync::Arc::ptr_eq(&device.runtime().inner, &queue.context().runtime().inner) {
            return Err(NgpuError::Validation(
                "surface device and queue belong to different devices".to_owned(),
            ));
        }
        let runtime = device.runtime().clone();
        let handle = {
            let backend = backend_of(&runtime);
            backend.create_surface(runtime.inner.handle, window, window, config)
        }
        .map_err(crate::error::NgpuError::from_backend)?;
        let surface = Self {
            inner: Arc::new(SurfaceInner {
                runtime,
                context: queue.context().clone(),
                handle,
                lifecycle: Mutex::new(SurfaceState::default()),
            }),
        };
        if config.present_mode != PresentMode::Auto {
            surface.set_present_mode(config.present_mode)?;
        }
        Ok(surface)
    }

    /// 次のスワップチェーン画像を取得してフレームを開く。
    ///
    /// # Errors
    /// 回復可能な失敗は [`NgpuError::Surface`]。
    /// [`SurfaceError::Outdated`] は `resize` 後に再取得、[`SurfaceError::Lost`] はサーフェス再作成、
    /// [`SurfaceError::Timeout`] と [`SurfaceError::Occluded`] はフレームのスキップで対処する。
    pub fn begin_frame(&self) -> Result<SurfaceFrame> {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        if state.destroyed {
            return Err(NgpuError::Validation(
                "surface has been destroyed".to_owned(),
            ));
        }
        if state.occluded {
            return Err(SurfaceError::Occluded.into());
        }
        if state
            .active_lease
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|lease| lease.is_valid())
        {
            return Err(NgpuError::Validation(
                "surface already has an active frame".to_owned(),
            ));
        }
        let backend = backend_of(&self.inner.runtime);
        let (token, texture_handle) = backend
            .begin_frame(self.inner.handle, self.inner.context.backend_handle())
            .map_err(NgpuError::from_backend)?;
        let suboptimal = backend.surface_take_suboptimal(self.inner.handle);
        let (width, height) = backend.surface_size(self.inner.handle);
        let format = backend.surface_format(self.inner.handle);
        let lease = TextureLease::new();
        state.active_lease = Some(Arc::downgrade(&lease));
        let texture = Texture::borrowed(
            &self.inner.runtime,
            texture_handle,
            (width, height, format),
            (TextureKind::Direct, TextureFlags::empty()),
            Some(Arc::clone(&self.inner) as super::encoder::Keepalive),
            Some(Arc::clone(&lease)),
        );
        Ok(SurfaceFrame {
            inner: Arc::clone(&self.inner),
            lease,
            token,
            texture,
            suboptimal,
            presented: false,
        })
    }

    /// スワップチェーンを再作成する。
    ///
    /// 幅または高さが 0 の間は再作成せず、`begin_frame` が [`SurfaceError::Occluded`] を返す。
    ///
    /// # Errors
    /// 再作成に失敗した場合。
    pub fn resize(&self, width: u32, height: u32) -> Result<()> {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        if state.destroyed {
            return Err(NgpuError::Validation(
                "surface has been destroyed".to_owned(),
            ));
        }
        // Even a zero-area resize retires the acquired image: after the
        // window returns, callers must acquire a fresh frame rather than
        // submit work recorded against the old extent/swapchain.
        SurfaceInner::invalidate_active(&mut state);
        let zero_area = width == 0 || height == 0;
        state.occluded = zero_area;
        if zero_area {
            return Ok(());
        }
        let backend = backend_of(&self.inner.runtime);
        backend
            .surface_resize(self.inner.handle, width, height)
            .map_err(crate::error::NgpuError::from_backend)
    }

    /// 現在のピクセル寸法。
    ///
    /// # Errors
    /// バックエンドのロックに失敗した場合。
    pub fn size(&self) -> Result<(u32, u32)> {
        Ok(backend_of(&self.inner.runtime).surface_size(self.inner.handle))
    }

    /// スワップチェーンのピクセル形式。パイプラインの `target_format` と一致させる。
    ///
    /// # Errors
    /// バックエンドのロックに失敗した場合。
    pub fn format(&self) -> Result<TextureFormat> {
        Ok(backend_of(&self.inner.runtime).surface_format(self.inner.handle))
    }

    /// サーフェスが対応する形式・表示モード・アルファモード。
    ///
    /// # Errors
    /// バックエンドが問い合わせに失敗した場合。
    pub fn capabilities(&self) -> Result<SurfaceCapabilities> {
        backend_of(&self.inner.runtime)
            .surface_capabilities(self.inner.handle)
            .map_err(crate::error::NgpuError::from_backend)
    }

    /// 表示モードを変更する。
    ///
    /// # Errors
    /// バックエンドが非対応のモードの場合。
    pub fn set_present_mode(&self, mode: PresentMode) -> Result<()> {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        if state.destroyed {
            return Err(NgpuError::Validation(
                "surface has been destroyed".to_owned(),
            ));
        }
        // Some backends recreate the swapchain for a present-mode change.
        SurfaceInner::invalidate_active(&mut state);
        let backend = backend_of(&self.inner.runtime);
        backend
            .surface_set_present_mode(self.inner.handle, mode)
            .map_err(crate::error::NgpuError::from_backend)
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        let mut state = self.inner.lifecycle.lock_unpoisoned();
        state.destroyed = true;
        SurfaceInner::invalidate_active(&mut state);
    }
}

/// 取得済みスワップチェーン画像。[`Self::present`] で表示する。Drop 時は未表示なら表示する。
pub struct SurfaceFrame {
    inner: Arc<SurfaceInner>,
    lease: Arc<TextureLease>,
    token: FrameToken,
    texture: Texture,
    suboptimal: bool,
    presented: bool,
}

impl SurfaceFrame {
    /// 取得時にスワップチェーンが最適でないと報告された場合 `true`。次のフレームまでに `resize` を推奨する。
    #[must_use]
    pub const fn suboptimal(&self) -> bool {
        self.suboptimal
    }

    /// このフレームの書き込み先テクスチャ（`Direct`、UAV 書き込み可）。present 時にスワップチェーンへコピーされる。
    #[must_use]
    pub const fn texture(&self) -> &Texture {
        &self.texture
    }

    /// 表示する。`after` は、このフレームの描画を含む最後の提出。`None` ならフレーム括りの提出を行う。
    ///
    /// # Errors
    /// コピーまたは表示に失敗した場合。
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
        // Retire the image before handing it to present. Work already
        // submitted is ordered by `after`; work merely recorded against a
        // clone will now fail at finish/submit instead of using a recycled
        // swapchain image.
        self.lease.invalidate();
        if state
            .active_lease
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|lease| Arc::ptr_eq(&lease, &self.lease))
        {
            state.active_lease = None;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Access, Device, ResourceBarrier, Stage, TextureDataLayout, Usage};
    use crate::types::ResourceAccess;

    struct MockWindow;

    impl HasWindowHandle for MockWindow {
        fn window_handle(
            &self,
        ) -> std::result::Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
        {
            Ok(unsafe {
                raw_window_handle::WindowHandle::borrow_raw(
                    raw_window_handle::RawWindowHandle::Web(
                        raw_window_handle::WebWindowHandle::new(0),
                    ),
                )
            })
        }
    }

    impl HasDisplayHandle for MockWindow {
        fn display_handle(
            &self,
        ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
        {
            Ok(unsafe {
                raw_window_handle::DisplayHandle::borrow_raw(
                    raw_window_handle::RawDisplayHandle::Web(
                        raw_window_handle::WebDisplayHandle::new(),
                    ),
                )
            })
        }
    }

    #[test]
    fn creates_resizes_and_presents_on_mock() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let surface = Surface::new(&device, &queue, &MockWindow, &SurfaceConfig::default())?;
        assert_eq!(surface.size()?, (800, 600));
        surface.resize(640, 480)?;
        assert_eq!(surface.size()?, (640, 480));

        let frame = surface.begin_frame()?;
        assert_eq!(
            (frame.texture().width(), frame.texture().height()),
            (640, 480)
        );
        assert!(!frame.suboptimal());
        frame.present(None)?;
        Ok(())
    }

    #[test]
    fn zero_area_resize_reports_occluded_until_restored() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let surface = Surface::new(&device, &queue, &MockWindow, &SurfaceConfig::default())?;

        surface.resize(0, 480)?;
        assert!(matches!(
            surface.begin_frame(),
            Err(NgpuError::Surface(SurfaceError::Occluded))
        ));
        assert_eq!(surface.size()?, (800, 600));

        surface.resize(640, 480)?;
        surface.begin_frame()?.present(None)?;
        Ok(())
    }

    fn assert_clone_expired(device: &Device, queue: &Queue, texture: &Texture) {
        assert_eq!(texture.bindless_id(ResourceAccess::Write, 0), None);
        let mut encoder = device.create_command_encoder(None);
        encoder.barrier(&[ResourceBarrier::Texture {
            texture,
            before: Usage {
                access: Access::Write,
                stage: Stage::Compute,
            },
            after: Usage {
                access: Access::Read,
                stage: Stage::Compute,
            },
        }]);
        assert!(encoder.finish().is_err());
        let region = TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
        let bytes = vec![0; texture.format().bytes_per_pixel() as usize];
        assert!(queue.write_texture(texture, &bytes, &region).is_err());
    }

    #[test]
    fn cloned_texture_expires_on_present_and_recorded_work_cannot_submit() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let surface = Surface::new(&device, &queue, &MockWindow, &SurfaceConfig::default())?;
        let frame = surface.begin_frame()?;
        let clone = frame.texture().clone();
        assert!(clone.bindless_id(ResourceAccess::Write, 0).is_some());

        let mut encoder = device.create_command_encoder(None);
        encoder.barrier(&[ResourceBarrier::Texture {
            texture: &clone,
            before: Usage {
                access: Access::Write,
                stage: Stage::Compute,
            },
            after: Usage {
                access: Access::Read,
                stage: Stage::Compute,
            },
        }]);
        let recorded = encoder.finish()?;

        frame.present(None)?;
        assert!(queue.submit([recorded]).is_err());
        assert_clone_expired(&device, &queue, &clone);
        Ok(())
    }

    #[test]
    fn cloned_texture_and_frame_expire_on_resize() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let surface = Surface::new(&device, &queue, &MockWindow, &SurfaceConfig::default())?;
        let frame = surface.begin_frame()?;
        let clone = frame.texture().clone();
        assert!(surface.begin_frame().is_err());

        surface.resize(640, 480)?;
        assert_clone_expired(&device, &queue, &clone);
        assert!(frame.present(None).is_err());

        surface.begin_frame()?.present(None)?;
        Ok(())
    }

    #[test]
    fn cloned_texture_and_frame_expire_on_surface_drop() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let surface = Surface::new(&device, &queue, &MockWindow, &SurfaceConfig::default())?;
        let frame = surface.begin_frame()?;
        let clone = frame.texture().clone();

        drop(surface);
        assert_clone_expired(&device, &queue, &clone);
        assert!(frame.present(None).is_err());
        Ok(())
    }

    #[test]
    fn capabilities_list_the_surface_format() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let surface = Surface::new(&device, &queue, &MockWindow, &SurfaceConfig::default())?;
        let capabilities = surface.capabilities()?;
        assert!(capabilities.formats.contains(&surface.format()?));
        assert!(!capabilities.present_modes.contains(&PresentMode::Auto));
        Ok(())
    }
}

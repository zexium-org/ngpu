//! ウィンドウ表示: スワップチェーン取得 → 提出 → present。

use super::queue::{Queue, SubmissionIndex};
use super::resource::{Texture, backend_of};
use super::{Device, Result};
use crate::backend::FrameToken;
use crate::context::Context;
use crate::error::{NgpuError, SurfaceError};
use crate::runtime::Runtime;
use crate::types::{
    PresentMode, SurfaceCapabilities, SurfaceConfig, TextureFlags, TextureFormat, TextureKind,
};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::sync::atomic::{AtomicBool, Ordering};

/// ウィンドウへ直接表示する GPU サーフェス。`queue` の提出タイムラインに紐付く。
pub struct Surface {
    runtime: Runtime,
    context: Context,
    handle: u64,
    /// Set while the window has zero area; `begin_frame` reports [`SurfaceError::Occluded`].
    occluded: AtomicBool,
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
            runtime,
            context: queue.context().clone(),
            handle,
            occluded: AtomicBool::new(false),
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
        if self.occluded.load(Ordering::Relaxed) {
            return Err(SurfaceError::Occluded.into());
        }
        let backend = backend_of(&self.runtime);
        let (token, texture_handle) = backend
            .begin_frame(self.handle, self.context.backend_handle())
            .map_err(NgpuError::from_backend)?;
        let suboptimal = backend.surface_take_suboptimal(self.handle);
        let (width, height) = backend.surface_size(self.handle);
        let format = backend.surface_format(self.handle);
        let texture = Texture::borrowed(
            &self.runtime,
            texture_handle,
            (width, height, format),
            (TextureKind::Direct, TextureFlags::empty()),
            None,
        );
        Ok(SurfaceFrame {
            runtime: self.runtime.clone(),
            context: self.context.clone(),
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
        let zero_area = width == 0 || height == 0;
        self.occluded.store(zero_area, Ordering::Relaxed);
        if zero_area {
            return Ok(());
        }
        let backend = backend_of(&self.runtime);
        backend
            .surface_resize(self.handle, width, height)
            .map_err(crate::error::NgpuError::from_backend)
    }

    /// 現在のピクセル寸法。
    ///
    /// # Errors
    /// バックエンドのロックに失敗した場合。
    pub fn size(&self) -> Result<(u32, u32)> {
        Ok(backend_of(&self.runtime).surface_size(self.handle))
    }

    /// スワップチェーンのピクセル形式。パイプラインの `target_format` と一致させる。
    ///
    /// # Errors
    /// バックエンドのロックに失敗した場合。
    pub fn format(&self) -> Result<TextureFormat> {
        Ok(backend_of(&self.runtime).surface_format(self.handle))
    }

    /// サーフェスが対応する形式・表示モード・アルファモード。
    ///
    /// # Errors
    /// バックエンドが問い合わせに失敗した場合。
    pub fn capabilities(&self) -> Result<SurfaceCapabilities> {
        backend_of(&self.runtime)
            .surface_capabilities(self.handle)
            .map_err(crate::error::NgpuError::from_backend)
    }

    /// 表示モードを変更する。
    ///
    /// # Errors
    /// バックエンドが非対応のモードの場合。
    pub fn set_present_mode(&self, mode: PresentMode) -> Result<()> {
        let backend = backend_of(&self.runtime);
        backend
            .surface_set_present_mode(self.handle, mode)
            .map_err(crate::error::NgpuError::from_backend)
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        self.runtime.inner.backend.destroy_surface(self.handle);
    }
}

/// 取得済みスワップチェーン画像。[`Self::present`] で表示する。Drop 時は未表示なら表示する。
pub struct SurfaceFrame {
    runtime: Runtime,
    context: Context,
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
        let submit_value = match after {
            Some(index) if !index.belongs_to(self.context.id()) => {
                return Err(NgpuError::Validation(
                    "submission index belongs to a different queue".to_owned(),
                ));
            }
            Some(index) => index.value(),
            None => backend_of(&self.runtime)
                .submit_frame(&self.token)
                .map_err(crate::error::NgpuError::from_backend)?,
        };
        let work = backend_of(&self.runtime)
            .take_present_gpu_work(self.token, submit_value)
            .map_err(crate::error::NgpuError::from_backend)?;
        let finish = work.run().map_err(crate::error::NgpuError::from_backend)?;
        let present_value = backend_of(&self.runtime)
            .finish_present(finish, submit_value)
            .map_err(crate::error::NgpuError::from_backend)?;
        self.context.advance_high_water_timeline(present_value);
        Ok(SubmissionIndex::new(self.context.id(), present_value))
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
    use crate::api::Device;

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

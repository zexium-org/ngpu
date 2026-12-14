//! ウィンドウ表示: スワップチェーン取得 → 提出 → present。

use super::queue::{Queue, SubmissionIndex};
use super::resource::{Texture, lock_backend};
use super::{Device, Result};
use crate::backend::FrameToken;
use crate::context::Context;
use crate::runtime::Runtime;
use crate::types::{PresentMode, SurfaceConfig, TextureFormat};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

/// ウィンドウへ直接表示する GPU サーフェス。`queue` の提出タイムラインに紐付く。
pub struct Surface {
    runtime: Runtime,
    context: Context,
    handle: u64,
}

impl Surface {
    /// `window` 用サーフェスを作る。フレームの提出と待機には同じ `queue` を使うこと。
    ///
    /// # Errors
    /// バックエンドがサーフェスを作れない場合。
    pub fn new<W>(device: &Device, queue: &Queue, window: &W, config: &SurfaceConfig) -> Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle,
    {
        let runtime = device.runtime().clone();
        let handle = {
            let mut backend = lock_backend(&runtime)?;
            backend.create_surface(runtime.inner.handle, window, window, config.depth_format)
        }?;
        let surface = Self {
            runtime,
            context: queue.context().clone(),
            handle,
        };
        if config.present_mode != PresentMode::Auto {
            surface.set_present_mode(config.present_mode)?;
        }
        Ok(surface)
    }

    /// 次のスワップチェーン画像を取得してフレームを開く。
    ///
    /// # Errors
    /// 画像取得に失敗した場合（サーフェス喪失・リサイズ待ちなど）。
    pub fn begin_frame(&self) -> Result<SurfaceFrame> {
        let mut backend = lock_backend(&self.runtime)?;
        let (token, texture_handle) = backend.begin_frame(self.handle, self.context.backend_handle())?;
        let (width, height) = backend.surface_size(self.handle);
        let format = backend.surface_format(self.handle);
        drop(backend);
        let texture = Texture::borrowed(&self.runtime, texture_handle, width, height, format)?;
        Ok(SurfaceFrame {
            runtime: self.runtime.clone(),
            context: self.context.clone(),
            token,
            texture,
            presented: false,
        })
    }

    /// スワップチェーンを再作成する。0 サイズは無視する。
    ///
    /// # Errors
    /// 再作成に失敗した場合。
    pub fn resize(&self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let mut backend = lock_backend(&self.runtime)?;
        Ok(backend.surface_resize(self.handle, width, height)?)
    }

    /// 現在のピクセル寸法。
    ///
    /// # Errors
    /// バックエンドのロックに失敗した場合。
    pub fn size(&self) -> Result<(u32, u32)> {
        Ok(lock_backend(&self.runtime)?.surface_size(self.handle))
    }

    /// スワップチェーンのピクセル形式。パイプラインの `target_format` と一致させる。
    ///
    /// # Errors
    /// バックエンドのロックに失敗した場合。
    pub fn format(&self) -> Result<TextureFormat> {
        Ok(lock_backend(&self.runtime)?.surface_format(self.handle))
    }

    /// 表示モードを変更する。
    ///
    /// # Errors
    /// バックエンドが非対応のモードの場合。
    pub fn set_present_mode(&self, mode: PresentMode) -> Result<()> {
        let mut backend = lock_backend(&self.runtime)?;
        Ok(backend.surface_set_present_mode(self.handle, mode)?)
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        if let Ok(mut backend) = self.runtime.inner.backend.lock() {
            backend.destroy_surface(self.handle);
        }
    }
}

/// 取得済みスワップチェーン画像。[`Self::present`] で表示する。Drop 時は未表示なら表示する。
pub struct SurfaceFrame {
    runtime: Runtime,
    context: Context,
    token: FrameToken,
    texture: Texture,
    presented: bool,
}

impl SurfaceFrame {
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
            Some(index) => index.value(),
            None => lock_backend(&self.runtime)?.submit_frame(&self.token)?,
        };
        let work = lock_backend(&self.runtime)?.take_present_gpu_work(self.token, submit_value)?;
        let finish = work.run()?;
        let present_value = lock_backend(&self.runtime)?.finish_present(finish, submit_value)?;
        self.context.advance_high_water_timeline(present_value);
        Ok(SubmissionIndex::from_value(present_value))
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
        ) -> std::result::Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
            Ok(unsafe {
                raw_window_handle::WindowHandle::borrow_raw(raw_window_handle::RawWindowHandle::Web(
                    raw_window_handle::WebWindowHandle::new(0),
                ))
            })
        }
    }

    impl HasDisplayHandle for MockWindow {
        fn display_handle(
            &self,
        ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
            Ok(unsafe {
                raw_window_handle::DisplayHandle::borrow_raw(raw_window_handle::RawDisplayHandle::Web(
                    raw_window_handle::WebDisplayHandle::new(),
                ))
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
        assert_eq!((frame.texture().width(), frame.texture().height()), (640, 480));
        frame.present(None)?;
        Ok(())
    }
}

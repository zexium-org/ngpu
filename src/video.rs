//! 平面ビデオフレーム（NV12 / YUV420P / P010）のアップロードとバインドレス ID 供給。
//!
//! 各プレーンは `Interpolated` テクスチャ。P010 は 16 bit ターゲット形式が無いため、
//! 生バイトを `Rg8Unorm`（Y）/ `Rgba8Unorm`（UV）として保持する。
//! シェーダー側は `ngpu_std` の色空間関数で復元・変換する。

use crate::api::{BindlessId, Device, Queue, Result, Texture, TextureDataLayout, TextureDesc};
use crate::error::NgpuError;
use crate::types::{
    ExternalFence, ExternalHandle, ExternalPlane, ExternalTextureDesc, ResourceAccess,
    TextureFlags, TextureFormat, TextureKind,
};

/// 未使用プレーンスロットに入れる push constants 値。0 は予約済みで有効 ID にならない。
pub const UNUSED_PLANE_WORD: u32 = 0;

/// 1 フレームが持つプレーン数の上限。
pub const MAX_PLANES: usize = 3;

/// ビデオのピクセル形式。幅と高さは偶数が必要。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoFormat {
    /// Y（8 bit）+ UV インターリーブ（8 bit、半解像度）。
    Nv12,
    /// Y・U・V の 3 プレーン（各 8 bit、U/V は半解像度）。
    Yuv420p,
    /// Y（16 bit LE、上位 10 bit 有効）+ UV インターリーブ（16 bit LE、半解像度）。
    P010,
}

struct PlaneLayout {
    width: u32,
    height: u32,
    format: TextureFormat,
}

impl VideoFormat {
    fn layout(self, width: u32, height: u32) -> Vec<PlaneLayout> {
        let (half_width, half_height) = (width / 2, height / 2);
        let plane = |width, height, format| PlaneLayout {
            width,
            height,
            format,
        };
        match self {
            Self::Nv12 => vec![
                plane(width, height, TextureFormat::R8Unorm),
                plane(half_width, half_height, TextureFormat::Rg8Unorm),
            ],
            Self::Yuv420p => vec![
                plane(width, height, TextureFormat::R8Unorm),
                plane(half_width, half_height, TextureFormat::R8Unorm),
                plane(half_width, half_height, TextureFormat::R8Unorm),
            ],
            Self::P010 => vec![
                plane(width, height, TextureFormat::Rg8Unorm),
                plane(half_width, half_height, TextureFormat::Rgba8Unorm),
            ],
        }
    }

    /// プレーン数。
    #[must_use]
    pub const fn plane_count(self) -> usize {
        match self {
            Self::Nv12 | Self::P010 => 2,
            Self::Yuv420p => 3,
        }
    }
}

/// GPU 上の平面ビデオフレーム。
pub struct PlanarVideoFrame {
    format: VideoFormat,
    width: u32,
    height: u32,
    planes: Vec<Texture>,
}

impl PlanarVideoFrame {
    /// フレームを確保する。
    ///
    /// # Errors
    /// 幅または高さが 0 または奇数、あるいはテクスチャ作成に失敗した場合。
    pub fn new(device: &Device, format: VideoFormat, width: u32, height: u32) -> Result<Self> {
        Self::check_extent(width, height)?;
        let planes = format
            .layout(width, height)
            .into_iter()
            .map(|plane| {
                device.create_texture(&TextureDesc {
                    label: Some("planar_video_plane"),
                    width: plane.width,
                    height: plane.height,
                    format: plane.format,
                    kind: TextureKind::Interpolated,
                    flags: TextureFlags::COPY_DST,
                    mip_levels: 1,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            format,
            width,
            height,
            planes,
        })
    }

    /// 外部画像（デコーダ出力）をコピーなしで取り込む。
    ///
    /// NV12 は 1 枚の画像から Y（R8）と UV（Rg8）の plane view を作り、それぞれ bindless 登録する。
    /// `acquire` があれば、その値への到達を待ってから使用可能にする。
    /// 取り込み元の寿命は呼び出し側に残る。フレームは `handle` の指す画像より先に破棄すること。
    ///
    /// # Errors
    /// 幅または高さが 0 または奇数、`EXTERNAL_TEXTURE` 未対応、またはバックエンドの取り込み失敗。
    pub fn from_external(
        device: &Device,
        format: VideoFormat,
        (width, height): (u32, u32),
        (handle, acquire): (&ExternalHandle, Option<&ExternalFence>),
    ) -> Result<Self> {
        Self::check_extent(width, height)?;
        let planes = format
            .layout(width, height)
            .into_iter()
            .map(|plane| ExternalPlane {
                width: plane.width,
                height: plane.height,
                format: plane.format,
            })
            .collect::<Vec<_>>();
        let planes = device.import_planes(&ExternalTextureDesc {
            label: Some("planar_video_external"),
            planes: &planes,
            handle,
            acquire,
        })?;
        Ok(Self {
            format,
            width,
            height,
            planes,
        })
    }

    fn check_extent(width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(NgpuError::Validation(format!(
                "video extent {width}x{height} must be non-zero and even"
            )));
        }
        Ok(())
    }

    /// ピクセル形式。
    #[must_use]
    pub const fn format(&self) -> VideoFormat {
        self.format
    }

    /// 幅（Y プレーン）。
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// 高さ（Y プレーン）。
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// プレーンのテクスチャ。
    #[must_use]
    pub fn planes(&self) -> &[Texture] {
        &self.planes
    }

    /// 各プレーンの密詰めバイト列を書き込む。`planes` はプレーン数と一致が必要。
    ///
    /// # Errors
    /// プレーン数または各バイト長が不一致、あるいは書き込みに失敗した場合。
    pub fn upload(&self, queue: &Queue, planes: &[&[u8]]) -> Result<()> {
        if planes.len() != self.planes.len() {
            return Err(NgpuError::Validation(format!(
                "expected {} planes, got {}",
                self.planes.len(),
                planes.len()
            )));
        }
        self.planes
            .iter()
            .zip(planes)
            .try_for_each(|(texture, data)| {
                queue.write_texture(
                    texture,
                    data,
                    &TextureDataLayout {
                        mip_level: 0,
                        x: 0,
                        y: 0,
                        width: texture.width(),
                        height: texture.height(),
                    },
                )
            })
    }

    /// プレーンの読み取り用バインドレス ID。
    ///
    /// # Errors
    /// いずれかのプレーンが読み取り用記述子を持たない場合。
    pub fn bindless_ids(&self) -> Result<Vec<BindlessId>> {
        self.planes
            .iter()
            .map(|plane| {
                plane.bindless_id(ResourceAccess::Read, 0).ok_or_else(|| {
                    NgpuError::Validation("video plane has no read descriptor".to_owned())
                })
            })
            .collect()
    }

    /// push constants 用の固定長ワード列。未使用スロットは [`UNUSED_PLANE_WORD`]。
    ///
    /// 生のスロット番号を返すため `set_bindings` の検証は通らない。ID は
    /// 呼び出し時点で生きているプレーンから発行されるので、このフレームが
    /// 生きている間だけ使うこと。
    ///
    /// # Errors
    /// [`Self::bindless_ids`] と同じ。
    pub fn push_words(&self) -> Result<[u32; MAX_PLANES]> {
        let mut words = [UNUSED_PLANE_WORD; MAX_PLANES];
        for (word, id) in words.iter_mut().zip(self.bindless_ids()?) {
            *word = id.get();
        }
        Ok(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_counts_match_layouts() {
        for format in [VideoFormat::Nv12, VideoFormat::Yuv420p, VideoFormat::P010] {
            assert_eq!(format.layout(4, 2).len(), format.plane_count());
            assert!(format.plane_count() <= MAX_PLANES);
        }
    }

    #[test]
    fn rejects_odd_extent() -> Result<()> {
        let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        assert!(PlanarVideoFrame::new(&device, VideoFormat::Nv12, 3, 2).is_err());
        assert!(PlanarVideoFrame::new(&device, VideoFormat::Nv12, 0, 2).is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn nv12_import_yields_two_bindless_planes() -> Result<()> {
        use crate::types::{DmaBufPlane, ExternalHandle};
        let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let file = std::fs::File::open("/dev/null").map_err(NgpuError::from)?;
        let plane = DmaBufPlane {
            fd_index: 0,
            offset: 0,
            row_pitch: 4,
        };
        let handle = ExternalHandle::DmaBuf {
            fds: vec![file.into()],
            modifier: 0,
            planes: vec![plane, plane],
        };
        let frame =
            PlanarVideoFrame::from_external(&device, VideoFormat::Nv12, (4, 2), (&handle, None))?;
        assert_eq!(frame.planes().len(), 2);
        assert_eq!(frame.planes()[1].width(), 2);
        assert!(frame.push_words()?[0] != UNUSED_PLANE_WORD);
        assert_eq!(frame.push_words()?[2], UNUSED_PLANE_WORD);
        Ok(())
    }
}

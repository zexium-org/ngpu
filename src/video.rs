//! Planar video frames (NV12/YUV420P/P010): upload and bindless ids.
//!
//! Planes are `Interpolated` textures. No backend sets
//! [`RuntimeFeatures::YCBCR_SAMPLER`], so conversion is manual: sample the
//! planes and convert in shader via the `ngpu_sample_*` / `ngpu_yuv_*`
//! helpers in `ngpu_std`. Uploaded P010 raw bytes are held as `Rg8Unorm`
//! (Y) / `Rgba8Unorm` (UV) and must be sampled with a nearest filter,
//! since filtering the packed lo/hi bytes separately corrupts the 10-bit
//! code. An imported P010 image instead exposes true `R16Unorm` /
//! `Rg16Unorm` plane views (sample with `ngpu_sample_p010_unorm`).

use crate::api::{BindlessId, Device, Queue, Result, Texture, TextureDataLayout, TextureDesc};
use crate::error::NgpuError;
use crate::runtime::RuntimeFeatures;
use crate::types::{
    ExternalFence, ExternalHandle, ExternalPlane, ExternalTextureDesc, ResourceAccess,
    TextureFlags, TextureFormat, TextureKind,
};

/// Push word for unused plane slots; 0 is reserved, never a valid id.
pub const UNUSED_PLANE_WORD: u32 = 0;

pub const MAX_PLANES: usize = 3;

/// How a planar frame becomes RGB on a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum YcbcrConversion {
    /// Hardware sampler conversion; one multiplanar texture sampled to RGB.
    HardwareSampler,
    /// Per-plane textures sampled and converted in shader (`ngpu_std`
    /// `ngpu_sample_nv12` / `ngpu_sample_yuv420p` / `ngpu_sample_p010`,
    /// then `ngpu_yuv_*_to_linear`).
    ManualShader,
}

impl YcbcrConversion {
    /// Path for `features`; manual unless the hardware sampler is reported.
    #[must_use]
    pub const fn from_features(features: RuntimeFeatures) -> Self {
        if features.contains(RuntimeFeatures::YCBCR_SAMPLER) {
            Self::HardwareSampler
        } else {
            Self::ManualShader
        }
    }

    /// Path for `device`. Currently [`Self::ManualShader`] everywhere.
    #[must_use]
    pub fn for_device(device: &Device) -> Self {
        Self::from_features(device.runtime().capabilities().features)
    }
}

/// Video pixel format; width and height must be even.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoFormat {
    /// Y (8-bit) + interleaved UV (8-bit, half resolution).
    Nv12,
    /// Y, U, V planes (8-bit; U/V half resolution).
    Yuv420p,
    /// Y (16-bit LE, top 10 bits) + interleaved UV (16-bit LE, half res).
    P010,
}

struct PlaneLayout {
    width: std::num::NonZeroU32,
    height: std::num::NonZeroU32,
    format: TextureFormat,
}

impl VideoFormat {
    /// Plane layout of an imported image; P010 planes are 16-bit views,
    /// unlike the packed-byte upload layout.
    fn external_layout(
        self,
        width: std::num::NonZeroU32,
        height: std::num::NonZeroU32,
    ) -> Vec<PlaneLayout> {
        if self != Self::P010 {
            return self.layout(width, height);
        }
        let plane = |width, height, format| PlaneLayout {
            width,
            height,
            format,
        };
        vec![
            plane(width, height, TextureFormat::R16Unorm),
            plane(
                std::num::NonZeroU32::new(width.get().div_ceil(2))
                    .unwrap_or(std::num::NonZeroU32::MIN),
                std::num::NonZeroU32::new(height.get().div_ceil(2))
                    .unwrap_or(std::num::NonZeroU32::MIN),
                TextureFormat::Rg16Unorm,
            ),
        ]
    }

    fn layout(self, width: std::num::NonZeroU32, height: std::num::NonZeroU32) -> Vec<PlaneLayout> {
        let (half_width, half_height) = (
            std::num::NonZeroU32::new(width.get().div_ceil(2)).unwrap_or(std::num::NonZeroU32::MIN),
            std::num::NonZeroU32::new(height.get().div_ceil(2))
                .unwrap_or(std::num::NonZeroU32::MIN),
        );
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

    #[must_use]
    pub const fn plane_count(self) -> usize {
        match self {
            Self::Nv12 | Self::P010 => 2,
            Self::Yuv420p => 3,
        }
    }
}

/// Planar video frame on the GPU.
pub struct PlanarVideoFrame {
    format: VideoFormat,
    width: u32,
    height: u32,
    planes: Vec<Texture>,
}

impl PlanarVideoFrame {
    /// Allocate a frame.
    ///
    /// # Errors
    /// Width/height zero or odd, or texture creation fails.
    pub fn new(device: &Device, format: VideoFormat, width: u32, height: u32) -> Result<Self> {
        Self::check_extent(width, height)?;
        let (width_nz, height_nz) = (
            std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
            std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
        );
        let planes = format
            .layout(width_nz, height_nz)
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

    /// Import an external image (decoder output) without copying.
    ///
    /// NV12 yields Y (R8) and UV (Rg8) plane views, P010 Y (R16) and UV
    /// (Rg16) views, each bindless-registered;
    /// `acquire`, if given, is waited on unboundedly before use: a
    /// producer that never signals blocks the import. Source lifetime stays with the
    /// caller: drop the frame before the image behind `handle`.
    ///
    /// Odd extents are accepted; chroma planes are `ceil(w/2) x ceil(h/2)`.
    ///
    /// # Errors
    /// Width/height zero, `EXTERNAL_TEXTURE` unsupported, or import fails.
    pub fn from_external(
        device: &Device,
        format: VideoFormat,
        (width, height): (u32, u32),
        (handle, acquire): (&ExternalHandle, Option<&ExternalFence>),
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(NgpuError::Validation(format!(
                "video extent {width}x{height} must be non-zero"
            )));
        }
        let planes = format
            .external_layout(
                std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
                std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
            )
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

    #[must_use]
    pub const fn format(&self) -> VideoFormat {
        self.format
    }

    /// Width (Y plane).
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height (Y plane).
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[must_use]
    pub fn planes(&self) -> &[Texture] {
        &self.planes
    }

    /// Write tightly packed plane bytes; count must match the format.
    ///
    /// # Errors
    /// Plane count or byte length mismatch, or write fails.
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
                queue.write_texture_sync(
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

    /// Read bindless ids per plane.
    ///
    /// # Errors
    /// A plane has no read descriptor.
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

    /// Fixed push words; unused slots are [`UNUSED_PLANE_WORD`]. Raw slots
    /// bypass `set_bindings` validation: use only while the frame lives.
    ///
    /// # Errors
    /// As [`Self::bindless_ids`].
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
            assert_eq!(
                format
                    .layout(
                        crate::types::nonzero_u32::<4>(),
                        crate::types::nonzero_u32::<2>()
                    )
                    .len(),
                format.plane_count()
            );
            assert!(format.plane_count() <= MAX_PLANES);
        }
    }

    #[test]
    fn conversion_path_follows_ycbcr_sampler_feature() {
        assert_eq!(
            YcbcrConversion::from_features(RuntimeFeatures::empty()),
            YcbcrConversion::ManualShader
        );
        assert_eq!(
            YcbcrConversion::from_features(RuntimeFeatures::YCBCR_SAMPLER),
            YcbcrConversion::HardwareSampler
        );
    }

    #[test]
    fn mock_device_uses_manual_shader_conversion() -> Result<()> {
        let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        assert!(
            !device
                .runtime()
                .capabilities()
                .features
                .contains(RuntimeFeatures::YCBCR_SAMPLER)
        );
        assert_eq!(
            YcbcrConversion::for_device(&device),
            YcbcrConversion::ManualShader
        );
        Ok(())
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

    #[cfg(unix)]
    #[test]
    fn odd_nv12_import_uses_ceil_chroma() -> Result<()> {
        use crate::types::{DmaBufPlane, ExternalHandle};
        let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let file = std::fs::File::open("/dev/null").map_err(NgpuError::from)?;
        let plane = DmaBufPlane {
            fd_index: 0,
            offset: 0,
            row_pitch: 8,
        };
        let handle = ExternalHandle::DmaBuf {
            fds: vec![file.into()],
            modifier: 0,
            planes: vec![plane, plane],
        };
        let frame =
            PlanarVideoFrame::from_external(&device, VideoFormat::Nv12, (5, 3), (&handle, None))?;
        assert_eq!(
            (frame.planes()[1].width(), frame.planes()[1].height()),
            (3, 2)
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn p010_import_yields_16_bit_planes() -> Result<()> {
        use crate::types::{DmaBufPlane, ExternalHandle};
        let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let file = std::fs::File::open("/dev/null").map_err(NgpuError::from)?;
        let plane = DmaBufPlane {
            fd_index: 0,
            offset: 0,
            row_pitch: 8,
        };
        let handle = ExternalHandle::DmaBuf {
            fds: vec![file.into()],
            modifier: 0,
            planes: vec![plane, plane],
        };
        let frame =
            PlanarVideoFrame::from_external(&device, VideoFormat::P010, (4, 2), (&handle, None))?;
        assert_eq!(frame.planes()[0].format(), TextureFormat::R16Unorm);
        assert_eq!(frame.planes()[1].format(), TextureFormat::Rg16Unorm);
        Ok(())
    }
}

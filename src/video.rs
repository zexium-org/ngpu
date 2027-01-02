//! Planar video frames (NV12/YUV420P/P010): upload and bindless ids.
//!
//! Planes are `Interpolated` textures. No backend sets
//! [RuntimeFeatures::YCBCR_SAMPLER](crate::api::device::RuntimeFeatures::YCBCR_SAMPLER), so conversion is manual: sample the
//! planes and convert in shader via the `ngpu_sample_*` / `ngpu_yuv_*`
//! helpers in `ngpu_std`. Uploaded P010 raw bytes are held as `Rg8Unorm`
//! (Y) / `Rgba8Unorm` (UV) and must be sampled with a nearest filter,
//! since filtering the packed lo/hi bytes separately corrupts the 10-bit
//! code. An imported P010 image instead exposes true `R16Unorm` /
//! `Rg16Unorm` plane views (sample with `ngpu_sample_p010_unorm`).

use crate::api::device::{Device, Queue, SlotPolicy};
use crate::api::encoder::FrameCommandEncoder;
use crate::api::error::Result;
use crate::api::resource::{
    BindlessId, ExternalTextureCap, InterpolatedKind, ReadAccess, Texture, TextureCategory,
    TextureDataLayout, TextureDesc, TextureRegion,
};
use crate::error::NgpuError;
use crate::runtime::RuntimeFeatures;
use crate::types::{
    Extent2D, ExternalFence, ExternalHandle, ExternalPlane, ExternalTextureDesc, MipLevels,
    PushWord, PushWords, SampledFormat, TextureFlags,
};

/// Push word for unused plane slots; 0 is reserved, never a valid id.
pub const UNUSED_PLANE_WORD: u32 = 0;

/// Maximum planes in a planar video frame.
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
    pub fn for_device(device: &Device<'_>) -> Self {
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
    format: SampledFormat,
}

const fn plane(
    width: std::num::NonZeroU32,
    height: std::num::NonZeroU32,
    format: SampledFormat,
) -> PlaneLayout {
    PlaneLayout {
        width,
        height,
        format,
    }
}

fn half(value: std::num::NonZeroU32) -> std::num::NonZeroU32 {
    std::num::NonZeroU32::new(value.get().div_ceil(2)).unwrap_or(std::num::NonZeroU32::MIN)
}

impl VideoFormat {
    fn nv12_layout(width: std::num::NonZeroU32, height: std::num::NonZeroU32) -> [PlaneLayout; 2] {
        [
            plane(width, height, SampledFormat::R8Unorm),
            plane(half(width), half(height), SampledFormat::Rg8Unorm),
        ]
    }

    fn yuv420p_layout(
        width: std::num::NonZeroU32,
        height: std::num::NonZeroU32,
    ) -> [PlaneLayout; 3] {
        [
            plane(width, height, SampledFormat::R8Unorm),
            plane(half(width), half(height), SampledFormat::R8Unorm),
            plane(half(width), half(height), SampledFormat::R8Unorm),
        ]
    }

    fn p010_layout(width: std::num::NonZeroU32, height: std::num::NonZeroU32) -> [PlaneLayout; 2] {
        [
            plane(width, height, SampledFormat::Rg8Unorm),
            plane(half(width), half(height), SampledFormat::Rgba8Unorm),
        ]
    }

    /// Plane layout of an imported P010 image; 16-bit views, unlike the
    /// packed-byte upload layout. NV12/YUV420P imports reuse the upload
    /// layout.
    fn p010_external_layout(
        width: std::num::NonZeroU32,
        height: std::num::NonZeroU32,
    ) -> [PlaneLayout; 2] {
        [
            plane(width, height, SampledFormat::R16Unorm),
            plane(half(width), half(height), SampledFormat::Rg16Unorm),
        ]
    }

    #[must_use]
    /// Number of planes in this format.
    pub const fn plane_count(self) -> usize {
        match self {
            Self::Nv12 | Self::P010 => 2,
            Self::Yuv420p => 3,
        }
    }
}

/// Planar video frame on the GPU, with a compile-time plane count:
/// [`Nv12Frame`] / [`P010Frame`] (2 planes) or [`Yuv420pFrame`] (3).
pub struct PlanarVideoFrame<'d, const PLANES: usize> {
    format: VideoFormat,
    width: u32,
    height: u32,
    planes: [Texture<'d, InterpolatedKind>; PLANES],
}

/// NV12 frame: Y + interleaved UV.
pub type Nv12Frame<'d> = PlanarVideoFrame<'d, 2>;
/// P010 frame: Y + interleaved UV, 10-bit in 16-bit words.
pub type P010Frame<'d> = PlanarVideoFrame<'d, 2>;
/// YUV420P frame: Y, U, V.
pub type Yuv420pFrame<'d> = PlanarVideoFrame<'d, 3>;

impl<'d> PlanarVideoFrame<'d, 2> {
    /// Allocate an NV12 frame.
    ///
    /// # Errors
    /// Width/height zero or odd, or texture creation fails.
    pub fn new_nv12(device: &Device<'d>, width: u32, height: u32) -> Result<Self> {
        Self::create(device, VideoFormat::Nv12, width, height, |w, h| {
            VideoFormat::nv12_layout(w, h)
        })
    }

    /// Allocate a P010 frame.
    ///
    /// # Errors
    /// Width/height zero or odd, or texture creation fails.
    pub fn new_p010(device: &Device<'d>, width: u32, height: u32) -> Result<Self> {
        Self::create(device, VideoFormat::P010, width, height, |w, h| {
            VideoFormat::p010_layout(w, h)
        })
    }

    /// Import an external NV12 image (decoder output) without copying;
    /// yields Y (R8) and UV (Rg8) plane views. See
    /// `PlanarVideoFrame::<'_, 3>::from_external_yuv420p` for the shared contract.
    ///
    /// # Errors
    /// Width/height zero, capability token from another device, or import fails.
    pub fn from_external_nv12(
        device: &Device<'d>,
        cap: ExternalTextureCap<'d>,
        (width, height): (u32, u32),
        (handle, acquire): (&ExternalHandle, Option<&ExternalFence>),
    ) -> Result<Self> {
        Self::import(
            device,
            cap,
            VideoFormat::Nv12,
            (width, height),
            (handle, acquire),
            VideoFormat::nv12_layout,
        )
    }

    /// Import an external P010 image without copying; yields Y (R16)
    /// and UV (Rg16) plane views. See `PlanarVideoFrame::<'_, 3>::from_external_yuv420p`
    /// for the shared contract.
    ///
    /// # Errors
    /// Width/height zero, capability token from another device, or import fails.
    pub fn from_external_p010(
        device: &Device<'d>,
        cap: ExternalTextureCap<'d>,
        (width, height): (u32, u32),
        (handle, acquire): (&ExternalHandle, Option<&ExternalFence>),
    ) -> Result<Self> {
        Self::import(
            device,
            cap,
            VideoFormat::P010,
            (width, height),
            (handle, acquire),
            VideoFormat::p010_external_layout,
        )
    }
}

impl<'d> PlanarVideoFrame<'d, 3> {
    /// Allocate a YUV420P frame.
    ///
    /// # Errors
    /// Width/height zero or odd, or texture creation fails.
    pub fn new_yuv420p(device: &Device<'d>, width: u32, height: u32) -> Result<Self> {
        Self::create(device, VideoFormat::Yuv420p, width, height, |w, h| {
            VideoFormat::yuv420p_layout(w, h)
        })
    }

    /// Import an external YUV420P image (decoder output) without
    /// copying; yields Y, U, V (R8) plane views, each
    /// bindless-registered. `acquire`, if given, is waited on
    /// unboundedly before use: a producer that never signals blocks the
    /// import. Source lifetime stays with the caller: drop the frame
    /// before the image behind `handle`.
    ///
    /// Odd extents are accepted; chroma planes are `ceil(w/2) x ceil(h/2)`.
    ///
    /// # Errors
    /// Width/height zero, capability token from another device, or import fails.
    pub fn from_external_yuv420p(
        device: &Device<'d>,
        cap: ExternalTextureCap<'d>,
        (width, height): (u32, u32),
        (handle, acquire): (&ExternalHandle, Option<&ExternalFence>),
    ) -> Result<Self> {
        Self::import(
            device,
            cap,
            VideoFormat::Yuv420p,
            (width, height),
            (handle, acquire),
            VideoFormat::yuv420p_layout,
        )
    }
}

impl<'d, const PLANES: usize> PlanarVideoFrame<'d, PLANES> {
    fn create(
        device: &Device<'d>,
        format: VideoFormat,
        width: u32,
        height: u32,
        layout: impl FnOnce(std::num::NonZeroU32, std::num::NonZeroU32) -> [PlaneLayout; PLANES],
    ) -> Result<Self> {
        Self::check_extent(width, height)?;
        let (width_nz, height_nz) = (
            std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
            std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
        );
        let planes: Vec<Texture<'d, InterpolatedKind>> = layout(width_nz, height_nz)
            .into_iter()
            .map(|plane| {
                device.create_texture(
                    SlotPolicy::Wait,
                    &TextureDesc {
                        label: Some("planar_video_plane"),
                        extent: Extent2D::new(plane.width, plane.height),
                        kind: InterpolatedKind {
                            format: plane.format,
                        },
                        flags: TextureFlags::COPY_DST,
                        mip_levels: MipLevels::ONE,
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let planes: [Texture<'d, InterpolatedKind>; PLANES] = planes
            .try_into()
            .map_err(|_| NgpuError::Validation("plane layout count mismatch".to_owned()))?;
        Ok(Self {
            format,
            width,
            height,
            planes,
        })
    }

    fn import(
        device: &Device<'d>,
        cap: ExternalTextureCap<'d>,
        format: VideoFormat,
        (width, height): (u32, u32),
        (handle, acquire): (&ExternalHandle, Option<&ExternalFence>),
        layout: impl FnOnce(std::num::NonZeroU32, std::num::NonZeroU32) -> [PlaneLayout; PLANES],
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(NgpuError::Validation(format!(
                "video extent {width}x{height} must be non-zero"
            )));
        }
        let planes = layout(
            std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
            std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
        )
        .map(|plane| ExternalPlane {
            width: plane.width,
            height: plane.height,
            format: plane.format.get(),
        });
        let planes = device.import_planes(
            SlotPolicy::Wait,
            cap,
            &ExternalTextureDesc {
                label: Some("planar_video_external"),
                planes: &planes,
                handle,
                acquire,
            },
        )?;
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
    /// Pixel format of this frame.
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
    /// Plane textures in format order.
    pub const fn planes(&self) -> &[Texture<'d, InterpolatedKind>; PLANES] {
        &self.planes
    }

    fn plane_layout(texture: &Texture<'d, InterpolatedKind>) -> TextureDataLayout {
        TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: texture.width(),
            height: texture.height(),
        }
    }

    fn check_plane_lengths(&self, planes: &[&[u8]; PLANES]) -> Result<()> {
        self.planes
            .iter()
            .zip(planes)
            .try_for_each(|(texture, data)| {
                let expected = u64::from(texture.width())
                    * u64::from(texture.height())
                    * u64::from(texture.format().bytes_per_pixel());
                let actual = u64::try_from(data.len())
                    .map_err(|error| NgpuError::Validation(error.to_string()))?;
                if actual != expected {
                    return Err(NgpuError::Validation(format!(
                        "video plane data is {actual} bytes, expected {expected}"
                    )));
                }
                Ok(())
            })
    }

    /// Record tightly packed plane bytes, one slice per plane, into
    /// `encoder`: batched with the submission that samples the frame,
    /// no per-plane submit/wait. Data is copied at record time.
    ///
    /// # Errors
    /// Byte length mismatch (nothing is recorded then).
    pub fn upload(
        &self,
        encoder: &mut FrameCommandEncoder<'d, '_>,
        planes: &[&[u8]; PLANES],
    ) -> Result<()> {
        self.check_plane_lengths(planes)?;
        for (texture, data) in self.planes.iter().zip(planes) {
            let region = TextureRegion::whole(texture)?;
            encoder.write_texture(&region, std::sync::Arc::<[u8]>::from(*data));
        }
        Ok(())
    }

    /// [`Self::upload`] blocking until every plane copy completes:
    /// one submit + wait per plane. Prefer recording into the
    /// sampling submission with [`Self::upload`].
    ///
    /// # Errors
    /// Byte length mismatch, or write fails.
    pub fn upload_sync(&self, queue: &Queue<'d>, planes: &[&[u8]; PLANES]) -> Result<()> {
        self.planes
            .iter()
            .zip(planes)
            .try_for_each(|(texture, data)| {
                queue.write_texture_sync(texture, data, &Self::plane_layout(texture))
            })
    }

    /// Read bindless ids per plane.
    ///
    /// # Errors
    /// A plane has no read descriptor.
    pub fn bindless_ids(&self) -> Result<[BindlessId<'d, TextureCategory, ReadAccess>; PLANES]> {
        let ids: Vec<BindlessId<'d, TextureCategory, ReadAccess>> = self
            .planes
            .iter()
            .map(|plane| {
                plane.read_id().ok_or_else(|| {
                    NgpuError::Validation("video plane has no read descriptor".to_owned())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ids.try_into()
            .map_err(|_| NgpuError::Validation("plane count mismatch".to_owned()))
    }

    /// Fixed push words; unused slots are [`UNUSED_PLANE_WORD`]. Plane
    /// ids enter as typed words; no raw slot number is exposed.
    ///
    /// # Errors
    /// As [`Self::bindless_ids`].
    pub fn push_words(&self) -> Result<PushWords<MAX_PLANES>> {
        let mut words = [UNUSED_PLANE_WORD; MAX_PLANES];
        for (word, id) in words.iter_mut().zip(self.bindless_ids()?) {
            *word = id.into_word();
        }
        Ok(PushWords::new(words))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_counts_match_layouts() {
        let (w, h) = (
            crate::types::nonzero_u32::<4>(),
            crate::types::nonzero_u32::<2>(),
        );
        assert_eq!(VideoFormat::nv12_layout(w, h).len(), 2);
        assert_eq!(VideoFormat::p010_layout(w, h).len(), 2);
        assert_eq!(VideoFormat::p010_external_layout(w, h).len(), 2);
        assert_eq!(VideoFormat::yuv420p_layout(w, h).len(), 3);
        for format in [VideoFormat::Nv12, VideoFormat::Yuv420p, VideoFormat::P010] {
            assert!(format.plane_count() <= MAX_PLANES);
        }
        assert_eq!(VideoFormat::Nv12.plane_count(), 2);
        assert_eq!(VideoFormat::P010.plane_count(), 2);
        assert_eq!(VideoFormat::Yuv420p.plane_count(), 3);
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
        crate::test_support::with_mock_device(|device, _queue| -> Result<()> {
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
        })
    }

    #[test]
    fn rejects_odd_extent() -> Result<()> {
        crate::test_support::with_mock_device(|device, _queue| -> Result<()> {
            assert!(PlanarVideoFrame::<'_, 2>::new_nv12(&device, 3, 2).is_err());
            assert!(PlanarVideoFrame::<'_, 2>::new_nv12(&device, 0, 2).is_err());
            assert!(PlanarVideoFrame::<'_, 2>::new_p010(&device, 3, 2).is_err());
            assert!(PlanarVideoFrame::<'_, 3>::new_yuv420p(&device, 2, 3).is_err());
            Ok(())
        })
    }

    #[cfg(unix)]
    #[test]
    fn nv12_import_yields_two_bindless_planes() -> Result<()> {
        crate::test_support::with_mock_device(|device, _queue| -> Result<()> {
            use crate::types::{DmaBufPlane, ExternalHandle};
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
            let frame = PlanarVideoFrame::<'_, 2>::from_external_nv12(
                &device,
                device.capability_external_texture().unwrap(),
                (4, 2),
                (&handle, None),
            )?;
            assert_eq!(frame.planes().len(), 2);
            assert_eq!(frame.planes()[1].width(), 2);
            assert_eq!(frame.bindless_ids()?.len(), 2);
            assert!(frame.push_words()?.as_slice()[0] != UNUSED_PLANE_WORD);
            assert_eq!(frame.push_words()?.as_slice()[2], UNUSED_PLANE_WORD);
            Ok(())
        })
    }

    #[cfg(unix)]
    #[test]
    fn odd_nv12_import_uses_ceil_chroma() -> Result<()> {
        crate::test_support::with_mock_device(|device, _queue| -> Result<()> {
            use crate::types::{DmaBufPlane, ExternalHandle};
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
            let frame = PlanarVideoFrame::<'_, 2>::from_external_nv12(
                &device,
                device.capability_external_texture().unwrap(),
                (5, 3),
                (&handle, None),
            )?;
            assert_eq!(
                (frame.planes()[1].width(), frame.planes()[1].height()),
                (3, 2)
            );
            Ok(())
        })
    }

    #[cfg(unix)]
    #[test]
    fn p010_import_yields_16_bit_planes() -> Result<()> {
        crate::test_support::with_mock_device(|device, _queue| -> Result<()> {
            use crate::types::{DmaBufPlane, ExternalHandle};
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
            let frame = PlanarVideoFrame::<'_, 2>::from_external_p010(
                &device,
                device.capability_external_texture().unwrap(),
                (4, 2),
                (&handle, None),
            )?;
            assert_eq!(frame.planes()[0].format(), SampledFormat::R16Unorm.get());
            assert_eq!(frame.planes()[1].format(), SampledFormat::Rg16Unorm.get());
            Ok(())
        })
    }
}

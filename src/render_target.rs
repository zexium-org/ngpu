//! Offscreen render target backing [`crate::api::RenderTarget`].

use crate::backend::{BarrierResource, RenderTargetHandle, TextureHandle};
use crate::runtime::Runtime;
use crate::types::{DepthFormat, MAX_COLOR_TARGETS, RenderTargetSpec, SampleCount, TextureFormat};
use anyhow::{Context, Result};

/// GPU render target.
pub struct RenderTarget {
    device: Runtime,
    handle: RenderTargetHandle,
    width: u32,
    height: u32,
    format: TextureFormat,
    formats: Vec<TextureFormat>,
    depth_format: Option<DepthFormat>,
    samples: SampleCount,
}

impl RenderTarget {
    /// Create a new render target with 1 to [`MAX_COLOR_TARGETS`] color attachments and an optional depth buffer.
    pub(crate) fn new_with_depth(
        device: &Runtime,
        width: u32,
        height: u32,
        color_formats: &[TextureFormat],
        depth_format: Option<DepthFormat>,
        samples: SampleCount,
    ) -> Result<Self> {
        let format = color_formats
            .first()
            .copied()
            .context("RenderTarget requires at least one color format")?;
        anyhow::ensure!(
            color_formats.len() <= MAX_COLOR_TARGETS,
            "RenderTarget requires 1..={MAX_COLOR_TARGETS} color formats, got {}",
            color_formats.len()
        );
        let capabilities = device.capabilities();
        for &color in color_formats {
            anyhow::ensure!(
                capabilities
                    .supported_sample_counts(color)
                    .contains(samples.flag()),
                "{samples:?} is not supported for {color:?}"
            );
        }
        tracing::debug!(
            width,
            height,
            ?color_formats,
            ?depth_format,
            "Creating render target"
        );
        let handle = {
            let backend = &device.inner.backend;
            backend.create_render_target_with_depth(
                device.inner.handle,
                &RenderTargetSpec {
                    width,
                    height,
                    color_formats,
                    depth: depth_format,
                    samples,
                },
            )?
        };

        Ok(Self {
            device: device.clone(),
            handle,
            width,
            height,
            format,
            formats: color_formats.to_vec(),
            depth_format,
            samples,
        })
    }

    pub(crate) const fn runtime(&self) -> &Runtime {
        &self.device
    }

    /// Backend texture handle of color attachment `index`; owned by the render target.
    pub(crate) fn color_texture(&self, index: usize) -> Option<TextureHandle> {
        let index = u32::try_from(index).ok()?;
        self.device
            .inner
            .backend
            .render_target_texture(self.handle, index)
    }

    /// Opaque backend handle for use with mixed compute+render task graphs.
    #[inline]
    pub(crate) const fn backend_handle(&self) -> RenderTargetHandle {
        self.handle
    }

    pub(crate) const fn width(&self) -> u32 {
        self.width
    }

    pub(crate) const fn height(&self) -> u32 {
        self.height
    }

    /// Format of color attachment 0.
    pub(crate) const fn format(&self) -> TextureFormat {
        self.format
    }

    pub(crate) const fn samples(&self) -> SampleCount {
        self.samples
    }

    pub(crate) fn formats(&self) -> &[TextureFormat] {
        &self.formats
    }

    /// Depth format, or `None` when the target has no depth buffer.
    pub(crate) const fn depth_format(&self) -> Option<DepthFormat> {
        self.depth_format
    }
}

impl Drop for RenderTarget {
    fn drop(&mut self) {
        // Color textures are borrowed by API clones (which keep this target
        // alive), so this drop is their destroy request: forget each color
        // handle in every context tracker before the backend destroys them,
        // or a reused texture handle would inherit the attachment's synced
        // usage. Handles must be queried while the target still exists.
        for index in 0..self.formats.len() {
            if let Some(texture) = self.color_texture(index) {
                self.device
                    .forget_barrier_resource(BarrierResource::Texture(texture));
            }
        }
        // Same for the depth attachment, tracked under the target handle:
        // a recycled target handle must not inherit this depth usage.
        if self.depth_format.is_some() {
            self.device
                .forget_barrier_resource(BarrierResource::DepthAttachment(self.handle));
        }
        {
            let backend = &self.device.inner.backend;
            backend.destroy_render_target(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;

    fn create_test_device() -> Runtime {
        Runtime::from_backend(Box::new(MockBackend::new())).unwrap()
    }

    #[test]
    fn test_render_target_creation() {
        let device = create_test_device();
        let target = RenderTarget::new_with_depth(
            &device,
            800,
            600,
            &[TextureFormat::Rgba8Unorm],
            None,
            SampleCount::X1,
        )
        .unwrap();

        assert_eq!(target.width(), 800);
        assert_eq!(target.height(), 600);
        assert_eq!(target.format(), TextureFormat::Rgba8Unorm);
    }

    #[test]
    fn test_render_target_with_depth() {
        let device = create_test_device();
        let target = RenderTarget::new_with_depth(
            &device,
            800,
            600,
            &[TextureFormat::Rgba8Unorm],
            Some(DepthFormat::Depth24Plus),
            SampleCount::X1,
        )
        .unwrap();

        assert_eq!(target.width(), 800);
        assert_eq!(target.height(), 600);
        assert_eq!(target.format(), TextureFormat::Rgba8Unorm);
    }

    #[test]
    fn test_sample_count_support() {
        let device = create_test_device();
        let create = |samples| {
            RenderTarget::new_with_depth(&device, 4, 4, &[TextureFormat::Rgba8Unorm], None, samples)
        };

        assert!(create(SampleCount::X4).is_ok());
        assert!(create(SampleCount::X8).is_err());
    }
}

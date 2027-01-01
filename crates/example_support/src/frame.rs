use crate::recording::CaptureDump;
use ngpu::api::readback::{ReadbackOutcome, ReadbackRing};
use ngpu::api::{
    CommandEncoder, Device, Maintain, Queue, RenderTarget, RenderTargetDesc, SubmissionIndex,
    Surface, Texture, TextureCopyRegion, TextureDesc,
};
use ngpu::api::{
    DepthFormat, Extent2D, MipLevels, RenderFormat, StorageFormat, SurfaceConfig, TextureFlags,
    TextureKindDesc,
};
use winit::window::Window;

struct Capture {
    dump: CaptureDump,
    texture: Texture,
    ring: ReadbackRing,
    pixels: Vec<u8>,
}

enum Sink<'w> {
    Window(Surface<'w>),
    Capture(Box<Capture>),
}

enum Source<'a> {
    Target,
    Texture(&'a Texture),
}

pub struct Output<'w> {
    sink: Sink<'w>,
    target: RenderTarget,
    depth: Option<DepthFormat>,
}

impl<'w> Output<'w> {
    fn target_for(
        device: &Device,
        format: RenderFormat,
        (width, height): (u32, u32),
        depth: Option<DepthFormat>,
    ) -> ngpu::api::Result<RenderTarget> {
        device.create_render_target(&RenderTargetDesc {
            extent: Extent2D::new(
                std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
                std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
            ),
            color_formats: vec![format],
            depth,
            sample_count: ngpu::api::SampleCount::X1,
        })
    }

    /// Kept across [`Self::resize`].
    ///
    /// # Errors
    /// Render target creation fails.
    pub fn with_depth(mut self, device: &Device, depth: DepthFormat) -> ngpu::api::Result<Self> {
        self.depth = Some(depth);
        self.target = Self::target_for(device, self.target.format(), self.size(), self.depth)?;
        Ok(self)
    }

    /// `queue` must be the queue that submits its frames.
    ///
    /// # Errors
    /// Surface or render target creation fails.
    pub fn window(device: &Device, queue: &Queue, window: &'w Window) -> ngpu::api::Result<Self> {
        // The window size is the initial extent: platforms that do
        // not fix one (Vulkan/Wayland) otherwise start occluded at
        // (0, 0) until the first resize event.
        let size = window.inner_size();
        let config = SurfaceConfig {
            initial_extent: std::num::NonZeroU32::new(size.width)
                .zip(std::num::NonZeroU32::new(size.height)),
            ..SurfaceConfig::default()
        };
        let surface = Surface::new(device, queue, window, &config)?;
        let target = Self::target_for(device, surface.format()?, surface.size()?, None)?;
        Ok(Self {
            sink: Sink::Window(surface),
            target,
            depth: None,
        })
    }

    /// Configured by `NGPU_EXAMPLE_CAPTURE*`.
    ///
    /// # Errors
    /// Dump file, capture texture, readback ring, or render target creation fails.
    pub fn capture(device: &Device, queue: &Queue) -> ngpu::api::Result<Self> {
        const READBACK_SLOTS: std::num::NonZeroUsize = match std::num::NonZeroUsize::new(3) {
            Some(slots) => slots,
            None => std::num::NonZeroUsize::MIN,
        };
        let dump = CaptureDump::from_env()?;
        let (width, height) = dump.size();
        let format = CaptureDump::format();
        let texture = device.create_texture(&TextureDesc {
            label: Some("capture"),
            extent: Extent2D::new(
                std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
                std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
            ),
            kind: TextureKindDesc::Direct {
                format: StorageFormat::Rgba8Unorm,
            },
            flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
            mip_levels: MipLevels::ONE,
        })?;
        let ring = ReadbackRing::new(device, queue, width, height, format, READBACK_SLOTS)?;
        let pixels = vec![0; ring.byte_len()?];
        let target = Self::target_for(device, RenderFormat::Rgba8Unorm, (width, height), None)?;
        Ok(Self {
            sink: Sink::Capture(Box::new(Capture {
                dump,
                texture,
                ring,
                pixels,
            })),
            target,
            depth: None,
        })
    }

    #[must_use]
    pub const fn target(&self) -> &RenderTarget {
        &self.target
    }

    #[must_use]
    pub fn format(&self) -> RenderFormat {
        self.target.format()
    }

    #[must_use]
    pub const fn is_capture(&self) -> bool {
        matches!(self.sink, Sink::Capture(_))
    }

    #[must_use]
    pub fn capture_dt(&self) -> Option<f32> {
        match &self.sink {
            Sink::Capture(capture) => Some(capture.dump.dt()),
            Sink::Window(_) => None,
        }
    }

    #[must_use]
    pub fn capture_time(&self) -> Option<f32> {
        match &self.sink {
            Sink::Capture(capture) => Some(capture.dump.time()),
            Sink::Window(_) => None,
        }
    }

    #[must_use]
    pub fn finished(&self) -> bool {
        match &self.sink {
            Sink::Capture(capture) => capture.dump.finished(),
            Sink::Window(_) => false,
        }
    }

    /// No-op in capture mode.
    ///
    /// # Errors
    /// Surface or render target resize fails.
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) -> ngpu::api::Result<()> {
        if let Sink::Window(surface) = &self.sink {
            surface.resize(width, height)?;
            self.target =
                Self::target_for(device, self.target.format(), surface.size()?, self.depth)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.target.width(), self.target.height())
    }

    /// Returns the frame's submission.
    ///
    /// # Errors
    /// Recording, submission, presentation, or capture write fails.
    pub fn present(
        &mut self,
        queue: &Queue,
        encoder: CommandEncoder,
    ) -> ngpu::api::Result<SubmissionIndex> {
        self.submit(queue, encoder, &Source::Target)
    }

    /// Copying `source` (output size and format) instead of the target.
    ///
    /// # Errors
    /// Recording, submission, presentation, or capture write fails.
    pub fn present_texture(
        &mut self,
        queue: &Queue,
        encoder: CommandEncoder,
        source: &Texture,
    ) -> ngpu::api::Result<SubmissionIndex> {
        self.submit(queue, encoder, &Source::Texture(source))
    }

    fn copy_into(
        target: &RenderTarget,
        encoder: &mut CommandEncoder,
        source: &Source<'_>,
        destination: &Texture,
    ) {
        match source {
            Source::Target => encoder.copy_render_target_to_texture(target, destination),
            Source::Texture(texture) => {
                let (width, height) = (target.width(), target.height());
                encoder.copy_texture_to_texture(
                    texture,
                    destination,
                    &TextureCopyRegion {
                        src_x: 0,
                        src_y: 0,
                        dst_x: 0,
                        dst_y: 0,
                        width,
                        height,
                    },
                );
            }
        }
    }

    fn submit(
        &mut self,
        queue: &Queue,
        mut encoder: CommandEncoder,
        source: &Source<'_>,
    ) -> ngpu::api::Result<SubmissionIndex> {
        let submitted = match &mut self.sink {
            Sink::Window(surface) => {
                let frame = surface.begin_frame()?;
                Self::copy_into(&self.target, &mut encoder, source, frame.texture());
                let index = queue.submit([encoder.finish()?])?;
                frame.present(Some(index))?
            }
            Sink::Capture(capture) => {
                Self::copy_into(&self.target, &mut encoder, source, &capture.texture);
                let ticket = capture.ring.record_copy(&mut encoder, &capture.texture)?;
                let index = queue.submit([encoder.finish()?])?;
                let ticket = capture.ring.commit(ticket, index)?;
                queue.poll(Maintain::WaitForSubmission(index))?;
                if matches!(
                    capture.ring.try_read(ticket, &mut capture.pixels)?,
                    ReadbackOutcome::Pending(_)
                ) {
                    return Err(ngpu::api::NgpuError::Validation(
                        "capture readback not ready".to_string(),
                    ));
                }
                capture.dump.write_rgba(&capture.pixels)?;
                index
            }
        };
        Ok(submitted)
    }
}

/// Leaks one `Arc` clone so examples can hold a `Surface<'static>` beside
/// the window in the same app struct; the window lives until process exit
/// in every example, so the leaked clone is never reclaimed.
#[must_use]
pub fn leak_window(window: std::sync::Arc<Window>) -> &'static Window {
    &*Box::leak(Box::new(window))
}

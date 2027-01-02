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

struct Capture<'d> {
    dump: CaptureDump,
    texture: Texture<'d>,
    ring: ReadbackRing<'d>,
    pixels: Vec<u8>,
}

enum Sink<'w, 'd> {
    Window(Surface<'w, 'd>),
    Capture(Box<Capture<'d>>),
}

enum Source<'a, 'd> {
    Target,
    Texture(&'a Texture<'d>),
}

/// `'w` is the window borrow, `'d` the device brand.
pub struct Output<'w, 'd> {
    sink: Sink<'w, 'd>,
    target: RenderTarget<'d>,
    depth: Option<DepthFormat>,
}

impl<'w, 'd> Output<'w, 'd> {
    fn target_for(
        device: &Device<'d>,
        format: RenderFormat,
        (width, height): (u32, u32),
        depth: Option<DepthFormat>,
    ) -> ngpu::api::Result<RenderTarget<'d>> {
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
    pub fn with_depth(
        mut self,
        device: &Device<'d>,
        depth: DepthFormat,
    ) -> ngpu::api::Result<Self> {
        self.depth = Some(depth);
        self.target = Self::target_for(device, self.target.format(), self.size(), self.depth)?;
        Ok(self)
    }

    /// `queue` must be the queue that submits its frames.
    ///
    /// # Errors
    /// Surface or render target creation fails.
    pub fn window(
        device: &Device<'d>,
        queue: &Queue<'d>,
        window: &'w Window,
    ) -> ngpu::api::Result<Self> {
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
    pub fn capture(device: &Device<'d>, queue: &Queue<'d>) -> ngpu::api::Result<Self> {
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
    pub const fn target(&self) -> &RenderTarget<'d> {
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
    pub fn resize(
        &mut self,
        device: &Device<'d>,
        width: u32,
        height: u32,
    ) -> ngpu::api::Result<()> {
        if let Sink::Window(surface) = &mut self.sink {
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

    /// Submits `encoder` (rendering into [`Self::target`]) first,
    /// then copies the target to the surface/capture sink.
    /// Returns the frame's submission.
    ///
    /// # Errors
    /// Recording, submission, presentation, or capture write fails.
    pub fn present(
        &mut self,
        device: &Device<'d>,
        queue: &Queue<'d>,
        encoder: CommandEncoder<'d>,
    ) -> ngpu::api::Result<SubmissionIndex<'d>> {
        self.submit(device, queue, encoder, &Source::Target)
    }

    /// Copying `source` (output size and format) instead of the target.
    ///
    /// # Errors
    /// Recording, submission, presentation, or capture write fails.
    pub fn present_texture(
        &mut self,
        device: &Device<'d>,
        queue: &Queue<'d>,
        encoder: CommandEncoder<'d>,
        source: &Texture<'d>,
    ) -> ngpu::api::Result<SubmissionIndex<'d>> {
        self.submit(device, queue, encoder, &Source::Texture(source))
    }

    fn copy_region(target: &RenderTarget<'d>) -> TextureCopyRegion {
        TextureCopyRegion {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            width: target.width(),
            height: target.height(),
        }
    }

    fn submit(
        &mut self,
        device: &Device<'d>,
        queue: &Queue<'d>,
        mut encoder: CommandEncoder<'d>,
        source: &Source<'_, 'd>,
    ) -> ngpu::api::Result<SubmissionIndex<'d>> {
        let submitted = match &mut self.sink {
            Sink::Window(surface) => {
                // The caller's encoder cannot record the surface
                // texture; submit it, then copy on a frame encoder.
                // Same-queue submission order keeps the copy after
                // the rendering it reads.
                let _rendered = queue.submit([encoder.finish()?])?;
                let frame = surface.begin_frame()?;
                let mut frame_encoder = frame.create_encoder(device);
                match source {
                    Source::Target => frame_encoder
                        .copy_render_target_to_surface_texture(&self.target, frame.texture()),
                    Source::Texture(texture) => frame_encoder.copy_texture_to_surface_texture(
                        texture,
                        frame.texture(),
                        &Self::copy_region(&self.target),
                    ),
                }
                let index = queue.submit([frame_encoder.finish()?])?;
                frame.present(Some(index))?
            }
            Sink::Capture(capture) => {
                match source {
                    Source::Target => {
                        encoder.copy_render_target_to_texture(&self.target, &capture.texture);
                    }
                    Source::Texture(texture) => encoder.copy_texture_to_texture(
                        texture,
                        &capture.texture,
                        &Self::copy_region(&self.target),
                    ),
                }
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

/// Leaks one `Arc` clone of the window.
///
/// Examples can then hold a `Surface<'static, 'd>` beside the
/// window in the same app struct; the window lives until process
/// exit in every example, so the leaked clone is never reclaimed.
#[must_use]
pub fn leak_window(window: std::sync::Arc<Window>) -> &'static Window {
    &*Box::leak(Box::new(window))
}

use crate::recording::CaptureDump;
use ngpu::api::device::{Device, Maintain, Queue, SlotPolicy, SubmissionIndex};
use ngpu::api::encoder::CommandEncoder;
use ngpu::api::pipeline::{RenderTarget, RenderTargetDesc};
use ngpu::api::readback::{ReadbackOutcome, ReadbackRing};
use ngpu::api::resource::{
    AnyTextureKind, DirectKind, Texture, TextureDesc, TextureKindMarker, TextureRegion,
};
use ngpu::api::resource::{
    DepthFormat, Extent2D, MipLevels, RenderFormat, StorageFormat, TextureFlags,
};
use ngpu::api::surface::Surface;
use ngpu::api::surface::SurfaceDesc;
use winit::window::Window;

struct Capture<'d> {
    dump: CaptureDump,
    texture: Texture<'d, DirectKind>,
    ring: ReadbackRing<'d>,
    pixels: Vec<u8>,
}

enum Sink<'d, 'w> {
    Window(Surface<'d, 'w>),
    Capture(Box<Capture<'d>>),
}

enum Source<'d, 'a> {
    Target,
    Texture(&'a Texture<'d, AnyTextureKind>),
}

/// `'w` is the window borrow, `'d` the device brand.
pub struct Output<'d, 'w> {
    sink: Sink<'d, 'w>,
    target: RenderTarget<'d, 1>,
    depth: Option<DepthFormat>,
}

impl<'d, 'w> Output<'d, 'w> {
    fn target_for(
        device: &Device<'d>,
        format: RenderFormat,
        (width, height): (u32, u32),
        depth: Option<DepthFormat>,
    ) -> ngpu::api::error::Result<RenderTarget<'d, 1>> {
        device.create_render_target(
            SlotPolicy::Wait,
            &RenderTargetDesc {
                label: None,
                extent: Extent2D::new(
                    std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
                    std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
                ),
                color_formats: [format],
                depth,
                sample_count: ngpu::api::pipeline::SampleCount::X1,
            },
        )
    }

    /// Kept across [`Self::resize`].
    ///
    /// # Errors
    /// Render target creation fails.
    pub fn with_depth(
        mut self,
        device: &Device<'d>,
        depth: DepthFormat,
    ) -> ngpu::api::error::Result<Self> {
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
    ) -> ngpu::api::error::Result<Self> {
        // The window size is the initial extent: platforms that do
        // not fix one (Vulkan/Wayland) otherwise start occluded at
        // (0, 0) until the first resize event.
        let size = window.inner_size();
        let config = SurfaceDesc {
            initial_extent: std::num::NonZeroU32::new(size.width)
                .zip(std::num::NonZeroU32::new(size.height)),
            ..SurfaceDesc::default()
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
    pub fn capture(device: &Device<'d>, queue: &Queue<'d>) -> ngpu::api::error::Result<Self> {
        const READBACK_SLOTS: std::num::NonZeroUsize = match std::num::NonZeroUsize::new(3) {
            Some(slots) => slots,
            None => std::num::NonZeroUsize::MIN,
        };
        let dump = CaptureDump::from_env()?;
        let (width, height) = dump.size();
        let format = CaptureDump::format();
        let texture = device.create_texture(
            SlotPolicy::Wait,
            &TextureDesc {
                label: Some("capture"),
                extent: Extent2D::new(
                    std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
                    std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
                ),
                kind: DirectKind {
                    format: StorageFormat::Rgba8Unorm,
                },
                flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
                mip_levels: MipLevels::ONE,
            },
        )?;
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
    pub const fn target(&self) -> &RenderTarget<'d, 1> {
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
    ) -> ngpu::api::error::Result<()> {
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
    ) -> ngpu::api::error::Result<SubmissionIndex<'d>> {
        self.submit(device, queue, encoder, &Source::Target)
    }

    /// Copying `source` (output size and format) instead of the target.
    ///
    /// # Errors
    /// Recording, submission, presentation, or capture write fails.
    pub fn present_texture<K: TextureKindMarker>(
        &mut self,
        device: &Device<'d>,
        queue: &Queue<'d>,
        encoder: CommandEncoder<'d>,
        source: &Texture<'d, K>,
    ) -> ngpu::api::error::Result<SubmissionIndex<'d>> {
        let erased = source.clone().erase_kind();
        self.submit(device, queue, encoder, &Source::Texture(&erased))
    }

    fn submit(
        &mut self,
        device: &Device<'d>,
        queue: &Queue<'d>,
        mut encoder: CommandEncoder<'d>,
        source: &Source<'d, '_>,
    ) -> ngpu::api::error::Result<SubmissionIndex<'d>> {
        let submitted = match &mut self.sink {
            Sink::Window(surface) => {
                // The caller's encoder cannot record the surface
                // texture; submit it, then copy on a frame encoder.
                // Same-queue submission order keeps the copy after
                // the rendering it reads.
                let _rendered = queue.submit([encoder.finish()?])?;
                let frame = surface.begin_frame()?;
                let mut frame_encoder = frame.encoder(device);
                match source {
                    Source::Target => frame_encoder
                        .copy_render_target_to_surface_texture(&self.target, frame.texture()),
                    Source::Texture(texture) => {
                        let region = TextureRegion::whole(texture).map_err(|error| {
                            ngpu::api::error::NgpuError::Validation(error.to_string())
                        })?;
                        frame_encoder.copy_texture_to_surface_texture(
                            &region,
                            frame.texture(),
                            0,
                            0,
                        );
                    }
                }
                let index = queue.submit([frame_encoder.finish()?])?;
                frame.present(Some(index))?
            }
            Sink::Capture(capture) => {
                match source {
                    Source::Target => {
                        encoder.copy_render_target_to_texture(&self.target, &capture.texture);
                    }
                    Source::Texture(texture) => {
                        let src = TextureRegion::whole(texture).map_err(|error| {
                            ngpu::api::error::NgpuError::Validation(error.to_string())
                        })?;
                        let dst = TextureRegion::whole(&capture.texture).map_err(|error| {
                            ngpu::api::error::NgpuError::Validation(error.to_string())
                        })?;
                        encoder.copy_texture_to_texture(&src, &dst);
                    }
                }
                let ticket = capture
                    .ring
                    .record_copy(&mut encoder, &capture.texture.clone().erase_kind())?;
                let index = queue.submit([encoder.finish()?])?;
                let ticket = capture.ring.commit(ticket, index)?;
                queue.poll(Maintain::WaitForSubmission(index))?;
                if matches!(
                    capture.ring.try_read(ticket, &mut capture.pixels)?,
                    ReadbackOutcome::Pending(_)
                ) {
                    return Err(ngpu::api::error::NgpuError::Validation(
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

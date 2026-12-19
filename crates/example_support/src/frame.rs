//! Frame destination: window swapchain or capture dump.

use crate::recording::CaptureDump;
use ngpu::api::readback::ReadbackRing;
use ngpu::api::{
    CommandEncoder, Device, Maintain, Queue, RenderTarget, RenderTargetDesc, SubmissionIndex,
    Surface, Texture, TextureCopyRegion, TextureDesc,
};
use ngpu::api::{DepthFormat, SurfaceConfig, TextureFlags, TextureFormat, TextureKind};
use winit::window::Window;

struct Capture {
    dump: CaptureDump,
    texture: Texture,
    ring: ReadbackRing,
    pixels: Vec<u8>,
}

enum Sink {
    Window(Surface),
    Capture(Box<Capture>),
}

/// Pixels copied into the frame destination.
enum Source<'a> {
    Target,
    Texture(&'a Texture),
}

/// Frame destination: window swapchain or capture dump, fed from one offscreen target.
pub struct Output {
    sink: Sink,
    target: RenderTarget,
    depth: Option<DepthFormat>,
}

impl Output {
    fn target_for(
        device: &Device,
        format: TextureFormat,
        (width, height): (u32, u32),
        depth: Option<DepthFormat>,
    ) -> ngpu::api::Result<RenderTarget> {
        device.create_render_target(&RenderTargetDesc {
            width: width.max(1),
            height: height.max(1),
            color_formats: vec![format],
            depth,
            sample_count: ngpu::api::SampleCount::X1,
        })
    }

    /// Recreate the offscreen target with a depth attachment; kept across [`Self::resize`].
    ///
    /// # Errors
    ///
    /// Fails when the render target cannot be created.
    pub fn with_depth(mut self, device: &Device, depth: DepthFormat) -> ngpu::api::Result<Self> {
        self.depth = Some(depth);
        self.target = Self::target_for(device, self.target.format(), self.size(), self.depth)?;
        Ok(self)
    }

    /// Window output; `queue` must be the queue that submits its frames.
    ///
    /// # Errors
    ///
    /// Fails when the surface or render target cannot be created.
    pub fn window(device: &Device, queue: &Queue, window: &Window) -> ngpu::api::Result<Self> {
        let surface = Surface::new(device, queue, window, &SurfaceConfig::default())?;
        let target = Self::target_for(device, surface.format()?, surface.size()?, None)?;
        Ok(Self {
            sink: Sink::Window(surface),
            target,
            depth: None,
        })
    }

    /// Capture output configured by `NGPU_EXAMPLE_CAPTURE*`.
    ///
    /// # Errors
    ///
    /// Fails when the dump file, capture texture, readback ring or render target cannot be created.
    pub fn capture(device: &Device, queue: &Queue) -> ngpu::api::Result<Self> {
        let dump = CaptureDump::from_env()?;
        let (width, height) = dump.size();
        let format = CaptureDump::format();
        let texture = device.create_texture(&TextureDesc {
            label: Some("capture"),
            width,
            height,
            format,
            kind: TextureKind::Direct,
            flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
            mip_levels: 1,
        })?;
        let ring = ReadbackRing::new(device, queue, width, height, format)?;
        let pixels = vec![0; ring.byte_len()?];
        let target = Self::target_for(device, format, (width, height), None)?;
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
    pub fn format(&self) -> TextureFormat {
        self.target.format()
    }

    #[must_use]
    pub const fn is_capture(&self) -> bool {
        matches!(self.sink, Sink::Capture(_))
    }

    /// Virtual frame time in capture mode.
    #[must_use]
    pub fn capture_dt(&self) -> Option<f32> {
        match &self.sink {
            Sink::Capture(capture) => Some(capture.dump.dt()),
            Sink::Window(_) => None,
        }
    }

    /// Virtual elapsed time in capture mode.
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

    /// Surface size in window mode; no-op in capture mode.
    ///
    /// # Errors
    ///
    /// Fails when the surface or render target cannot be resized.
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

    /// Append the render-target copy to `encoder`, submit, and present or dump the frame.
    /// Returns the frame's submission.
    ///
    /// # Errors
    ///
    /// Fails when recording, submission, presentation or the capture write fails.
    pub fn present(
        &mut self,
        queue: &Queue,
        encoder: CommandEncoder,
    ) -> ngpu::api::Result<SubmissionIndex> {
        self.submit(queue, encoder, &Source::Target)
    }

    /// Like [`Self::present`], copying `source` (output size and format) instead of the target.
    ///
    /// # Errors
    ///
    /// Fails when recording, submission, presentation or the capture write fails.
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
                capture.ring.commit(ticket, index)?;
                queue.poll(Maintain::WaitForSubmission(index))?;
                if !(capture.ring.try_read(ticket, &mut capture.pixels)?) {
                    return Err(ngpu::api::NgpuError::Validation(
                        "capture readback not ready".to_string(),
                    ));
                };
                capture.dump.write_rgba(&capture.pixels)?;
                index
            }
        };
        Ok(submitted)
    }
}

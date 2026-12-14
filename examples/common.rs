//! Shared helpers for interactive examples (run limits, perf reporting, book captures).
//!
//! Set `NGPU_EXAMPLE_CAPTURE` to a raw-RGBA output path to render headlessly
//! into pixels that `scripts/record_example_captures.sh` stitches with ffmpeg.
//! Optional: `NGPU_EXAMPLE_CAPTURE_FRAMES` (default 75), `NGPU_EXAMPLE_CAPTURE_FPS`
//! (default 15), `NGPU_EXAMPLE_CAPTURE_WIDTH` / `HEIGHT` (default 640×480).
//!
//! [`Output`] renders into an offscreen target, then copies it to the swapchain
//! or, in capture mode, reads it back through a [`ReadbackRing`].

use anyhow::ensure;
use ngpu::api::{
    CommandEncoder, Device, Maintain, Queue, RenderTarget, RenderTargetDesc, SubmissionIndex, Surface, Texture,
    TextureCopyRegion, TextureDesc,
};
use ngpu::readback::ReadbackRing;
use ngpu::{DepthFormat, SurfaceConfig, TextureFlags, TextureFormat, TextureKind};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use winit::event_loop::ActiveEventLoop;
use winit::window::{Window, WindowAttributes};

/// Window attributes for examples that reveal only after the first frame is ready.
#[expect(dead_code)]
pub fn hidden_window(title: impl Into<String>, width: u32, height: u32) -> WindowAttributes {
    Window::default_attributes()
        .with_title(title.into())
        .with_inner_size(winit::dpi::LogicalSize::new(width, height))
        .with_visible(false)
}

/// Show a window after GPU init and an initial present path have completed.
pub fn reveal_window(window: &Window) {
    window.set_visible(true);
}

/// Rolling frame timestamps for windowed FPS (e.g. last 5s at exit).
#[expect(dead_code)]
pub struct FpsWindow {
    window: Duration,
    frames: Vec<Instant>,
}

#[expect(dead_code)]
impl FpsWindow {
    pub fn new(window_secs: f64) -> Self {
        Self {
            window: Duration::from_secs_f64(window_secs),
            frames: Vec::new(),
        }
    }

    pub fn record(&mut self, now: Instant) {
        self.prune(now);
        self.frames.push(now);
    }

    fn prune(&mut self, now: Instant) {
        let cutoff = now.checked_sub(self.window).unwrap_or(now);
        let keep_from = self.frames.partition_point(|t| *t < cutoff);
        if keep_from > 0 {
            self.frames.drain(..keep_from);
        }
    }

    /// Returns `(frames_in_window, window_span_secs, fps)` for the trailing window.
    pub fn stats(&mut self, now: Instant) -> Option<(u64, f64, f64)> {
        self.prune(now);
        let n = self.frames.len();
        if n == 0 {
            return None;
        }
        let span = now.duration_since(self.frames[0]).as_secs_f64();
        if span <= 0.0 {
            return None;
        }
        Some((n as u64, span, n as f64 / span))
    }
}

/// True when this process should dump frames instead of opening a window.
pub fn capture_requested() -> bool {
    match std::env::var("NGPU_EXAMPLE_CAPTURE") {
        Ok(path) => !path.is_empty(),
        Err(_) => false,
    }
}

fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(default)
}

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.parse().ok())
        .filter(|n| *n > 0.0)
        .unwrap_or(default)
}

/// Packed-RGBA dump for mdBook clips (`NGPU_EXAMPLE_CAPTURE`). Not a Ngpu type.
pub struct CaptureDump {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    last: Option<Vec<u8>>,
    fps: f32,
    frames: u32,
    written: u32,
    width: u32,
    height: u32,
}

#[expect(dead_code)]
impl CaptureDump {
    fn capture_size() -> (u32, u32, u32, f32) {
        (
            env_u32("NGPU_EXAMPLE_CAPTURE_WIDTH", 640),
            env_u32("NGPU_EXAMPLE_CAPTURE_HEIGHT", 480),
            env_u32("NGPU_EXAMPLE_CAPTURE_FRAMES", 75),
            env_f32("NGPU_EXAMPLE_CAPTURE_FPS", 15.0),
        )
    }

    /// File dump from `NGPU_EXAMPLE_CAPTURE`.
    pub fn from_env() -> anyhow::Result<Self> {
        let path = std::env::var("NGPU_EXAMPLE_CAPTURE").expect("NGPU_EXAMPLE_CAPTURE");
        let path = PathBuf::from(path);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let (width, height, frames, fps) = Self::capture_size();
        let file = File::create(&path)?;
        Ok(Self {
            path,
            writer: Some(BufWriter::new(file)),
            last: None,
            fps,
            frames,
            written: 0,
            width,
            height,
        })
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub const fn format() -> TextureFormat {
        TextureFormat::Rgba8Unorm
    }

    /// Virtual clock `written / fps` so clips are deterministic.
    pub fn time(&self) -> f32 {
        self.written as f32 / self.fps
    }

    pub fn dt(&self) -> f32 {
        1.0 / self.fps
    }

    pub const fn finished(&self) -> bool {
        self.written >= self.frames
    }

    pub fn write_rgba(&mut self, pixels: &[u8]) -> anyhow::Result<()> {
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        anyhow::ensure!(
            pixels.len() == expected,
            "capture frame is {} bytes, expected {expected} ({}x{} rgba)",
            pixels.len(),
            self.width,
            self.height
        );
        if let Some(file) = &mut self.writer {
            file.write_all(pixels)?;
        }
        self.last = Some(pixels.to_vec());
        self.written += 1;
        if let Some(file) = &mut self.writer
            && self.written >= self.frames
        {
            file.flush()?;
            println!(
                "NGPU_CAPTURE: wrote {} frames ({}x{} rgba) to {}",
                self.written,
                self.width,
                self.height,
                self.path.display()
            );
        }
        Ok(())
    }

    pub const fn take_rgba(&mut self) -> Option<Vec<u8>> {
        self.last.take()
    }
}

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
    ) -> anyhow::Result<RenderTarget> {
        Ok(device.create_render_target(&RenderTargetDesc {
            width: width.max(1),
            height: height.max(1),
            format,
            depth,
        })?)
    }

    /// Recreate the offscreen target with a depth attachment; kept across [`Self::resize`].
    pub fn with_depth(mut self, device: &Device, depth: DepthFormat) -> anyhow::Result<Self> {
        self.depth = Some(depth);
        self.target = Self::target_for(device, self.target.format(), self.size(), self.depth)?;
        Ok(self)
    }

    /// Window output; `queue` must be the queue that submits its frames.
    pub fn window(device: &Device, queue: &Queue, window: &Window) -> anyhow::Result<Self> {
        let surface = Surface::new(device, queue, window, &SurfaceConfig::default())?;
        let target = Self::target_for(device, surface.format()?, surface.size()?, None)?;
        Ok(Self {
            sink: Sink::Window(surface),
            target,
            depth: None,
        })
    }

    /// Capture output configured by `NGPU_EXAMPLE_CAPTURE*`.
    pub fn capture(device: &Device, queue: &Queue) -> anyhow::Result<Self> {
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

    pub const fn target(&self) -> &RenderTarget {
        &self.target
    }

    pub fn format(&self) -> TextureFormat {
        self.target.format()
    }

    pub const fn is_capture(&self) -> bool {
        matches!(self.sink, Sink::Capture(_))
    }

    /// Virtual frame time in capture mode.
    pub fn capture_dt(&self) -> Option<f32> {
        match &self.sink {
            Sink::Capture(capture) => Some(capture.dump.dt()),
            Sink::Window(_) => None,
        }
    }

    /// Virtual elapsed time in capture mode.
    pub fn capture_time(&self) -> Option<f32> {
        match &self.sink {
            Sink::Capture(capture) => Some(capture.dump.time()),
            Sink::Window(_) => None,
        }
    }

    pub fn finished(&self) -> bool {
        match &self.sink {
            Sink::Capture(capture) => capture.dump.finished(),
            Sink::Window(_) => false,
        }
    }

    /// Surface size in window mode; no-op in capture mode.
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) -> anyhow::Result<()> {
        if let Sink::Window(surface) = &self.sink {
            surface.resize(width, height)?;
            self.target = Self::target_for(device, self.target.format(), surface.size()?, self.depth)?;
        }
        Ok(())
    }

    pub fn size(&self) -> (u32, u32) {
        (self.target.width(), self.target.height())
    }

    /// Append the render-target copy to `encoder`, submit, and present or dump the frame.
    /// Returns the frame's submission.
    pub fn present(&mut self, queue: &Queue, encoder: CommandEncoder) -> anyhow::Result<SubmissionIndex> {
        self.submit(queue, encoder, &Source::Target)
    }

    /// Like [`Self::present`], copying `source` (output size and format) instead of the target.
    pub fn present_texture(
        &mut self,
        queue: &Queue,
        encoder: CommandEncoder,
        source: &Texture,
    ) -> anyhow::Result<SubmissionIndex> {
        self.submit(queue, encoder, &Source::Texture(source))
    }

    fn copy_into(target: &RenderTarget, encoder: &mut CommandEncoder, source: &Source<'_>, destination: &Texture) {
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
    ) -> anyhow::Result<SubmissionIndex> {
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
                ensure!(
                    capture.ring.try_read(ticket, &mut capture.pixels)?,
                    "capture readback not ready"
                );
                capture.dump.write_rgba(&capture.pixels)?;
                index
            }
        };
        Ok(submitted)
    }
}
/// Run limit in seconds from `NGPU_EXAMPLE_TIMEOUT` or `EXAMPLE_TIMEOUT`.
pub fn run_limit_secs() -> Option<f64> {
    for key in ["NGPU_EXAMPLE_TIMEOUT", "EXAMPLE_TIMEOUT"] {
        if let Ok(raw) = std::env::var(key)
            && let Ok(secs) = raw.parse::<f64>()
            && secs > 0.0
        {
            return Some(secs);
        }
    }
    None
}

/// Exit the event loop once the run limit elapses so `Drop` can print `NGPU_PERF`.
pub fn exit_if_timed_out(event_loop: &ActiveEventLoop, start: Instant) {
    if let Some(limit) = run_limit_secs()
        && start.elapsed() >= Duration::from_secs_f64(limit)
    {
        event_loop.exit();
    }
}

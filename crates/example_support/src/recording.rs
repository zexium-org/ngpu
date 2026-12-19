//! Raw-RGBA frame dump for book clips.

use ngpu::api::TextureFormat;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const CAPTURE_ENV: &str = "NGPU_EXAMPLE_CAPTURE";
const BYTES_PER_PIXEL: usize = 4;

fn capture_path() -> Option<PathBuf> {
    std::env::var_os(CAPTURE_ENV)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

/// True when this process should dump frames instead of opening a window.
#[must_use]
pub fn capture_requested() -> bool {
    capture_path().is_some()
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
    writer: BufWriter<File>,
    frame_dt: f32,
    time: f32,
    frames: u32,
    written: u32,
    width: u32,
    height: u32,
}

impl CaptureDump {
    /// File dump from `NGPU_EXAMPLE_CAPTURE`.
    ///
    /// # Errors
    ///
    /// Fails when `NGPU_EXAMPLE_CAPTURE` is unset or its file cannot be created.
    pub fn from_env() -> ngpu::api::Result<Self> {
        let Some(path) = capture_path() else {
            return Err(ngpu::api::NgpuError::Validation(format!(
                "{CAPTURE_ENV} is not set"
            )));
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(&path)?;
        Ok(Self {
            path,
            writer: BufWriter::new(file),
            frame_dt: 1.0 / env_f32("NGPU_EXAMPLE_CAPTURE_FPS", 15.0),
            time: 0.0,
            frames: env_u32("NGPU_EXAMPLE_CAPTURE_FRAMES", 75),
            written: 0,
            width: env_u32("NGPU_EXAMPLE_CAPTURE_WIDTH", 640),
            height: env_u32("NGPU_EXAMPLE_CAPTURE_HEIGHT", 480),
        })
    }

    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub const fn format() -> TextureFormat {
        TextureFormat::Rgba8Unorm
    }

    /// Virtual clock advanced by one frame interval per written frame, so clips are deterministic.
    pub const fn time(&self) -> f32 {
        self.time
    }

    pub const fn dt(&self) -> f32 {
        self.frame_dt
    }

    pub const fn finished(&self) -> bool {
        self.written >= self.frames
    }

    /// Append one frame of packed RGBA pixels.
    ///
    /// # Errors
    ///
    /// Fails when `pixels` does not match the capture size or the write fails.
    pub fn write_rgba(&mut self, pixels: &[u8]) -> ngpu::api::Result<()> {
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(BYTES_PER_PIXEL);
        if !(pixels.len() == expected) {
            return Err(ngpu::api::NgpuError::Validation(format!(
                "capture frame is {} bytes, expected {expected} ({}x{} rgba)",
                pixels.len(),
                self.width,
                self.height
            )));
        };
        self.writer.write_all(pixels)?;
        self.written += 1;
        self.time += self.frame_dt;
        if self.finished() {
            self.writer.flush()?;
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
}

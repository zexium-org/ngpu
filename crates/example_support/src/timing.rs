//! Frame-rate bookkeeping for the examples.

use std::time::{Duration, Instant};

/// Frame statistics over the trailing window of an [`FpsWindow`].
#[derive(Default)]
pub struct FpsStats {
    pub frames: u32,
    pub span_secs: f64,
    pub fps: f64,
}

/// Rolling frame timestamps for windowed FPS (e.g. last 5s at exit).
pub struct FpsWindow {
    window: Duration,
    frames: Vec<Instant>,
}

impl FpsWindow {
    #[must_use]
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

    /// Statistics for the trailing window; `None` while it holds no measurable span.
    pub fn stats(&mut self, now: Instant) -> Option<FpsStats> {
        self.prune(now);
        let first = *self.frames.first()?;
        let span_secs = now.duration_since(first).as_secs_f64();
        if span_secs <= 0.0 {
            return None;
        }
        let frames = u32::try_from(self.frames.len()).ok()?;
        Some(FpsStats {
            frames,
            span_secs,
            fps: f64::from(frames) / span_secs,
        })
    }
}

/// Print the `NGPU_PERF` line for `frames` frames rendered since `start`.
pub fn report_average_fps(frames: u32, start: Instant) {
    let elapsed = start.elapsed().as_secs_f64();
    let fps = if elapsed > 0.0 {
        f64::from(frames) / elapsed
    } else {
        0.0
    };
    println!("NGPU_PERF: frames={frames} elapsed={elapsed:.2}s avg_fps={fps:.1}");
}

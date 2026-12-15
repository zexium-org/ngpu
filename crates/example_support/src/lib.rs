//! Shared helpers for the interactive examples (run limits, perf reporting, book captures).
//!
//! Set `NGPU_EXAMPLE_CAPTURE` to a raw-RGBA output path to render headlessly
//! into pixels that `scripts/record_example_captures.sh` stitches with ffmpeg.
//! Optional: `NGPU_EXAMPLE_CAPTURE_FRAMES` (default 75), `NGPU_EXAMPLE_CAPTURE_FPS`
//! (default 15), `NGPU_EXAMPLE_CAPTURE_WIDTH` / `HEIGHT` (default 640×480).
//!
//! [`Output`] renders into an offscreen target, then copies it to the swapchain
//! or, in capture mode, reads it back through a `ReadbackRing`.

mod frame;
mod lifecycle;
mod recording;
mod timing;

pub use frame::Output;
pub use lifecycle::{create_hidden_window, exit_if_timed_out, reveal_window, run_limit_secs};
pub use recording::capture_requested;
pub use timing::{FpsStats, FpsWindow, report_average_fps};

use tracing_subscriber::EnvFilter;

/// Install the `tracing` subscriber; `RUST_LOG` overrides the default `warn` filter.
pub fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

//! Shared example helpers. `NGPU_EXAMPLE_CAPTURE` (raw-RGBA path) renders headlessly for
//! `scripts/record_example_captures.sh`; optional `NGPU_EXAMPLE_CAPTURE_FRAMES` (75),
//! `_FPS` (15), `_WIDTH`/`_HEIGHT` (640x480). [`Output`] renders offscreen, then copies to
//! the swapchain or reads back via `ReadbackRing` in capture mode.

mod frame;
mod lifecycle;
mod recording;
mod timing;

pub use frame::{Output, leak_window};
pub use lifecycle::{create_hidden_window, exit_if_timed_out, reveal_window, run_limit_secs};
pub use recording::capture_requested;
pub use timing::{FpsStats, FpsWindow, report_average_fps};

use tracing_subscriber::EnvFilter;

/// `RUST_LOG` overrides the default `warn` filter.
pub fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::dpi::LogicalSize;
use winit::event_loop::ActiveEventLoop;
use winit::window::Window;

/// Hidden until [`reveal_window`] after the first frame.
/// Logs the failure and stops the event loop on error.
#[must_use]
pub fn create_hidden_window(
    event_loop: &ActiveEventLoop,
    title: &str,
    width: u32,
    height: u32,
) -> Option<Arc<Window>> {
    let attributes = Window::default_attributes()
        .with_title(title)
        .with_inner_size(LogicalSize::new(width, height))
        .with_visible(false);
    event_loop
        .create_window(attributes)
        .inspect_err(|e| {
            tracing::error!("Window creation failed: {e}");
            event_loop.exit();
        })
        .ok()
        .map(Arc::new)
}

pub fn reveal_window(window: &Window) {
    window.set_visible(true);
}

/// From `NGPU_EXAMPLE_TIMEOUT` or `EXAMPLE_TIMEOUT`.
#[must_use]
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

pub fn exit_if_timed_out(event_loop: &ActiveEventLoop, start: Instant) {
    if let Some(limit) = run_limit_secs()
        && start.elapsed() >= Duration::from_secs_f64(limit)
    {
        event_loop.exit();
    }
}

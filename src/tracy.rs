//! Tracy integration; wrappers are no-ops without the `tracy` feature.

/// Mark a CPU profiling zone that lasts until the binding is dropped.
#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! tracy_zone {
    ($name:expr) => {
        $crate::_tracy_client::span!($name, 0)
    };
    ($name:expr, $text:expr) => {{
        let span = $crate::_tracy_client::span!($name, 0);
        span.emit_text($text);
        span
    }};
}

/// Mark a CPU profiling zone that lasts until the binding is dropped.
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! tracy_zone {
    ($name:expr) => {{
        let _ = $name;
        $crate::api::tracy::NoopZone
    }};
    ($name:expr, $text:expr) => {{
        let _ = ($name, $text);
        $crate::api::tracy::NoopZone
    }};
}

/// Mark the end of the main frame (Tracy's primary frame counter).
#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! tracy_frame_mark {
    () => {
        $crate::_tracy_client::frame_mark()
    };
}

/// Mark the end of the main frame (Tracy's primary frame counter).
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! tracy_frame_mark {
    () => {};
}

/// Plot a named numeric value over time in Tracy's plot view.
#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! tracy_plot {
    ($name:expr, $value:expr) => {
        $crate::_tracy_client::plot!($name, $value)
    };
}

/// Plot a named numeric value over time in Tracy's plot view.
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! tracy_plot {
    ($name:expr, $value:expr) => {};
}

/// No-op zone guard when Tracy is disabled.
#[cfg(not(feature = "tracy"))]
pub struct NoopZone;

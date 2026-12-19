/// Recoverable swapchain acquisition failure.
///
/// Backends raise it inside an `anyhow::Error`; [`NgpuError::from_backend`] restores the type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SurfaceError {
    /// The swapchain no longer matches the window. Resize, then acquire again.
    #[error("surface out of date: resize and acquire again")]
    Outdated,
    /// The surface is gone. Recreate it.
    #[error("surface lost: recreate the surface")]
    Lost,
    /// No frame became available in time. Skip this frame.
    #[error("surface acquire timed out: skip this frame")]
    Timeout,
    /// The window is not visible (minimized or zero-sized). Skip this frame.
    #[error("surface occluded: skip this frame")]
    Occluded,
}

/// Typed error variants for the ngpu public API.
///
/// Returned by [`crate::api`] submit and wait calls so callers can distinguish recoverable conditions (timeout)
/// from permanent ones (device loss) without string-matching.
#[derive(Debug, thiserror::Error)]
pub enum NgpuError {
    /// The GPU device has been lost and cannot process further commands.
    ///
    /// Any resources associated with this device are now invalid. The caller
    /// should drop the [`Runtime`](crate::api::Runtime) and re-create from a new
    /// [`Instance`](crate::api::Instance) if recovery is desired.
    #[error("GPU device lost")]
    DeviceLost,

    /// The GPU or driver ran out of memory.
    ///
    /// The operation was not completed. The caller may attempt to free
    /// resources and retry, or treat this as fatal.
    #[error("GPU out of memory")]
    OutOfMemory,

    /// A fence or timeline wait exceeded the requested timeout.
    ///
    /// The GPU has not reached the target timeline value within the specified
    /// `timeout_ms`. The device itself is still healthy.
    #[error("GPU submit timed out")]
    SubmitTimeout,

    /// Record-time or submit-time misuse with a diagnosis and a suggested fix.
    ///
    /// Raised on record and submit calls when Ngpu can
    /// explain the problem without waiting for a GPU validation layer.
    #[error("{0}")]
    Validation(String),

    /// Swapchain acquisition failed in a recoverable way.
    #[error(transparent)]
    Surface(#[from] SurfaceError),

    /// An unexpected backend error that does not map to the typed variants above.
    #[error(transparent)]
    Backend(#[from] anyhow::Error),
}

impl NgpuError {
    /// Converts a backend error, restoring a [`SurfaceError`] raised inside it.
    #[must_use]
    pub fn from_backend(error: anyhow::Error) -> Self {
        match error.downcast::<SurfaceError>() {
            Ok(surface) => Self::Surface(surface),
            Err(other) => Self::Backend(other),
        }
    }

    /// Full error text for logging, including anyhow context chains on backend failures.
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::Backend(e) => format!("{e:#}"),
            Self::Validation(s) => s.clone(),
            _ => self.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_backend_restores_each_surface_error() {
        for expected in [
            SurfaceError::Outdated,
            SurfaceError::Lost,
            SurfaceError::Timeout,
            SurfaceError::Occluded,
        ] {
            let wrapped = anyhow::Error::new(expected).context("begin_frame");
            assert!(
                matches!(NgpuError::from_backend(wrapped), NgpuError::Surface(e) if e == expected)
            );
        }
    }

    #[test]
    fn from_backend_keeps_other_errors() {
        assert!(matches!(
            NgpuError::from_backend(anyhow::anyhow!("other")),
            NgpuError::Backend(_)
        ));
    }
}

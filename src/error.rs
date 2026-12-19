use std::time::Duration;

/// Recoverable swapchain acquisition failure.
///
/// Backends raise it inside an internal error chain; [`NgpuError::from_backend`]
/// restores the typed variant at the public API boundary.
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

/// Typed error returned by every fallible public ngpu API.
///
/// Internal backends may use `anyhow` for context-rich propagation, but that
/// type is not part of the public signatures. The original chain is retained
/// as the source for device-loss, out-of-memory, and backend failures.
#[derive(Debug, thiserror::Error)]
pub enum NgpuError {
    /// The GPU device has been lost and cannot process further commands.
    ///
    /// Any resources associated with this device are now invalid. The caller
    /// should drop the [`Runtime`](crate::api::Runtime) and re-create from a new
    /// [`Instance`](crate::api::Instance) if recovery is desired.
    #[error("GPU device lost: {0:#}")]
    DeviceLost(#[source] BackendErrorSource),

    /// The GPU, driver, or a finite GPU resource pool ran out of memory.
    ///
    /// The operation was not completed. The caller may attempt to free
    /// resources and retry, or treat this as fatal.
    #[error("GPU out of memory: {0:#}")]
    OutOfMemory(#[source] BackendErrorSource),

    /// A submission did not complete within the caller-provided timeout.
    ///
    /// This does not imply device loss; the submission may still complete and
    /// can be waited on again.
    #[error("GPU submission did not complete within {timeout:?}")]
    SubmitTimeout {
        /// Timeout supplied by the caller.
        timeout: Duration,
    },

    /// Invalid API usage or an invalid descriptor/source, with a diagnosis.
    #[error("{0}")]
    Validation(String),

    /// Swapchain acquisition failed in a recoverable way.
    #[error(transparent)]
    Surface(#[from] SurfaceError),

    /// An unexpected backend, compiler, or platform error.
    #[error(transparent)]
    Backend(BackendErrorSource),
}

/// Opaque retained source chain for backend/compiler failures.
///
/// This keeps the internal error-propagation type out of public signatures
/// while preserving the full diagnostic chain through [`std::fmt::Display`],
/// [`std::fmt::Debug`], and [`std::error::Error::source`].
pub struct BackendErrorSource(anyhow::Error);

impl BackendErrorSource {
    pub(crate) fn from_anyhow(error: anyhow::Error) -> Self {
        Self(error)
    }
}

impl std::fmt::Display for BackendErrorSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#}", self.0)
    }
}

impl std::fmt::Debug for BackendErrorSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl std::error::Error for BackendErrorSource {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

/// Result type returned by every fallible public ngpu API.
pub type Result<T> = std::result::Result<T, NgpuError>;

impl NgpuError {
    /// Classify an internal backend/compiler error at the public boundary.
    ///
    /// Classification is deliberately evidence-based: typed surface errors and
    /// known device-loss / out-of-memory codes or allocation-exhaustion
    /// messages are promoted; everything else remains [`Self::Backend`] with
    /// its full context chain intact.
    #[must_use]
    pub(crate) fn from_backend(error: anyhow::Error) -> Self {
        if let Some(surface) = error
            .chain()
            .find_map(|cause| cause.downcast_ref::<SurfaceError>().copied())
        {
            return Self::Surface(surface);
        }
        if error.chain().any(|cause| {
            cause
                .downcast_ref::<BackendFailure>()
                .is_some_and(|failure| *failure == BackendFailure::DeviceLost)
        }) || chain_contains_any(
            &error,
            &[
                "error_device_lost",
                "vk_error_device_lost",
                "dxgi_error_device_removed",
                "dxgi_error_device_reset",
                "dxgi_error_device_hung",
                "metal device lost",
                "device lost",
                "device is lost",
                "device removed",
                "gpu device removed",
            ],
        ) {
            return Self::DeviceLost(BackendErrorSource(error));
        }
        if error.chain().any(|cause| {
            cause
                .downcast_ref::<BackendFailure>()
                .is_some_and(|failure| *failure == BackendFailure::OutOfMemory)
        }) || chain_contains_any(
            &error,
            &[
                "error_out_of_host_memory",
                "error_out_of_device_memory",
                "error_out_of_pool_memory",
                "vk_error_out_of_host_memory",
                "vk_error_out_of_device_memory",
                "vk_error_out_of_pool_memory",
                "error_fragmentation",
                "vk_error_fragmentation",
                "e_outofmemory",
                "0x8007000e",
                "out of memory",
                "not enough memory resources",
                "descriptor heap exhausted",
                "bindless slots exhausted",
            ],
        ) {
            return Self::OutOfMemory(BackendErrorSource(error));
        }
        Self::Backend(BackendErrorSource(error))
    }

    /// Full error text for logging, including retained context chains.
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::DeviceLost(error) | Self::OutOfMemory(error) | Self::Backend(error) => {
                error.to_string()
            }
            Self::Validation(message) => message.clone(),
            Self::SubmitTimeout { .. } | Self::Surface(_) => self.to_string(),
        }
    }
}

fn chain_contains_any(error: &anyhow::Error, needles: &[&str]) -> bool {
    error.chain().any(|cause| {
        let text = cause.to_string().to_ascii_lowercase();
        needles.iter().any(|needle| text.contains(needle))
    })
}

impl From<std::io::Error> for NgpuError {
    fn from(error: std::io::Error) -> Self {
        if error.kind() == std::io::ErrorKind::OutOfMemory {
            Self::OutOfMemory(BackendErrorSource(anyhow::Error::new(error)))
        } else {
            Self::Backend(BackendErrorSource(anyhow::Error::new(error)))
        }
    }
}

impl From<std::num::TryFromIntError> for NgpuError {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self::Validation(error.to_string())
    }
}

impl From<std::ffi::NulError> for NgpuError {
    fn from(error: std::ffi::NulError) -> Self {
        Self::Validation(error.to_string())
    }
}

/// Typed internal marker for backends that can identify a failure class
/// before it crosses the public boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum BackendFailure {
    #[error("GPU device lost")]
    DeviceLost,
    #[error("GPU out of memory")]
    OutOfMemory,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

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
    fn from_backend_classifies_known_oom_codes_and_preserves_source() {
        for message in [
            "vkCreateBuffer failed: ERROR_OUT_OF_DEVICE_MEMORY",
            "CreateCommittedResource failed: 0x8007000E",
            "DX12 RTV descriptor heap exhausted (256 slots)",
        ] {
            let error = NgpuError::from_backend(anyhow::anyhow!(message).context("allocating"));
            assert!(matches!(error, NgpuError::OutOfMemory(_)), "{error:?}");
            assert!(error.source().is_some());
            assert!(error.detail().contains("allocating"));
            assert!(error.detail().contains(message));
        }
    }

    #[test]
    fn from_backend_classifies_device_loss_and_preserves_source() {
        let error = NgpuError::from_backend(
            anyhow::anyhow!("queue submit failed: ERROR_DEVICE_LOST").context("frame 42"),
        );
        assert!(matches!(error, NgpuError::DeviceLost(_)));
        assert!(error.source().is_some());
        assert!(error.detail().contains("frame 42"));
    }

    #[test]
    fn from_backend_classifies_dx12_device_removed() {
        let error =
            NgpuError::from_backend(anyhow::anyhow!("GPU device removed (TDR) after fence wait"));
        assert!(matches!(error, NgpuError::DeviceLost(_)));
    }

    #[test]
    fn from_backend_keeps_other_errors() {
        assert!(matches!(
            NgpuError::from_backend(anyhow::anyhow!("other")),
            NgpuError::Backend(_)
        ));
    }
}

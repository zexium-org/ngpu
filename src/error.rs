/// Typed error variants for the ngpu public API.
///
/// Returned by [`crate::api`] submit and wait calls so callers can distinguish recoverable conditions (timeout)
/// from permanent ones (device loss) without string-matching.
#[derive(Debug, thiserror::Error)]
pub enum NgpuError {
    /// The GPU device has been lost and cannot process further commands.
    ///
    /// Any resources associated with this device are now invalid. The caller
    /// should drop the [`Runtime`](crate::Runtime) and re-create from a new
    /// [`Instance`](crate::Instance) if recovery is desired.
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

    /// An unexpected backend error that does not map to the typed variants above.
    #[error(transparent)]
    Backend(#[from] anyhow::Error),
}

impl NgpuError {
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

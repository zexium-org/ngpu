//! Per-device FIFO submission worker.

mod runtime;
#[cfg(test)]
mod tests;
mod types;
mod worker;

#[cfg(any(
    test,
    feature = "mock",
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use runtime::allocate_timeline_value;
#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub use runtime::submission_horizon;
#[cfg(any(
    test,
    feature = "mock",
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use types::PendingSubmit;
pub use types::SubmissionEpochWait;
#[cfg(feature = "vulkan")]
pub use worker::ImmediateSubmit;
#[cfg(any(
    test,
    feature = "mock",
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use worker::SubmissionWorker;

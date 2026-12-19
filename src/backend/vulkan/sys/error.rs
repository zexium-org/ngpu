//! Error types of the facade.
//!
//! `Error` stores the raw `VkResult` code as `i32`. Codes returned by drivers are never
//! materialised as a Rust enum, so an enumerant unknown to the registry cannot cause
//! undefined behaviour.

use core::fmt;

use vulkane::raw::bindings::VkResult;

/// Facade result alias. The error type defaults to [`Error`].
pub type Result<T, E = Error> = core::result::Result<T, E>;

/// Raw `VkResult` code. Every non-`SUCCESS` code is an `Error`, including the positive
/// status codes (`NOT_READY`, `TIMEOUT`, `SUBOPTIMAL_KHR`), as in `ash`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Error(i32);

impl Error {
    pub const NOT_READY: Self = Self(1);
    pub const SUBOPTIMAL_KHR: Self = Self(1_000_001_003);
    pub const ERROR_INITIALIZATION_FAILED: Self = Self(-3);
    #[allow(dead_code)]
    pub const ERROR_OUT_OF_HOST_MEMORY: Self = Self(-1);
    #[allow(dead_code)]
    pub const ERROR_OUT_OF_DEVICE_MEMORY: Self = Self(-2);
    pub const ERROR_DEVICE_LOST: Self = Self(-4);
    #[allow(dead_code)]
    pub const ERROR_OUT_OF_POOL_MEMORY: Self = Self(-1_000_069_000);
    #[allow(dead_code)]
    pub const ERROR_FRAGMENTATION: Self = Self(-1_000_161_000);
    pub const ERROR_EXTENSION_NOT_PRESENT: Self = Self(-7);
    pub const ERROR_FEATURE_NOT_PRESENT: Self = Self(-8);
    pub const ERROR_SURFACE_LOST_KHR: Self = Self(-1_000_000_000);
    pub const ERROR_OUT_OF_DATE_KHR: Self = Self(-1_000_001_004);
    /// Argument rejected by the facade before any driver call (count overflow, slice
    /// shorter than the count stored in a structure). Outside the `VkResult` range.
    pub const INVALID_ARGUMENT: Self = Self(i32::MIN);
}

#[cfg(test)]
impl Error {
    pub(super) const fn from_raw(code: i32) -> Self {
        Self(code)
    }

    pub(super) const fn raw(self) -> i32 {
        self.0
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::INVALID_ARGUMENT {
            return f.write_str("INVALID_ARGUMENT");
        }
        match VkResult::from_raw(self.0) {
            Some(known) => write!(f, "{known:?}"),
            None => write!(f, "VkResult({})", self.0),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for Error {}

/// `VkResult` as returned by the driver. `repr(transparent)` over `i32` has the ABI of the
/// `#[repr(i32)]` enum `VkResult` while accepting any value.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct RawResult(i32);

impl RawResult {
    pub(super) const SUCCESS: Self = Self(0);
    pub(super) const INCOMPLETE: Self = Self(5);
}

/// `SUCCESS` to `Ok(())`, every other code to `Err`.
#[inline]
pub(super) fn check(result: RawResult) -> Result<()> {
    if result == RawResult::SUCCESS {
        Ok(())
    } else {
        Err(Error(result.0))
    }
}

/// Failure while loading the library or building dispatch state.
#[derive(Debug)]
pub enum InitError {
    /// The Vulkan shared library or `vkGetInstanceProcAddr` could not be loaded.
    Library(String),
    /// A command required for the negotiated API version resolved to null.
    MissingCommand(&'static str),
    /// The driver rejected an instance or device creation call.
    Vulkan(Error),
}

impl fmt::Display for InitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Library(msg) => write!(f, "failed to load the Vulkan library: {msg}"),
            Self::MissingCommand(name) => write!(f, "required Vulkan command {name} is missing"),
            Self::Vulkan(error) => write!(f, "Vulkan error: {error}"),
        }
    }
}

impl std::error::Error for InitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vulkan(error) => Some(error),
            Self::Library(_) | Self::MissingCommand(_) => None,
        }
    }
}

impl From<Error> for InitError {
    fn from(error: Error) -> Self {
        Self::Vulkan(error)
    }
}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn oom_and_device_lost_codes_render_their_vk_names() {
        // `NgpuError::from_backend` classifies on these names in the chain.
        assert_eq!(
            Error::ERROR_OUT_OF_HOST_MEMORY.to_string(),
            "ERROR_OUT_OF_HOST_MEMORY"
        );
        assert_eq!(
            Error::ERROR_OUT_OF_DEVICE_MEMORY.to_string(),
            "ERROR_OUT_OF_DEVICE_MEMORY"
        );
        assert_eq!(
            Error::ERROR_OUT_OF_POOL_MEMORY.to_string(),
            "ERROR_OUT_OF_POOL_MEMORY"
        );
        assert_eq!(
            Error::ERROR_FRAGMENTATION.to_string(),
            "ERROR_FRAGMENTATION"
        );
        assert_eq!(Error::ERROR_DEVICE_LOST.to_string(), "ERROR_DEVICE_LOST");
    }
}

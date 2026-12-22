//! Raw `VkResult` codes are stored as `i32`, never materialised as a Rust enum,
//! so unknown enumerants cannot cause UB.

use core::fmt;

use vulkane::raw::bindings::VkResult;

pub type Result<T, E = Error> = core::result::Result<T, E>;

/// Every non-`SUCCESS` code is an error, including positive status codes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Error(i32);

impl Error {
    pub const NOT_READY: Self = Self(1);
    pub const SUBOPTIMAL_KHR: Self = Self(1_000_001_003);
    pub const ERROR_INITIALIZATION_FAILED: Self = Self(-3);
    #[cfg(test)]
    pub const ERROR_OUT_OF_HOST_MEMORY: Self = Self(-1);
    #[cfg(test)]
    pub const ERROR_OUT_OF_DEVICE_MEMORY: Self = Self(-2);
    pub const ERROR_DEVICE_LOST: Self = Self(-4);
    #[cfg(test)]
    pub const ERROR_OUT_OF_POOL_MEMORY: Self = Self(-1_000_069_000);
    #[cfg(test)]
    pub const ERROR_FRAGMENTATION: Self = Self(-1_000_161_000);
    pub const ERROR_EXTENSION_NOT_PRESENT: Self = Self(-7);
    pub const ERROR_FEATURE_NOT_PRESENT: Self = Self(-8);
    pub const ERROR_SURFACE_LOST_KHR: Self = Self(-1_000_000_000);
    pub const ERROR_OUT_OF_DATE_KHR: Self = Self(-1_000_001_004);
    /// Rejected before any driver call; outside the `VkResult` range.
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

/// `repr(transparent)` over `i32`: `VkResult` ABI, any value accepted.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct RawResult(i32);

impl RawResult {
    pub(super) const SUCCESS: Self = Self(0);
    pub(super) const INCOMPLETE: Self = Self(5);
}

#[inline]
pub(super) fn check(result: RawResult) -> Result<()> {
    if result == RawResult::SUCCESS {
        Ok(())
    } else {
        Err(Error(result.0))
    }
}

#[derive(Debug)]
pub enum InitError {
    Library(String),
    MissingCommand(&'static str),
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

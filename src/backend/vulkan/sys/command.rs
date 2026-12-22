use core::mem::{size_of, transmute_copy};

use super::error::{Error, InitError, RawResult, Result, check};

/// Facade and `vulkane` signatures come from the same `vk.xml` entry and differ
/// only in ABI-identical scalar aliases.
const fn cast_fn<P: Copy, Q: Copy>(pointer: P) -> Q {
    const { assert!(size_of::<P>() == size_of::<Q>()) };
    unsafe { transmute_copy::<P, Q>(&pointer) }
}

pub(super) fn required<P: Copy, Q: Copy>(
    pointer: Option<P>,
    name: &'static str,
) -> core::result::Result<Q, InitError> {
    pointer.map(cast_fn).ok_or(InitError::MissingCommand(name))
}

pub(super) fn optional<P: Copy, Q: Copy>(pointer: Option<P>) -> Option<Q> {
    pointer.map(cast_fn)
}

/// Required when `core`, otherwise optional.
pub(super) fn gated<P: Copy, Q: Copy>(
    pointer: Option<P>,
    name: &'static str,
    core: bool,
) -> core::result::Result<Option<Q>, InitError> {
    if core {
        required(pointer, name).map(Some)
    } else {
        Ok(optional(pointer))
    }
}

pub(super) fn api_at_least(api_version: u32, major: u32, minor: u32) -> bool {
    let version = vulkane::raw::version::Version::from_raw(api_version);
    (version.major, version.minor) >= (major, minor)
}

/// Rejects overflow.
pub(super) fn count(len: usize) -> Result<u32> {
    u32::try_from(len).map_err(|_| Error::INVALID_ARGUMENT)
}

/// Count never exceeds `slice.len()`.
pub(super) fn slice_parts<T>(slice: &[T]) -> (*const T, u32) {
    (
        slice.as_ptr(),
        u32::try_from(slice.len()).unwrap_or(u32::MAX),
    )
}

/// Two-call enumeration with retry on `INCOMPLETE`.
///
/// # Safety
/// `call` must follow the Vulkan enumeration contract and write only values of
/// `T` valid for every bit pattern the driver may produce.
pub(super) unsafe fn fill_vec<T>(
    mut call: impl FnMut(*mut u32, *mut T) -> RawResult,
) -> Result<Vec<T>> {
    loop {
        let mut total = 0u32;
        check(call(&raw mut total, core::ptr::null_mut()))?;
        let mut items = Vec::<T>::with_capacity(total as usize);
        let mut written = total;
        let result = call(&raw mut written, items.as_mut_ptr());
        if result == RawResult::INCOMPLETE {
            continue;
        }
        check(result)?;
        unsafe { items.set_len(written.min(total) as usize) };
        return Ok(items);
    }
}

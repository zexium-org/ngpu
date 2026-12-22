//! The pointer is valid while the slice is borrowed; storing it beyond the
//! borrow is the caller's obligation.

/// Saturated at `u32::MAX`; never exceeds `slice.len()`.
#[inline]
pub fn slice_len<T>(slice: &[T]) -> u32 {
    u32::try_from(slice.len()).unwrap_or(u32::MAX)
}

/// Dangling but aligned and non-null when empty.
#[inline]
pub const fn slice_ptr<T>(slice: &[T]) -> *const T {
    slice.as_ptr()
}

#[inline]
pub const fn slice_bytes<T>(slice: &[T]) -> usize {
    core::mem::size_of_val(slice)
}

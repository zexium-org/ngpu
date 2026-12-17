//! Count and pointer fields of raw structures set from a slice (`ash` builder setters).
//!
//! The pointer is valid while the slice is borrowed. Storing it in a structure that outlives
//! the borrow is the caller's obligation; the structure never dereferences it by itself.

/// Element count of `slice`, saturated at `u32::MAX`. The count never exceeds `slice.len()`.
#[inline]
pub fn slice_len<T>(slice: &[T]) -> u32 {
    u32::try_from(slice.len()).unwrap_or(u32::MAX)
}

/// Pointer to the first element of `slice`; dangling but aligned and non-null when empty.
#[inline]
pub const fn slice_ptr<T>(slice: &[T]) -> *const T {
    slice.as_ptr()
}

/// Size of `slice` in bytes.
#[inline]
pub const fn slice_bytes<T>(slice: &[T]) -> usize {
    core::mem::size_of_val(slice)
}

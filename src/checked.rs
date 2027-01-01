//! Bounds-checked access as errors; saturating narrowing for bounded values.

use std::slice::SliceIndex;

use anyhow::{Result, anyhow};

/// Element access by position.
pub trait CheckedAt<T> {
    /// Returns the element at `index`.
    ///
    /// # Errors
    /// Fails when `index` is out of bounds.
    fn at(&self, index: usize) -> Result<&T>;

    /// Returns the element at `index` for mutation.
    ///
    /// # Errors
    /// Fails when `index` is out of bounds.
    #[cfg(any(
        test,
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    fn at_mut(&mut self, index: usize) -> Result<&mut T>;
}

impl<T> CheckedAt<T> for [T] {
    fn at(&self, index: usize) -> Result<&T> {
        let len = self.len();
        self.get(index)
            .ok_or_else(|| anyhow!("index {index} out of bounds (len {len})"))
    }

    #[cfg(any(
        test,
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    fn at_mut(&mut self, index: usize) -> Result<&mut T> {
        let len = self.len();
        self.get_mut(index)
            .ok_or_else(|| anyhow!("index {index} out of bounds (len {len})"))
    }
}

/// Range access.
pub trait CheckedSpan<T: ?Sized> {
    /// Returns the sub-range `range`.
    ///
    /// # Errors
    /// Fails when `range` is out of bounds or not on a character boundary.
    fn span<I: SliceIndex<T>>(&self, range: I) -> Result<&I::Output>;

    /// Returns the sub-range `range` for mutation.
    ///
    /// # Errors
    /// Fails when `range` is out of bounds or not on a character boundary.
    fn span_mut<I: SliceIndex<T>>(&mut self, range: I) -> Result<&mut I::Output>;
}

impl<T> CheckedSpan<[T]> for [T] {
    fn span<I: SliceIndex<[T]>>(&self, range: I) -> Result<&I::Output> {
        self.get(range)
            .ok_or_else(|| anyhow!("range out of bounds"))
    }

    fn span_mut<I: SliceIndex<[T]>>(&mut self, range: I) -> Result<&mut I::Output> {
        self.get_mut(range)
            .ok_or_else(|| anyhow!("range out of bounds"))
    }
}

impl CheckedSpan<Self> for str {
    fn span<I: SliceIndex<Self>>(&self, range: I) -> Result<&I::Output> {
        self.get(range)
            .ok_or_else(|| anyhow!("range out of bounds or not on a character boundary"))
    }

    fn span_mut<I: SliceIndex<Self>>(&mut self, range: I) -> Result<&mut I::Output> {
        self.get_mut(range)
            .ok_or_else(|| anyhow!("range out of bounds or not on a character boundary"))
    }
}

/// `usize → u32`, saturating at `u32::MAX`. For counts and indices bounded far below `u32::MAX`.
pub fn sat_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Exact-to-nearest `u64 → f64` without `as` casts.
pub fn f64_from_u64(value: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = value.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

/// Nearest `u32 → f32` without `as` casts.
#[cfg(feature = "vulkan")]
pub fn f32_from_u32(value: u32) -> f32 {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    let low = u16::from_le_bytes([b0, b1]);
    let high = u16::from_le_bytes([b2, b3]);
    f32::from(high).mul_add(65_536.0, f32::from(low))
}

/// Native-endian `u32` at `offset`.
///
/// # Errors
/// Fails when fewer than 4 bytes remain at `offset`.
#[cfg(any(
    feature = "vulkan",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub fn read_u32_ne(bytes: &[u8], offset: usize) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| anyhow!("u32 offset overflow"))?;
    let word = <[u8; 4]>::try_from(bytes.span(offset..end)?)
        .map_err(|e| anyhow!("u32 slice length: {e}"))?;
    Ok(u32::from_ne_bytes(word))
}

/// `f64 → u32`, truncating toward zero; NaN and values `<= 0` map to 0, values `>= 2^32` to `u32::MAX`.
#[cfg_attr(
    not(all(feature = "metal", any(target_os = "macos", target_os = "ios"))),
    expect(dead_code)
)]
pub fn sat_u32_from_f64(value: f64) -> u32 {
    const LIMIT: f64 = 4_294_967_296.0;
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    if value >= LIMIT {
        return u32::MAX;
    }
    unsafe { value.to_int_unchecked() }
}

/// `f64 → u64`, truncating toward zero; NaN and values `<= 0` map to 0, values `>= 2^64` to `u64::MAX`.
#[cfg(any(
    feature = "vulkan",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub fn sat_u64_from_f64(value: f64) -> u64 {
    const LIMIT: f64 = 18_446_744_073_709_551_616.0;
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    if value >= LIMIT {
        return u64::MAX;
    }
    unsafe { value.to_int_unchecked() }
}

/// Normalized `f32` channel to `u8` (`c * 255` truncated); NaN and `c <= 0` map to 0, `c >= 1` to 255.
pub fn unorm8(channel: f32) -> u8 {
    let scaled = channel * 255.0;
    if scaled.is_nan() || scaled <= 0.0 {
        return 0;
    }
    if scaled >= 255.0 {
        return u8::MAX;
    }
    unsafe { scaled.to_int_unchecked() }
}

//! Bounds-checked element and range access reporting failures as errors.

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
    fn at_mut(&mut self, index: usize) -> Result<&mut T>;
}

impl<T> CheckedAt<T> for [T] {
    fn at(&self, index: usize) -> Result<&T> {
        let len = self.len();
        self.get(index)
            .ok_or_else(|| anyhow!("index {index} out of bounds (len {len})"))
    }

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
        self.get(range).ok_or_else(|| anyhow!("range out of bounds"))
    }

    fn span_mut<I: SliceIndex<[T]>>(&mut self, range: I) -> Result<&mut I::Output> {
        self.get_mut(range).ok_or_else(|| anyhow!("range out of bounds"))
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

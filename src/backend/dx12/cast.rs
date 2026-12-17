//! Lossy-conversion helpers for D3D12 interop.
//!
//! D3D12 structures use `u32` for counts and sizes. Values originate from `usize` or `u64`
//! host quantities; a value above `u32::MAX` is saturated so the runtime rejects it during
//! validation instead of operating on a silently truncated value.

/// Converts `value` to `u32`, saturating at `u32::MAX`.
pub(super) fn saturating_u32<T: TryInto<u32>>(value: T) -> u32 {
    value.try_into().unwrap_or(u32::MAX)
}

/// Converts a texture dimension to `f32` exactly.
///
/// D3D12 limits texture dimensions to 16384, which `u16` and `f32` both represent exactly;
/// larger inputs saturate at `u16::MAX`.
pub(super) fn exact_f32(dimension: u32) -> f32 {
    f32::from(u16::try_from(dimension).unwrap_or(u16::MAX))
}

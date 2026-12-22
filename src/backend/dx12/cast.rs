//! Saturating conversions for D3D12 `u32` fields: overflow saturates so validation rejects it
//! instead of silently truncating.

pub(super) fn saturating_u32<T: TryInto<u32>>(value: T) -> u32 {
    value.try_into().unwrap_or(u32::MAX)
}

/// Exact for D3D12 dimensions (max 16384); larger inputs saturate at `u16::MAX`.
pub(super) fn exact_f32(dimension: u32) -> f32 {
    f32::from(u16::try_from(dimension).unwrap_or(u16::MAX))
}

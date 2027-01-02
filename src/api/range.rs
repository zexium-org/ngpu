//! Range-proof views: bounds and alignment are validated once at
//! view construction, so copy/write/read recording takes the view
//! and runs no range check. Device identity is proven by the
//! brand `'d` shared with the encoder, never checked at runtime.
//! Lifetime order is brand first, then borrow:
//! `BufferSlice<'d, 'a, K, A>`.

use super::error::Result;
use super::resource::{Buffer, BufferKindMarker, Texture, TextureDataLayout, TextureKindMarker};
use crate::error::NgpuError;

/// Byte offset proven to be a multiple of `A` (a power of two).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AlignedOffset<const A: u64> {
    offset: u64,
}

impl<const A: u64> AlignedOffset<A> {
    /// Offset 0.
    pub const ZERO: Self = Self { offset: 0 };

    /// # Panics
    /// `A` is not a power of two (const-asserted).
    #[must_use]
    pub const fn try_new(offset: u64) -> Option<Self> {
        const { assert!(A.is_power_of_two(), "alignment must be a power of two") }
        if offset.is_multiple_of(A) {
            Some(Self { offset })
        } else {
            None
        }
    }

    #[must_use]
    /// The offset in bytes.
    pub const fn get(self) -> u64 {
        self.offset
    }
}

/// Mip level proven to exist on the texture it was checked against.
/// The proof is a value, not tied to one texture object; prefer
/// [`TextureRegion`] when recording against a specific texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct MipLevel(u32);

impl MipLevel {
    /// Level 0, present on every texture.
    pub const BASE: Self = Self(0);

    #[must_use]
    /// `level` as a proven mip level of `texture`; `None` when out of range.
    pub fn within<K: TextureKindMarker>(texture: &Texture<'_, K>, level: u32) -> Option<Self> {
        (level < texture.mip_levels()).then_some(Self(level))
    }

    #[must_use]
    /// The level index.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Borrowed buffer range proven in bounds.
///
/// `A` additionally proves offset and length are multiples of `A`
/// (see [`Self::try_aligned`]); `A = 1` is the plain range proof
/// and is written explicitly: there are no default type arguments.
#[derive(Clone, Copy)]
pub struct BufferSlice<'d, 'a, K: BufferKindMarker, const A: u64> {
    buffer: &'a Buffer<'d, K>,
    offset: u64,
    len: u64,
}

impl<'d, 'a, K: BufferKindMarker> BufferSlice<'d, 'a, K, 1> {
    /// Validate `offset..offset + len` against `buffer` once.
    ///
    /// # Errors
    /// The range is empty or exceeds the buffer.
    pub fn new(buffer: &'a Buffer<'d, K>, offset: u64, len: u64) -> Result<Self> {
        if len == 0 {
            return Err(crate::error::NgpuError::Validation(
                "buffer slice must be non-empty".to_owned(),
            ));
        }
        buffer.check_range(offset, len)?;
        Ok(Self {
            buffer,
            offset,
            len,
        })
    }

    /// The whole buffer.
    #[must_use]
    pub fn whole(buffer: &'a Buffer<'d, K>) -> Self {
        Self {
            buffer,
            offset: 0,
            len: buffer.size(),
        }
    }
}

impl<'d, 'a, K: BufferKindMarker, const A: u64> BufferSlice<'d, 'a, K, A> {
    #[must_use]
    /// The sliced buffer.
    pub const fn buffer(&self) -> &'a Buffer<'d, K> {
        self.buffer
    }

    #[must_use]
    /// Byte offset of the slice start.
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    #[must_use]
    /// Slice length in bytes.
    pub const fn len(&self) -> u64 {
        self.len
    }

    #[must_use]
    /// Whether the slice is empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Offset as an [`AlignedOffset`]; `A = 1` proves nothing.
    #[must_use]
    pub const fn aligned_offset(&self) -> AlignedOffset<A> {
        AlignedOffset {
            offset: self.offset,
        }
    }

    /// Sub-range of this slice, validated against the slice only.
    ///
    /// # Errors
    /// The sub-range exceeds this slice.
    pub fn subslice(&self, offset: u64, len: u64) -> Result<BufferSlice<'d, 'a, K, 1>> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len => Ok(BufferSlice {
                buffer: self.buffer,
                offset: self.offset + offset,
                len,
            }),
            _ => Err(NgpuError::Validation(format!(
                "subslice {offset}+{len} exceeds slice length {}",
                self.len
            ))),
        }
    }

    /// Strengthen the proof: offset and length multiples of `B`.
    ///
    /// # Panics
    /// `B` is not a power of two (const-asserted).
    #[must_use]
    pub fn try_aligned<const B: u64>(self) -> Option<BufferSlice<'d, 'a, K, B>> {
        const { assert!(B.is_power_of_two(), "alignment must be a power of two") }
        (self.offset.is_multiple_of(B) && self.len.is_multiple_of(B)).then_some(BufferSlice {
            buffer: self.buffer,
            offset: self.offset,
            len: self.len,
        })
    }
}

/// Borrowed texture rectangle proven inside one mip level, with its
/// tightly packed byte size cached at construction.
#[derive(Clone, Copy)]
pub struct TextureRegion<'d, 'a, K: TextureKindMarker> {
    texture: &'a Texture<'d, K>,
    layout: TextureDataLayout,
    bytes: u64,
}

impl<'d, 'a, K: TextureKindMarker> TextureRegion<'d, 'a, K> {
    /// Validate `layout` against `texture` once.
    ///
    /// # Errors
    /// The mip level or rectangle is out of range, or empty.
    pub fn new(texture: &'a Texture<'d, K>, layout: TextureDataLayout) -> Result<Self> {
        texture.check_region(&layout)?;
        Ok(Self {
            texture,
            layout,
            bytes: texture.region_bytes(&layout),
        })
    }

    /// The full base level.
    ///
    /// # Errors
    /// The texture extent is empty (not constructible through `Device`).
    pub fn whole(texture: &'a Texture<'d, K>) -> Result<Self> {
        Self::new(
            texture,
            TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: texture.width(),
                height: texture.height(),
            },
        )
    }

    #[must_use]
    /// The region texture.
    pub const fn texture(&self) -> &'a Texture<'d, K> {
        self.texture
    }

    #[must_use]
    /// The proven rectangle layout.
    pub const fn layout(&self) -> &TextureDataLayout {
        &self.layout
    }

    /// Tightly packed byte size of the rectangle.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    /// The region mip level.
    pub const fn mip_level(&self) -> MipLevel {
        MipLevel(self.layout.mip_level)
    }
}

#[cfg(test)]
mod tests {
    use super::AlignedOffset;

    #[test]
    fn aligned_offset_proves_multiple() {
        assert_eq!(
            AlignedOffset::<4>::try_new(8).map(AlignedOffset::get),
            Some(8)
        );
        assert_eq!(AlignedOffset::<4>::try_new(6), None);
        assert_eq!(AlignedOffset::<256>::ZERO.get(), 0);
    }
}

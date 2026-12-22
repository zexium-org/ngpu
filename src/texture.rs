//! Texture copy layout.

use crate::types::TextureFormat;

/// Linear layout for copying a mip subresource to a buffer: tight
/// `logical_bytes` vs staged `row_pitch`/`footprint_offset` (DX12 pads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureCopyFootprint {
    pub mip_level: u32,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub logical_bytes: u64,
    pub staging_bytes: u64,
    pub row_pitch: u32,
    /// Byte offset of the subresource footprint within the staging buffer (DX12 placed copy).
    pub footprint_offset: u64,
}

/// Full mip-chain length to 1x1; 0 for zero extent.
#[must_use]
pub fn full_mip_chain_len(width: u32, height: u32) -> u32 {
    width.max(height).bit_width()
}

impl TextureCopyFootprint {
    #[must_use]
    pub const fn tight_row_bytes(&self) -> u32 {
        self.width.saturating_mul(self.format.bytes_per_pixel())
    }
}

#[cfg(test)]
mod tests {
    use super::full_mip_chain_len;

    #[test]
    fn full_chain_ends_at_one_by_one() {
        assert_eq!(full_mip_chain_len(1, 1), 1);
        assert_eq!(full_mip_chain_len(2, 2), 2);
        assert_eq!(full_mip_chain_len(256, 64), 9);
        assert_eq!(full_mip_chain_len(5, 3), 3);
        assert_eq!(full_mip_chain_len(0, 0), 0);
    }
}

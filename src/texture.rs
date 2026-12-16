//! Texture copy layout.

use crate::types::TextureFormat;

/// Linear buffer layout for copying a 2D texture subresource into a buffer.
///
/// `width` / `height` are the extent of the `mip_level` subresource.
/// `logical_bytes` is the tight linear size clients observe (`width * height * bpp`).
/// `staging_bytes`, `row_pitch`, and `footprint_offset` describe how rows are laid out in
/// the destination buffer (DX12 may pad rows to alignment; Vulkan/Metal use tight rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureCopyFootprint {
    /// Source subresource mip level.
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

/// 幅 `width`・高さ `height` の画像が持つ全ミップ段数（1×1 まで）。0 を渡すと 0。
#[must_use]
pub(crate) const fn full_mip_chain_len(width: u32, height: u32) -> u32 {
    let longest = if width > height { width } else { height };
    u32::BITS - longest.leading_zeros()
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

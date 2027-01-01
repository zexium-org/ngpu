use super::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, TextureHandle};

pub(in crate::backend::dx12) enum TextureUploadSource {
    /// Returned to the pool after execution.
    Pooled(super::super::staging::TextureStagingEntry),
    /// Already footprint-aligned; used directly in `CopyTextureRegion`.
    Direct(windows::Win32::Graphics::Direct3D12::ID3D12Resource),
}

impl TextureUploadSource {
    pub(in crate::backend::dx12) const fn resource(
        &self,
    ) -> &windows::Win32::Graphics::Direct3D12::ID3D12Resource {
        match self {
            Self::Pooled(entry) => &entry.resource,
            Self::Direct(res) => res,
        }
    }
}

pub(in crate::backend::dx12) struct StagedTextureUpload {
    pub source: TextureUploadSource,
    pub footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub texture_handle: TextureHandle,
    pub dst_x: u32,
    pub dst_y: u32,
    pub mip_level: u32,
    // No `layout_before`: staging runs before recording, and earlier
    // commands in the same submit may transition the texture. The record
    // path reads the texture's current `last_layout` instead.
}

#[derive(Clone, Copy)]
pub(in crate::backend::dx12) struct TextureUploadRegion<'a> {
    pub texture_handle: TextureHandle,
    pub mip_level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

#[derive(Clone, Copy)]
pub(in crate::backend::dx12) struct BufferToTextureCopy {
    pub src: super::super::super::BufferHandle,
    pub src_offset: u64,
    /// `0` when tightly packed.
    pub src_row_pitch: u32,
    pub dst: TextureHandle,
    pub region: crate::backend::TextureRegion,
}

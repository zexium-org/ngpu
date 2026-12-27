//! DX12 texture creation, upload, readback, and destruction, split into submodules.

pub(in crate::backend::dx12) use super::barriers;
pub(in crate::backend::dx12) use super::texture_heap::HeapKind;
pub(in crate::backend::dx12) use super::types::{Dx12State, PendingDeletion, TextureState};
pub(in crate::backend::dx12) use super::utils::{
    execute_command_lists_and_signal_device, format_to_dxgi, wait_for_fence,
};
pub(in crate::backend::dx12) use super::{BufferHandle, DeviceHandle, TextureHandle};
pub(in crate::backend::dx12) use crate::backend::slot_heaps::Slot;
pub(in crate::backend::dx12) use crate::sync::{MutexExt, RwLockExt};
pub(in crate::backend::dx12) use crate::types::{TextureFlags, TextureFormat, TextureKind};
pub(in crate::backend::dx12) use anyhow::{Context, Result};
pub(in crate::backend::dx12) use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_NONE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D,
        D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEX2D_SRV, D3D12_TEX2D_UAV, D3D12_TEXTURE_BARRIER,
        D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
        D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UAV_DIMENSION_TEXTURE2D,
        D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12CommandList,
        ID3D12Fence, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
    },
    Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_SAMPLE_DESC},
};
pub(in crate::backend::dx12) use windows::core::Interface;

mod create;
mod external;
mod helpers;
mod lifecycle;
mod readback;
mod upload_record;
mod upload_stage;
mod upload_types;

pub(super) use create::create;
pub(super) use external::import_external;
#[expect(unused_imports)]
pub(super) use helpers::init_storage_texture_uav_layout;
use helpers::{
    access_for_layout, cbv_srv_uav_cpu_handle, create_texture_views, initialize_placed_texture,
    level_extent, post_copy_texture_state,
};
pub(super) use lifecycle::{bindless_index, bindless_sampled_index, destroy};
pub(super) use readback::{query_texture_copy_footprint, record_copy_texture_to_readback};
#[expect(unused_imports)]
pub(super) use upload_record::execute_staged_uploads_sync;
pub(super) use upload_record::{record_staged_texture_upload, write_region};
pub(super) use upload_stage::{
    stage_copy_buffer_to_texture_upload, stage_texture_upload_full, stage_texture_upload_region,
};
pub(super) use upload_types::{
    BufferToTextureCopy, StagedTextureUpload, TextureUploadRegion, TextureUploadSource,
};

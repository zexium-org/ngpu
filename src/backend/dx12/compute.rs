//! DX12 compute recording and submission, split into submodules.

pub(in crate::backend::dx12) use super::super::shared;
pub(in crate::backend::dx12) use super::barriers;
pub(in crate::backend::dx12) use super::cast::saturating_u32;
pub(in crate::backend::dx12) use super::pso_cache;
pub(in crate::backend::dx12) use super::shader;
pub(in crate::backend::dx12) use super::submit_session::{
    Dx12SubmitScope, record_state_from_backend,
};
pub(in crate::backend::dx12) use super::types::{
    self, ComputeAllocatorSlot, ComputePipelineState, DeferredSlot, Dx12State,
};
pub(in crate::backend::dx12) use super::{
    ComputePipelineHandle, ContextHandle, DeviceHandle, RayTracingPipelineHandle, ShaderHandle,
};
pub(in crate::backend::dx12) use crate::backend::submission_worker::allocate_timeline_value;
pub(in crate::backend::dx12) use crate::backend::{
    GpuCommand, GraphCommand, RenderCommand, SubmitSync,
};
pub(in crate::backend::dx12) use crate::timeline::TimelineValue;
pub(in crate::backend::dx12) use crate::tracy_zone;
pub(in crate::backend::dx12) use anyhow::Result;
pub(in crate::backend::dx12) use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_INDEX_BUFFER,
    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_PRESENT,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
    D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
    D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_BARRIER_SYNC_RAYTRACING, D3D12_BARRIER_SYNC_RENDER_TARGET,
    D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BOX, D3D12_BUFFER_BARRIER,
    D3D12_CACHED_PIPELINE_STATE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_GLOBAL_BARRIER, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_MESSAGE,
    D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_INFO,
    D3D12_MESSAGE_SEVERITY_MESSAGE, D3D12_MESSAGE_SEVERITY_WARNING, D3D12_PIPELINE_STATE_FLAG_NONE,
    D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP,
    D3D12_RANGE, D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_BARRIER,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device10, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList4, ID3D12GraphicsCommandList7,
    ID3D12InfoQueue, ID3D12PipelineState, ID3D12QueryHeap, ID3D12Resource,
};
pub(in crate::backend::dx12) use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

pub(in crate::backend::dx12) use crate::backend::{BarrierResource, ResourceBarrier};
pub(in crate::backend::dx12) use crate::barrier::{Access, Stage, Usage};
pub(in crate::backend::dx12) use crate::types::ResourceCategory;

mod barrier_layout;
mod barrier_sync;
mod graph;
mod pipeline_create;
mod profile;
mod record;
mod record_barrier;
mod record_copy;
mod record_copy_texture;
mod record_pipeline;
mod scope_allocator;
mod submit;
mod submit_finish;
#[cfg(test)]
mod tests;

pub(in crate::backend::dx12) use barrier_layout::*;
pub(in crate::backend::dx12) use barrier_sync::*;
pub(in crate::backend::dx12) use graph::*;
pub(in crate::backend::dx12) use pipeline_create::*;
pub(in crate::backend::dx12) use profile::*;
pub(in crate::backend::dx12) use record::*;
pub(in crate::backend::dx12) use record_barrier::*;
pub(in crate::backend::dx12) use record_copy::*;
pub(in crate::backend::dx12) use record_copy_texture::*;
pub(in crate::backend::dx12) use record_pipeline::*;
pub(in crate::backend::dx12) use scope_allocator::*;
pub(in crate::backend::dx12) use submit::*;
pub(in crate::backend::dx12) use submit_finish::*;

//! Swapchain surfaces. Flip-model backbuffers cannot be UAVs, so compute writes a
//! per-buffer scratch texture and `present` copies scratch to backbuffer on the
//! same queue; `acquire` waits on DXGI's frame-latency object and the per-slot fence.

pub(in crate::backend::dx12) use super::ContextHandle;
pub(in crate::backend::dx12) use super::barriers;
pub(in crate::backend::dx12) use super::cast::saturating_u32;
pub(in crate::backend::dx12) use super::texture;
pub(in crate::backend::dx12) use super::types::{
    FrameSync, LogicalDevice, MAX_FRAMES_IN_FLIGHT, SendSyncHandle, SurfaceState,
};
pub(in crate::backend::dx12) use super::utils::{
    depth_format_to_dxgi, dxgi_to_format, execute_command_lists_and_signal_device,
    execute_with_waits_and_signal_device,
};
pub(in crate::backend::dx12) use super::{
    DeviceHandle, Dx12State, SurfaceHandle, SwapchainImageHandle, TextureHandle,
};
pub(in crate::backend::dx12) use crate::backend::FrameToken;
pub(in crate::backend::dx12) use crate::sync::{MutexExt, RwLockExt};
pub(in crate::backend::dx12) use crate::types::{TextureFlags, TextureFormat, TextureKind};
pub(in crate::backend::dx12) use anyhow::{Context, Result};
pub(in crate::backend::dx12) use raw_window_handle::RawWindowHandle;
pub(in crate::backend::dx12) use windows::{
    Win32::{
        Foundation::{CloseHandle, HWND, RECT},
        Graphics::{
            Direct3D12::{
                D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_PRESENT, D3D12_BARRIER_LAYOUT_UNDEFINED,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_NONE, D3D12_CLEAR_VALUE, D3D12_CLEAR_VALUE_0,
                D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                D3D12_DEPTH_STENCIL_VALUE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
                D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12CommandAllocator,
                ID3D12CommandList, ID3D12Fence, ID3D12GraphicsCommandList,
                ID3D12GraphicsCommandList7, ID3D12Resource,
            },
            Dxgi::{
                Common::{
                    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
                },
                DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING, DXGI_SCALING_STRETCH,
                DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
                DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
                DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGISwapChain1, IDXGISwapChain2, IDXGISwapChain3,
            },
        },
        System::Threading::{CreateEventA, INFINITE, WaitForSingleObject},
        UI::WindowsAndMessaging::GetClientRect,
    },
    core::Interface,
};

mod acquire;
mod create;
mod helpers;
mod present;
mod resize;

pub(super) use acquire::{acquire, frame_texture, submit_frame};
pub(super) use create::{create, destroy};
pub(super) use present::{finish_present, prepare_present_work};
pub(super) use resize::{capabilities, format, resize, set_present_mode, size};

use super::cast::saturating_u32;
use super::pso_cache;
use super::types::{self, AdapterCaps, AdapterGpuFeatures, DxgiAdapterInfo, LogicalDevice};
use super::{DeviceHandle, Dx12State, utils};
use crate::backend::{AdapterInfo, BackendType};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};
use std::collections::HashMap;
use windows::Win32::Graphics::{
    Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob},
    Direct3D12::{
        D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
        D3D12_COMMAND_QUEUE_FLAG_NONE, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
        D3D12_COMMAND_SIGNATURE_DESC, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_FEATURE_D3D12_OPTIONS,
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_D3D12_OPTIONS7,
        D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS,
        D3D12_FEATURE_DATA_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS5,
        D3D12_FEATURE_DATA_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS12,
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
        D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_INDIRECT_ARGUMENT_DESC, D3D12_INDIRECT_ARGUMENT_DESC_0,
        D3D12_INDIRECT_ARGUMENT_DESC_0_1, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_MESH_SHADER_TIER_1, D3D12_RAYTRACING_TIER_1_0,
        D3D12_RAYTRACING_TIER_1_1, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_ROOT_CONSTANTS,
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_0,
        D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
        D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0, D3D12CreateDevice,
        D3D12SerializeVersionedRootSignature, ID3D12CommandAllocator, ID3D12CommandQueue,
        ID3D12CommandSignature, ID3D12DescriptorHeap, ID3D12Device, ID3D12Device10, ID3D12Fence,
        ID3D12Resource, ID3D12RootSignature,
    },
    Dxgi::{DXGI_ADAPTER_FLAG, IDXGIAdapter1, IDXGIDevice},
};
use windows::core::Interface;

fn device_with_enhanced_barriers(device: &ID3D12Device) -> Result<ID3D12Device10> {
    let mut options12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut options12).cast(),
                saturating_u32(std::mem::size_of_val(&options12)),
            )
            .context("CheckFeatureSupport(D3D12_OPTIONS12) failed")?;
    }
    if !options12.EnhancedBarriersSupported.as_bool() {
        anyhow::bail!(
            "Ngpu DX12 requires D3D12 enhanced barriers (Windows 11 + WDDM 3.0+ driver, or WARP with NGPU_DX12_FORCE_WARP=1 on Win11)"
        );
    }
    device
        .cast::<ID3D12Device10>()
        .context("ID3D12Device10 required for enhanced barriers")
}

pub(super) fn enumerate(adapters: &[DxgiAdapterInfo]) -> Vec<AdapterInfo> {
    adapters
        .iter()
        .map(|adapter| {
            let name = String::from_utf16_lossy(&adapter.desc.Description)
                .trim_end_matches('\0')
                .to_string();
            let flags = DXGI_ADAPTER_FLAG(adapter.desc.Flags.cast_signed());
            let device_type = utils::device_type_from_flags(flags);
            let vendor = utils::vendor_name(adapter.desc.VendorId);

            AdapterInfo {
                id: adapter.adapter_id,
                name,
                vendor: vendor.to_string(),
                backend: BackendType::Dx12,
                device_type,
            }
        })
        .collect()
}

pub(super) fn query_adapter_gpu_features(adapter: &IDXGIAdapter1) -> AdapterGpuFeatures {
    let mut device: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &raw mut device) }.is_err() {
        return AdapterGpuFeatures::default();
    }
    let Some(device) = device else {
        return AdapterGpuFeatures::default();
    };

    let mut features = AdapterGpuFeatures::default();
    let mut d3d12_options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe {
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut d3d12_options).cast(),
                saturating_u32(std::mem::size_of_val(&d3d12_options)),
            )
            .is_ok()
        {
            features.caps.set(
                AdapterCaps::RESERVED_BUFFERS,
                d3d12_options.TiledResourcesTier.0 >= 1,
            );
        }
    }

    let mut options5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    unsafe {
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut options5).cast(),
                saturating_u32(std::mem::size_of_val(&options5)),
            )
            .is_ok()
        {
            features.raytracing_tier = options5.RaytracingTier.0;
            features.caps.set(
                AdapterCaps::RAY_TRACING_PIPELINES,
                options5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_0.0,
            );
            features.caps.set(
                AdapterCaps::RAY_QUERY,
                options5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0,
            );
        }
    }

    let mut options7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    unsafe {
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options7).cast(),
                saturating_u32(std::mem::size_of_val(&options7)),
            )
            .is_ok()
        {
            features.caps.set(
                AdapterCaps::MESH_SHADERS,
                options7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0,
            );
        }
    }

    let mut options1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    unsafe {
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut options1).cast(),
                saturating_u32(std::mem::size_of_val(&options1)),
            )
            .is_ok()
            && options1.WaveOps.as_bool()
            && options1.WaveLaneCountMin == options1.WaveLaneCountMax
            && options1.WaveLaneCountMin > 0
        {
            features.subgroup_width = Some(options1.WaveLaneCountMin);
        }
    }

    features.sample_support = query_sample_support(&device);
    features
}

fn query_sample_support(device: &ID3D12Device) -> crate::types::SampleSupport {
    use crate::types::{SampleCount, SampleCounts};
    crate::types::SampleSupport::probe(|format| {
        [SampleCount::X2, SampleCount::X4, SampleCount::X8]
            .into_iter()
            .filter(|samples| {
                let mut levels = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
                    Format: super::utils::format_to_dxgi(format),
                    SampleCount: samples.get(),
                    ..Default::default()
                };
                let queried = unsafe {
                    device.CheckFeatureSupport(
                        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                        std::ptr::from_mut(&mut levels).cast(),
                        saturating_u32(size_of_val(&levels)),
                    )
                };
                queried.is_ok() && levels.NumQualityLevels > 0
            })
            .fold(SampleCounts::empty(), |set, samples| set | samples.flag())
    })
}

pub(super) fn adapter_capabilities(
    adapters: &[DxgiAdapterInfo],
    adapter_id: u32,
) -> crate::runtime::RuntimeCapabilities {
    let mut caps = crate::runtime::RuntimeCapabilities::default();
    caps.features
        .remove(crate::runtime::RuntimeFeatures::ZERO_COPY_STORAGE_READBACK);
    caps.features
        .insert(crate::runtime::RuntimeFeatures::HOST_SIDECAR_ON_SUBMIT_WORKER);
    let Some(adapter) = adapters.iter().find(|a| a.adapter_id == adapter_id) else {
        return caps;
    };
    if adapter.gpu.caps.contains(AdapterCaps::RESERVED_BUFFERS)
        && !super::env_disable_reserved_buffers()
    {
        caps.buffer_resize_cost = crate::types::BufferResizeCost::PageBind;
        caps.buffer_page_size = 64 * 1024;
        caps.features
            .insert(crate::runtime::RuntimeFeatures::BUFFER_DECOMMIT);
    }
    caps.sample_support = adapter.gpu.sample_support;
    caps.features.set(
        crate::runtime::RuntimeFeatures::RAY_QUERY,
        adapter.gpu.caps.contains(AdapterCaps::RAY_QUERY),
    );
    caps.features.set(
        crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES,
        adapter
            .gpu
            .caps
            .contains(AdapterCaps::RAY_TRACING_PIPELINES),
    );
    caps.features.set(
        crate::runtime::RuntimeFeatures::MESH_SHADERS,
        adapter.gpu.caps.contains(AdapterCaps::MESH_SHADERS),
    );
    caps.features.set(
        crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS,
        adapter.gpu.caps.contains(AdapterCaps::MESH_SHADERS),
    );
    caps.features
        .insert(crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE);
    caps.subgroup_width = adapter.gpu.subgroup_width;
    caps
}

#[expect(clippy::too_many_lines)]
pub(super) fn create(state: &mut Dx12State, adapter_id: u32) -> Result<DeviceHandle> {
    let adapter = state
        .adapters
        .iter()
        .find(|a| a.adapter_id == adapter_id)
        .context("Invalid adapter ID")?;

    let adapter_name = String::from_utf16_lossy(&adapter.desc.Description)
        .trim_end_matches('\0')
        .to_string();
    let diag_attempt = super::device_diag_attempt(
        adapter_id,
        &adapter_name,
        adapter.desc.VendorId,
        adapter.desc.DeviceId,
        adapter_id == super::WARP_ADAPTER_ID,
    );
    let mut device: Option<ID3D12Device> = None;
    if let Err(e) =
        unsafe { D3D12CreateDevice(&adapter.adapter, D3D_FEATURE_LEVEL_12_0, &raw mut device) }
    {
        super::device_diag_failed(diag_attempt, adapter_id, &format!("{e:?}"));
        return Err(e).context("Failed to create D3D12 device");
    }

    let device = device.context("D3D12CreateDevice returned null")?;
    let device = device_with_enhanced_barriers(&device)?;

    super::install_debug_layer_exception_handler();

    let supports_reserved_buffers = adapter.gpu.caps.contains(AdapterCaps::RESERVED_BUFFERS);
    let raytracing_tier = adapter.gpu.raytracing_tier;
    #[cfg(debug_assertions)]
    {
        let mut d3d12_options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        let live_reserved_buffers = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut d3d12_options).cast(),
                saturating_u32(std::mem::size_of_val(&d3d12_options)),
            )
        }
        .is_ok()
            && d3d12_options.TiledResourcesTier.0 >= 1;
        debug_assert_eq!(
            supports_reserved_buffers, live_reserved_buffers,
            "DxgiAdapterInfo reserved-buffer flag out of sync with live query"
        );
    }

    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
        Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
        NodeMask: 0,
    };

    let command_queue: ID3D12CommandQueue =
        unsafe { device.CreateCommandQueue(&raw const queue_desc) }
            .context("Failed to create command queue")?;

    let command_allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .context("Failed to create command allocator")?;

    let rtv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        NumDescriptors: super::types::RTV_DSV_HEAP_CAPACITY,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };

    let rtv_heap: ID3D12DescriptorHeap =
        unsafe { device.CreateDescriptorHeap(&raw const rtv_heap_desc) }
            .context("Failed to create RTV heap")?;

    let rtv_descriptor_size =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) };

    let dsv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        NumDescriptors: super::types::RTV_DSV_HEAP_CAPACITY,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };

    let dsv_heap: ID3D12DescriptorHeap =
        unsafe { device.CreateDescriptorHeap(&raw const dsv_heap_desc) }
            .context("Failed to create DSV heap")?;

    let dsv_descriptor_size =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) };

    let cbv_srv_uav_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 16384,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };

    let cbv_srv_uav_heap: ID3D12DescriptorHeap =
        unsafe { device.CreateDescriptorHeap(&raw const cbv_srv_uav_heap_desc) }
            .context("Failed to create CBV/SRV/UAV heap")?;

    let cbv_srv_uav_descriptor_size =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };

    let sampler_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        NumDescriptors: 2048,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };

    let sampler_heap: ID3D12DescriptorHeap =
        unsafe { device.CreateDescriptorHeap(&raw const sampler_heap_desc) }
            .context("Failed to create sampler heap")?;

    let sampler_descriptor_size =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) };

    tracing::info!("DX12 bindless (SM 6.6 via Slang DXIL)");

    let bindless_root_signature = {
        let root_constants = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: saturating_u32(types::TOTAL_PUSH_BYTES / 4),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };

        let root_params = [root_constants];

        let desc1 = D3D12_ROOT_SIGNATURE_DESC1 {
            NumParameters: 1,
            pParameters: root_params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
        };

        let versioned_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: desc1 },
        };

        let mut signature_blob: Option<ID3DBlob> = None;
        let mut error_blob: Option<ID3DBlob> = None;

        unsafe {
            D3D12SerializeVersionedRootSignature(
                &raw const versioned_desc,
                &raw mut signature_blob,
                Some(&raw mut error_blob),
            )
        }
        .context("Failed to serialize shared bindless root signature")?;

        let blob = signature_blob.context("Root signature serialization produced no output")?;
        let root_sig: ID3D12RootSignature = unsafe {
            device.CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer() as *const u8,
                    blob.GetBufferSize(),
                ),
            )
        }
        .context("Failed to create shared bindless root signature")?;

        tracing::debug!("Created shared bindless root signature");
        Some(root_sig)
    };

    let compute_dispatch_indirect_signature = {
        let arg_desc = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            Anonymous: unsafe { std::mem::zeroed() },
        };
        let arg_descs = [arg_desc];
        let cmd_sig_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 12,
            NumArgumentDescs: 1,
            pArgumentDescs: arg_descs.as_ptr(),
            NodeMask: 0,
        };
        let mut sig: Option<ID3D12CommandSignature> = None;
        unsafe { device.CreateCommandSignature(&raw const cmd_sig_desc, None, &raw mut sig) }
            .context("Failed to create compute indirect command signature")?;
        tracing::debug!("Created compute indirect dispatch command signature");
        sig
    };

    if bindless_root_signature.is_none() {
        tracing::warn!("No bindless root signature; DispatchBatch batch path unavailable");
    }
    let compute_batch_dispatch_signature = bindless_root_signature.as_ref().and_then(|root_sig| {
        use crate::backend::shared::TOTAL_PUSH_BYTES;
        let arg_descs = [
            D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                    Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                        RootParameterIndex: 0,
                        DestOffsetIn32BitValues: 0,
                        Num32BitValuesToSet: saturating_u32(TOTAL_PUSH_BYTES / 4),
                    },
                },
            },
            D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                Anonymous: unsafe { std::mem::zeroed() },
            },
        ];
        let stride = saturating_u32(TOTAL_PUSH_BYTES + 3 * 4);
        let cmd_sig_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: stride,
            NumArgumentDescs: saturating_u32(arg_descs.len()),
            pArgumentDescs: arg_descs.as_ptr(),
            NodeMask: 0,
        };
        let mut sig: Option<ID3D12CommandSignature> = None;
        let result = unsafe {
            device.CreateCommandSignature(&raw const cmd_sig_desc, root_sig, &raw mut sig)
        };
        if let Err(e) = result {
            tracing::warn!(
                "Failed to create batch dispatch command signature: {e}; DispatchBatch will use per-dispatch fallback"
            );
            None
        } else {
            tracing::debug!("Created batch dispatch command signature (stride={stride}B)");
            sig
        }
    });

    let zero_buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: super::buffer::ZERO_BUFFER_SIZE,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let zero_heap_props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let mut zero_buffer_opt: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &raw const zero_heap_props,
            D3D12_HEAP_FLAG_NONE,
            &raw const zero_buffer_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut zero_buffer_opt,
        )
    }
    .context("Failed to create zero buffer")?;
    let zero_buffer =
        zero_buffer_opt.context("CreateCommittedResource returned null for zero buffer")?;

    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
        .context("Failed to create fence")?;

    let handle = state.devices.next_handle;
    state.devices.next_handle += 1;

    let pso_identity = pso_cache::PsoCacheIdentity {
        driver_version: unsafe { adapter.adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map_or(0, |version| u64::from_ne_bytes(version.to_ne_bytes())),
        vendor_id: adapter.desc.VendorId,
        device_id: adapter.desc.DeviceId,
    };
    let (graphics_pso_blobs, compute_pso_blobs) = dirs::cache_dir().map_or_else(
        || (HashMap::new(), HashMap::new()),
        |cache_root| {
            pso_cache::load_maps(
                &cache_root
                    .join("ngpu")
                    .join(format!("dx12_pso_{adapter_id}.bin")),
                pso_identity,
            )
        },
    );

    let device_last_submitted_seq = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));

    let resource_registry = std::sync::Arc::new(super::types::ResourceRegistry::new());
    state.devices.logical.insert(
        handle,
        std::sync::Arc::new(LogicalDevice {
            device,
            adapter_id,
            command_queue,
            command_allocator,
            rtv_heap,
            rtv_descriptor_size,
            dsv_heap,
            dsv_descriptor_size,
            rtv_dsv: std::sync::Mutex::default(),
            cbv_srv_uav_heap,
            cbv_srv_uav_descriptor_size,
            sampler_heap,
            sampler_descriptor_size,
            fence,
            timeline_next: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1)),
            retired_floor: std::sync::atomic::AtomicU64::new(0),
            supports_reserved_buffers,
            tile_heap_pool: std::sync::Mutex::new(if supports_reserved_buffers {
                Some(super::tiles::TileHeapPool::new())
            } else {
                None
            }),
            texture_heaps: super::texture_heap::TextureHeaps::default(),
            bindless_root_signature,
            compute_dispatch_indirect_signature,
            compute_batch_dispatch_signature,
            zero_buffer,
            deletion_queue: std::sync::Mutex::new(super::types::DeviceDeletionQueue::new()),
            pending_buffer_gpu_releases: std::sync::Mutex::new(Vec::new()),
            device_removed: std::sync::Arc::clone(&state.device_removed),
            descriptors: std::sync::Arc::new(std::sync::Mutex::new(
                super::types::DescriptorRegistry::new(std::sync::Arc::clone(&resource_registry)),
            )),
            resource_registry,
            pso_cache: std::sync::Arc::new(std::sync::RwLock::new(super::types::PsoCache::new(
                graphics_pso_blobs,
                compute_pso_blobs,
                pso_identity.driver_version,
                pso_identity.vendor_id,
                pso_identity.device_id,
            ))),
            queue_lock: std::sync::Arc::new(std::sync::Mutex::new(())),
            device_last_submitted_seq: std::sync::Arc::clone(&device_last_submitted_seq),
            device_direct_pool: std::sync::Mutex::new(Vec::new()),
            legacy_frame_table: std::sync::Mutex::new(None),
            submission_worker: std::sync::Arc::new(
                crate::backend::submission_worker::SubmissionWorker::new(
                    crate::backend::submission_worker::SUBMISSION_QUEUE_CAPACITY,
                )?,
            ),
        }),
    );

    let owner_id = state.contexts.next_id;
    state.contexts.next_id = state.contexts.next_id.saturating_add(1);
    let ld = state
        .devices
        .logical
        .get(&handle)
        .context("Invalid device handle")?;
    state.contexts.fences.write_unpoisoned().insert(
        owner_id,
        (handle, ld.fence.clone(), device_last_submitted_seq),
    );
    state.devices.owners.insert(handle, owner_id);

    {
        let ld = state
            .devices
            .logical
            .get(&handle)
            .context("Invalid device handle")?;
        super::frame_table::reserve_device_bindless_slots(ld);
    }

    if super::rt_trace_enabled() {
        let name = String::from_utf16_lossy(&adapter.desc.Description)
            .trim_end_matches('\0')
            .to_string();
        eprintln!(
            "[ngpu dx12 rt] device adapter={name:?} warp={} raytracing_tier={raytracing_tier}",
            adapter_id == super::WARP_ADAPTER_ID,
        );
        super::compute::dump_info_queue(&ld.device, "device create");
    }
    super::device_diag_created(diag_attempt, adapter_id);
    tracing::info!(
        "Created DX12 device {} for adapter {} (raytracing tier {})",
        handle,
        adapter_id,
        raytracing_tier
    );
    if super::api_log::enabled() {
        super::api_log::log_device_create(adapter_id, handle);
    }
    Ok(handle)
}

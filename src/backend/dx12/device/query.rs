use super::super::cast::saturating_u32;
use super::super::types::{AdapterCaps, AdapterGpuFeatures, DxgiAdapterInfo};
use super::super::utils;
use crate::backend::{AdapterInfo, BackendType};
use windows::Win32::Graphics::{
    Direct3D::D3D_FEATURE_LEVEL_12_0,
    Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_D3D12_OPTIONS5,
        D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS,
        D3D12_FEATURE_DATA_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS5,
        D3D12_FEATURE_DATA_D3D12_OPTIONS7, D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS,
        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, D3D12_MESH_SHADER_TIER_1,
        D3D12_RAYTRACING_TIER_1_0, D3D12_RAYTRACING_TIER_1_1, D3D12CreateDevice, ID3D12Device,
    },
    Dxgi::{DXGI_ADAPTER_FLAG, IDXGIAdapter1},
};

pub(in crate::backend::dx12) fn enumerate(adapters: &[DxgiAdapterInfo]) -> Vec<AdapterInfo> {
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

pub(in crate::backend::dx12) fn query_adapter_gpu_features(
    adapter: &IDXGIAdapter1,
) -> AdapterGpuFeatures {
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
            features.subgroup_width = std::num::NonZeroU32::new(options1.WaveLaneCountMin);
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
                    Format: super::super::utils::format_to_dxgi(format),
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

pub(in crate::backend::dx12) fn adapter_capabilities(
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
        && !super::super::env_disable_reserved_buffers()
    {
        caps.buffer_resize_cost = crate::types::BufferResizeCost::PageBind;
        // Specification constant, not a placeholder: the D3D12
        // tiled-resources tile size is 64 KiB on every device
        // (`D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES` in `d3d12.h`);
        // there is no per-device query for it.
        caps.buffer_page_size = std::num::NonZeroU64::new(64 * 1024);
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

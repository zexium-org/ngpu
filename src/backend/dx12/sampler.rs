use super::types::{Dx12State, SamplerState};
use super::utils;
use super::{DeviceHandle, SamplerHandle};
use crate::sync::{MutexExt, RwLockExt};
use crate::types::SamplerDesc;
use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{D3D12_COMPARISON_FUNC_ALWAYS, D3D12_SAMPLER_DESC};

pub(super) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    desc: &SamplerDesc,
) -> Result<SamplerHandle> {
    validate_sampler_desc(desc)?;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let handle = state.resources.samplers.write_unpoisoned().alloc_handle();
    let sampler_offset = logical_device.resource_registry.register_sampler(handle)?;

    let sampler_desc = D3D12_SAMPLER_DESC {
        Filter: utils::filter_to_d3d12(
            desc.min_filter,
            desc.mag_filter,
            desc.mipmap_filter,
            desc.compare.is_some(),
            anisotropy_level(desc.max_anisotropy) > 1,
        ),
        AddressU: utils::address_mode_to_d3d12(desc.address_mode_u),
        AddressV: utils::address_mode_to_d3d12(desc.address_mode_v),
        AddressW: utils::address_mode_to_d3d12(desc.address_mode_w),
        MipLODBias: 0.0,
        MaxAnisotropy: anisotropy_level(desc.max_anisotropy),
        ComparisonFunc: desc
            .compare
            .map_or(D3D12_COMPARISON_FUNC_ALWAYS, utils::compare_to_d3d12),
        BorderColor: [0.0, 0.0, 0.0, 0.0],
        MinLOD: desc.lod_min_clamp,
        MaxLOD: desc.lod_max_clamp,
    };

    let sampler_cpu_handle = unsafe {
        let mut handle = logical_device
            .sampler_heap
            .GetCPUDescriptorHandleForHeapStart();
        handle.ptr += (sampler_offset * logical_device.sampler_descriptor_size) as usize;
        handle
    };
    unsafe {
        logical_device
            .device
            .CreateSampler(&raw const sampler_desc, sampler_cpu_handle);
    }

    state.resources.samplers.write_unpoisoned().entries.insert(
        handle,
        SamplerState {
            device_handle,
            sampler_offset,
            desc: desc.clone(),
            bindless_offset: Some(sampler_offset),
        },
    );

    tracing::debug!("Created sampler (handle={})", handle);
    Ok(handle)
}

pub(super) fn destroy(state: &Dx12State, sampler_handle: SamplerHandle) {
    if let Some(sampler) = state
        .resources
        .samplers
        .write_unpoisoned()
        .entries
        .remove(&sampler_handle)
        && let Some(ld) = state.devices.logical.get(&sampler.device_handle)
    {
        let fallback =
            super::context::reclamation_requirements_all_contexts(state, sampler.device_handle);
        ld.descriptors
            .lock_unpoisoned()
            .reclaim_sampler_slots(sampler_handle, &fallback);
    }
}

pub(super) fn bindless_index(state: &Dx12State, sampler_handle: SamplerHandle) -> Option<u32> {
    state
        .resources
        .samplers
        .read_unpoisoned()
        .entries
        .get(&sampler_handle)
        .and_then(|s| s.bindless_offset)
}

/// Anisotropy level `1..=16`, rounding down. 16 is the D3D12
/// specification maximum for `D3D12_SAMPLER_DESC::MaxAnisotropy`
/// ("Sampler" in the D3D12 functional specification: valid range
/// 1..16).
fn anisotropy_level(ratio: f32) -> u32 {
    (1..=16u8)
        .rev()
        .find(|level| f32::from(*level) <= ratio)
        .map_or(1, u32::from)
}

/// D3D12 requires `0 <= MinLOD <= MaxLOD` and finite values; NaN or inverted
/// clamps are debug-layer errors with undefined sampling.
fn validate_sampler_desc(desc: &SamplerDesc) -> Result<()> {
    anyhow::ensure!(
        desc.max_anisotropy.is_finite(),
        "sampler max_anisotropy must be finite, got {}",
        desc.max_anisotropy
    );
    anyhow::ensure!(
        desc.lod_min_clamp.is_finite() && desc.lod_min_clamp >= 0.0,
        "sampler lod_min_clamp must be finite and >= 0, got {}",
        desc.lod_min_clamp
    );
    anyhow::ensure!(
        desc.lod_max_clamp.is_finite() && desc.lod_max_clamp >= desc.lod_min_clamp,
        "sampler lod_max_clamp must be finite and >= lod_min_clamp ({}), got {}",
        desc.lod_min_clamp,
        desc.lod_max_clamp
    );
    Ok(())
}

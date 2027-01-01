use super::types::{self, SamplerState, SharedSamplerTable};
use super::utils::{address_mode_to_vk, compare_to_vk, filter_to_vk, mipmap_mode_to_vk};
use super::{DeviceHandle, SamplerHandle};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::SamplerDesc;
use anyhow::{Context, Result};

use std::collections::HashMap;

pub(super) fn create(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    samplers: &SharedSamplerTable,
    device_handle: DeviceHandle,
    desc: &SamplerDesc,
) -> Result<SamplerHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    validate_sampler_desc(desc)?;
    // `anisotropyEnable` needs the `samplerAnisotropy` feature and
    // `maxAnisotropy` must not exceed the device limit; clamp like DX12.
    let max_anisotropy = desc
        .max_anisotropy
        .clamp(1.0, logical_device.limits.max_sampler_anisotropy);

    let sampler_info = sys::vk_struct!(sys::VkSamplerCreateInfo {
        magFilter: filter_to_vk(desc.mag_filter),
        minFilter: filter_to_vk(desc.min_filter),
        mipmapMode: mipmap_mode_to_vk(desc.mipmap_filter),
        addressModeU: address_mode_to_vk(desc.address_mode_u),
        addressModeV: address_mode_to_vk(desc.address_mode_v),
        addressModeW: address_mode_to_vk(desc.address_mode_w),
        mipLodBias: 0.0,
        anisotropyEnable: u32::from(max_anisotropy > 1.0),
        maxAnisotropy: max_anisotropy,
        compareEnable: u32::from(desc.compare.is_some()),
        compareOp: desc
            .compare
            .map_or(sys::VkCompareOp::COMPARE_OP_ALWAYS, compare_to_vk),
        minLod: desc.lod_min_clamp,
        maxLod: desc.lod_max_clamp,
        borderColor: sys::VkBorderColor::BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        unnormalizedCoordinates: 0
    });

    let sampler = unsafe { logical_device.device.create_sampler(&sampler_info) }
        .context("Failed to create sampler")?;

    let bindless_descriptor_set = logical_device.bindless_descriptor_set;

    let handle = samplers.write_unpoisoned().alloc_handle();

    let bindless_index = {
        let index = match logical_device.resource_registry.register_sampler(handle) {
            Ok(index) => index,
            Err(error) => {
                unsafe { logical_device.device.destroy_sampler(sampler) };
                return Err(error);
            }
        };

        if let Some(descriptor_set) = bindless_descriptor_set {
            let sampler_info = sys::vk_plain!(sys::VkDescriptorImageInfo {
                sampler: sampler.raw()
            });

            let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
                dstSet: descriptor_set.raw(),
                dstBinding: types::bindless_bindings::SAMPLERS,
                dstArrayElement: index,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLER,
                descriptorCount: sys::slice_len(std::slice::from_ref(&sampler_info)),
                pImageInfo: sys::slice_ptr(std::slice::from_ref(&sampler_info))
            });

            unsafe {
                logical_device
                    .device
                    .update_descriptor_sets(std::slice::from_ref(&write), &[]);
            }

            tracing::trace!("Registered sampler {} at bindless index {}", handle, index);
        }

        Some(index)
    };

    samplers.write_unpoisoned().entries.insert(
        handle,
        SamplerState {
            device_handle,
            sampler,
            bindless_index,
        },
    );

    tracing::debug!("Created sampler (handle={})", handle);
    Ok(handle)
}

pub(super) fn destroy(state: &types::VulkanState, sampler_handle: SamplerHandle) {
    let samplers = &state.resources.samplers;
    if let Some(sampler) = samplers.write_unpoisoned().entries.remove(&sampler_handle)
        && let Some(logical_device) = state.devices.logical.get(&sampler.device_handle)
    {
        // Fallback snapshot before queueing: another thread's drain must not
        // free and overwrite the slot ahead of the wait below.
        let fallback = super::context::slot_fallback_requirements(state, sampler.device_handle);
        logical_device
            .descriptors
            .lock_unpoisoned()
            .reclaim_sampler_slots(sampler_handle, &fallback);

        unsafe {
            let _ = logical_device.synchronized_device_wait_idle();
            logical_device.device.destroy_sampler(sampler.sampler);
        }
    }
}

pub(super) fn bindless_index(
    samplers: &SharedSamplerTable,
    sampler_handle: SamplerHandle,
) -> Option<u32> {
    samplers
        .read_unpoisoned()
        .entries
        .get(&sampler_handle)
        .and_then(|s| s.bindless_index)
}

/// Vulkan requires finite LOD clamps with `0 <= min <= max`; NaN or inverted
/// clamps are validation errors with undefined sampling.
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

#[cfg(test)]
mod tests {
    use super::validate_sampler_desc;
    use crate::types::SamplerDesc;

    #[test]
    fn sampler_desc_validation() {
        assert!(validate_sampler_desc(&SamplerDesc::default()).is_ok());
        for desc in [
            SamplerDesc {
                max_anisotropy: f32::NAN,
                ..SamplerDesc::default()
            },
            SamplerDesc {
                lod_min_clamp: -1.0,
                ..SamplerDesc::default()
            },
            SamplerDesc {
                lod_min_clamp: 4.0,
                lod_max_clamp: 2.0,
                ..SamplerDesc::default()
            },
            SamplerDesc {
                lod_max_clamp: f32::INFINITY,
                ..SamplerDesc::default()
            },
        ] {
            assert!(validate_sampler_desc(&desc).is_err());
        }
    }
}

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
    desc: &SamplerDesc<'_>,
) -> Result<SamplerHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    // `anisotropyEnable` needs the `samplerAnisotropy` feature and
    // `maxAnisotropy` must not exceed the device limit; clamp like DX12.
    let max_anisotropy = desc
        .anisotropy
        .get()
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
        minLod: desc.lod.min(),
        maxLod: desc.lod.max(),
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

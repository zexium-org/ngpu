use super::super::types::PhysicalDeviceInfo;
use crate::backend::vulkan::sys;
use anyhow::{Context, Result};
use std::ffi::{CStr, c_char};

#[derive(Clone, Copy)]
pub(super) struct FeatureSnapshot {
    pub(super) descriptor_indexing: sys::VkBool32,
    pub(super) timeline_semaphore: sys::VkBool32,
    pub(super) descriptor_binding_partially_bound: sys::VkBool32,
    pub(super) descriptor_binding_sampled_image_update_after_bind: sys::VkBool32,
    pub(super) descriptor_binding_storage_buffer_update_after_bind: sys::VkBool32,
    pub(super) descriptor_binding_storage_image_update_after_bind: sys::VkBool32,
    pub(super) descriptor_binding_uniform_buffer_update_after_bind: sys::VkBool32,
    pub(super) runtime_descriptor_array: sys::VkBool32,
    pub(super) shader_storage_buffer_array_non_uniform_indexing: sys::VkBool32,
    pub(super) shader_sampled_image_array_non_uniform_indexing: sys::VkBool32,
    pub(super) shader_uniform_buffer_array_non_uniform_indexing: sys::VkBool32,
    pub(super) shader_float16: sys::VkBool32,
    pub(super) shader_int8: sys::VkBool32,
    pub(super) buffer_device_address: sys::VkBool32,
    pub(super) dynamic_rendering: sys::VkBool32,
    pub(super) synchronization2: sys::VkBool32,
}

#[derive(Clone, Copy)]
#[expect(clippy::struct_excessive_bools)]
pub(super) struct CreateDeviceParams<'a> {
    pub(super) instance: &'a sys::Instance,
    pub(super) physical_device: &'a PhysicalDeviceInfo,
    pub(super) device_create_info: &'a sys::VkDeviceCreateInfo,
    pub(super) device_extensions: &'a [*const c_char],
    pub(super) queue_families: &'a [sys::VkQueueFamilyProperties],
    pub(super) dev_major: u32,
    pub(super) dev_minor: u32,
    pub(super) feature_snapshot: FeatureSnapshot,
    pub(super) supports_sparse: bool,
    pub(super) supports_compute_derivative_quads: bool,
    pub(super) enable_accel: bool,
    pub(super) enable_ray_query: bool,
    pub(super) enable_rtp: bool,
    pub(super) enable_mesh: bool,
}

#[expect(clippy::too_many_lines)]
pub(super) fn create_device(params: CreateDeviceParams<'_>) -> Result<sys::Device> {
    // Bounded retry heuristic for `ERROR_INITIALIZATION_FAILED`
    // only (every other error fails immediately): 6 attempts with
    // 150ms-step backoff bounds the added startup latency at
    // 2.25s of sleep. The count is not derived from a driver
    // guarantee and correctness does not depend on it; it only
    // trades startup latency against riding out a transient
    // initialization failure.
    const ATTEMPTS: u32 = 6;
    let CreateDeviceParams {
        dev_major,
        dev_minor,
        feature_snapshot,
        supports_sparse,
        supports_compute_derivative_quads,
        enable_accel,
        enable_ray_query,
        enable_rtp,
        enable_mesh,
        ..
    } = params;
    let mut last_err: Option<sys::InitError> = None;
    let mut created = None;
    for attempt in 0..ATTEMPTS {
        match unsafe {
            params
                .instance
                .create_device(params.physical_device.handle, params.device_create_info)
        } {
            Ok(d) => {
                created = Some(d);
                break;
            }
            Err(e)
                if matches!(
                    e,
                    sys::InitError::Vulkan(sys::Error::ERROR_INITIALIZATION_FAILED)
                ) && attempt + 1 < ATTEMPTS =>
            {
                tracing::warn!(
                    attempt = attempt + 1,
                    attempts = ATTEMPTS,
                    "vkCreateDevice INITIALIZATION_FAILED; retrying"
                );
                std::thread::sleep(std::time::Duration::from_millis(
                    150 * (u64::from(attempt) + 1),
                ));
                last_err = Some(e);
            }
            Err(e) => {
                let enabled: Vec<String> = params
                    .device_extensions
                    .iter()
                    .map(|name| {
                        unsafe { CStr::from_ptr(*name) }
                            .to_string_lossy()
                            .into_owned()
                    })
                    .collect();
                let dev_name = unsafe {
                    CStr::from_ptr(params.physical_device.properties.deviceName.as_ptr())
                }
                .to_string_lossy()
                .into_owned();
                let families: Vec<String> = params
                    .queue_families
                    .iter()
                    .enumerate()
                    .map(|(i, q)| format!("{i}:flags={:#x},count={}", q.queueFlags, q.queueCount))
                    .collect();
                return Err(e).with_context(|| {
                    format!(
                        "Failed to create logical device on {dev_name} \
                         (Vulkan {dev_major}.{dev_minor}, extensions={enabled:?}, \
                         queue_families={families:?}, \
                         descriptorIndexing={}, timelineSemaphore={}, \
                         descriptorBindingPartiallyBound={}, \
                         descriptorBindingSampledImageUpdateAfterBind={}, \
                         descriptorBindingStorageBufferUpdateAfterBind={}, \
                         descriptorBindingStorageImageUpdateAfterBind={}, \
                         descriptorBindingUniformBufferUpdateAfterBind={}, \
                         runtimeDescriptorArray={}, \
                         shaderStorageBufferArrayNonUniformIndexing={}, \
                         shaderSampledImageArrayNonUniformIndexing={}, \
                         shaderUniformBufferArrayNonUniformIndexing={}, \
                         shaderFloat16={}, shaderInt8={}, bufferDeviceAddress={}, \
                         dynamicRendering={}, synchronization2={}, \
                         sparse={supports_sparse}, \
                         compute_derivative_quads={supports_compute_derivative_quads}, \
                         accel={enable_accel}, ray_query={enable_ray_query}, \
                         rtp={enable_rtp}, mesh={enable_mesh}, \
                         external_texture={})",
                        feature_snapshot.descriptor_indexing,
                        feature_snapshot.timeline_semaphore,
                        feature_snapshot.descriptor_binding_partially_bound,
                        feature_snapshot.descriptor_binding_sampled_image_update_after_bind,
                        feature_snapshot.descriptor_binding_storage_buffer_update_after_bind,
                        feature_snapshot.descriptor_binding_storage_image_update_after_bind,
                        feature_snapshot.descriptor_binding_uniform_buffer_update_after_bind,
                        feature_snapshot.runtime_descriptor_array,
                        feature_snapshot.shader_storage_buffer_array_non_uniform_indexing,
                        feature_snapshot.shader_sampled_image_array_non_uniform_indexing,
                        feature_snapshot.shader_uniform_buffer_array_non_uniform_indexing,
                        feature_snapshot.shader_float16,
                        feature_snapshot.shader_int8,
                        feature_snapshot.buffer_device_address,
                        feature_snapshot.dynamic_rendering,
                        feature_snapshot.synchronization2,
                        params.physical_device.external_texture,
                    )
                });
            }
        }
    }
    created
        .ok_or_else(|| {
            last_err.unwrap_or(sys::InitError::Vulkan(
                sys::Error::ERROR_INITIALIZATION_FAILED,
            ))
        })
        .context("Failed to create logical device")
}

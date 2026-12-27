use super::super::{DeviceHandle, VulkanState};
use super::{queues, setup};
use crate::backend::vulkan::sys;
use crate::checked::sat_u32;
use anyhow::{Context, Result};
use std::ffi::CStr;

#[expect(clippy::too_many_lines)]
pub(in crate::backend::vulkan) fn create(
    state: &mut VulkanState,
    adapter_id: u32,
) -> Result<DeviceHandle> {
    let physical_device = state
        .physical_devices
        .iter()
        .find(|d| d.adapter_id == adapter_id)
        .context("Invalid adapter ID")?;

    let physical_device_handle = physical_device.handle;

    let queue_families = unsafe {
        state
            .instance
            .get_physical_device_queue_family_properties(physical_device_handle)
    };

    let queue_family_index = queue_families
        .iter()
        .enumerate()
        .find(|(_, props)| {
            sys::QueueFlags::from_raw(props.queueFlags).contains(sys::QueueFlags::GRAPHICS)
        })
        .map(|(idx, _)| sat_u32(idx))
        .context("No graphics queue family found")?;

    let pdev_features = unsafe {
        state
            .instance
            .get_physical_device_features(physical_device_handle)
    };
    let enable_if_present = |bit: sys::VkBool32, name: &'static str| -> sys::VkBool32 {
        if bit == sys::VK_FALSE {
            tracing::warn!(
                "{name} is not available. A shader that declares it is invalid here; Ngpu does not reject that module before dispatch"
            );
            sys::VK_FALSE
        } else {
            sys::VK_TRUE
        }
    };
    let mut supported_11 = sys::vk_struct!(sys::VkPhysicalDeviceVulkan11Features {});
    let mut supported_12 = sys::vk_struct!(sys::VkPhysicalDeviceVulkan12Features {});
    let mut supported_13 = sys::vk_struct!(sys::VkPhysicalDeviceVulkan13Features {});
    let mut supported_robustness =
        sys::vk_struct!(sys::VkPhysicalDevicePipelineRobustnessFeatures {});
    let mut supported_features2 = sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceFeatures2 {  }); &mut supported_11, &mut supported_12, &mut supported_13, &mut supported_robustness);
    unsafe {
        state
            .instance
            .get_physical_device_features2(physical_device_handle, &mut supported_features2);
    }
    let shader_float16 = supported_12.shaderFloat16 == sys::VK_TRUE;
    let shader_int8 = supported_12.shaderInt8 == sys::VK_TRUE;
    let shader_draw_parameters = supported_11.shaderDrawParameters == sys::VK_TRUE;
    if !shader_float16 {
        tracing::warn!(
            "shaderFloat16 is not available. A shader that declares Float16 is invalid here; Ngpu does not reject that module before dispatch"
        );
    }
    if !shader_int8 {
        tracing::warn!(
            "shaderInt8 is not available. A shader that declares Int8 is invalid here; Ngpu does not reject that module before dispatch"
        );
    }
    if !shader_draw_parameters {
        tracing::warn!(
            "shaderDrawParameters is not available; vertex SV_InstanceID is unavailable"
        );
    }
    let mut supports_sparse = physical_device.supports_sparse_buffer;
    debug_assert_eq!(
        supports_sparse,
        pdev_features.sparseBinding != 0 && pdev_features.sparseResidencyBuffer != 0,
        "PhysicalDeviceInfo sparse flag out of sync with live query"
    );

    let available_device_exts: std::collections::HashSet<String> = unsafe {
        state
            .instance
            .enumerate_device_extension_properties(physical_device_handle)
    }
    .unwrap_or_default()
    .into_iter()
    .map(|ext| {
        unsafe { CStr::from_ptr(ext.extensionName.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    })
    .collect();

    let has_khr_compute_derivatives =
        available_device_exts.contains("VK_KHR_compute_shader_derivatives");
    let has_nv_compute_derivatives =
        available_device_exts.contains("VK_NV_compute_shader_derivatives");
    let supports_compute_derivative_quads = if has_khr_compute_derivatives
        || has_nv_compute_derivatives
    {
        let mut supported_compute_derivatives =
            sys::VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR::default();
        let mut supported_features2 = sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceFeatures2 {  }); &mut supported_compute_derivatives);
        unsafe {
            state
                .instance
                .get_physical_device_features2(physical_device_handle, &mut supported_features2);
        }
        supported_compute_derivatives.computeDerivativeGroupQuads != sys::VK_FALSE
    } else {
        false
    };

    // Sparse features without a sparse-binding queue cannot bind; disable sparse
    // instead of failing creation (llvmpipe reports features without the queue).
    let sparse_queue_family_index = if supports_sparse {
        if let Some((idx, _)) = queue_families.iter().enumerate().find(|(_, props)| {
            sys::QueueFlags::from_raw(props.queueFlags).contains(sys::QueueFlags::SPARSE_BINDING)
        }) {
            sat_u32(idx)
        } else {
            tracing::warn!(
                "sparse features reported but no queue family reports SPARSE_BINDING; sparse disabled"
            );
            supports_sparse = false;
            queue_family_index
        }
    } else {
        queue_family_index
    };

    let dev_api = physical_device.properties.apiVersion;
    let dev_major = sys::vk_api_version_major(dev_api);
    let dev_minor = sys::vk_api_version_minor(dev_api);
    if dev_major < 1 || (dev_major == 1 && dev_minor < 4) {
        let name = unsafe { CStr::from_ptr(physical_device.properties.deviceName.as_ptr()) };
        anyhow::bail!(
            "Adapter {} reports Vulkan {}.{}, but Ngpu requires 1.4+",
            name.to_string_lossy(),
            dev_major,
            dev_minor
        );
    }

    // Optional extension: enabling it unconditionally fails creation where absent (llvmpipe).
    let has_pipeline_robustness = available_device_exts.contains("VK_EXT_pipeline_robustness")
        && supported_robustness.pipelineRobustness == sys::VK_TRUE;
    if !has_pipeline_robustness {
        tracing::warn!(
            "VK_EXT_pipeline_robustness not available; pipeline robustness behaviors disabled"
        );
    }

    // Feature dependencies are strict: enabling a feature without its dependency
    // fails `vkCreateDevice` on strict drivers (llvmpipe).
    let descriptor_indexing =
        enable_if_present(supported_12.descriptorIndexing, "descriptorIndexing");
    let dyn_uniform = enable_if_present(
        pdev_features.shaderUniformBufferArrayDynamicIndexing,
        "shaderUniformBufferArrayDynamicIndexing",
    );
    let dyn_sampled = enable_if_present(
        pdev_features.shaderSampledImageArrayDynamicIndexing,
        "shaderSampledImageArrayDynamicIndexing",
    );
    let dyn_storage_buffer = enable_if_present(
        pdev_features.shaderStorageBufferArrayDynamicIndexing,
        "shaderStorageBufferArrayDynamicIndexing",
    );
    let dyn_storage_image = enable_if_present(
        pdev_features.shaderStorageImageArrayDynamicIndexing,
        "shaderStorageImageArrayDynamicIndexing",
    );
    let gate = |dep: sys::VkBool32, bit: sys::VkBool32, name: &'static str| -> sys::VkBool32 {
        if dep == sys::VK_FALSE {
            sys::VK_FALSE
        } else {
            enable_if_present(bit, name)
        }
    };
    let mut vulkan_12_features = sys::vk_struct!(sys::VkPhysicalDeviceVulkan12Features {
        descriptorIndexing: descriptor_indexing,
        storageBuffer8BitAccess: enable_if_present(
            supported_12.storageBuffer8BitAccess,
            "storageBuffer8BitAccess",
        ),
        uniformAndStorageBuffer8BitAccess: enable_if_present(
            supported_12.uniformAndStorageBuffer8BitAccess,
            "uniformAndStorageBuffer8BitAccess",
        ),
        timelineSemaphore: enable_if_present(supported_12.timelineSemaphore, "timelineSemaphore"),
        descriptorBindingPartiallyBound: gate(
            descriptor_indexing,
            supported_12.descriptorBindingPartiallyBound,
            "descriptorBindingPartiallyBound",
        ),
        descriptorBindingSampledImageUpdateAfterBind: gate(
            descriptor_indexing,
            supported_12.descriptorBindingSampledImageUpdateAfterBind,
            "descriptorBindingSampledImageUpdateAfterBind",
        ),
        descriptorBindingStorageBufferUpdateAfterBind: gate(
            descriptor_indexing,
            supported_12.descriptorBindingStorageBufferUpdateAfterBind,
            "descriptorBindingStorageBufferUpdateAfterBind",
        ),
        descriptorBindingStorageImageUpdateAfterBind: gate(
            descriptor_indexing,
            supported_12.descriptorBindingStorageImageUpdateAfterBind,
            "descriptorBindingStorageImageUpdateAfterBind",
        ),
        descriptorBindingUniformBufferUpdateAfterBind: gate(
            descriptor_indexing,
            supported_12.descriptorBindingUniformBufferUpdateAfterBind,
            "descriptorBindingUniformBufferUpdateAfterBind",
        ),
        runtimeDescriptorArray: gate(
            descriptor_indexing,
            supported_12.runtimeDescriptorArray,
            "runtimeDescriptorArray",
        ),
        shaderStorageBufferArrayNonUniformIndexing: gate(
            dyn_storage_buffer,
            supported_12.shaderStorageBufferArrayNonUniformIndexing,
            "shaderStorageBufferArrayNonUniformIndexing",
        ),
        shaderSampledImageArrayNonUniformIndexing: gate(
            dyn_sampled,
            supported_12.shaderSampledImageArrayNonUniformIndexing,
            "shaderSampledImageArrayNonUniformIndexing",
        ),
        shaderUniformBufferArrayNonUniformIndexing: gate(
            dyn_uniform,
            supported_12.shaderUniformBufferArrayNonUniformIndexing,
            "shaderUniformBufferArrayNonUniformIndexing",
        ),
        shaderFloat16: u32::from(shader_float16),
        shaderInt8: u32::from(shader_int8)
    });

    let enable_ray_query = physical_device.rt_mesh.ray_tracing.ray_query;
    let enable_rtp = physical_device.rt_mesh.ray_tracing.pipelines;
    let enable_mesh = physical_device.rt_mesh.mesh.mesh_shaders;
    let enable_amp = physical_device.rt_mesh.mesh.amplification_shaders;
    let enable_accel = enable_ray_query || enable_rtp;
    if enable_accel {
        vulkan_12_features.bufferDeviceAddress =
            enable_if_present(supported_12.bufferDeviceAddress, "bufferDeviceAddress");
    }

    let mut vulkan_11_features = sys::vk_struct!(sys::VkPhysicalDeviceVulkan11Features {
        storageBuffer16BitAccess: enable_if_present(
            supported_11.storageBuffer16BitAccess,
            "storageBuffer16BitAccess",
        ),
        uniformAndStorageBuffer16BitAccess: enable_if_present(
            supported_11.uniformAndStorageBuffer16BitAccess,
            "uniformAndStorageBuffer16BitAccess",
        ),
        shaderDrawParameters: u32::from(shader_draw_parameters)
    });

    let mut vulkan_13_features = sys::vk_struct!(sys::VkPhysicalDeviceVulkan13Features {
        dynamicRendering: enable_if_present(supported_13.dynamicRendering, "dynamicRendering"),
        synchronization2: enable_if_present(supported_13.synchronization2, "synchronization2")
    });

    let mut pipeline_robustness_features =
        sys::vk_struct!(sys::VkPhysicalDevicePipelineRobustnessFeatures {
            pipelineRobustness: 1
        });

    let mut compute_derivatives_features =
        sys::vk_struct!(sys::VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR {
            computeDerivativeGroupQuads: 1
        });

    let mut accel_structure_features =
        sys::vk_struct!(sys::VkPhysicalDeviceAccelerationStructureFeaturesKHR {
            accelerationStructure: 1,
            descriptorBindingAccelerationStructureUpdateAfterBind: 1
        });
    let mut ray_query_features =
        sys::vk_struct!(sys::VkPhysicalDeviceRayQueryFeaturesKHR { rayQuery: 1 });
    let mut ray_tracing_pipeline_features =
        sys::vk_struct!(sys::VkPhysicalDeviceRayTracingPipelineFeaturesKHR {
            rayTracingPipeline: 1
        });
    let mut mesh_shader_features = sys::vk_struct!(sys::VkPhysicalDeviceMeshShaderFeaturesEXT {
        meshShader: 1,
        taskShader: u32::from(enable_amp)
    });

    let vertex_pipeline_stores = if pdev_features.vertexPipelineStoresAndAtomics == sys::VK_FALSE {
        tracing::warn!(
            "vertexPipelineStoresAndAtomics not available; vertex-stage image/buffer stores disabled"
        );
        sys::VK_FALSE
    } else {
        sys::VK_TRUE
    };
    let core_features = sys::VkPhysicalDeviceFeatures {
        vertexPipelineStoresAndAtomics: vertex_pipeline_stores,
        fragmentStoresAndAtomics: enable_if_present(
            pdev_features.fragmentStoresAndAtomics,
            "fragmentStoresAndAtomics",
        ),
        shaderInt16: enable_if_present(pdev_features.shaderInt16, "shaderInt16"),
        shaderInt64: enable_if_present(pdev_features.shaderInt64, "shaderInt64"),
        independentBlend: enable_if_present(pdev_features.independentBlend, "independentBlend"),
        shaderUniformBufferArrayDynamicIndexing: dyn_uniform,
        shaderSampledImageArrayDynamicIndexing: dyn_sampled,
        shaderStorageBufferArrayDynamicIndexing: dyn_storage_buffer,
        shaderStorageImageArrayDynamicIndexing: dyn_storage_image,
        sparseBinding: if supports_sparse {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        },
        sparseResidencyBuffer: if supports_sparse {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        },
        ..Default::default()
    };

    let feature_snapshot = super::retry::FeatureSnapshot {
        descriptor_indexing: vulkan_12_features.descriptorIndexing,
        timeline_semaphore: vulkan_12_features.timelineSemaphore,
        descriptor_binding_partially_bound: vulkan_12_features.descriptorBindingPartiallyBound,
        descriptor_binding_sampled_image_update_after_bind: vulkan_12_features
            .descriptorBindingSampledImageUpdateAfterBind,
        descriptor_binding_storage_buffer_update_after_bind: vulkan_12_features
            .descriptorBindingStorageBufferUpdateAfterBind,
        descriptor_binding_storage_image_update_after_bind: vulkan_12_features
            .descriptorBindingStorageImageUpdateAfterBind,
        descriptor_binding_uniform_buffer_update_after_bind: vulkan_12_features
            .descriptorBindingUniformBufferUpdateAfterBind,
        runtime_descriptor_array: vulkan_12_features.runtimeDescriptorArray,
        shader_storage_buffer_array_non_uniform_indexing: vulkan_12_features
            .shaderStorageBufferArrayNonUniformIndexing,
        shader_sampled_image_array_non_uniform_indexing: vulkan_12_features
            .shaderSampledImageArrayNonUniformIndexing,
        shader_uniform_buffer_array_non_uniform_indexing: vulkan_12_features
            .shaderUniformBufferArrayNonUniformIndexing,
        shader_float16: vulkan_12_features.shaderFloat16,
        shader_int8: vulkan_12_features.shaderInt8,
        buffer_device_address: vulkan_12_features.bufferDeviceAddress,
        dynamic_rendering: vulkan_13_features.dynamicRendering,
        synchronization2: vulkan_13_features.synchronization2,
    };

    let mut features2 = sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceFeatures2 { features: core_features }); &mut vulkan_11_features, &mut vulkan_13_features, &mut vulkan_12_features);

    if has_pipeline_robustness {
        features2 = features2.push(&mut pipeline_robustness_features);
    }

    if supports_compute_derivative_quads {
        features2 = features2.push(&mut compute_derivatives_features);
    }
    if enable_accel {
        features2 = features2.push(&mut accel_structure_features);
    }
    if enable_ray_query {
        features2 = features2.push(&mut ray_query_features);
    }
    if enable_rtp {
        features2 = features2.push(&mut ray_tracing_pipeline_features);
    }
    if enable_mesh {
        features2 = features2.push(&mut mesh_shader_features);
    }

    let queues::QueuePlan {
        compute_queue_family,
        compute_pool_size,
        compute_queue_topology,
        queue_priority_storage: _queue_priority_storage,
        queue_create_infos,
        device_extensions,
    } = queues::plan(queues::QueuePlanParams {
        queue_families: &queue_families,
        queue_family_index,
        supports_sparse,
        sparse_queue_family_index,
        available_device_exts: &available_device_exts,
        has_pipeline_robustness,
        supports_compute_derivative_quads,
        has_khr_compute_derivatives,
        has_nv_compute_derivatives,
        enable_accel,
        enable_ray_query,
        enable_rtp,
        enable_mesh,
        external_texture: physical_device.external_texture,
    })?;

    let device_create_info = sys::chain!(sys::vk_struct!(sys::VkDeviceCreateInfo { queueCreateInfoCount: sys::slice_len(&queue_create_infos), pQueueCreateInfos: sys::slice_ptr(&queue_create_infos), enabledExtensionCount: sys::slice_len(&device_extensions), ppEnabledExtensionNames: sys::slice_ptr(&device_extensions).cast() }); &mut *features2);

    let device = super::retry::create_device(super::retry::CreateDeviceParams {
        instance: &state.instance,
        physical_device,
        device_create_info: &device_create_info,
        device_extensions: &device_extensions,
        queue_families: &queue_families,
        dev_major,
        dev_minor,
        feature_snapshot,
        supports_sparse,
        has_pipeline_robustness,
        supports_compute_derivative_quads,
        enable_accel,
        enable_ray_query,
        enable_rtp,
        enable_mesh,
    })?;

    setup::finish(
        state,
        setup::FinishParams {
            adapter_id,
            device,
            physical_device_handle,
            queue_family_index,
            compute_queue_family,
            compute_pool_size,
            compute_queue_topology,
            sparse_queue_family_index,
            supports_sparse,
            available_device_exts: &available_device_exts,
            has_pipeline_robustness,
            enable_accel,
            enable_rtp,
            enable_mesh,
            rt_mesh: physical_device.rt_mesh,
            external_texture: physical_device.external_texture,
            max_storage_buffer_range: u64::from(
                physical_device.properties.limits.maxStorageBufferRange,
            ),
            vk_timestamp_compute_and_graphics: physical_device.vk_timestamp_compute_and_graphics,
            vk_timestamp_period_ns: physical_device.vk_timestamp_period_ns,
        },
    )
}

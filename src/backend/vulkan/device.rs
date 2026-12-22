//! Runtime management logic.

use super::types::{self, PhysicalDeviceInfo};
use super::{DeviceHandle, VulkanState};
use crate::backend::vulkan::sys;
use crate::backend::{AdapterInfo, BackendType};
use crate::checked::{CheckedAt, sat_u32};
use crate::sync::{MutexExt, RwLockExt};
use crate::types::DeviceType;
use anyhow::{Context, Result};

use std::collections::{BTreeMap, VecDeque};
use std::ffi::CStr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

/// Enumerate available physical devices/adapters.
pub(super) fn enumerate(physical_devices: &[PhysicalDeviceInfo]) -> Vec<AdapterInfo> {
    physical_devices
        .iter()
        .map(|dev| {
            let name = unsafe { CStr::from_ptr(dev.properties.deviceName.as_ptr()) };
            let device_type = match sys::VkPhysicalDeviceType::from_raw(dev.properties.deviceType) {
                Some(sys::VkPhysicalDeviceType::PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) => {
                    DeviceType::DiscreteGpu
                }
                Some(sys::VkPhysicalDeviceType::PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) => {
                    DeviceType::IntegratedGpu
                }
                Some(sys::VkPhysicalDeviceType::PHYSICAL_DEVICE_TYPE_CPU) => DeviceType::Cpu,
                _ => DeviceType::Other,
            };

            let vendor = match dev.properties.vendorID {
                0x1002 | 0x1022 => "AMD",
                0x10DE => "NVIDIA",
                0x8086 => "Intel",
                0x13B5 => "ARM",
                0x5143 => "Qualcomm",
                0x106B => "Apple",
                _ => "Unknown",
            };

            AdapterInfo {
                id: dev.adapter_id,
                name: name.to_string_lossy().into_owned(),
                vendor: vendor.to_string(),
                backend: BackendType::Vulkan,
                device_type,
            }
        })
        .collect()
}

/// Hardware RT / mesh flags queried from device extensions + `VkPhysicalDeviceFeatures2`.
#[derive(Clone, Copy, Default)]
pub struct RtMeshFeatures {
    pub ray_tracing: RayTracingFeatures,
    pub mesh: MeshFeatures,
}

/// Ray-tracing flags of [`RtMeshFeatures`].
#[derive(Clone, Copy, Default)]
pub struct RayTracingFeatures {
    pub ray_query: bool,
    pub pipelines: bool,
}

/// Mesh-shading flags of [`RtMeshFeatures`].
#[derive(Clone, Copy, Default)]
pub struct MeshFeatures {
    pub mesh_shaders: bool,
    pub amplification_shaders: bool,
}

/// Probe RT and mesh-shader support without creating a logical device.
pub(super) fn query_rt_mesh_features(
    instance: &sys::Instance,
    handle: sys::PhysicalDevice,
) -> RtMeshFeatures {
    let ext_names: std::collections::HashSet<String> =
        unsafe { instance.enumerate_device_extension_properties(handle) }
            .unwrap_or_default()
            .into_iter()
            .map(|ext| {
                unsafe { CStr::from_ptr(ext.extensionName.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();

    let has_as = ext_names.contains("VK_KHR_acceleration_structure");
    let has_rq = ext_names.contains("VK_KHR_ray_query");
    let has_rtp = ext_names.contains("VK_KHR_ray_tracing_pipeline");
    let has_mesh = ext_names.contains("VK_EXT_mesh_shader");
    if !has_as && !has_rq && !has_rtp && !has_mesh {
        return RtMeshFeatures::default();
    }

    let mut as_feat = sys::vk_struct!(sys::VkPhysicalDeviceAccelerationStructureFeaturesKHR {});
    let mut rq_feat = sys::vk_struct!(sys::VkPhysicalDeviceRayQueryFeaturesKHR {});
    let mut rtp_feat = sys::vk_struct!(sys::VkPhysicalDeviceRayTracingPipelineFeaturesKHR {});
    let mut mesh_feat = sys::vk_struct!(sys::VkPhysicalDeviceMeshShaderFeaturesEXT {});
    let mut features2 = sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceFeatures2 {}));
    if has_as {
        features2 = features2.push(&mut as_feat);
    }
    if has_rq {
        features2 = features2.push(&mut rq_feat);
    }
    if has_rtp {
        features2 = features2.push(&mut rtp_feat);
    }
    if has_mesh {
        features2 = features2.push(&mut mesh_feat);
    }
    unsafe {
        instance.get_physical_device_features2(handle, &mut features2);
    }

    let accel = has_as
        && as_feat.accelerationStructure == sys::VK_TRUE
        && as_feat.descriptorBindingAccelerationStructureUpdateAfterBind == sys::VK_TRUE;
    RtMeshFeatures {
        ray_tracing: RayTracingFeatures {
            ray_query: accel && has_rq && rq_feat.rayQuery == sys::VK_TRUE,
            pipelines: accel && has_rtp && rtp_feat.rayTracingPipeline == sys::VK_TRUE,
        },
        mesh: MeshFeatures {
            mesh_shaders: has_mesh && mesh_feat.meshShader == sys::VK_TRUE,
            amplification_shaders: has_mesh && mesh_feat.taskShader == sys::VK_TRUE,
        },
    }
}

/// dma-buf と opaque fd 同期の取り込みに必要な 4 拡張が揃うか（unix のみ）。
pub(super) fn query_external_texture(
    instance: &sys::Instance,
    handle: sys::PhysicalDevice,
) -> bool {
    const REQUIRED: [&CStr; 4] = [
        c"VK_KHR_external_memory_fd",
        c"VK_EXT_external_memory_dma_buf",
        c"VK_EXT_image_drm_format_modifier",
        c"VK_KHR_external_semaphore_fd",
    ];
    if !cfg!(unix) {
        return false;
    }
    let available =
        unsafe { instance.enumerate_device_extension_properties(handle) }.unwrap_or_default();
    REQUIRED.iter().all(|required| {
        available.iter().any(|ext| {
            let name = unsafe { CStr::from_ptr(ext.extensionName.as_ptr()) };
            name == *required
        })
    })
}

/// Build the public capability snapshot for a physical adapter.
pub(super) fn adapter_capabilities(
    physical_devices: &[PhysicalDeviceInfo],
    adapter_id: u32,
) -> crate::runtime::RuntimeCapabilities {
    let mut caps = crate::runtime::RuntimeCapabilities::default();
    caps.features
        .insert(crate::runtime::RuntimeFeatures::HOST_SIDECAR_ON_SUBMIT_WORKER);
    let Some(dev) = physical_devices.iter().find(|d| d.adapter_id == adapter_id) else {
        return caps;
    };
    if dev.supports_sparse_buffer {
        caps.buffer_resize_cost = crate::types::BufferResizeCost::PageBind;
        caps.buffer_page_size = 64 * 1024;
        caps.features
            .insert(crate::runtime::RuntimeFeatures::BUFFER_DECOMMIT);
    }
    caps.features.set(
        crate::runtime::RuntimeFeatures::RAY_QUERY,
        dev.rt_mesh.ray_tracing.ray_query,
    );
    caps.features.set(
        crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES,
        dev.rt_mesh.ray_tracing.pipelines,
    );
    caps.features.set(
        crate::runtime::RuntimeFeatures::MESH_SHADERS,
        dev.rt_mesh.mesh.mesh_shaders,
    );
    caps.features.set(
        crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS,
        dev.rt_mesh.mesh.amplification_shaders,
    );
    caps.features.set(
        crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE,
        dev.external_texture,
    );
    caps.subgroup_width = dev.subgroup_width;
    caps.sample_support = dev.sample_support;
    caps.storage_binding_range = u64::from(dev.properties.limits.maxStorageBufferRange);
    caps
}

/// Sample counts usable as a color attachment of each format alongside any depth buffer.
pub(super) fn query_sample_support(
    instance: &sys::Instance,
    handle: sys::PhysicalDevice,
) -> crate::types::SampleSupport {
    use crate::types::SampleCount;
    let limits = unsafe { instance.get_physical_device_properties(handle) }.limits;
    let depth = sys::SampleCount::from_raw(
        limits.framebufferDepthSampleCounts & limits.framebufferStencilSampleCounts,
    );
    crate::types::SampleSupport::probe(|format| {
        let color = unsafe {
            instance.get_physical_device_image_format_properties(
                handle,
                super::utils::format_to_vk(format),
                sys::VkImageType::IMAGE_TYPE_2D,
                sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
                sys::ImageUsage::COLOR_ATTACHMENT,
                sys::ImageCreate::empty(),
            )
        }
        .map_or(sys::SampleCount::TYPE_1, |properties| {
            sys::SampleCount::from_raw(properties.sampleCounts)
        });
        [SampleCount::X2, SampleCount::X4, SampleCount::X8]
            .into_iter()
            .filter(|&samples| (color & depth).contains(super::utils::samples_to_vk(samples)))
            .fold(crate::types::SampleCounts::empty(), |set, samples| {
                set | samples.flag()
            })
    })
}

/// The subgroup size of compute shaders, when it cannot vary (the minimum and maximum
/// subgroup sizes agree) and compute subgroups can shuffle.
pub(super) fn query_subgroup_width(
    instance: &sys::Instance,
    handle: sys::PhysicalDevice,
) -> Option<u32> {
    let mut subgroup = sys::vk_struct!(sys::VkPhysicalDeviceSubgroupProperties {});
    let mut size_control = sys::vk_struct!(sys::VkPhysicalDeviceSubgroupSizeControlProperties {});
    let mut props2 = sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceProperties2 {  }); &mut subgroup, &mut size_control);
    unsafe { instance.get_physical_device_properties2(handle, &mut props2) };
    let shuffles = sys::ShaderStage::from_raw(subgroup.supportedStages)
        .contains(sys::ShaderStage::COMPUTE)
        && sys::SubgroupFeature::from_raw(subgroup.supportedOperations)
            .contains(sys::SubgroupFeature::BASIC | sys::SubgroupFeature::SHUFFLE);
    let fixed = size_control.minSubgroupSize == subgroup.subgroupSize
        && size_control.maxSubgroupSize == subgroup.subgroupSize;
    (shuffles && fixed && subgroup.subgroupSize > 0).then_some(subgroup.subgroupSize)
}

/// Create a logical device from a physical device adapter ID.
#[expect(clippy::too_many_lines)]
pub(super) fn create(state: &mut VulkanState, adapter_id: u32) -> Result<DeviceHandle> {
    const NV_COMPUTE_DERIVATIVES: &CStr = c"VK_NV_compute_shader_derivatives";
    const KHR_COMPUTE_DERIVATIVES: &CStr = c"VK_KHR_compute_shader_derivatives";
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

    // Sparse features without a SPARSE_BINDING queue cannot bind anything;
    // disable sparse instead of failing device creation (llvmpipe reports the
    // features without a sparse queue family).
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

    // VK_EXT_pipeline_robustness is optional (absent on llvmpipe): enabling the
    // extension or feature unconditionally fails vkCreateDevice there with
    // ERROR_EXTENSION_NOT_PRESENT / ERROR_FEATURE_NOT_PRESENT.
    let has_pipeline_robustness = available_device_exts.contains("VK_EXT_pipeline_robustness")
        && supported_robustness.pipelineRobustness == sys::VK_TRUE;
    if !has_pipeline_robustness {
        tracing::warn!(
            "VK_EXT_pipeline_robustness not available; pipeline robustness behaviors disabled"
        );
    }

    // Feature dependencies (Vulkan spec): descriptorBinding* and
    // runtimeDescriptorArray require descriptorIndexing; non-uniform
    // indexing requires the matching core dynamic-indexing feature;
    // shaderFloat16/shaderInt8 require 16/8-bit storage access. Enabling a
    // feature without its dependency is invalid and strict drivers
    // (llvmpipe) fail vkCreateDevice with ERROR_FEATURE_NOT_PRESENT.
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

    let dedicated_compute_family = queue_families.iter().enumerate().find_map(|(idx, props)| {
        let has_compute =
            sys::QueueFlags::from_raw(props.queueFlags).contains(sys::QueueFlags::COMPUTE);
        let has_graphics =
            sys::QueueFlags::from_raw(props.queueFlags).contains(sys::QueueFlags::GRAPHICS);
        (has_compute && !has_graphics).then_some(sat_u32(idx))
    });

    let (
        compute_queue_family,
        compute_pool_size,
        graphics_family_queue_count,
        compute_queue_topology,
    ) = if let Some(cf) = dedicated_compute_family {
        let family_count = queue_families.at(cf as usize)?.queueCount;
        let n = family_count.clamp(1, types::MAX_CONTEXT_COMPUTE_QUEUES);
        (cf, n, 1u32, types::ComputeQueueTopology::Dedicated)
    } else {
        let available = queue_families.at(queue_family_index as usize)?.queueCount;
        let spare = available.saturating_sub(1);
        if spare == 0 {
            (
                queue_family_index,
                types::MAX_CONTEXT_COMPUTE_QUEUES,
                1u32,
                types::ComputeQueueTopology::SharedWithGraphics,
            )
        } else {
            let n = spare.min(types::MAX_CONTEXT_COMPUTE_QUEUES);
            (
                queue_family_index,
                n,
                1 + n,
                types::ComputeQueueTopology::Dedicated,
            )
        }
    };

    let mut queue_priority_storage: Vec<Vec<f32>> = Vec::new();
    let mut queue_family_counts: Vec<(u32, usize)> = Vec::new();
    if compute_queue_topology == types::ComputeQueueTopology::SharedWithGraphics {
        queue_family_counts.push((queue_family_index, 1));
        queue_priority_storage.push(vec![1.0f32]);
    } else if compute_queue_family == queue_family_index {
        queue_family_counts.push((queue_family_index, graphics_family_queue_count as usize));
        queue_priority_storage.push(vec![1.0f32; graphics_family_queue_count as usize]);
    } else {
        queue_family_counts.push((queue_family_index, 1));
        queue_priority_storage.push(vec![1.0f32]);
        queue_family_counts.push((compute_queue_family, compute_pool_size as usize));
        queue_priority_storage.push(vec![1.0f32; compute_pool_size as usize]);
    }
    if supports_sparse
        && sparse_queue_family_index != queue_family_index
        && sparse_queue_family_index != compute_queue_family
    {
        queue_family_counts.push((sparse_queue_family_index, 1));
        queue_priority_storage.push(vec![1.0f32]);
    }
    let queue_create_infos: Vec<sys::VkDeviceQueueCreateInfo> = queue_family_counts
        .iter()
        .zip(&queue_priority_storage)
        .map(|((family, _), priorities)| {
            sys::vk_struct!(sys::VkDeviceQueueCreateInfo {
                queueFamilyIndex: *family,
                queueCount: sys::slice_len(priorities),
                pQueuePriorities: sys::slice_ptr(priorities)
            })
        })
        .collect();
    let mut device_extensions = Vec::new();
    if available_device_exts.contains("VK_KHR_swapchain") {
        device_extensions.push(c"VK_KHR_swapchain".as_ptr());
    } else {
        tracing::warn!("VK_KHR_swapchain is not available; presentation is disabled");
    }
    // vkMapMemory2 is Vulkan 1.4 core; only enable the KHR alias extension
    // when advertised (enabling an unadvertised extension fails creation).
    if available_device_exts.contains("VK_KHR_map_memory2") {
        device_extensions.push(c"VK_KHR_map_memory2".as_ptr());
    }
    if has_pipeline_robustness {
        device_extensions.push(c"VK_EXT_pipeline_robustness".as_ptr());
    }
    if supports_compute_derivative_quads && has_khr_compute_derivatives {
        device_extensions.push(KHR_COMPUTE_DERIVATIVES.as_ptr());
    }
    if supports_compute_derivative_quads && has_nv_compute_derivatives {
        device_extensions.push(NV_COMPUTE_DERIVATIVES.as_ptr());
    }
    if enable_accel {
        device_extensions.push(c"VK_KHR_deferred_host_operations".as_ptr());
        device_extensions.push(c"VK_KHR_acceleration_structure".as_ptr());
    }
    if enable_ray_query {
        device_extensions.push(c"VK_KHR_ray_query".as_ptr());
    }
    if enable_rtp {
        device_extensions.push(c"VK_KHR_ray_tracing_pipeline".as_ptr());
    }
    if enable_mesh {
        device_extensions.push(c"VK_EXT_mesh_shader".as_ptr());
    }
    if physical_device.external_texture {
        device_extensions.push(c"VK_KHR_external_memory_fd".as_ptr());
        device_extensions.push(c"VK_EXT_external_memory_dma_buf".as_ptr());
        device_extensions.push(c"VK_EXT_image_drm_format_modifier".as_ptr());
        device_extensions.push(c"VK_KHR_external_semaphore_fd".as_ptr());
    }

    let device_create_info = sys::chain!(sys::vk_struct!(sys::VkDeviceCreateInfo { queueCreateInfoCount: sys::slice_len(&queue_create_infos), pQueueCreateInfos: sys::slice_ptr(&queue_create_infos), enabledExtensionCount: sys::slice_len(&device_extensions), ppEnabledExtensionNames: sys::slice_ptr(&device_extensions).cast() }); &mut *features2);

    let device = {
        const ATTEMPTS: u32 = 6;
        let mut last_err: Option<sys::InitError> = None;
        let mut created = None;
        for attempt in 0..ATTEMPTS {
            match unsafe {
                state
                    .instance
                    .create_device(physical_device_handle, &device_create_info)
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
                    let enabled: Vec<String> = device_extensions
                        .iter()
                        .map(|name| {
                            unsafe { CStr::from_ptr(*name) }
                                .to_string_lossy()
                                .into_owned()
                        })
                        .collect();
                    let dev_name =
                        unsafe { CStr::from_ptr(physical_device.properties.deviceName.as_ptr()) }
                            .to_string_lossy()
                            .into_owned();
                    let families: Vec<String> = queue_families
                        .iter()
                        .enumerate()
                        .map(|(i, q)| {
                            format!("{i}:flags={:#x},count={}", q.queueFlags, q.queueCount)
                        })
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
                             sparse={supports_sparse}, pipeline_robustness={has_pipeline_robustness}, \
                             compute_derivative_quads={supports_compute_derivative_quads}, \
                             accel={enable_accel}, ray_query={enable_ray_query}, \
                             rtp={enable_rtp}, mesh={enable_mesh}, \
                             external_texture={})",
                            vulkan_12_features.descriptorIndexing,
                            vulkan_12_features.timelineSemaphore,
                            vulkan_12_features.descriptorBindingPartiallyBound,
                            vulkan_12_features.descriptorBindingSampledImageUpdateAfterBind,
                            vulkan_12_features.descriptorBindingStorageBufferUpdateAfterBind,
                            vulkan_12_features.descriptorBindingStorageImageUpdateAfterBind,
                            vulkan_12_features.descriptorBindingUniformBufferUpdateAfterBind,
                            vulkan_12_features.runtimeDescriptorArray,
                            vulkan_12_features.shaderStorageBufferArrayNonUniformIndexing,
                            vulkan_12_features.shaderSampledImageArrayNonUniformIndexing,
                            vulkan_12_features.shaderUniformBufferArrayNonUniformIndexing,
                            vulkan_12_features.shaderFloat16,
                            vulkan_12_features.shaderInt8,
                            vulkan_12_features.bufferDeviceAddress,
                            vulkan_13_features.dynamicRendering,
                            vulkan_13_features.synchronization2,
                            physical_device.external_texture,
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
            .context("Failed to create logical device")?
    };

    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    let mut compute_queues = Vec::with_capacity(compute_pool_size as usize);
    if compute_queue_topology == types::ComputeQueueTopology::SharedWithGraphics {
        for _ in 0..compute_pool_size {
            compute_queues.push(queue);
        }
    } else if compute_queue_family == queue_family_index {
        for i in 1..=compute_pool_size {
            compute_queues.push(unsafe { device.get_device_queue(compute_queue_family, i) });
        }
    } else {
        for i in 0..compute_pool_size {
            compute_queues.push(unsafe { device.get_device_queue(compute_queue_family, i) });
        }
    }
    let free_compute_queue_indices: VecDeque<usize> = (0..compute_queues.len()).collect();

    let sparse_binding_queue = if supports_sparse {
        unsafe { device.get_device_queue(sparse_queue_family_index, 0) }
    } else {
        sys::Queue::default()
    };

    if supports_sparse {
        let sparse_buffer_block_size = super::sparse::query_sparse_buffer_block_size(&device)
            .context("query_sparse_buffer_block_size")?;
        debug_assert_eq!(
            sparse_buffer_block_size,
            64 * 1024,
            "sparse_buffer_block_size deviates from the 64 KiB assumed by RuntimeCapabilities::buffer_page_size"
        );
    }

    let map_memory2_loader =
        sys::ext::MapMemory2::new(&device).context("Failed to load VK_KHR_map_memory2")?;

    let pool_info = sys::vk_struct!(sys::VkCommandPoolCreateInfo {
        queueFamilyIndex: queue_family_index,
        flags: sys::CommandPoolCreate::RESET_COMMAND_BUFFER.bits()
    });

    let command_pool = unsafe { device.create_command_pool(&pool_info) }
        .context("Failed to create command pool")?;

    let (
        bindless_descriptor_pool,
        bindless_descriptor_set_layout,
        bindless_descriptor_set,
        bindless_pipeline_layout,
    ) = {
        let mut binding_flags = vec![
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
        ];
        if enable_accel {
            binding_flags.push(
                sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            );
        }

        let mut binding_flags_info =
            sys::vk_struct!(sys::VkDescriptorSetLayoutBindingFlagsCreateInfo {
                bindingCount: sys::slice_len(&binding_flags),
                pBindingFlags: sys::slice_ptr(&binding_flags).cast()
            });

        let mut bindings = vec![
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::STORAGE_BUFFERS,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: types::MAX_BINDLESS_RESOURCES,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::UNIFORM_BUFFERS,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: types::MAX_BINDLESS_RESOURCES,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::SAMPLED_IMAGES,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: types::MAX_BINDLESS_RESOURCES,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::STORAGE_IMAGES,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptorCount: types::MAX_BINDLESS_RESOURCES,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::SAMPLERS,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLER,
                descriptorCount: types::MAX_BINDLESS_RESOURCES,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
        ];
        if enable_accel {
            bindings.push(sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::ACCEL,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptorCount: types::MAX_BINDLESS_RESOURCES,
                stageFlags: sys::ShaderStage::ALL.bits()
            }));
        }

        let layout_info = sys::chain!(sys::vk_struct!(sys::VkDescriptorSetLayoutCreateInfo { bindingCount: sys::slice_len(&bindings), pBindings: sys::slice_ptr(&bindings), flags: sys::DescriptorSetLayoutCreate::UPDATE_AFTER_BIND_POOL.bits() }); &mut binding_flags_info);

        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&layout_info) }
            .context("Failed to create bindless descriptor set layout")?;

        let mut pool_sizes = vec![
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: types::MAX_BINDLESS_RESOURCES
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: types::MAX_BINDLESS_RESOURCES
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: types::MAX_BINDLESS_RESOURCES
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptorCount: types::MAX_BINDLESS_RESOURCES
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLER,
                descriptorCount: types::MAX_BINDLESS_RESOURCES
            }),
        ];
        if enable_accel {
            pool_sizes.push(sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptorCount: types::MAX_BINDLESS_RESOURCES
            }));
        }

        let pool_info = sys::vk_struct!(sys::VkDescriptorPoolCreateInfo {
            poolSizeCount: sys::slice_len(&pool_sizes),
            pPoolSizes: sys::slice_ptr(&pool_sizes),
            maxSets: 1,
            flags: sys::DescriptorPoolCreate::UPDATE_AFTER_BIND.bits()
        });

        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info) }
            .context("Failed to create bindless descriptor pool")?;

        let set_layouts = [descriptor_set_layout];
        let alloc_info = sys::vk_struct!(sys::VkDescriptorSetAllocateInfo {
            descriptorPool: descriptor_pool.raw(),
            descriptorSetCount: sys::slice_len(&set_layouts),
            pSetLayouts: sys::slice_ptr(&set_layouts).cast()
        });

        let descriptor_sets = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .context("Failed to allocate bindless descriptor set")?;

        let descriptor_set = *descriptor_sets.at(0)?;

        let layouts = [descriptor_set_layout];

        let slot_range = sys::vk_plain!(sys::VkPushConstantRange {
            stageFlags: sys::ShaderStage::ALL.bits(),
            offset: 0,
            size: sat_u32(types::TOTAL_PUSH_BYTES)
        });

        let pipeline_layout_info = sys::vk_struct!(sys::VkPipelineLayoutCreateInfo {
            setLayoutCount: sys::slice_len(&layouts),
            pSetLayouts: sys::slice_ptr(&layouts).cast(),
            pushConstantRangeCount: sys::slice_len(std::slice::from_ref(&slot_range)),
            pPushConstantRanges: sys::slice_ptr(std::slice::from_ref(&slot_range))
        });

        let pipeline_layout = unsafe { device.create_pipeline_layout(&pipeline_layout_info) }
            .context("Failed to create bindless pipeline layout")?;

        tracing::info!(
            "Pipeline layout includes {} bytes of push constants for resource slot indices",
            slot_range.size
        );

        tracing::info!("Created descriptor infrastructure: pool, layout, set, pipeline layout");

        (
            Some(descriptor_pool),
            Some(descriptor_set_layout),
            Some(descriptor_set),
            Some(pipeline_layout),
        )
    };

    let initial_pipeline_cache_bytes = dirs::cache_dir()
        .map(|d| {
            d.join("ngpu")
                .join(format!("pipeline_cache_{adapter_id}.bin"))
        })
        .and_then(|path| std::fs::read(path).ok())
        .unwrap_or_default();
    let pipeline_cache_ci = sys::vk_struct!(sys::VkPipelineCacheCreateInfo {
        initialDataSize: sys::slice_bytes(&initial_pipeline_cache_bytes),
        pInitialData: sys::slice_ptr(&initial_pipeline_cache_bytes).cast()
    });
    let pipeline_cache = unsafe { device.create_pipeline_cache(&pipeline_cache_ci) }
        .context("Failed to create VkPipelineCache")?;

    let handle = state.devices.next_handle;
    state.devices.next_handle += 1;

    let accel_khr = enable_accel
        .then(|| sys::ext::AccelerationStructure::new(&device))
        .transpose()
        .context("Failed to load VK_KHR_acceleration_structure")?;
    let rtp_khr = enable_rtp
        .then(|| sys::ext::RayTracingPipeline::new(&device))
        .transpose()
        .context("Failed to load VK_KHR_ray_tracing_pipeline")?;
    let mesh_ext = enable_mesh
        .then(|| sys::ext::MeshShader::new(&device))
        .transpose()
        .context("Failed to load VK_EXT_mesh_shader")?;
    let (
        rt_shader_group_handle_size,
        rt_shader_group_handle_alignment,
        rt_shader_group_base_alignment,
    ) = if enable_rtp {
        let mut rtp_props =
            sys::vk_struct!(sys::VkPhysicalDeviceRayTracingPipelinePropertiesKHR {});
        let mut props2 =
            sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceProperties2 {  }); &mut rtp_props);
        unsafe {
            state
                .instance
                .get_physical_device_properties2(physical_device_handle, &mut props2);
        }
        (
            rtp_props.shaderGroupHandleSize,
            rtp_props.shaderGroupHandleAlignment.max(1),
            rtp_props.shaderGroupBaseAlignment.max(1),
        )
    } else {
        (0, 1, 1)
    };

    let resource_registry = Arc::new(types::ResourceRegistry::new());
    state.devices.logical.insert(
        handle,
        Arc::new(types::LogicalDevice {
            device,
            physical_device: physical_device_handle,
            adapter_id,
            queue,
            queue_family: queue_family_index,
            compute_queue_family,
            compute_queues,
            compute_queue_topology,
            free_compute_queue_indices: Mutex::new(free_compute_queue_indices),
            free_device_cmd_buffers: Mutex::new(Vec::new()),
            sparse_binding_queue,
            command_pool,
            enabled_extensions: {
                let mut exts = types::EnabledDeviceExtensions::empty();
                exts.set(
                    types::EnabledDeviceExtensions::SWAPCHAIN,
                    available_device_exts.contains("VK_KHR_swapchain"),
                );
                exts.set(
                    types::EnabledDeviceExtensions::PIPELINE_ROBUSTNESS,
                    has_pipeline_robustness,
                );
                exts
            },
            map_memory2: map_memory2_loader,
            rt_mesh: physical_device.rt_mesh,
            #[cfg(unix)]
            external_texture: physical_device.external_texture,
            accel_khr,
            rtp_khr,
            mesh_ext,
            rt_shader_group_handle_size,
            rt_shader_group_handle_alignment,
            rt_shader_group_base_alignment,
            bindless_descriptor_pool,
            bindless_descriptor_set_layout,
            bindless_descriptor_set,
            storage_binding_range: std::sync::atomic::AtomicU64::new(u64::from(
                physical_device.properties.limits.maxStorageBufferRange,
            )),
            bindless_pipeline_layout,
            descriptors: Arc::new(Mutex::new(types::DescriptorRegistry::new(Arc::clone(
                &resource_registry,
            )))),
            resource_registry,
            deletion_queue: Mutex::new(types::DeviceDeletionQueue::new()),
            image_heaps: super::image_heap::ImageHeaps::default(),
            pending_buffer_gpu_releases: Mutex::new(Vec::new()),
            timeline_next: Arc::new(AtomicU64::new(1)),
            retired_floor: AtomicU64::new(0),
            timeline_wait_targets: Mutex::new(BTreeMap::new()),
            timeline_retired: AtomicU64::new(0),
            queue_lock: Arc::new(Mutex::new(())),
            active_context_queue_locks: Mutex::new(Vec::new()),
            pipeline_cache,
            vk_timestamp_compute_and_graphics: physical_device.vk_timestamp_compute_and_graphics,
            vk_timestamp_period_ns: physical_device.vk_timestamp_period_ns,
            legacy_frame_table: Mutex::new(None),
            submission_worker: Arc::new(crate::backend::submission_worker::SubmissionWorker::new(
                crate::backend::submission_worker::SUBMISSION_QUEUE_CAPACITY,
            )?),
        }),
    );

    tracing::info!(
        "Created Vulkan device {} for adapter {} (compute pool: {} slots, family {}, topology={:?})",
        handle,
        adapter_id,
        compute_pool_size,
        compute_queue_family,
        compute_queue_topology
    );
    if let Some(ld) = state.devices.logical.get(&handle).cloned() {
        super::frame_table::reserve_device_bindless_slots(&ld);
        create_device_owner_context(state, handle, &ld)?;
    }
    Ok(handle)
}

/// Synthetic submission context for device-queue render epoch stamps.
fn create_device_owner_context(
    state: &mut VulkanState,
    device_handle: DeviceHandle,
    ld: &types::SharedLogicalDevice,
) -> Result<()> {
    let mut timeline_sem_type = sys::vk_struct!(sys::VkSemaphoreTypeCreateInfo {
        semaphoreType: sys::VkSemaphoreType::SEMAPHORE_TYPE_TIMELINE,
        initialValue: 0
    });
    let timeline_sem_ci =
        sys::chain!(sys::vk_struct!(sys::VkSemaphoreCreateInfo {  }); &mut timeline_sem_type);
    let timeline_semaphore = unsafe { ld.device.create_semaphore(&timeline_sem_ci) }
        .context("Failed to create device-owner Vulkan timeline semaphore")?;

    let pool_info = sys::vk_struct!(sys::VkCommandPoolCreateInfo {
        queueFamilyIndex: ld.queue_family,
        flags: sys::CommandPoolCreate::RESET_COMMAND_BUFFER.bits()
    });
    let command_pool = unsafe { ld.device.create_command_pool(&pool_info) }
        .context("Failed to create device-owner command pool")?;

    let owner_id = state.contexts.next_id;
    state.contexts.next_id = state.contexts.next_id.saturating_add(1);

    state.contexts.map.write_unpoisoned().insert(
        owner_id,
        Arc::new(Mutex::new(types::SubmissionContext {
            device: device_handle,
            is_device_owner: true,
            queue: ld.queue,
            queue_family: ld.queue_family,
            queue_index: None,
            queue_lock: Arc::clone(&ld.queue_lock),
            timeline_semaphore,
            last_submitted_seq: 0,
            signal_queue: Arc::new(crate::signal::SignalQueue::new()),
            fence_shutdown: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            fence_thread: None,
            command_pool,
            free_cmd_buffers: Vec::new(),
            timeline_cmd_buffers: std::collections::HashMap::new(),
            graphics_timeline_cmd_buffers: std::collections::HashMap::new(),
            staging_belt: super::staging::StagingBelt::new(
                super::staging::DEFAULT_STAGING_CHUNK_SIZE,
            ),
            texture_staging_pool: super::staging::TextureStagingPool::new(),
            deletion_queue: types::DeletionQueue::new(),
            frame_table: super::frame_table::device_owner_frame_table_stub(),
            pending_gpu_profiles: Vec::new(),
        })),
    );
    state.devices.owners.insert(device_handle, owner_id);
    Ok(())
}

/// Destroy a logical device and all resources associated with it.
#[expect(clippy::too_many_lines)]
pub(super) fn destroy(state: &mut VulkanState, device_handle: DeviceHandle) {
    let device_owner = state.devices.owners.remove(&device_handle);
    tracing::info!(
        %device_handle,
        global_devices = state.devices.logical.len(),
        buffers = state.resources.buffers.read_unpoisoned().entries.len(),
        shaders = state.resources.shaders.read_unpoisoned().entries.len(),
        graphics_pipelines = state.resources.pipelines.read_unpoisoned().entries.len(),
        compute_pipelines = state.resources.compute_pipelines.read_unpoisoned().entries.len(),
        render_targets = state.resources.render_targets.read_unpoisoned().entries.len(),
        textures = state.resources.textures.read_unpoisoned().entries.len(),
        samplers = state.resources.samplers.read_unpoisoned().entries.len(),
        "destroying Vulkan device"
    );
    if let Some(logical_device) = state.devices.logical.remove(&device_handle) {
        let wait_result = logical_device.synchronized_device_wait_idle();

        if !matches!(wait_result, Err(sys::Error::ERROR_DEVICE_LOST))
            && let Some(ft) = logical_device.legacy_frame_table.lock_unpoisoned().take()
        {
            super::frame_table::destroy_context(state, &logical_device, &ft);
        }

        unsafe {
            if matches!(wait_result, Err(sys::Error::ERROR_DEVICE_LOST)) {
                let pending = logical_device
                    .deletion_queue
                    .lock_unpoisoned()
                    .pending_len();
                tracing::warn!(
                    %device_handle,
                    pending_deferred = pending,
                    "lost Vulkan device — skipping per-object destroy, calling vkDestroyDevice only (driver may be in an invalid state)"
                );
                state
                    .resources
                    .buffers
                    .write_unpoisoned()
                    .entries
                    .retain(|_, b| b.device_handle != device_handle);
                state
                    .resources
                    .shaders
                    .write_unpoisoned()
                    .entries
                    .retain(|_, s| s.device_handle != device_handle);
                state
                    .resources
                    .pipelines
                    .write_unpoisoned()
                    .entries
                    .retain(|_, p| p.device_handle != device_handle);
                state
                    .resources
                    .compute_pipelines
                    .write_unpoisoned()
                    .entries
                    .retain(|_, p| p.device_handle != device_handle);
                state
                    .resources
                    .render_targets
                    .write_unpoisoned()
                    .entries
                    .retain(|_, t| t.device_handle != device_handle);
                state
                    .resources
                    .textures
                    .write_unpoisoned()
                    .entries
                    .retain(|_, t| t.device_handle != device_handle);
                state
                    .resources
                    .samplers
                    .write_unpoisoned()
                    .entries
                    .retain(|_, s| s.device_handle != device_handle);
                state
                    .staging
                    .compute_fences
                    .lock_unpoisoned()
                    .retain(|_, (dh, _, _)| *dh != device_handle);
                state
                    .contexts
                    .map
                    .write_unpoisoned()
                    .retain(|_, sc| sc.lock_unpoisoned().device != device_handle);
                logical_device
                    .image_heaps
                    .destroy_all(&logical_device.device);
                logical_device.device.destroy_device();
                return;
            }

            logical_device.flush_deletion_queue();

            if let Some(owner) = device_owner {
                super::context::destroy_device_owner(state, &logical_device, owner);
            }

            let ctx_keys: Vec<_> = state
                .contexts
                .map
                .read_unpoisoned()
                .iter()
                .filter(|(_, sc)| sc.lock_unpoisoned().device == device_handle)
                .map(|(k, _)| *k)
                .collect();
            for key in ctx_keys {
                let value = state.contexts.map.write_unpoisoned().remove(&key);
                if let Some(sc_arc) = value {
                    let mut sc = sc_arc.lock_unpoisoned();
                    sc.staging_belt.destroy_all(&logical_device);
                    sc.texture_staging_pool.destroy_all(&logical_device);
                }
            }

            let buffer_handles: Vec<_> = state
                .resources
                .buffers
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, b)| b.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();

            for handle in buffer_handles {
                if let Some(buffer) = state
                    .resources
                    .buffers
                    .write_unpoisoned()
                    .entries
                    .remove(&handle)
                    && !buffer.state.contains(super::types::BufferStateFlags::VIEW)
                {
                    logical_device.device.destroy_buffer(buffer.buffer);
                    logical_device.device.free_memory(buffer.memory);
                    if let Some(staging) = buffer.staging_buffer {
                        logical_device.device.destroy_buffer(staging);
                    }
                    if let Some(staging_mem) = buffer.staging_memory {
                        logical_device.device.free_memory(staging_mem);
                    }
                }
            }

            let shader_handles: Vec<_> = state
                .resources
                .shaders
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in shader_handles {
                let value = state
                    .resources
                    .shaders
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(shader) = value {
                    if let Some(module) = shader.vertex_module {
                        logical_device.device.destroy_shader_module(module);
                    }
                    if let Some(module) = shader.fragment_module {
                        logical_device.device.destroy_shader_module(module);
                    }
                    if let Some(module) = shader.compute_module {
                        logical_device.device.destroy_shader_module(module);
                    }
                }
            }

            let pipeline_handles: Vec<_> = state
                .resources
                .pipelines
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, p)| p.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in pipeline_handles {
                let value = state
                    .resources
                    .pipelines
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(pipeline) = value {
                    if pipeline.pipeline != sys::Pipeline::NULL {
                        logical_device.device.destroy_pipeline(pipeline.pipeline);
                    }
                    if pipeline.owns_layout && pipeline.layout != sys::PipelineLayout::NULL {
                        logical_device
                            .device
                            .destroy_pipeline_layout(pipeline.layout);
                    }
                }
            }

            let compute_pipeline_handles: Vec<_> = state
                .resources
                .compute_pipelines
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, p)| p.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in compute_pipeline_handles {
                let value = state
                    .resources
                    .compute_pipelines
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(pipeline) = value {
                    if pipeline.pipeline != sys::Pipeline::NULL {
                        logical_device.device.destroy_pipeline(pipeline.pipeline);
                    }
                    if pipeline.owns_layout && pipeline.layout != sys::PipelineLayout::NULL {
                        logical_device
                            .device
                            .destroy_pipeline_layout(pipeline.layout);
                    }
                }
            }

            let pipeline_cache_disk_path = dirs::cache_dir().map(|d| {
                d.join("ngpu")
                    .join(format!("pipeline_cache_{}.bin", logical_device.adapter_id))
            });
            if logical_device.pipeline_cache != sys::PipelineCache::NULL {
                match logical_device
                    .device
                    .get_pipeline_cache_data(logical_device.pipeline_cache)
                {
                    Ok(data) => {
                        if let Some(path) = pipeline_cache_disk_path.as_ref() {
                            if let Some(parent) = path.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            if let Err(e) = std::fs::write(path, data) {
                                tracing::warn!(?e, path = ?path, "failed to write VkPipelineCache");
                            }
                        }
                    }
                    Err(e) => tracing::warn!(?e, "failed vkGetPipelineCacheData"),
                }
                logical_device
                    .device
                    .destroy_pipeline_cache(logical_device.pipeline_cache);
            }

            let target_handles: Vec<_> = state
                .resources
                .render_targets
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, t)| t.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in target_handles {
                let value = state
                    .resources
                    .render_targets
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(target) = value {
                    if let Some(depth_view) = target.depth_view {
                        logical_device.device.destroy_image_view(depth_view);
                    }
                    if let Some(depth_image) = target.depth_image {
                        logical_device.device.destroy_image(depth_image);
                    }
                    if let Some(depth_memory) = target.depth_memory {
                        logical_device.device.free_memory(depth_memory);
                    }
                }
            }

            let surface_handles: Vec<_> = state
                .resources
                .surfaces
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in surface_handles {
                super::surface::destroy_with_logical_device(
                    &state.instance,
                    &logical_device,
                    &state.devices.logical,
                    &mut state.resources.surfaces,
                    &state.resources.textures,
                    handle,
                    true,
                );
            }

            let texture_handles: Vec<_> = state
                .resources
                .textures
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, t)| t.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in texture_handles {
                let value = state
                    .resources
                    .textures
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(texture) = value {
                    texture.views.destroy_all(&logical_device.device);
                    logical_device.device.destroy_image(texture.image);
                    logical_device.image_heaps.release_memory(
                        &logical_device.device,
                        texture.memory,
                        texture.heap_slot,
                    );
                    if let Some(staging_buffer) = texture.staging_buffer {
                        logical_device.device.destroy_buffer(staging_buffer);
                    }
                    if let Some(staging_memory) = texture.staging_memory {
                        logical_device.device.free_memory(staging_memory);
                    }
                }
            }

            let accel_handles: Vec<_> = state
                .resources
                .accels
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, a)| a.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in accel_handles {
                let value = state
                    .resources
                    .accels
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(accel) = value {
                    if let Some(khr) = logical_device.accel_khr.as_ref() {
                        khr.destroy_acceleration_structure(accel.as_handle);
                    }
                    logical_device.device.destroy_buffer(accel.buffer);
                    logical_device.device.free_memory(accel.memory);
                    logical_device.device.destroy_buffer(accel.scratch);
                    logical_device.device.free_memory(accel.scratch_memory);
                }
            }

            let sampler_handles: Vec<_> = state
                .resources
                .samplers
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in sampler_handles {
                let value = state
                    .resources
                    .samplers
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(sampler) = value {
                    logical_device.device.destroy_sampler(sampler.sampler);
                }
            }

            let fence_tokens: Vec<u64> = state
                .staging
                .compute_fences
                .lock_unpoisoned()
                .iter()
                .filter(|(_, (dh, _, _))| *dh == device_handle)
                .map(|(tok, _)| *tok)
                .collect();
            let mut fence_pool = state.staging.compute_fences.lock_unpoisoned();
            for tok in fence_tokens {
                if let Some((_, fence, cmd_buf)) = fence_pool.remove(&tok) {
                    if let Some(cb) = cmd_buf {
                        logical_device.free_device_cmd_buffers_now(&[cb]);
                    }
                    logical_device.device.destroy_fence(fence);
                }
            }

            if let Some(pipeline_layout) = logical_device.bindless_pipeline_layout {
                logical_device
                    .device
                    .destroy_pipeline_layout(pipeline_layout);
            }
            if let Some(pool) = logical_device.bindless_descriptor_pool {
                logical_device.device.destroy_descriptor_pool(pool);
            }
            if let Some(layout) = logical_device.bindless_descriptor_set_layout {
                logical_device.device.destroy_descriptor_set_layout(layout);
            }

            logical_device
                .free_device_cmd_buffers
                .lock_unpoisoned()
                .clear();
            logical_device
                .device
                .destroy_command_pool(logical_device.command_pool);

            logical_device
                .image_heaps
                .destroy_all(&logical_device.device);
            logical_device.device.destroy_device();
        }
        tracing::info!(%device_handle, "destroyed Vulkan device");
    }
}

/// Check if a device handle is valid.
pub(super) fn is_valid(state: &VulkanState, device_handle: DeviceHandle) -> bool {
    state.devices.logical.contains_key(&device_handle)
}

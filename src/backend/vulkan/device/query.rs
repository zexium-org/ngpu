use super::super::types::{DeviceLimits, PhysicalDeviceInfo};
use crate::backend::vulkan::sys;
use crate::backend::{AdapterInfo, BackendType};
use crate::types::DeviceType;
use std::ffi::CStr;

pub(in crate::backend::vulkan) fn enumerate(
    physical_devices: &[PhysicalDeviceInfo],
) -> Vec<AdapterInfo> {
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

#[derive(Clone, Copy, Default)]
pub struct RtMeshFeatures {
    pub ray_tracing: RayTracingFeatures,
    pub mesh: MeshFeatures,
}

#[derive(Clone, Copy, Default)]
pub struct RayTracingFeatures {
    pub ray_query: bool,
    pub pipelines: bool,
}

#[derive(Clone, Copy, Default)]
pub struct MeshFeatures {
    pub mesh_shaders: bool,
    pub amplification_shaders: bool,
}

pub(in crate::backend::vulkan) fn query_rt_mesh_features(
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

/// All four dma-buf/opaque-fd import extensions present (unix only).
pub(in crate::backend::vulkan) fn query_external_texture(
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

pub(in crate::backend::vulkan) fn adapter_capabilities(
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
        // `buffer_page_size` stays `None` at adapter level: the
        // sparse block size is only measurable on a logical device,
        // and `Runtime::capabilities` fills in the measured value
        // after creation. No placeholder is reported.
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
    caps.storage_binding_range = dev.limits.max_storage_buffer_range;
    caps.storage_binding_alignment = dev.limits.min_storage_buffer_offset_alignment;
    caps
}

pub(in crate::backend::vulkan) fn query_sample_support(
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
                super::super::utils::format_to_vk(format),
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
            .filter(|&samples| {
                (color & depth).contains(super::super::utils::samples_to_vk(samples))
            })
            .fold(crate::types::SampleCounts::empty(), |set, samples| {
                set | samples.flag()
            })
    })
}

/// Subgroup size when fixed (min equals max) and compute subgroups can shuffle.
pub(in crate::backend::vulkan) fn query_subgroup_width(
    instance: &sys::Instance,
    handle: sys::PhysicalDevice,
) -> Option<std::num::NonZeroU32> {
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
    (shuffles && fixed)
        .then(|| std::num::NonZeroU32::new(subgroup.subgroupSize))
        .flatten()
}

/// Core limits plus Vulkan 1.1/1.2/1.3 properties in one
/// `vkGetPhysicalDeviceProperties2` chain; mesh and
/// acceleration-structure properties join the chain only when those
/// features will be enabled, since chaining an unsupported extension's
/// property struct is invalid.
pub(in crate::backend::vulkan) fn query_device_limits(
    instance: &sys::Instance,
    handle: sys::PhysicalDevice,
    properties: &sys::VkPhysicalDeviceProperties,
    features: &sys::VkPhysicalDeviceFeatures,
    rt_mesh: RtMeshFeatures,
) -> DeviceLimits {
    let mut props11 = sys::vk_struct!(sys::VkPhysicalDeviceVulkan11Properties {});
    let mut props12 = sys::vk_struct!(sys::VkPhysicalDeviceVulkan12Properties {});
    let mut props13 = sys::vk_struct!(sys::VkPhysicalDeviceVulkan13Properties {});
    let mut mesh_props = sys::vk_struct!(sys::VkPhysicalDeviceMeshShaderPropertiesEXT {});
    let mut accel_props =
        sys::vk_struct!(sys::VkPhysicalDeviceAccelerationStructurePropertiesKHR {});
    let enable_mesh = rt_mesh.mesh.mesh_shaders;
    let enable_accel = rt_mesh.ray_tracing.ray_query || rt_mesh.ray_tracing.pipelines;
    let mut chain_root = sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceProperties2 {  }); &mut props11, &mut props12, &mut props13);
    if enable_mesh {
        chain_root = chain_root.push(&mut mesh_props);
    }
    if enable_accel {
        chain_root = chain_root.push(&mut accel_props);
    }
    unsafe { instance.get_physical_device_properties2(handle, &mut chain_root) };
    DeviceLimits::from_properties(
        properties,
        features,
        &props11,
        &props12,
        &props13,
        enable_mesh.then_some(&mesh_props),
        enable_accel.then_some(&accel_props),
    )
}

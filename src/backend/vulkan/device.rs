//! Runtime management logic.

use super::types::{self, PhysicalDeviceInfo};
use super::{DeviceHandle, VulkanState};
use crate::backend::{AdapterInfo, BackendType};
use crate::checked::{CheckedAt, sat_u32};
use crate::sync::{MutexExt, RwLockExt};
use crate::types::DeviceType;
use anyhow::{Context, Result};
use ash::vk;
use ash::{ext, khr};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::CStr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

/// Enumerate available physical devices/adapters.
pub(super) fn enumerate(physical_devices: &[PhysicalDeviceInfo]) -> Vec<AdapterInfo> {
    physical_devices
        .iter()
        .map(|dev| {
            let name = unsafe { CStr::from_ptr(dev.properties.device_name.as_ptr()) };
            let device_type = match dev.properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => DeviceType::DiscreteGpu,
                vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceType::IntegratedGpu,
                vk::PhysicalDeviceType::CPU => DeviceType::Cpu,
                _ => DeviceType::Other,
            };

            let vendor = match dev.properties.vendor_id {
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
    instance: &ash::Instance,
    handle: vk::PhysicalDevice,
) -> RtMeshFeatures {
    let ext_names: std::collections::HashSet<String> =
        unsafe { instance.enumerate_device_extension_properties(handle) }
            .unwrap_or_default()
            .into_iter()
            .map(|ext| {
                unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }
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

    let mut as_feat = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut rq_feat = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut rtp_feat = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
    let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    if has_as {
        features2 = features2.push_next(&mut as_feat);
    }
    if has_rq {
        features2 = features2.push_next(&mut rq_feat);
    }
    if has_rtp {
        features2 = features2.push_next(&mut rtp_feat);
    }
    if has_mesh {
        features2 = features2.push_next(&mut mesh_feat);
    }
    unsafe {
        instance.get_physical_device_features2(handle, &mut features2);
    }

    let accel = has_as
        && as_feat.acceleration_structure == vk::TRUE
        && as_feat.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE;
    RtMeshFeatures {
        ray_tracing: RayTracingFeatures {
            ray_query: accel && has_rq && rq_feat.ray_query == vk::TRUE,
            pipelines: accel && has_rtp && rtp_feat.ray_tracing_pipeline == vk::TRUE,
        },
        mesh: MeshFeatures {
            mesh_shaders: has_mesh && mesh_feat.mesh_shader == vk::TRUE,
            amplification_shaders: has_mesh && mesh_feat.task_shader == vk::TRUE,
        },
    }
}

/// dma-buf と opaque fd 同期の取り込みに必要な 4 拡張が揃うか（unix のみ）。
pub(super) fn query_external_texture(instance: &ash::Instance, handle: vk::PhysicalDevice) -> bool {
    const REQUIRED: [&CStr; 4] = [
        khr::external_memory_fd::NAME,
        ext::external_memory_dma_buf::NAME,
        ext::image_drm_format_modifier::NAME,
        khr::external_semaphore_fd::NAME,
    ];
    if !cfg!(unix) {
        return false;
    }
    let available =
        unsafe { instance.enumerate_device_extension_properties(handle) }.unwrap_or_default();
    REQUIRED.iter().all(|required| {
        available.iter().any(|ext| {
            ext.extension_name_as_c_str()
                .is_ok_and(|name| name == *required)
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
    caps.storage_binding_range = u64::from(dev.properties.limits.max_storage_buffer_range);
    caps
}

/// Sample counts usable as a color attachment of each format alongside any depth buffer.
pub(super) fn query_sample_support(
    instance: &ash::Instance,
    handle: vk::PhysicalDevice,
) -> crate::types::SampleSupport {
    use crate::types::SampleCount;
    let limits = unsafe { instance.get_physical_device_properties(handle) }.limits;
    let depth = limits.framebuffer_depth_sample_counts & limits.framebuffer_stencil_sample_counts;
    crate::types::SampleSupport::probe(|format| {
        let color = unsafe {
            instance.get_physical_device_image_format_properties(
                handle,
                super::utils::format_to_vk(format),
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageCreateFlags::empty(),
            )
        }
        .map_or(vk::SampleCountFlags::TYPE_1, |properties| {
            properties.sample_counts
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
    instance: &ash::Instance,
    handle: vk::PhysicalDevice,
) -> Option<u32> {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut size_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut subgroup)
        .push_next(&mut size_control);
    unsafe { instance.get_physical_device_properties2(handle, &mut props2) };
    let shuffles = subgroup
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::SHUFFLE);
    let fixed = size_control.min_subgroup_size == subgroup.subgroup_size
        && size_control.max_subgroup_size == subgroup.subgroup_size;
    (shuffles && fixed && subgroup.subgroup_size > 0).then_some(subgroup.subgroup_size)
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
        .find(|(_, props)| props.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|(idx, _)| sat_u32(idx))
        .context("No graphics queue family found")?;

    let pdev_features = unsafe {
        state
            .instance
            .get_physical_device_features(physical_device_handle)
    };
    let enable_if_present = |bit: vk::Bool32, name: &'static str| -> vk::Bool32 {
        if bit == vk::FALSE {
            tracing::warn!(
                "{name} is not available. A shader that declares it is invalid here; Ngpu does not reject that module before dispatch"
            );
            vk::FALSE
        } else {
            vk::TRUE
        }
    };
    let mut supported_11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut supported_12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut supported_features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut supported_11)
        .push_next(&mut supported_12);
    unsafe {
        state
            .instance
            .get_physical_device_features2(physical_device_handle, &mut supported_features2);
    }
    let shader_float16 = supported_12.shader_float16 == vk::TRUE;
    let shader_int8 = supported_12.shader_int8 == vk::TRUE;
    let shader_draw_parameters = supported_11.shader_draw_parameters == vk::TRUE;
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
    let supports_sparse = physical_device.supports_sparse_buffer;
    debug_assert_eq!(
        supports_sparse,
        pdev_features.sparse_binding != 0 && pdev_features.sparse_residency_buffer != 0,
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
        unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }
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
            vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut supported_features2 =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut supported_compute_derivatives);
        unsafe {
            state
                .instance
                .get_physical_device_features2(physical_device_handle, &mut supported_features2);
        }
        supported_compute_derivatives.compute_derivative_group_quads != vk::FALSE
    } else {
        false
    };

    let sparse_queue_family_index = if supports_sparse {
        queue_families
            .iter()
            .enumerate()
            .find(|(_, props)| props.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
            .map(|(idx, _)| sat_u32(idx))
            .context("sparse features enabled but no queue family reports SPARSE_BINDING")?
    } else {
        queue_family_index
    };

    let dev_api = physical_device.properties.api_version;
    let dev_major = vk::api_version_major(dev_api);
    let dev_minor = vk::api_version_minor(dev_api);
    if dev_major < 1 || (dev_major == 1 && dev_minor < 4) {
        let name = unsafe { CStr::from_ptr(physical_device.properties.device_name.as_ptr()) };
        anyhow::bail!(
            "Adapter {} reports Vulkan {}.{}, but Ngpu requires 1.4+",
            name.to_string_lossy(),
            dev_major,
            dev_minor
        );
    }

    let mut vulkan_12_features = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        .descriptor_binding_partially_bound(true)
        .descriptor_binding_sampled_image_update_after_bind(true)
        .descriptor_binding_storage_buffer_update_after_bind(true)
        .descriptor_binding_storage_image_update_after_bind(true)
        .descriptor_binding_uniform_buffer_update_after_bind(true)
        .runtime_descriptor_array(true)
        .shader_storage_buffer_array_non_uniform_indexing(true)
        .shader_sampled_image_array_non_uniform_indexing(true)
        .shader_uniform_buffer_array_non_uniform_indexing(true)
        .shader_float16(shader_float16)
        .shader_int8(shader_int8);

    let enable_ray_query = physical_device.rt_mesh.ray_tracing.ray_query;
    let enable_rtp = physical_device.rt_mesh.ray_tracing.pipelines;
    let enable_mesh = physical_device.rt_mesh.mesh.mesh_shaders;
    let enable_amp = physical_device.rt_mesh.mesh.amplification_shaders;
    let enable_accel = enable_ray_query || enable_rtp;
    if enable_accel {
        vulkan_12_features = vulkan_12_features.buffer_device_address(true);
    }

    let mut vulkan_11_features = vk::PhysicalDeviceVulkan11Features::default()
        .shader_draw_parameters(shader_draw_parameters);

    let mut vulkan_13_features = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true);

    let mut pipeline_robustness_features =
        vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default().pipeline_robustness(true);

    let mut compute_derivatives_features =
        vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
            .compute_derivative_group_quads(true);

    let mut accel_structure_features =
        vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true)
            .descriptor_binding_acceleration_structure_update_after_bind(true);
    let mut ray_query_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
    let mut ray_tracing_pipeline_features =
        vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default().ray_tracing_pipeline(true);
    let mut mesh_shader_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .mesh_shader(true)
        .task_shader(enable_amp);

    let vertex_pipeline_stores = if pdev_features.vertex_pipeline_stores_and_atomics == vk::FALSE {
        tracing::warn!(
            "vertexPipelineStoresAndAtomics not available; vertex-stage image/buffer stores disabled"
        );
        vk::FALSE
    } else {
        vk::TRUE
    };
    let core_features = vk::PhysicalDeviceFeatures {
        vertex_pipeline_stores_and_atomics: vertex_pipeline_stores,
        fragment_stores_and_atomics: enable_if_present(
            pdev_features.fragment_stores_and_atomics,
            "fragmentStoresAndAtomics",
        ),
        shader_int16: enable_if_present(pdev_features.shader_int16, "shaderInt16"),
        shader_int64: enable_if_present(pdev_features.shader_int64, "shaderInt64"),
        independent_blend: enable_if_present(pdev_features.independent_blend, "independentBlend"),
        sparse_binding: if supports_sparse { vk::TRUE } else { vk::FALSE },
        sparse_residency_buffer: if supports_sparse { vk::TRUE } else { vk::FALSE },
        ..Default::default()
    };

    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .features(core_features)
        .push_next(&mut vulkan_11_features)
        .push_next(&mut vulkan_13_features)
        .push_next(&mut vulkan_12_features)
        .push_next(&mut pipeline_robustness_features);

    if supports_compute_derivative_quads {
        features2 = features2.push_next(&mut compute_derivatives_features);
    }
    if enable_accel {
        features2 = features2.push_next(&mut accel_structure_features);
    }
    if enable_ray_query {
        features2 = features2.push_next(&mut ray_query_features);
    }
    if enable_rtp {
        features2 = features2.push_next(&mut ray_tracing_pipeline_features);
    }
    if enable_mesh {
        features2 = features2.push_next(&mut mesh_shader_features);
    }

    let dedicated_compute_family = queue_families.iter().enumerate().find_map(|(idx, props)| {
        let has_compute = props.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let has_graphics = props.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        (has_compute && !has_graphics).then_some(sat_u32(idx))
    });

    let (
        compute_queue_family,
        compute_pool_size,
        graphics_family_queue_count,
        compute_queue_topology,
    ) = if let Some(cf) = dedicated_compute_family {
        let family_count = queue_families.at(cf as usize)?.queue_count;
        let n = family_count.clamp(1, types::MAX_CONTEXT_COMPUTE_QUEUES);
        (cf, n, 1u32, types::ComputeQueueTopology::Dedicated)
    } else {
        let available = queue_families.at(queue_family_index as usize)?.queue_count;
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
    let queue_create_infos: Vec<vk::DeviceQueueCreateInfo> = queue_family_counts
        .iter()
        .zip(&queue_priority_storage)
        .map(|((family, _), priorities)| {
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(*family)
                .queue_priorities(priorities)
        })
        .collect();
    let mut device_extensions = Vec::new();
    if available_device_exts.contains("VK_KHR_swapchain") {
        device_extensions.push(khr::swapchain::NAME.as_ptr());
    } else {
        tracing::warn!("VK_KHR_swapchain is not available; presentation is disabled");
    }
    device_extensions.push(khr::map_memory2::NAME.as_ptr());
    device_extensions.push(ext::pipeline_robustness::NAME.as_ptr());
    if supports_compute_derivative_quads && has_khr_compute_derivatives {
        device_extensions.push(KHR_COMPUTE_DERIVATIVES.as_ptr());
    }
    if supports_compute_derivative_quads && has_nv_compute_derivatives {
        device_extensions.push(NV_COMPUTE_DERIVATIVES.as_ptr());
    }
    if enable_accel {
        device_extensions.push(khr::deferred_host_operations::NAME.as_ptr());
        device_extensions.push(khr::acceleration_structure::NAME.as_ptr());
    }
    if enable_ray_query {
        device_extensions.push(khr::ray_query::NAME.as_ptr());
    }
    if enable_rtp {
        device_extensions.push(khr::ray_tracing_pipeline::NAME.as_ptr());
    }
    if enable_mesh {
        device_extensions.push(ext::mesh_shader::NAME.as_ptr());
    }
    if physical_device.external_texture {
        device_extensions.push(khr::external_memory_fd::NAME.as_ptr());
        device_extensions.push(ext::external_memory_dma_buf::NAME.as_ptr());
        device_extensions.push(ext::image_drm_format_modifier::NAME.as_ptr());
        device_extensions.push(khr::external_semaphore_fd::NAME.as_ptr());
    }

    let device_create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_create_infos)
        .enabled_extension_names(&device_extensions)
        .push_next(&mut features2);

    let device = {
        const ATTEMPTS: u32 = 6;
        let mut last_err: Option<vk::Result> = None;
        let mut created = None;
        for attempt in 0..ATTEMPTS {
            match unsafe {
                state
                    .instance
                    .create_device(physical_device_handle, &device_create_info, None)
            } {
                Ok(d) => {
                    created = Some(d);
                    break;
                }
                Err(e)
                    if e == vk::Result::ERROR_INITIALIZATION_FAILED && attempt + 1 < ATTEMPTS =>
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
                    return Err(e).context("Failed to create logical device");
                }
            }
        }
        created
            .ok_or_else(|| last_err.unwrap_or(vk::Result::ERROR_INITIALIZATION_FAILED))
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
        vk::Queue::default()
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

    let map_memory2_loader = ash::khr::map_memory2::Device::new(&state.instance, &device);

    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(queue_family_index)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

    let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
        .context("Failed to create command pool")?;

    let (
        bindless_descriptor_pool,
        bindless_descriptor_set_layout,
        bindless_descriptor_set,
        bindless_pipeline_layout,
    ) = {
        let mut binding_flags = vec![
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
        ];
        if enable_accel {
            binding_flags.push(
                vk::DescriptorBindingFlags::PARTIALLY_BOUND
                    | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            );
        }

        let mut binding_flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(types::bindless_bindings::STORAGE_BUFFERS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(types::MAX_BINDLESS_RESOURCES)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(types::bindless_bindings::UNIFORM_BUFFERS)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(types::MAX_BINDLESS_RESOURCES)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(types::bindless_bindings::SAMPLED_IMAGES)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(types::MAX_BINDLESS_RESOURCES)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(types::bindless_bindings::STORAGE_IMAGES)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(types::MAX_BINDLESS_RESOURCES)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(types::bindless_bindings::SAMPLERS)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(types::MAX_BINDLESS_RESOURCES)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];
        if enable_accel {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(types::bindless_bindings::ACCEL)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(types::MAX_BINDLESS_RESOURCES)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&bindings)
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .push_next(&mut binding_flags_info);

        let descriptor_set_layout =
            unsafe { device.create_descriptor_set_layout(&layout_info, None) }
                .context("Failed to create bindless descriptor set layout")?;

        let mut pool_sizes = vec![
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: types::MAX_BINDLESS_RESOURCES,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: types::MAX_BINDLESS_RESOURCES,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: types::MAX_BINDLESS_RESOURCES,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: types::MAX_BINDLESS_RESOURCES,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: types::MAX_BINDLESS_RESOURCES,
            },
        ];
        if enable_accel {
            pool_sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                descriptor_count: types::MAX_BINDLESS_RESOURCES,
            });
        }

        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(1)
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);

        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .context("Failed to create bindless descriptor pool")?;

        let set_layouts = [descriptor_set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&set_layouts);

        let descriptor_sets = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .context("Failed to allocate bindless descriptor set")?;

        let descriptor_set = *descriptor_sets.at(0)?;

        let layouts = [descriptor_set_layout];

        let slot_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: sat_u32(types::TOTAL_PUSH_BYTES),
        };

        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(std::slice::from_ref(&slot_range));

        let pipeline_layout = unsafe { device.create_pipeline_layout(&pipeline_layout_info, None) }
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
    let pipeline_cache_ci =
        vk::PipelineCacheCreateInfo::default().initial_data(&initial_pipeline_cache_bytes);
    let pipeline_cache = unsafe { device.create_pipeline_cache(&pipeline_cache_ci, None) }
        .context("Failed to create VkPipelineCache")?;

    let handle = state.next_device_handle;
    state.next_device_handle += 1;

    let accel_khr = if enable_accel {
        Some(ash::khr::acceleration_structure::Device::new(
            &state.instance,
            &device,
        ))
    } else {
        None
    };
    let rtp_khr = if enable_rtp {
        Some(ash::khr::ray_tracing_pipeline::Device::new(
            &state.instance,
            &device,
        ))
    } else {
        None
    };
    let mesh_ext = if enable_mesh {
        Some(ash::ext::mesh_shader::Device::new(&state.instance, &device))
    } else {
        None
    };
    let (
        rt_shader_group_handle_size,
        rt_shader_group_handle_alignment,
        rt_shader_group_base_alignment,
    ) = if enable_rtp {
        let mut rtp_props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut rtp_props);
        unsafe {
            state
                .instance
                .get_physical_device_properties2(physical_device_handle, &mut props2);
        }
        (
            rtp_props.shader_group_handle_size,
            rtp_props.shader_group_handle_alignment.max(1),
            rtp_props.shader_group_base_alignment.max(1),
        )
    } else {
        (0, 1, 1)
    };

    state.devices.insert(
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
            has_swapchain: available_device_exts.contains("VK_KHR_swapchain"),
            map_memory2: map_memory2_loader,
            rt_mesh: physical_device.rt_mesh,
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
                physical_device.properties.limits.max_storage_buffer_range,
            )),
            bindless_pipeline_layout,
            descriptors: Arc::new(Mutex::new(types::DescriptorRegistry::new())),
            deletion_queue: Mutex::new(types::DeviceDeletionQueue::new()),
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
    if let Some(ld) = state.devices.get(&handle).cloned() {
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
    let mut timeline_sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let timeline_sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut timeline_sem_type);
    let timeline_semaphore = unsafe { ld.device.create_semaphore(&timeline_sem_ci, None) }
        .context("Failed to create device-owner Vulkan timeline semaphore")?;

    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(ld.queue_family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let command_pool = unsafe { ld.device.create_command_pool(&pool_info, None) }
        .context("Failed to create device-owner command pool")?;

    let owner_id = state.next_context_id;
    state.next_context_id = state.next_context_id.saturating_add(1);

    state.contexts.write_unpoisoned().insert(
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
    state.device_owner_handles.insert(device_handle, owner_id);
    Ok(())
}

/// Destroy a logical device and all resources associated with it.
#[expect(clippy::too_many_lines)]
pub(super) fn destroy(state: &mut VulkanState, device_handle: DeviceHandle) {
    let device_owner = state.device_owner_handles.remove(&device_handle);
    tracing::info!(
        %device_handle,
        global_devices = state.devices.len(),
        buffers = state.buffers.read_unpoisoned().entries.len(),
        shaders = state.shaders.read_unpoisoned().entries.len(),
        graphics_pipelines = state.pipelines.read_unpoisoned().entries.len(),
        compute_pipelines = state.compute_pipelines.read_unpoisoned().entries.len(),
        render_targets = state.render_targets.read_unpoisoned().entries.len(),
        textures = state.textures.read_unpoisoned().entries.len(),
        samplers = state.samplers.read_unpoisoned().entries.len(),
        "destroying Vulkan device"
    );
    if let Some(logical_device) = state.devices.remove(&device_handle) {
        let wait_result = logical_device.synchronized_device_wait_idle();

        if !matches!(wait_result, Err(vk::Result::ERROR_DEVICE_LOST))
            && let Some(ft) = logical_device.legacy_frame_table.lock_unpoisoned().take()
        {
            super::frame_table::destroy_context(state, &logical_device, &ft);
        }

        unsafe {
            if matches!(wait_result, Err(vk::Result::ERROR_DEVICE_LOST)) {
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
                    .buffers
                    .write_unpoisoned()
                    .entries
                    .retain(|_, b| b.device_handle != device_handle);
                state
                    .shaders
                    .write_unpoisoned()
                    .entries
                    .retain(|_, s| s.device_handle != device_handle);
                state
                    .pipelines
                    .write_unpoisoned()
                    .entries
                    .retain(|_, p| p.device_handle != device_handle);
                state
                    .compute_pipelines
                    .write_unpoisoned()
                    .entries
                    .retain(|_, p| p.device_handle != device_handle);
                state
                    .render_targets
                    .write_unpoisoned()
                    .entries
                    .retain(|_, t| t.device_handle != device_handle);
                state
                    .textures
                    .write_unpoisoned()
                    .entries
                    .retain(|_, t| t.device_handle != device_handle);
                state
                    .samplers
                    .write_unpoisoned()
                    .entries
                    .retain(|_, s| s.device_handle != device_handle);
                state
                    .compute_fence_pool
                    .lock_unpoisoned()
                    .retain(|_, (dh, _, _)| *dh != device_handle);
                state
                    .contexts
                    .write_unpoisoned()
                    .retain(|_, sc| sc.lock_unpoisoned().device != device_handle);
                logical_device.device.destroy_device(None);
                return;
            }

            logical_device.flush_deletion_queue();

            if let Some(owner) = device_owner {
                super::context::destroy_device_owner(state, &logical_device, owner);
            }

            let ctx_keys: Vec<_> = state
                .contexts
                .read_unpoisoned()
                .iter()
                .filter(|(_, sc)| sc.lock_unpoisoned().device == device_handle)
                .map(|(k, _)| *k)
                .collect();
            for key in ctx_keys {
                let value = state.contexts.write_unpoisoned().remove(&key);
                if let Some(sc_arc) = value {
                    let mut sc = sc_arc.lock_unpoisoned();
                    sc.staging_belt.destroy_all(&logical_device);
                    sc.texture_staging_pool.destroy_all(&logical_device);
                }
            }

            let buffer_handles: Vec<_> = state
                .buffers
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, b)| b.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();

            for handle in buffer_handles {
                if let Some(buffer) = state.buffers.write_unpoisoned().entries.remove(&handle)
                    && !buffer.state.contains(super::types::BufferStateFlags::VIEW)
                {
                    logical_device.device.destroy_buffer(buffer.buffer, None);
                    logical_device.device.free_memory(buffer.memory, None);
                    if let Some(staging) = buffer.staging_buffer {
                        logical_device.device.destroy_buffer(staging, None);
                    }
                    if let Some(staging_mem) = buffer.staging_memory {
                        logical_device.device.free_memory(staging_mem, None);
                    }
                }
            }

            let shader_handles: Vec<_> = state
                .shaders
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in shader_handles {
                let value = state.shaders.write_unpoisoned().entries.remove(&handle);
                if let Some(shader) = value {
                    if let Some(module) = shader.vertex_module {
                        logical_device.device.destroy_shader_module(module, None);
                    }
                    if let Some(module) = shader.fragment_module {
                        logical_device.device.destroy_shader_module(module, None);
                    }
                    if let Some(module) = shader.compute_module {
                        logical_device.device.destroy_shader_module(module, None);
                    }
                }
            }

            let pipeline_handles: Vec<_> = state
                .pipelines
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, p)| p.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in pipeline_handles {
                let value = state.pipelines.write_unpoisoned().entries.remove(&handle);
                if let Some(pipeline) = value {
                    if pipeline.pipeline != vk::Pipeline::null() {
                        logical_device
                            .device
                            .destroy_pipeline(pipeline.pipeline, None);
                    }
                    if pipeline.owns_layout && pipeline.layout != vk::PipelineLayout::null() {
                        logical_device
                            .device
                            .destroy_pipeline_layout(pipeline.layout, None);
                    }
                }
            }

            let compute_pipeline_handles: Vec<_> = state
                .compute_pipelines
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, p)| p.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in compute_pipeline_handles {
                let value = state
                    .compute_pipelines
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(pipeline) = value {
                    if pipeline.pipeline != vk::Pipeline::null() {
                        logical_device
                            .device
                            .destroy_pipeline(pipeline.pipeline, None);
                    }
                    if pipeline.owns_layout && pipeline.layout != vk::PipelineLayout::null() {
                        logical_device
                            .device
                            .destroy_pipeline_layout(pipeline.layout, None);
                    }
                }
            }

            let pipeline_cache_disk_path = dirs::cache_dir().map(|d| {
                d.join("ngpu")
                    .join(format!("pipeline_cache_{}.bin", logical_device.adapter_id))
            });
            if logical_device.pipeline_cache != vk::PipelineCache::null() {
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
                    .destroy_pipeline_cache(logical_device.pipeline_cache, None);
            }

            let target_handles: Vec<_> = state
                .render_targets
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, t)| t.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in target_handles {
                let value = state
                    .render_targets
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(target) = value {
                    if let Some(depth_view) = target.depth_view {
                        logical_device.device.destroy_image_view(depth_view, None);
                    }
                    if let Some(depth_image) = target.depth_image {
                        logical_device.device.destroy_image(depth_image, None);
                    }
                    if let Some(depth_memory) = target.depth_memory {
                        logical_device.device.free_memory(depth_memory, None);
                    }
                }
            }

            let surface_handles: Vec<_> = state
                .surfaces
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in surface_handles {
                super::surface::destroy_with_logical_device(
                    &state.entry,
                    &state.instance,
                    &logical_device,
                    &state.devices,
                    &mut state.surfaces,
                    &state.textures,
                    handle,
                    true,
                );
            }

            let texture_handles: Vec<_> = state
                .textures
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, t)| t.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in texture_handles {
                let value = state.textures.write_unpoisoned().entries.remove(&handle);
                if let Some(texture) = value {
                    texture.views.destroy_all(&logical_device.device);
                    logical_device.device.destroy_image(texture.image, None);
                    logical_device.device.free_memory(texture.memory, None);
                    if let Some(staging_buffer) = texture.staging_buffer {
                        logical_device.device.destroy_buffer(staging_buffer, None);
                    }
                    if let Some(staging_memory) = texture.staging_memory {
                        logical_device.device.free_memory(staging_memory, None);
                    }
                }
            }

            let accel_handles: Vec<_> = state
                .accels
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, a)| a.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in accel_handles {
                let value = state.accels.write_unpoisoned().entries.remove(&handle);
                if let Some(accel) = value {
                    if let Some(khr) = logical_device.accel_khr.as_ref() {
                        khr.destroy_acceleration_structure(accel.as_handle, None);
                    }
                    logical_device.device.destroy_buffer(accel.buffer, None);
                    logical_device.device.free_memory(accel.memory, None);
                    logical_device.device.destroy_buffer(accel.scratch, None);
                    logical_device
                        .device
                        .free_memory(accel.scratch_memory, None);
                }
            }

            let sampler_handles: Vec<_> = state
                .samplers
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in sampler_handles {
                let value = state.samplers.write_unpoisoned().entries.remove(&handle);
                if let Some(sampler) = value {
                    logical_device.device.destroy_sampler(sampler.sampler, None);
                }
            }

            let fence_tokens: Vec<u64> = state
                .compute_fence_pool
                .lock_unpoisoned()
                .iter()
                .filter(|(_, (dh, _, _))| *dh == device_handle)
                .map(|(tok, _)| *tok)
                .collect();
            let mut fence_pool = state.compute_fence_pool.lock_unpoisoned();
            for tok in fence_tokens {
                if let Some((_, fence, cmd_buf)) = fence_pool.remove(&tok) {
                    if let Some(cb) = cmd_buf {
                        logical_device.free_device_cmd_buffers_now(&[cb]);
                    }
                    logical_device.device.destroy_fence(fence, None);
                }
            }

            if let Some(pipeline_layout) = logical_device.bindless_pipeline_layout {
                logical_device
                    .device
                    .destroy_pipeline_layout(pipeline_layout, None);
            }
            if let Some(pool) = logical_device.bindless_descriptor_pool {
                logical_device.device.destroy_descriptor_pool(pool, None);
            }
            if let Some(layout) = logical_device.bindless_descriptor_set_layout {
                logical_device
                    .device
                    .destroy_descriptor_set_layout(layout, None);
            }

            logical_device
                .free_device_cmd_buffers
                .lock_unpoisoned()
                .clear();
            logical_device
                .device
                .destroy_command_pool(logical_device.command_pool, None);

            logical_device.device.destroy_device(None);
        }
        tracing::info!(%device_handle, "destroyed Vulkan device");
    }
}

/// Check if a device handle is valid.
pub(super) fn is_valid(state: &VulkanState, device_handle: DeviceHandle) -> bool {
    state.devices.contains_key(&device_handle)
}

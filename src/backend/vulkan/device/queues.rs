use super::super::types;
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use anyhow::Result;
use std::collections::HashSet;
use std::ffi::{CStr, c_char};

pub(super) struct QueuePlan {
    pub(super) compute_queue_family: u32,
    pub(super) compute_pool_size: u32,
    pub(super) compute_queue_topology: types::ComputeQueueTopology,
    pub(super) queue_priority_storage: Vec<Vec<f32>>,
    pub(super) queue_create_infos: Vec<sys::VkDeviceQueueCreateInfo>,
    pub(super) device_extensions: Vec<*const c_char>,
}

#[derive(Clone, Copy)]
#[expect(clippy::struct_excessive_bools)]
pub(super) struct QueuePlanParams<'a> {
    pub(super) queue_families: &'a [sys::VkQueueFamilyProperties],
    pub(super) queue_family_index: u32,
    pub(super) supports_sparse: bool,
    pub(super) sparse_queue_family_index: u32,
    pub(super) available_device_exts: &'a HashSet<String>,
    pub(super) supports_compute_derivative_quads: bool,
    pub(super) has_khr_compute_derivatives: bool,
    pub(super) has_nv_compute_derivatives: bool,
    pub(super) enable_accel: bool,
    pub(super) enable_ray_query: bool,
    pub(super) enable_rtp: bool,
    pub(super) enable_mesh: bool,
    pub(super) external_texture: bool,
}

#[expect(clippy::too_many_lines)]
pub(super) fn plan(params: QueuePlanParams<'_>) -> Result<QueuePlan> {
    const NV_COMPUTE_DERIVATIVES: &CStr = c"VK_NV_compute_shader_derivatives";
    const KHR_COMPUTE_DERIVATIVES: &CStr = c"VK_KHR_compute_shader_derivatives";
    let QueuePlanParams {
        queue_families,
        queue_family_index,
        supports_sparse,
        sparse_queue_family_index,
        available_device_exts,
        supports_compute_derivative_quads,
        has_khr_compute_derivatives,
        has_nv_compute_derivatives,
        enable_accel,
        enable_ray_query,
        enable_rtp,
        enable_mesh,
        external_texture,
    } = params;
    let dedicated_compute_family = queue_families.iter().enumerate().find_map(|(idx, props)| {
        let has_compute =
            sys::QueueFlags::from_raw(props.queueFlags).contains(sys::QueueFlags::COMPUTE);
        let has_graphics =
            sys::QueueFlags::from_raw(props.queueFlags).contains(sys::QueueFlags::GRAPHICS);
        (has_compute && !has_graphics).then_some(sat_u32(idx))
    });

    // Every queue the family reports is requested; there is no
    // artificial pool cap. Contexts beyond the queue count share a
    // queue (and its submit lock) instead of failing creation.
    let (
        compute_queue_family,
        compute_pool_size,
        graphics_family_queue_count,
        compute_queue_topology,
    ) = if let Some(cf) = dedicated_compute_family {
        let family_count = queue_families.at(cf as usize)?.queueCount;
        anyhow::ensure!(
            family_count > 0,
            "dedicated compute queue family {cf} reports queueCount 0"
        );
        (
            cf,
            family_count,
            1u32,
            types::ComputeQueueTopology::Dedicated,
        )
    } else {
        let available = queue_families.at(queue_family_index as usize)?.queueCount;
        let spare = available.saturating_sub(1);
        if spare == 0 {
            (
                queue_family_index,
                1u32,
                1u32,
                types::ComputeQueueTopology::SharedWithGraphics,
            )
        } else {
            (
                queue_family_index,
                spare,
                1 + spare,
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
    // Devices are 1.4+, but a pre-1.4 loader/validation layer cannot surface
    // the core `vkMapMemory2` name; enabling the promoted extension when
    // advertised lets the identical KHR alias resolve instead.
    if available_device_exts.contains("VK_KHR_map_memory2") {
        device_extensions.push(c"VK_KHR_map_memory2".as_ptr());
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
    if external_texture {
        device_extensions.push(c"VK_KHR_external_memory_fd".as_ptr());
        device_extensions.push(c"VK_EXT_external_memory_dma_buf".as_ptr());
        device_extensions.push(c"VK_EXT_image_drm_format_modifier".as_ptr());
        device_extensions.push(c"VK_KHR_external_semaphore_fd".as_ptr());
    }

    Ok(QueuePlan {
        compute_queue_family,
        compute_pool_size,
        compute_queue_topology,
        queue_priority_storage,
        queue_create_infos,
        device_extensions,
    })
}

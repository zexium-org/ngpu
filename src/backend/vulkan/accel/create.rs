use super::super::types::{self, AccelState, VulkanState};
use super::super::{AccelerationStructureHandle, DeviceHandle};
use super::common::{
    AccelUpload, CreatedGeometry, create_geometry, create_gpu_buffer, query_build_sizes,
    write_accel_descriptor,
};
use crate::backend::GpuAccelCreate;
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

/// Validated `(acceleration structure size, padded scratch size)`: the
/// count is checked against the device primitive/instance ceiling
/// before the build-size query, and the scratch size carries alignment
/// padding so the build can align the scratch address up to
/// `minAccelerationStructureScratchOffsetAlignment` (record side adds
/// the offset) without running past the buffer.
fn validated_sizes(
    ld: &types::LogicalDevice,
    accel_khr: &sys::ext::AccelerationStructure,
    desc: &GpuAccelCreate,
) -> Result<(CreatedGeometry, u64, u64)> {
    let created = create_geometry(desc);
    let top_level = created.ty
        == sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    ld.limits
        .validate_accel_count(top_level, created.max_primitives)?;
    let size_info = query_build_sizes(accel_khr, created.ty, created.geom, created.max_primitives)?;
    Ok((
        created,
        size_info.accelerationStructureSize.max(256),
        ld.limits
            .padded_scratch_size(size_info.buildScratchSize.max(256)),
    ))
}

/// Scratch buffer for the build; destroys the AS buffer/memory pair on
/// failure so `create` has no partial-allocation leak.
fn create_scratch_buffer(
    state: &VulkanState,
    ld: &types::LogicalDevice,
    scratch_size: u64,
    buffer: sys::Buffer,
    memory: sys::DeviceMemory,
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    create_gpu_buffer(
        &state.instance,
        ld,
        scratch_size,
        sys::BufferUsage::STORAGE_BUFFER | sys::BufferUsage::SHADER_DEVICE_ADDRESS,
    )
    .inspect_err(|_| unsafe {
        ld.device.destroy_buffer(buffer);
        ld.device.free_memory(memory);
    })
}

pub(in crate::backend::vulkan) fn create(
    state: &VulkanState,
    device_handle: DeviceHandle,
    desc: &GpuAccelCreate,
) -> Result<AccelerationStructureHandle> {
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let accel_khr = ld
        .accel_khr
        .as_ref()
        .context("Vulkan device has no acceleration structures")?;

    let (created, as_size, scratch_size) = validated_sizes(&ld, accel_khr, desc)?;
    let ty = created.ty;
    let (buffer, memory) = create_gpu_buffer(
        &state.instance,
        &ld,
        as_size,
        sys::BufferUsage::ACCELERATION_STRUCTURE_STORAGE_KHR
            | sys::BufferUsage::SHADER_DEVICE_ADDRESS
            | sys::BufferUsage::STORAGE_BUFFER,
    )?;
    let (scratch, scratch_memory) =
        create_scratch_buffer(state, &ld, scratch_size, buffer, memory)?;

    let create_info = sys::vk_struct!(sys::VkAccelerationStructureCreateInfoKHR {
        buffer: buffer.raw(),
        size: as_size,
        r#type: ty
    });
    let as_handle = match unsafe { accel_khr.create_acceleration_structure(&create_info) }
        .context("vkCreateAccelerationStructureKHR")
    {
        Ok(handle) => handle,
        Err(error) => {
            unsafe {
                ld.device.destroy_buffer(buffer);
                ld.device.free_memory(memory);
                ld.device.destroy_buffer(scratch);
                ld.device.free_memory(scratch_memory);
            }
            return Err(error);
        }
    };

    let handle = state.resources.accels.write_unpoisoned().alloc_handle();
    let bindless_index =
        if ty == sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR {
            match ld.resource_registry.register_accel(handle) {
                Ok(index) => {
                    write_accel_descriptor(&ld, as_handle, index);
                    Some(index)
                }
                Err(error) => {
                    unsafe {
                        accel_khr.destroy_acceleration_structure(as_handle);
                        ld.device.destroy_buffer(buffer);
                        ld.device.free_memory(memory);
                        ld.device.destroy_buffer(scratch);
                        ld.device.free_memory(scratch_memory);
                    }
                    return Err(error);
                }
            }
        } else {
            None
        };

    let device_address = {
        let info = sys::vk_struct!(sys::VkAccelerationStructureDeviceAddressInfoKHR {
            accelerationStructure: as_handle.raw()
        });
        unsafe { accel_khr.get_acceleration_structure_device_address(&info) }
    };

    state.resources.accels.write_unpoisoned().entries.insert(
        handle,
        AccelState {
            device_handle,
            kind: ty,
            buffer,
            memory,
            as_handle,
            device_address,
            bindless_index,
            scratch,
            scratch_memory,
            max_primitives: created.max_primitives,
            max_vertices: created.max_vertices,
            vertex_stride: created.vertex_stride,
            estimated_bytes: as_size.saturating_add(scratch_size),
        },
    );
    Ok(handle)
}

pub(in crate::backend::vulkan) fn destroy(
    state: &VulkanState,
    handle: AccelerationStructureHandle,
) {
    let Some(accel) = state
        .resources
        .accels
        .write_unpoisoned()
        .entries
        .remove(&handle)
    else {
        return;
    };
    let Some(ld) = state.devices.logical.get(&accel.device_handle) else {
        return;
    };
    let ctx_h = super::super::context::destroy_attribution_context(state, accel.device_handle);
    let base = super::super::context::reclamation_requirements(state, accel.device_handle, ctx_h);
    let requirements = {
        let registry = ld.descriptors.lock_unpoisoned();
        registry.bindless_retirement_requirements_for_accel(handle, base)
    };
    ld.deletion_queue.lock_unpoisoned().queue_sized(
        requirements,
        types::PendingDeletion::Accel {
            accel_handle: handle,
            as_handle: accel.as_handle,
            buffer: accel.buffer,
            memory: accel.memory,
            scratch: accel.scratch,
            scratch_memory: accel.scratch_memory,
        },
        accel.estimated_bytes,
    );
}

pub(in crate::backend::vulkan) fn bindless_index(
    state: &VulkanState,
    handle: AccelerationStructureHandle,
) -> Option<u32> {
    state
        .resources
        .accels
        .read_unpoisoned()
        .entries
        .get(&handle)
        .and_then(|a| a.bindless_index)
}

pub(in crate::backend::vulkan) fn queue_uploads(
    scope: &super::super::submit_session::VulkanSubmitScope<'_>,
    signal_value: u64,
    uploads: Vec<AccelUpload>,
) {
    if uploads.is_empty() {
        return;
    }
    let mut sc = scope.sc.lock_unpoisoned();
    for (buffer, memory) in uploads {
        sc.deletion_queue.queue(
            signal_value,
            types::PendingDeletion::ReplacedBufferGpu {
                buffer,
                memory,
                staging_buffer: None,
                staging_memory: None,
            },
        );
    }
}

use super::super::types::{self, LogicalDevice};
use crate::backend::GpuAccelCreate;
use crate::backend::vulkan::sys;
use anyhow::{Context, Result};

pub(in crate::backend::vulkan) type AccelUpload = (sys::Buffer, sys::DeviceMemory);

pub(super) fn buffer_device_address(
    device: &sys::Device,
    buffer: sys::Buffer,
) -> sys::VkDeviceAddress {
    let info = sys::vk_struct!(sys::VkBufferDeviceAddressInfo {
        buffer: buffer.raw()
    });
    unsafe { device.get_buffer_device_address(&info) }
}

pub(super) fn alloc_device_address_memory(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    mem_requirements: sys::VkMemoryRequirements,
    property_flags: sys::MemoryProperty,
) -> Result<sys::DeviceMemory> {
    let memory_type = super::super::utils::find_memory_type(
        instance,
        ld.physical_device,
        mem_requirements.memoryTypeBits,
        property_flags,
    )
    .context("accel: no memory type")?;
    let mut flags = sys::vk_struct!(sys::VkMemoryAllocateFlagsInfo {
        flags: sys::MemoryAllocate::DEVICE_ADDRESS.bits()
    });
    let alloc_info = sys::chain!(sys::vk_struct!(sys::VkMemoryAllocateInfo { allocationSize: mem_requirements.size, memoryTypeIndex: memory_type }); &mut flags);
    unsafe { ld.device.allocate_memory(&alloc_info) }.context("accel: allocate_memory")
}

pub(super) fn create_gpu_buffer(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    size: u64,
    usage: sys::BufferUsage,
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    ld.limits.validate_buffer(size.max(1), size.max(1), false)?;
    let qf = ld.concurrent_queue_families();
    let buffer_info = super::super::utils::with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size.max(1),
            usage: usage.bits()
        }),
        qf.as_ref(),
    );
    let buffer =
        unsafe { ld.device.create_buffer(&buffer_info) }.context("accel: create_buffer")?;
    let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let bound = (|| -> Result<sys::DeviceMemory> {
        let memory =
            alloc_device_address_memory(instance, ld, req, sys::MemoryProperty::DEVICE_LOCAL)?;
        if let Err(error) = unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe { ld.device.free_memory(memory) };
            return Err(anyhow::Error::from(error).context("accel: bind_buffer_memory"));
        }
        Ok(memory)
    })();
    match bound {
        Ok(memory) => Ok((buffer, memory)),
        Err(error) => {
            unsafe { ld.device.destroy_buffer(buffer) };
            Err(error)
        }
    }
}

pub(super) fn write_accel_descriptor(
    ld: &LogicalDevice,
    as_handle: sys::AccelerationStructureHandle,
    index: u32,
) {
    let Some(set) = ld.bindless_descriptor_set else {
        return;
    };
    let handles = [as_handle];
    let mut as_info = sys::vk_struct!(sys::VkWriteDescriptorSetAccelerationStructureKHR {
        accelerationStructureCount: sys::slice_len(&handles),
        pAccelerationStructures: sys::slice_ptr(&handles).cast()
    });
    let write = sys::chain!(sys::vk_struct!(sys::VkWriteDescriptorSet { dstSet: set.raw(), dstBinding: types::bindless_bindings::ACCEL, dstArrayElement: index, descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, descriptorCount: 1 }); &mut as_info);
    unsafe {
        ld.device
            .update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// Creation geometry plus the ceilings the build is later checked
/// against (`max_vertices`/`vertex_stride` are `0` for a TLAS).
pub(super) struct CreatedGeometry {
    pub ty: sys::VkAccelerationStructureTypeKHR,
    pub geom: sys::VkAccelerationStructureGeometryKHR,
    pub max_primitives: u32,
    pub max_vertices: u32,
    pub vertex_stride: u32,
}

pub(super) fn create_geometry(desc: &GpuAccelCreate) -> CreatedGeometry {
    match *desc {
        GpuAccelCreate::BlasTriangles {
            max_triangles,
            max_vertices,
            vertex_stride,
        } => {
            let triangles = sys::vk_struct!(sys::VkAccelerationStructureGeometryTrianglesDataKHR {
                vertexFormat: sys::VkFormat::FORMAT_R32G32B32_SFLOAT,
                vertexStride: u64::from(vertex_stride),
                maxVertex: max_vertices.saturating_sub(1),
                indexType: sys::VkIndexType::INDEX_TYPE_UINT32
            });
            let geom = sys::vk_struct!(sys::VkAccelerationStructureGeometryKHR {
                geometryType: sys::VkGeometryTypeKHR::GEOMETRY_TYPE_TRIANGLES_KHR,
                geometry: sys::VkAccelerationStructureGeometryDataKHR { triangles },
                flags: sys::GeometryFlags::OPAQUE.bits()
            });
            CreatedGeometry {
                ty: sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                geom,
                max_primitives: max_triangles,
                max_vertices,
                vertex_stride,
            }
        }
        GpuAccelCreate::Tlas { max_instances } => {
            let instances = sys::vk_struct!(sys::VkAccelerationStructureGeometryInstancesDataKHR {
                arrayOfPointers: 0
            });
            let geom = sys::vk_struct!(sys::VkAccelerationStructureGeometryKHR {
                geometryType: sys::VkGeometryTypeKHR::GEOMETRY_TYPE_INSTANCES_KHR,
                geometry: sys::VkAccelerationStructureGeometryDataKHR { instances }
            });
            CreatedGeometry {
                ty: sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                geom,
                max_primitives: max_instances,
                max_vertices: 0,
                vertex_stride: 0,
            }
        }
    }
}

pub(super) fn query_build_sizes(
    accel_khr: &sys::ext::AccelerationStructure,
    ty: sys::VkAccelerationStructureTypeKHR,
    geom: sys::VkAccelerationStructureGeometryKHR,
    max_primitives: u32,
) -> Result<sys::VkAccelerationStructureBuildSizesInfoKHR> {
    let geoms = [geom];
    let max_prim = [max_primitives];
    let build_info = sys::vk_struct!(sys::VkAccelerationStructureBuildGeometryInfoKHR {
        r#type: ty,
        flags: sys::BuildAccelerationStructureFlags::PREFER_FAST_TRACE.bits(),
        mode: sys::VkBuildAccelerationStructureModeKHR::BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        geometryCount: sys::slice_len(&geoms),
        pGeometries: sys::slice_ptr(&geoms)
    });
    let mut size_info = sys::vk_struct!(sys::VkAccelerationStructureBuildSizesInfoKHR {});
    unsafe {
        accel_khr.get_acceleration_structure_build_sizes(
            sys::VkAccelerationStructureBuildTypeKHR::ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &build_info,
            &max_prim,
            &mut size_info,
        )?;
    }
    Ok(size_info)
}

pub(super) fn create_host_upload(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    bytes: &[u8],
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let size = bytes.len() as u64;
    let qf = ld.concurrent_queue_families();
    let buffer_info = super::super::utils::with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size.max(1),
            usage: (sys::BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | sys::BufferUsage::SHADER_DEVICE_ADDRESS
                | sys::BufferUsage::TRANSFER_DST)
                .bits()
        }),
        qf.as_ref(),
    );
    let buffer = unsafe { ld.device.create_buffer(&buffer_info) }?;
    let filled = (|| -> Result<sys::DeviceMemory> {
        let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
        let memory = alloc_device_address_memory(
            instance,
            ld,
            req,
            sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
        )?;
        let mut mapped = false;
        let written = (|| -> Result<()> {
            unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }?;
            let ptr = unsafe { ld.map_memory2(memory, 0, size.max(1)) }?;
            mapped = true;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                ld.unmap_memory2(memory)?;
            }
            mapped = false;
            Ok(())
        })();
        match written {
            Ok(()) => Ok(memory),
            Err(error) => {
                unsafe {
                    if mapped {
                        let _ = ld.unmap_memory2(memory);
                    }
                    ld.device.free_memory(memory);
                }
                Err(error)
            }
        }
    })();
    match filled {
        Ok(memory) => Ok((buffer, memory)),
        Err(error) => {
            unsafe { ld.device.destroy_buffer(buffer) };
            Err(error)
        }
    }
}

/// 64-byte `VkAccelerationStructureInstanceKHR`, built field by field (native endian):
/// row-major 3x4 transform, `customIndex:24 | mask:8`, `sbtRecordOffset:24 | flags:8`, AS address.
pub(super) fn instance_bytes(
    transform: &[f32; 12],
    custom_index: u32,
    mask: u8,
    flags: u8,
    blas_address: u64,
) -> Result<[u8; 64]> {
    anyhow::ensure!(
        custom_index < 1 << 24,
        "instance custom index {custom_index} exceeds 24 bits"
    );
    let mut bytes = [0u8; 64];
    for (chunk, value) in bytes[..48].as_chunks_mut::<4>().0.iter_mut().zip(transform) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
    let custom_and_mask = custom_index | (u32::from(mask) << 24);
    let offset_and_flags = u32::from(flags) << 24;
    bytes[48..52].copy_from_slice(&custom_and_mask.to_ne_bytes());
    bytes[52..56].copy_from_slice(&offset_and_flags.to_ne_bytes());
    bytes[56..].copy_from_slice(&blas_address.to_ne_bytes());
    Ok(bytes)
}

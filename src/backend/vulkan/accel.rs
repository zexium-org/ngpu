//! Vulkan acceleration structures and `vkCmdBuildAccelerationStructuresKHR`.

use super::types::{self, AccelState, LogicalDevice, VulkanState};
use super::{AccelerationStructureHandle, DeviceHandle};
use crate::backend::vulkan::sys;
use crate::backend::{AccelBuildCommand, AccelInstanceRecord, BufferHandle, GpuAccelCreate};
use crate::checked::sat_u32;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

fn buffer_device_address(device: &sys::Device, buffer: sys::Buffer) -> sys::VkDeviceAddress {
    let info = sys::vk_struct!(sys::VkBufferDeviceAddressInfo {
        buffer: buffer.raw()
    });
    unsafe { device.get_buffer_device_address(&info) }
}

fn alloc_device_address_memory(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    mem_requirements: sys::VkMemoryRequirements,
    property_flags: sys::MemoryProperty,
) -> Result<sys::DeviceMemory> {
    let memory_type = super::utils::find_memory_type(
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

fn create_gpu_buffer(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    size: u64,
    usage: sys::BufferUsage,
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let qf = ld.concurrent_queue_families();
    let buffer_info = super::utils::with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size.max(1),
            usage: usage.bits()
        }),
        qf.as_ref(),
    );
    let buffer =
        unsafe { ld.device.create_buffer(&buffer_info) }.context("accel: create_buffer")?;
    let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory = alloc_device_address_memory(instance, ld, req, sys::MemoryProperty::DEVICE_LOCAL)?;
    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
        .context("accel: bind_buffer_memory")?;
    Ok((buffer, memory))
}

fn write_accel_descriptor(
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

/// 作成記述子から AS 種別・ジオメトリ・最大プリミティブ数を導出する。
fn create_geometry(
    desc: &GpuAccelCreate,
) -> (
    sys::VkAccelerationStructureTypeKHR,
    sys::VkAccelerationStructureGeometryKHR,
    u32,
) {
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
                geometry: sys::VkAccelerationStructureGeometryDataKHR {
                    triangles: triangles
                },
                flags: sys::GeometryFlags::OPAQUE.bits()
            });
            (
                sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                geom,
                max_triangles,
            )
        }
        GpuAccelCreate::Tlas { max_instances } => {
            let instances = sys::vk_struct!(sys::VkAccelerationStructureGeometryInstancesDataKHR {
                arrayOfPointers: 0
            });
            let geom = sys::vk_struct!(sys::VkAccelerationStructureGeometryKHR {
                geometryType: sys::VkGeometryTypeKHR::GEOMETRY_TYPE_INSTANCES_KHR,
                geometry: sys::VkAccelerationStructureGeometryDataKHR {
                    instances: instances
                }
            });
            (
                sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                geom,
                max_instances,
            )
        }
    }
}

/// AS 本体と構築スクラッチに必要なサイズを問い合わせる。
fn query_build_sizes(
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

pub(super) fn create(
    state: &VulkanState,
    device_handle: DeviceHandle,
    desc: &GpuAccelCreate,
) -> Result<AccelerationStructureHandle> {
    let ld = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let accel_khr = ld
        .accel_khr
        .as_ref()
        .context("Vulkan device has no acceleration structures")?;

    let (ty, geom, max_primitives) = create_geometry(desc);
    let size_info = query_build_sizes(accel_khr, ty, geom, max_primitives)?;

    let as_size = size_info.accelerationStructureSize.max(256);
    let scratch_size = size_info.buildScratchSize.max(256);
    let (buffer, memory) = create_gpu_buffer(
        &state.instance,
        &ld,
        as_size,
        sys::BufferUsage::ACCELERATION_STRUCTURE_STORAGE_KHR
            | sys::BufferUsage::SHADER_DEVICE_ADDRESS
            | sys::BufferUsage::STORAGE_BUFFER,
    )?;
    let (scratch, scratch_memory) = create_gpu_buffer(
        &state.instance,
        &ld,
        scratch_size,
        sys::BufferUsage::STORAGE_BUFFER | sys::BufferUsage::SHADER_DEVICE_ADDRESS,
    )?;

    let create_info = sys::vk_struct!(sys::VkAccelerationStructureCreateInfoKHR {
        buffer: buffer.raw(),
        size: as_size,
        r#type: ty
    });
    let as_handle = unsafe { accel_khr.create_acceleration_structure(&create_info) }
        .context("vkCreateAccelerationStructureKHR")?;

    let handle = state.accels.write_unpoisoned().alloc_handle();
    let bindless_index = (ty
        == sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
        .then(|| {
            let index = ld
                .descriptors
                .lock_unpoisoned()
                .resource_registry
                .register_accel(handle);
            write_accel_descriptor(&ld, as_handle, index);
            index
        });

    let device_address = {
        let info = sys::vk_struct!(sys::VkAccelerationStructureDeviceAddressInfoKHR {
            accelerationStructure: as_handle.raw()
        });
        unsafe { accel_khr.get_acceleration_structure_device_address(&info) }
    };

    state.accels.write_unpoisoned().entries.insert(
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
            max_primitives,
        },
    );
    Ok(handle)
}

pub(super) fn destroy(state: &VulkanState, handle: AccelerationStructureHandle) {
    let Some(accel) = state.accels.write_unpoisoned().entries.remove(&handle) else {
        return;
    };
    let Some(ld) = state.devices.get(&accel.device_handle) else {
        return;
    };
    let ctx_h = super::context::destroy_attribution_context(state, accel.device_handle);
    let base = super::context::reclamation_requirements(state, accel.device_handle, ctx_h);
    let requirements = {
        let registry = ld.descriptors.lock_unpoisoned();
        registry.bindless_retirement_requirements_for_accel(handle, base)
    };
    ld.deletion_queue.lock_unpoisoned().queue(
        requirements,
        types::PendingDeletion::Accel {
            accel_handle: handle,
            as_handle: accel.as_handle,
            buffer: accel.buffer,
            memory: accel.memory,
            scratch: accel.scratch,
            scratch_memory: accel.scratch_memory,
        },
    );
}

pub(super) fn bindless_index(
    state: &VulkanState,
    handle: AccelerationStructureHandle,
) -> Option<u32> {
    state
        .accels
        .read_unpoisoned()
        .entries
        .get(&handle)
        .and_then(|a| a.bindless_index)
}

pub(super) type AccelUpload = (sys::Buffer, sys::DeviceMemory);

pub(super) fn queue_uploads(
    scope: &super::submit_session::VulkanSubmitScope<'_>,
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

/// `record_build` が共有する読み取りロック済みテーブルと記録先。
struct BuildCtx<'a> {
    ld: &'a LogicalDevice,
    accel_khr: &'a sys::ext::AccelerationStructure,
    cmd: sys::CommandBuffer,
    buffers: std::sync::RwLockReadGuard<'a, types::BufferTable>,
    accels: std::sync::RwLockReadGuard<'a, types::AccelTable>,
}

/// `AccelBuildCommand::BlasTriangles` のフィールド束。
struct BlasInput<'a> {
    dest: &'a AccelerationStructureHandle,
    vertex_buffer: &'a BufferHandle,
    vertex_offset: &'a u64,
    vertex_count: &'a u32,
    vertex_stride: &'a u32,
    index_buffer: &'a Option<BufferHandle>,
    index_offset: &'a u64,
    index_count: &'a u32,
}

fn record_blas_triangles(c: &BuildCtx<'_>, input: &BlasInput<'_>) -> Result<()> {
    let BlasInput {
        dest,
        vertex_buffer,
        vertex_offset,
        vertex_count,
        vertex_stride,
        index_buffer,
        index_offset,
        index_count,
    } = *input;
    let dest_as = c.accels.entries.get(dest).context("invalid BLAS handle")?;
    anyhow::ensure!(
        dest_as.kind
            == sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        "build_blas destination is not a BLAS"
    );
    let vb = c
        .buffers
        .entries
        .get(vertex_buffer)
        .context("invalid vertex buffer")?;
    let vaddr = buffer_device_address(&c.ld.device, vb.buffer) + vertex_offset;
    let mut triangles = sys::vk_struct!(sys::VkAccelerationStructureGeometryTrianglesDataKHR {
        vertexFormat: sys::VkFormat::FORMAT_R32G32B32_SFLOAT,
        vertexData: sys::VkDeviceOrHostAddressConstKHR {
            deviceAddress: vaddr
        },
        vertexStride: u64::from(*vertex_stride),
        maxVertex: vertex_count.saturating_sub(1)
    });
    if let Some(ib) = index_buffer {
        let idx = c.buffers.entries.get(ib).context("invalid index buffer")?;
        let iaddr = buffer_device_address(&c.ld.device, idx.buffer) + index_offset;
        triangles.indexType = sys::VkIndexType::INDEX_TYPE_UINT32;
        triangles.indexData = sys::VkDeviceOrHostAddressConstKHR {
            deviceAddress: iaddr,
        };
    } else {
        triangles.indexType = sys::VkIndexType::INDEX_TYPE_NONE_KHR;
    }
    let geom = sys::vk_struct!(sys::VkAccelerationStructureGeometryKHR {
        geometryType: sys::VkGeometryTypeKHR::GEOMETRY_TYPE_TRIANGLES_KHR,
        geometry: sys::VkAccelerationStructureGeometryDataKHR {
            triangles: triangles
        },
        flags: sys::GeometryFlags::OPAQUE.bits()
    });
    let primitive_count = if *index_count > 0 {
        *index_count / 3
    } else {
        *vertex_count / 3
    };
    record_build_inner(
        c.ld,
        c.accel_khr,
        c.cmd,
        dest_as,
        sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        geom,
        primitive_count,
    )
}

/// TLAS インスタンス配列を GPU 配置バイト列へ直列化する。
fn pack_tlas_instances(c: &BuildCtx<'_>, instances: &[AccelInstanceRecord]) -> Result<Vec<u8>> {
    let cull_disable =
        u8::try_from(sys::GeometryInstanceFlags::TRIANGLE_FACING_CULL_DISABLE.bits())?;
    let mut packed = Vec::with_capacity(instances.len() * 64);
    for inst in instances {
        let blas = c
            .accels
            .entries
            .get(&inst.blas)
            .context("invalid instance BLAS")?;
        packed.extend_from_slice(&instance_bytes(
            &inst.transform,
            inst.custom_index,
            inst.mask,
            cull_disable,
            blas.device_address,
        )?);
    }
    Ok(packed)
}

fn record_tlas(
    c: &BuildCtx<'_>,
    view: &super::submit_session::VulkanSubmitView<'_>,
    dest: AccelerationStructureHandle,
    instances: &[AccelInstanceRecord],
    uploads: &mut Vec<AccelUpload>,
) -> Result<()> {
    let dest_as = c.accels.entries.get(&dest).context("invalid TLAS handle")?;
    anyhow::ensure!(
        dest_as.kind
            == sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        "build_tlas destination is not a TLAS"
    );
    let packed = pack_tlas_instances(c, instances)?;
    let (inst_buf, inst_mem) = create_host_upload(view.instance, c.ld, &packed)?;
    uploads.push((inst_buf, inst_mem));
    let inst_addr = buffer_device_address(&c.ld.device, inst_buf);
    let instances_data = sys::vk_struct!(sys::VkAccelerationStructureGeometryInstancesDataKHR {
        arrayOfPointers: 0,
        data: sys::VkDeviceOrHostAddressConstKHR {
            deviceAddress: inst_addr
        }
    });
    let geom = sys::vk_struct!(sys::VkAccelerationStructureGeometryKHR {
        geometryType: sys::VkGeometryTypeKHR::GEOMETRY_TYPE_INSTANCES_KHR,
        geometry: sys::VkAccelerationStructureGeometryDataKHR {
            instances: instances_data
        }
    });
    record_build_inner(
        c.ld,
        c.accel_khr,
        c.cmd,
        dest_as,
        sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        geom,
        sat_u32(instances.len()),
    )
}

pub(super) fn record_build(
    view: &super::submit_session::VulkanSubmitView<'_>,
    cmd: sys::CommandBuffer,
    device_handle: DeviceHandle,
    build: &AccelBuildCommand,
    uploads: &mut Vec<AccelUpload>,
) -> Result<()> {
    let ld = view.devices.get(&device_handle).context("Invalid device")?;
    let accel_khr = ld
        .accel_khr
        .as_ref()
        .context("no acceleration_structure loader")?;
    let ctx = BuildCtx {
        ld,
        accel_khr,
        cmd,
        buffers: view.buffers.read_unpoisoned(),
        accels: view.accels.read_unpoisoned(),
    };
    match build {
        AccelBuildCommand::BlasTriangles {
            dest,
            vertex_buffer,
            vertex_offset,
            vertex_count,
            vertex_stride,
            index_buffer,
            index_offset,
            index_count,
        } => record_blas_triangles(
            &ctx,
            &BlasInput {
                dest,
                vertex_buffer,
                vertex_offset,
                vertex_count,
                vertex_stride,
                index_buffer,
                index_offset,
                index_count,
            },
        ),
        AccelBuildCommand::Tlas { dest, instances } => {
            record_tlas(&ctx, view, *dest, instances, uploads)
        }
    }
}

fn create_host_upload(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    bytes: &[u8],
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let size = bytes.len() as u64;
    let qf = ld.concurrent_queue_families();
    let buffer_info = super::utils::with_buffer_sharing(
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
    let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory = alloc_device_address_memory(
        instance,
        ld,
        req,
        sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
    )?;
    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }?;
    let ptr = unsafe { ld.map_memory2(memory, 0, size.max(1)) }?;
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
        ld.unmap_memory2(memory)?;
    }
    Ok((buffer, memory))
}

fn record_build_inner(
    ld: &LogicalDevice,
    accel_khr: &sys::ext::AccelerationStructure,
    cmd: sys::CommandBuffer,
    dest: &AccelState,
    ty: sys::VkAccelerationStructureTypeKHR,
    geom: sys::VkAccelerationStructureGeometryKHR,
    primitive_count: u32,
) -> Result<()> {
    anyhow::ensure!(
        dest.kind == ty,
        "acceleration structure build kind mismatch"
    );
    anyhow::ensure!(
        primitive_count <= dest.max_primitives,
        "AS build count {primitive_count} exceeds create-time max {}",
        dest.max_primitives
    );
    let scratch_addr = buffer_device_address(&ld.device, dest.scratch);
    let pre = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: (sys::PipelineStageFlags2::HOST
            | sys::PipelineStageFlags2::TRANSFER
            | sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .bits(),
        srcAccessMask: (sys::AccessFlags2::HOST_WRITE
            | sys::AccessFlags2::TRANSFER_WRITE
            | sys::AccessFlags2::SHADER_WRITE
            | sys::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .bits(),
        dstStageMask: sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.bits(),
        dstAccessMask: (sys::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
            | sys::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
            | sys::AccessFlags2::SHADER_READ)
            .bits()
    });
    let pre_dep = sys::vk_struct!(sys::VkDependencyInfo {
        memoryBarrierCount: sys::slice_len(std::slice::from_ref(&pre)),
        pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&pre))
    });
    unsafe {
        ld.device.cmd_pipeline_barrier2(cmd, &pre_dep)?;
    }
    let geoms = [geom];
    let build_info = sys::vk_struct!(sys::VkAccelerationStructureBuildGeometryInfoKHR {
        r#type: ty,
        flags: sys::BuildAccelerationStructureFlags::PREFER_FAST_TRACE.bits(),
        mode: sys::VkBuildAccelerationStructureModeKHR::BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        dstAccelerationStructure: dest.as_handle.raw(),
        geometryCount: sys::slice_len(&geoms),
        pGeometries: sys::slice_ptr(&geoms),
        scratchData: sys::VkDeviceOrHostAddressKHR {
            deviceAddress: scratch_addr
        }
    });
    let range = sys::vk_plain!(sys::VkAccelerationStructureBuildRangeInfoKHR {
        primitiveCount: primitive_count
    });
    let ranges = [&[range][..]];
    let infos = [build_info];
    unsafe {
        accel_khr.cmd_build_acceleration_structures(cmd, &infos, &ranges)?;
    }
    let barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.bits(),
        srcAccessMask: sys::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.bits(),
        dstStageMask: (sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            | sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::RAY_TRACING_SHADER_KHR)
            .bits(),
        dstAccessMask: (sys::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
            | sys::AccessFlags2::SHADER_READ)
            .bits()
    });
    let dep = sys::vk_struct!(sys::VkDependencyInfo {
        memoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
        pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
    });
    unsafe {
        ld.device.cmd_pipeline_barrier2(cmd, &dep)?;
    }
    Ok(())
}

/// 64-byte `VkAccelerationStructureInstanceKHR` in the layout the specification defines
/// (native endian): row-major 3x4 transform, `customIndex:24 | mask:8`,
/// `sbtRecordOffset:24 | flags:8`, acceleration structure address. Built field by field,
/// so the result does not depend on the bit-field representation of the generated binding.
fn instance_bytes(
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
    for (chunk, value) in bytes[..48].chunks_exact_mut(4).zip(transform) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
    let custom_and_mask = custom_index | (u32::from(mask) << 24);
    let offset_and_flags = u32::from(flags) << 24;
    bytes[48..52].copy_from_slice(&custom_and_mask.to_ne_bytes());
    bytes[52..56].copy_from_slice(&offset_and_flags.to_ne_bytes());
    bytes[56..].copy_from_slice(&blas_address.to_ne_bytes());
    Ok(bytes)
}

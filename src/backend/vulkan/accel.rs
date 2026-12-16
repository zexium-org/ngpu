//! Vulkan acceleration structures and `vkCmdBuildAccelerationStructuresKHR`.

use super::types::{self, AccelState, LogicalDevice, VulkanState};
use super::{AccelerationStructureHandle, DeviceHandle};
use crate::backend::{AccelBuildCommand, AccelInstanceRecord, BufferHandle, GpuAccelCreate};
use crate::checked::sat_u32;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use ash::vk;

fn buffer_device_address(device: &ash::Device, buffer: vk::Buffer) -> vk::DeviceAddress {
    let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    unsafe { device.get_buffer_device_address(&info) }
}

fn alloc_device_address_memory(
    instance: &ash::Instance,
    ld: &LogicalDevice,
    mem_requirements: vk::MemoryRequirements,
    property_flags: vk::MemoryPropertyFlags,
) -> Result<vk::DeviceMemory> {
    let memory_type = super::utils::find_memory_type(
        instance,
        ld.physical_device,
        mem_requirements.memory_type_bits,
        property_flags,
    )
    .context("accel: no memory type")?;
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(mem_requirements.size)
        .memory_type_index(memory_type)
        .push_next(&mut flags);
    unsafe { ld.device.allocate_memory(&alloc_info, None) }.context("accel: allocate_memory")
}

fn create_gpu_buffer(
    instance: &ash::Instance,
    ld: &LogicalDevice,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory)> {
    let qf = ld.concurrent_queue_families();
    let buffer_info = super::utils::with_buffer_sharing(
        vk::BufferCreateInfo::default()
            .size(size.max(1))
            .usage(usage),
        qf.as_ref(),
    );
    let buffer =
        unsafe { ld.device.create_buffer(&buffer_info, None) }.context("accel: create_buffer")?;
    let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory =
        alloc_device_address_memory(instance, ld, req, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
        .context("accel: bind_buffer_memory")?;
    Ok((buffer, memory))
}

fn write_accel_descriptor(ld: &LogicalDevice, as_handle: vk::AccelerationStructureKHR, index: u32) {
    let Some(set) = ld.bindless_descriptor_set else {
        return;
    };
    let handles = [as_handle];
    let mut as_info =
        vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&handles);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(types::bindless_bindings::ACCEL)
        .dst_array_element(index)
        .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
        .descriptor_count(1)
        .push_next(&mut as_info);
    unsafe {
        ld.device
            .update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// 作成記述子から AS 種別・ジオメトリ・最大プリミティブ数を導出する。
fn create_geometry(
    desc: &GpuAccelCreate,
) -> (
    vk::AccelerationStructureTypeKHR,
    vk::AccelerationStructureGeometryKHR<'static>,
    u32,
) {
    match *desc {
        GpuAccelCreate::BlasTriangles {
            max_triangles,
            max_vertices,
            vertex_stride,
        } => {
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_stride(u64::from(vertex_stride))
                .max_vertex(max_vertices.saturating_sub(1))
                .index_type(vk::IndexType::UINT32);
            let geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                .flags(vk::GeometryFlagsKHR::OPAQUE);
            (
                vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                geom,
                max_triangles,
            )
        }
        GpuAccelCreate::Tlas { max_instances } => {
            let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false);
            let geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
            (
                vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                geom,
                max_instances,
            )
        }
    }
}

/// AS 本体と構築スクラッチに必要なサイズを問い合わせる。
fn query_build_sizes(
    accel_khr: &ash::khr::acceleration_structure::Device,
    ty: vk::AccelerationStructureTypeKHR,
    geom: vk::AccelerationStructureGeometryKHR<'_>,
    max_primitives: u32,
) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
    let geoms = [geom];
    let max_prim = [max_primitives];
    let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(ty)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geoms);
    let mut size_info = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        accel_khr.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build_info,
            &max_prim,
            &mut size_info,
        );
    }
    size_info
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
    let size_info = query_build_sizes(accel_khr, ty, geom, max_primitives);

    let as_size = size_info.acceleration_structure_size.max(256);
    let scratch_size = size_info.build_scratch_size.max(256);
    let (buffer, memory) = create_gpu_buffer(
        &state.instance,
        &ld,
        as_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    let (scratch, scratch_memory) = create_gpu_buffer(
        &state.instance,
        &ld,
        scratch_size,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
    )?;

    let create_info = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(buffer)
        .size(as_size)
        .ty(ty);
    let as_handle = unsafe { accel_khr.create_acceleration_structure(&create_info, None) }
        .context("vkCreateAccelerationStructureKHR")?;

    let handle = state.accels.write_unpoisoned().alloc_handle();
    let bindless_index = (ty == vk::AccelerationStructureTypeKHR::TOP_LEVEL).then(|| {
        let index = ld
            .descriptors
            .lock_unpoisoned()
            .resource_registry
            .register_accel(handle);
        write_accel_descriptor(&ld, as_handle, index);
        index
    });

    let device_address = {
        let info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
            .acceleration_structure(as_handle);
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

pub(super) type AccelUpload = (vk::Buffer, vk::DeviceMemory);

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
    accel_khr: &'a ash::khr::acceleration_structure::Device,
    cmd: vk::CommandBuffer,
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
        dest_as.kind == vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        "build_blas destination is not a BLAS"
    );
    let vb = c
        .buffers
        .entries
        .get(vertex_buffer)
        .context("invalid vertex buffer")?;
    let vaddr = buffer_device_address(&c.ld.device, vb.buffer) + vertex_offset;
    let mut triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vaddr,
        })
        .vertex_stride(u64::from(*vertex_stride))
        .max_vertex(vertex_count.saturating_sub(1));
    if let Some(ib) = index_buffer {
        let idx = c.buffers.entries.get(ib).context("invalid index buffer")?;
        let iaddr = buffer_device_address(&c.ld.device, idx.buffer) + index_offset;
        triangles = triangles.index_type(vk::IndexType::UINT32).index_data(
            vk::DeviceOrHostAddressConstKHR {
                device_address: iaddr,
            },
        );
    } else {
        triangles = triangles.index_type(vk::IndexType::NONE_KHR);
    }
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
        .flags(vk::GeometryFlagsKHR::OPAQUE);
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
        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        geom,
        primitive_count,
    )
}

/// TLAS インスタンス配列を GPU 配置バイト列へ直列化する。
fn pack_tlas_instances(c: &BuildCtx<'_>, instances: &[AccelInstanceRecord]) -> Result<Vec<u8>> {
    let cull_disable =
        u8::try_from(vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw())?;
    let mut packed = Vec::with_capacity(instances.len() * 64);
    for inst in instances {
        let blas = c
            .accels
            .entries
            .get(&inst.blas)
            .context("invalid instance BLAS")?;
        let mut transform = vk::TransformMatrixKHR { matrix: [0.0; 12] };
        transform.matrix.copy_from_slice(&inst.transform);
        let vk_inst = vk::AccelerationStructureInstanceKHR {
            transform,
            instance_custom_index_and_mask: vk::Packed24_8::new(inst.custom_index, inst.mask),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                cull_disable,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: blas.device_address,
            },
        };
        packed.extend_from_slice(&instance_bytes::instance_to_bytes(&vk_inst));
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
        dest_as.kind == vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        "build_tlas destination is not a TLAS"
    );
    let packed = pack_tlas_instances(c, instances)?;
    let (inst_buf, inst_mem) = create_host_upload(view.instance, c.ld, &packed)?;
    uploads.push((inst_buf, inst_mem));
    let inst_addr = buffer_device_address(&c.ld.device, inst_buf);
    let instances_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .array_of_pointers(false)
        .data(vk::DeviceOrHostAddressConstKHR {
            device_address: inst_addr,
        });
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: instances_data,
        });
    record_build_inner(
        c.ld,
        c.accel_khr,
        c.cmd,
        dest_as,
        vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        geom,
        sat_u32(instances.len()),
    )
}

pub(super) fn record_build(
    view: &super::submit_session::VulkanSubmitView<'_>,
    cmd: vk::CommandBuffer,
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
    instance: &ash::Instance,
    ld: &LogicalDevice,
    bytes: &[u8],
) -> Result<(vk::Buffer, vk::DeviceMemory)> {
    let size = bytes.len() as u64;
    let qf = ld.concurrent_queue_families();
    let buffer_info = super::utils::with_buffer_sharing(
        vk::BufferCreateInfo::default().size(size.max(1)).usage(
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_DST,
        ),
        qf.as_ref(),
    );
    let buffer = unsafe { ld.device.create_buffer(&buffer_info, None) }?;
    let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory = alloc_device_address_memory(
        instance,
        ld,
        req,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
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
    accel_khr: &ash::khr::acceleration_structure::Device,
    cmd: vk::CommandBuffer,
    dest: &AccelState,
    ty: vk::AccelerationStructureTypeKHR,
    geom: vk::AccelerationStructureGeometryKHR<'_>,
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
    let pre = vk::MemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::HOST
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
        )
        .src_access_mask(
            vk::AccessFlags2::HOST_WRITE
                | vk::AccessFlags2::TRANSFER_WRITE
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
        )
        .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .dst_access_mask(
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                | vk::AccessFlags2::SHADER_READ,
        );
    let pre_dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&pre));
    unsafe {
        ld.device.cmd_pipeline_barrier2(cmd, &pre_dep);
    }
    let geoms = [geom];
    let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(ty)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .dst_acceleration_structure(dest.as_handle)
        .geometries(&geoms)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch_addr,
        });
    let range =
        vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitive_count);
    let ranges = [&[range][..]];
    let infos = [build_info];
    unsafe {
        accel_khr.cmd_build_acceleration_structures(cmd, &infos, &ranges);
    }
    let barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR,
        )
        .dst_access_mask(
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ,
        );
    let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        ld.device.cmd_pipeline_barrier2(cmd, &dep);
    }
    Ok(())
}

/// `vk::AccelerationStructureInstanceKHR` is not `Pod`; convert via raw bytes.
mod instance_bytes {
    use super::vk;
    pub const fn instance_to_bytes(i: &vk::AccelerationStructureInstanceKHR) -> [u8; 64] {
        const _: () = assert!(std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() == 64);
        unsafe { std::mem::transmute_copy(i) }
    }
}

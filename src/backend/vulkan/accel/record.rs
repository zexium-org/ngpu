use super::super::types::{self, AccelState, LogicalDevice};
use super::super::{AccelerationStructureHandle, DeviceHandle};
use super::common::{AccelUpload, buffer_device_address, create_host_upload, instance_bytes};
use crate::backend::vulkan::sys;
use crate::backend::{AccelBuildCommand, AccelInstanceRecord, BufferHandle};
use crate::checked::sat_u32;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

struct BuildCtx<'a> {
    ld: &'a LogicalDevice,
    accel_khr: &'a sys::ext::AccelerationStructure,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
    buffers: std::sync::RwLockReadGuard<'a, types::BufferTable>,
    accels: std::sync::RwLockReadGuard<'a, types::AccelTable>,
}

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
    anyhow::ensure!(
        *vertex_count <= dest_as.max_vertices,
        "BLAS build vertex_count {vertex_count} exceeds create-time max_vertices {}",
        dest_as.max_vertices
    );
    anyhow::ensure!(
        *vertex_stride == dest_as.vertex_stride,
        "BLAS build vertex_stride {vertex_stride} does not match create-time \
         vertex_stride {}",
        dest_as.vertex_stride
    );
    let vb = c
        .buffers
        .entries
        .get(vertex_buffer)
        .context("invalid vertex buffer")?;
    // Without ACCEL_INPUT the buffer has neither build-input usage
    // nor a device address; taking one anyway is invalid.
    anyhow::ensure!(
        vb.flags.contains(crate::types::BufferFlags::ACCEL_INPUT),
        "BLAS vertex buffer was not created with BufferFlags::ACCEL_INPUT"
    );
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
        anyhow::ensure!(
            idx.flags.contains(crate::types::BufferFlags::ACCEL_INPUT),
            "BLAS index buffer was not created with BufferFlags::ACCEL_INPUT"
        );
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
        geometry: sys::VkAccelerationStructureGeometryDataKHR { triangles },
        flags: sys::GeometryFlags::OPAQUE.bits()
    });
    let primitive_count = if *index_count > 0 {
        *index_count / 3
    } else {
        *vertex_count / 3
    };
    record_build_inner(
        c,
        dest_as,
        sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        geom,
        primitive_count,
    )
}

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
    view: &super::super::submit_session::VulkanSubmitView<'_>,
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
        c,
        dest_as,
        sys::VkAccelerationStructureTypeKHR::ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        geom,
        sat_u32(instances.len()),
    )
}

pub(in crate::backend::vulkan) fn record_build(
    view: &super::super::submit_session::VulkanSubmitView<'_>,
    cmd: sys::CommandBuffer,
    device_handle: DeviceHandle,
    build: &AccelBuildCommand,
    uploads: &mut Vec<AccelUpload>,
    on_graphics_queue: bool,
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
        on_graphics_queue,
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

/// Graphics shader stages that may read an AS (inline `RayQuery`) or write
/// build inputs. Empty off the graphics queue: a dedicated compute family
/// rejects graphics stages in a barrier (VUID-09673/09674). Mesh/task bits
/// are gated on the enabled features (VUID-03934/03935).
fn graphics_shader_stages(
    on_graphics_queue: bool,
    mesh_shaders: bool,
    task_shaders: bool,
) -> sys::PipelineStageFlags2 {
    use sys::PipelineStageFlags2 as Stage;
    if !on_graphics_queue {
        return Stage::empty();
    }
    let mut stages = Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER;
    if mesh_shaders {
        stages |= Stage::MESH_SHADER_EXT;
    }
    if task_shaders {
        stages |= Stage::TASK_SHADER_EXT;
    }
    stages
}

fn record_build_inner(
    c: &BuildCtx<'_>,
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
    let ld = c.ld;
    let cmd = c.cmd;
    let graphics = graphics_shader_stages(
        c.on_graphics_queue,
        ld.rt_mesh.mesh.mesh_shaders,
        ld.rt_mesh.mesh.amplification_shaders,
    );
    let scratch_base = buffer_device_address(&ld.device, dest.scratch);
    let scratch_addr = scratch_base
        + types::scratch_address_offset(
            scratch_base,
            ld.limits
                .accel
                .map_or(1, |accel| accel.scratch_offset_alignment),
        );
    let pre = sys::vk_struct!(sys::VkMemoryBarrier2 {
        // Prior input writes (any shader stage) and prior AS reads
        // (rebuild WAR, TLAS reading BLAS) must complete first.
        srcStageMask: (sys::PipelineStageFlags2::HOST
            | sys::PipelineStageFlags2::TRANSFER
            | sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
            | sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            | graphics)
            .bits(),
        srcAccessMask: (sys::AccessFlags2::HOST_WRITE
            | sys::AccessFlags2::TRANSFER_WRITE
            | sys::AccessFlags2::SHADER_WRITE
            | sys::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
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
        ld.device.cmd_pipeline_barrier2(cmd, &pre_dep);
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
        c.accel_khr
            .cmd_build_acceleration_structures(cmd, &infos, &ranges)?;
    }
    let barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.bits(),
        srcAccessMask: sys::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.bits(),
        // Inline RayQuery runs in graphics shading too (on that queue).
        dstStageMask: (sys::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            | sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
            | graphics)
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
        ld.device.cmd_pipeline_barrier2(cmd, &dep);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::graphics_shader_stages;
    use crate::backend::vulkan::sys::PipelineStageFlags2 as Stage;

    #[test]
    fn graphics_stages_masked_off_graphics_queue() {
        assert_eq!(graphics_shader_stages(false, true, true), Stage::empty());
        assert_eq!(
            graphics_shader_stages(true, false, false),
            Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER
        );
        assert_eq!(
            graphics_shader_stages(true, true, true),
            Stage::VERTEX_SHADER
                | Stage::FRAGMENT_SHADER
                | Stage::MESH_SHADER_EXT
                | Stage::TASK_SHADER_EXT
        );
        assert_eq!(
            graphics_shader_stages(true, true, false),
            Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER | Stage::MESH_SHADER_EXT
        );
    }
}

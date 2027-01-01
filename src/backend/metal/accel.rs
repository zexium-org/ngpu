use super::mtl;
use super::types::{AccelState, MetalState};
use super::{AccelerationStructureHandle, DeviceHandle};
use crate::backend::{AccelBuildCommand, AccelInstanceRecord, GpuAccelCreate};
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use mtl::{DeviceRef, MTLResourceOptions};
use mtl::{
    MTLAccelerationStructureCommandEncoder as _, MTLCommandBuffer as _, MTLCommandEncoder as _,
    MTLDevice as _,
};
use objc2::rc::Retained;

fn write_bindless(
    ld: &super::types::LogicalDevice,
    accel_encoder: &mtl::SyncArgumentEncoder,
    accel: &mtl::AccelerationStructure,
    local: u32,
) -> Result<()> {
    let encoded_length = mtl::u64_from_ns(accel_encoder.encoded_length());
    let offset = u64::from(ld.resource_registry.accel_global_index(local)) * encoded_length;
    anyhow::ensure!(
        offset + encoded_length <= ld.argument_buffer_size,
        "accel argument buffer overflow: offset {offset} + encoded_length {encoded_length} \
         exceeds argument buffer size {}",
        ld.argument_buffer_size
    );
    accel_encoder.encode_acceleration_structure(ld.argument_buffer.as_ref(), offset, accel);
    ld.mark_argument_dirty(offset, encoded_length);
    Ok(())
}

fn dummy_triangle_descriptor(
    max_triangles: u32,
    vertex_stride: u32,
) -> mtl::PrimitiveAccelerationStructureDescriptor {
    let geom = mtl::MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    geom.setTriangleCount(mtl::ns_uint(max_triangles));
    geom.setVertexStride(mtl::ns_uint(vertex_stride));
    geom.setOpaque(true);
    let geom: mtl::AccelerationStructureGeometryDescriptor = Retained::into_super(geom);
    let prim = mtl::MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    prim.setGeometryDescriptors(Some(mtl::NSArray::from_retained_slice(&[geom]).as_ref()));
    prim
}

pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: &GpuAccelCreate,
) -> Result<AccelerationStructureHandle> {
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    anyhow::ensure!(
        ld.device.supportsRaytracing(),
        "Metal device has no ray tracing"
    );
    let accel_encoder = ld
        .accel_encoder
        .as_ref()
        .context("accel encoder missing on device without ray tracing")?;

    let (is_tlas, as_desc, max_primitives, max_vertices, vertex_stride): (
        bool,
        mtl::AccelerationStructureDescriptor,
        u32,
        u32,
        u32,
    ) = match *desc {
        GpuAccelCreate::BlasTriangles {
            max_triangles,
            max_vertices,
            vertex_stride,
        } => {
            let prim = dummy_triangle_descriptor(max_triangles, vertex_stride);
            (
                false,
                Retained::into_super(prim),
                max_triangles,
                max_vertices,
                vertex_stride,
            )
        }
        GpuAccelCreate::Tlas { max_instances } => {
            let inst = mtl::MTLInstanceAccelerationStructureDescriptor::descriptor();
            inst.setInstanceCount(mtl::ns_uint(max_instances));
            (true, Retained::into_super(inst), max_instances, 0, 0)
        }
    };

    let sizes = ld.device.accelerationStructureSizesWithDescriptor(&as_desc);
    let accel = ld
        .device
        .newAccelerationStructureWithSize(mtl::ns_uint(sizes.accelerationStructureSize))
        .map(mtl::AccelerationStructure::from)
        .ok_or_else(|| anyhow::anyhow!("newAccelerationStructureWithSize returned nil"))?;
    let scratch = ld
        .device
        .newBufferWithLength_options(
            mtl::ns_uint(sizes.buildScratchBufferSize.max(16)),
            MTLResourceOptions::StorageModePrivate,
        )
        .map(mtl::Buffer::from)
        .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;

    let handle = state.resources.next_accel_handle;
    state.resources.next_accel_handle += 1;
    // On exhaustion accel/scratch drop with this error; nothing recorded.
    let local = ld.resource_registry.register_accel(handle)?;
    if let Err(error) = write_bindless(&ld, accel_encoder, &accel, local) {
        for key in ld.resource_registry.extract_accel_slots(handle) {
            ld.resource_registry.free_slot(key);
        }
        return Err(error);
    }

    state.resources.accels.insert(
        &handle,
        AccelState {
            device_handle,
            is_tlas,
            accel,
            scratch,
            max_primitives,
            max_vertices,
            vertex_stride,
            arg_buffer_index: local,
            estimated_bytes: u64::try_from(sizes.accelerationStructureSize)
                .unwrap_or(u64::MAX)
                .saturating_add(u64::try_from(sizes.buildScratchBufferSize).unwrap_or(u64::MAX)),
        },
    );
    let _ = max_vertices;
    Ok(handle)
}

pub(super) fn destroy(state: &mut MetalState, handle: AccelerationStructureHandle) {
    let Some(accel) = state.resources.accels.remove(&handle) else {
        return;
    };
    let gpu_idle = super::gpu_is_idle(state);
    let device_handle = accel.device_handle;
    let ctx_h = super::context::context_handle_for_thread(state, device_handle);
    let base_barrier = super::context::reclamation_barrier(state, device_handle, gpu_idle);
    let base = ctx_h
        .filter(|_| !gpu_idle && base_barrier > 0)
        .map_or_default(|h| vec![(h, base_barrier)]);
    let fallback = super::context::snapshot_context_submitted_values(state, device_handle);
    let barrier = state
        .devices
        .logical
        .get(&device_handle)
        .map_or(base_barrier, |device| {
            let mut registry = device.descriptors.lock_unpoisoned();
            let requirements = registry.bindless_retirement_requirements_for_accel(handle, base);
            let barrier = requirements
                .iter()
                .map(|(_, seq)| *seq)
                .max()
                .unwrap_or(0)
                .max(base_barrier);
            let _ = registry.reclaim_accel_slots(handle, &fallback);
            barrier
        });
    let deletion = super::types::PendingDeletion::Accel {
        accel: accel.accel,
        scratch: accel.scratch,
    };
    if let Some(h) = ctx_h
        && let Some(sc_arc) = state.contexts.map.get(&h)
    {
        sc_arc.lock_unpoisoned().deletion_queue.queue_sized(
            barrier,
            deletion,
            accel.estimated_bytes,
        );
        return;
    }
    if let Some(device) = state.devices.logical.get(&device_handle) {
        device.deletion_queue.lock_unpoisoned().queue_sized(
            barrier,
            deletion,
            accel.estimated_bytes,
        );
    }
}

pub(super) fn bindless_index(
    state: &MetalState,
    handle: AccelerationStructureHandle,
) -> Option<u32> {
    state
        .resources
        .accels
        .get(&handle)
        .map(|a| a.arg_buffer_index)
}

pub(super) fn encode_build(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    build: &AccelBuildCommand,
    uploads: &mut Vec<mtl::Buffer>,
) -> Result<()> {
    let encoder = command_buffer
        .accelerationStructureCommandEncoder()
        .ok_or_else(|| anyhow::anyhow!("accelerationStructureCommandEncoder returned nil"))?;
    let result = match build {
        AccelBuildCommand::BlasTriangles { .. } => encode_blas(state, &encoder, build),
        AccelBuildCommand::Tlas { dest, instances } => {
            encode_tlas(state, &encoder, *dest, instances, uploads)
        }
    };
    encoder.endEncoding();
    result
}

fn encode_blas(
    state: &MetalState,
    encoder: &mtl::AccelerationStructureCommandEncoderRef,
    build: &AccelBuildCommand,
) -> Result<()> {
    let AccelBuildCommand::BlasTriangles {
        dest,
        vertex_buffer,
        vertex_offset,
        vertex_count,
        vertex_stride,
        index_buffer,
        index_offset,
        index_count,
    } = build
    else {
        anyhow::bail!("encode_blas requires BlasTriangles");
    };
    let dest_as = state.resources.accels.get(dest).context("invalid BLAS")?;
    anyhow::ensure!(!dest_as.is_tlas, "build_blas destination is a TLAS");
    anyhow::ensure!(
        *vertex_count <= dest_as.max_vertices,
        "build_blas vertex_count {vertex_count} exceeds create-time max_vertices {}",
        dest_as.max_vertices
    );
    anyhow::ensure!(
        *vertex_stride == dest_as.vertex_stride,
        "build_blas vertex_stride {vertex_stride} does not match create-time stride {}",
        dest_as.vertex_stride
    );
    let vb = state
        .resources
        .buffers
        .get(vertex_buffer)
        .context("invalid vertex buffer")?;
    let vertex_end = vertex_offset
        .saturating_add(u64::from(vertex_count.saturating_sub(1)) * u64::from(*vertex_stride) + 12);
    anyhow::ensure!(
        vertex_end <= vb.size,
        "build_blas vertex range exceeds buffer size"
    );
    let geom = mtl::MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    geom.setVertexBuffer(Some(vb.buffer.as_ref()));
    unsafe {
        geom.setVertexBufferOffset(mtl::ns_uint(*vertex_offset));
    }
    geom.setVertexStride(mtl::ns_uint(*vertex_stride));
    geom.setOpaque(true);
    let tri_count = if *index_count > 0 {
        anyhow::ensure!(
            *index_count % 3 == 0,
            "build_blas index_count {index_count} is not a multiple of 3"
        );
        *index_count / 3
    } else {
        *vertex_count / 3
    };
    anyhow::ensure!(
        tri_count <= dest_as.max_primitives,
        "build_blas triangle count {tri_count} exceeds create-time max {}",
        dest_as.max_primitives
    );
    geom.setTriangleCount(mtl::ns_uint(tri_count));
    if let Some(ib) = index_buffer {
        let idx = state
            .resources
            .buffers
            .get(ib)
            .context("invalid index buffer")?;
        let index_end = index_offset.saturating_add(u64::from(*index_count) * 4);
        anyhow::ensure!(
            index_end <= idx.size,
            "build_blas index range exceeds buffer size"
        );
        geom.setIndexBuffer(Some(idx.buffer.as_ref()));
        unsafe {
            geom.setIndexBufferOffset(mtl::ns_uint(*index_offset));
        }
        geom.setIndexType(mtl::MTLIndexType::UInt32);
    }
    let geom: mtl::AccelerationStructureGeometryDescriptor = Retained::into_super(geom);
    let prim = mtl::MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    prim.setGeometryDescriptors(Some(mtl::NSArray::from_retained_slice(&[geom]).as_ref()));
    encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
        &dest_as.accel,
        &prim,
        &dest_as.scratch,
        0,
    );
    Ok(())
}

fn instance_descriptor(
    inst: &AccelInstanceRecord,
    blas_index: u32,
) -> mtl::MTLAccelerationStructureUserIDInstanceDescriptor {
    let t = &inst.transform;
    let column = |x, y, z| mtl::MTLPackedFloat3 { x, y, z };
    mtl::MTLAccelerationStructureUserIDInstanceDescriptor {
        transformationMatrix: mtl::MTLPackedFloat4x3 {
            columns: [
                column(t[0], t[4], t[8]),
                column(t[1], t[5], t[9]),
                column(t[2], t[6], t[10]),
                column(t[3], t[7], t[11]),
            ],
        },
        options: mtl::MTLAccelerationStructureInstanceOptions::Opaque,
        mask: u32::from(inst.mask),
        userID: inst.custom_index,
        intersectionFunctionTableOffset: 0,
        accelerationStructureIndex: blas_index,
    }
}

fn encode_tlas(
    state: &MetalState,
    encoder: &mtl::AccelerationStructureCommandEncoderRef,
    dest: AccelerationStructureHandle,
    instances: &[AccelInstanceRecord],
    uploads: &mut Vec<mtl::Buffer>,
) -> Result<()> {
    let dest_as = state.resources.accels.get(&dest).context("invalid TLAS")?;
    anyhow::ensure!(dest_as.is_tlas, "build_tlas destination is a BLAS");
    anyhow::ensure!(
        instances.len() <= dest_as.max_primitives as usize,
        "build_tlas instance count {} exceeds create-time max {}",
        instances.len(),
        dest_as.max_primitives
    );
    let ld = state
        .devices
        .logical
        .get(&dest_as.device_handle)
        .context("invalid device")?;
    let mut packed = Vec::with_capacity(instances.len());
    let mut as_refs = Vec::with_capacity(instances.len());
    for inst in instances {
        let blas = state
            .resources
            .accels
            .get(&inst.blas)
            .context("invalid instance BLAS")?;
        let blas_index = u32::try_from(as_refs.len())?;
        as_refs.push(blas.accel.retained());
        packed.push(instance_descriptor(inst, blas_index));
    }
    let descriptor_size = u64::try_from(std::mem::size_of::<
        mtl::MTLAccelerationStructureUserIDInstanceDescriptor,
    >())?;
    let byte_len = descriptor_size * u64::try_from(packed.len())?;
    let inst_buf = unsafe {
        ld.device.newBufferWithBytes_length_options(
            std::ptr::NonNull::from(packed.as_slice()).cast(),
            mtl::ns_uint(byte_len),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .map(mtl::Buffer::from)
    .ok_or_else(|| anyhow::anyhow!("newBufferWithBytes_length_options returned nil"))?;
    let tlas_desc = mtl::MTLInstanceAccelerationStructureDescriptor::descriptor();
    tlas_desc.setInstanceCount(mtl::ns_uint(instances.len()));
    tlas_desc
        .setInstanceDescriptorType(mtl::MTLAccelerationStructureInstanceDescriptorType::UserID);
    tlas_desc.setInstanceDescriptorBuffer(Some(inst_buf.as_ref()));
    unsafe {
        tlas_desc.setInstanceDescriptorStride(mtl::ns_uint(descriptor_size));
    }
    tlas_desc
        .setInstancedAccelerationStructures(Some(&mtl::NSArray::from_retained_slice(&as_refs)));
    encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
        &dest_as.accel,
        &tlas_desc,
        &dest_as.scratch,
        0,
    );
    uploads.push(inst_buf);
    Ok(())
}

const fn _device_ref(_: &DeviceRef) {}

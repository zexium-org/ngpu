use super::super::AccelerationStructureHandle;
use super::super::barriers;
use super::super::cast::saturating_u32;
use super::super::types::AccelState;
use super::build::{
    BuildEnv, TriangleSource, as_access_before, issue_build, post_build_barriers,
    pre_build_barriers, submit_barriers,
};
use super::common::{
    buffer_desc, create_committed, dummy_triangle_geom, rt_trace_enabled, upload_heap,
};
use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_ALL, D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0, D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, D3D12_RAYTRACING_GEOMETRY_DESC,
    D3D12_RAYTRACING_INSTANCE_DESC, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, ID3D12Device10, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

fn validate_triangle_build(dest_as: &AccelState, source: &TriangleSource) -> Result<()> {
    anyhow::ensure!(!dest_as.is_tlas, "build_blas destination is a TLAS");
    anyhow::ensure!(
        source.vertex_count <= dest_as.max_vertices,
        "build_blas vertex_count {} exceeds create-time max_vertices {}",
        source.vertex_count,
        dest_as.max_vertices
    );
    anyhow::ensure!(
        source.vertex_stride == dest_as.vertex_stride,
        "build_blas vertex_stride {} does not match create-time stride {}",
        source.vertex_stride,
        dest_as.vertex_stride
    );
    let primitive_count = if source.index_count > 0 {
        anyhow::ensure!(
            source.index_count.is_multiple_of(3),
            "build_blas index_count {} is not a multiple of 3",
            source.index_count
        );
        source.index_count / 3
    } else {
        source.vertex_count / 3
    };
    anyhow::ensure!(
        primitive_count <= dest_as.max_primitives,
        "build_blas primitive count {primitive_count} exceeds create-time max_triangles {}",
        dest_as.max_primitives
    );
    Ok(())
}

fn triangle_geometry(
    dest_as: &AccelState,
    source: &TriangleSource,
    vertex_buffer: &ID3D12Resource,
    index: Option<&super::super::types::BufferState>,
) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    let mut geom = dummy_triangle_geom(
        dest_as.max_vertices,
        dest_as.max_primitives,
        source.vertex_stride,
        index.is_some(),
    );
    let vaddr = unsafe { vertex_buffer.GetGPUVirtualAddress() } + source.vertex_offset;
    geom.Anonymous.Triangles.VertexBuffer.StartAddress = vaddr;
    geom.Anonymous.Triangles.VertexBuffer.StrideInBytes = u64::from(source.vertex_stride);
    geom.Anonymous.Triangles.VertexCount = source.vertex_count;
    if let Some(idx) = index {
        geom.Anonymous.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        geom.Anonymous.Triangles.IndexCount = source.index_count;
        geom.Anonymous.Triangles.IndexBuffer =
            unsafe { idx.resource.GetGPUVirtualAddress() } + source.index_offset;
    }
    geom
}

#[expect(clippy::vec_box)]
pub(super) fn record_blas_triangles(
    env: &BuildEnv<'_>,
    dest: AccelerationStructureHandle,
    source: &TriangleSource,
    geom_keep: &mut Vec<Box<D3D12_RAYTRACING_GEOMETRY_DESC>>,
) -> Result<()> {
    let dest_as = env.accels.entries.get(&dest).context("invalid BLAS")?;
    validate_triangle_build(dest_as, source)?;
    let vb = env
        .buffers
        .entries
        .get(&source.vertex_buffer)
        .context("invalid vertex buffer")?;
    let index = source
        .index_buffer
        .map(|h| env.buffers.entries.get(&h).context("invalid index buffer"))
        .transpose()?;

    anyhow::ensure!(
        !vb.is_withdraw_staging() && index.is_none_or(|idx| !idx.is_withdraw_staging()),
        "build_blas geometry buffer is on the readback heap"
    );
    let rebuild = dest_as.built.load(std::sync::atomic::Ordering::Relaxed);
    // First build rests in the init copy's broad access; rebuilds in `SHADER_RESOURCE`.
    // Upload-heap geometry rests in GENERIC_READ and cannot transition, so
    // it takes no barrier (declaring UAV on it is debug-layer 1332).
    let geom_access_before = if rebuild {
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
    } else {
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        )
    };
    let mut pre = pre_build_barriers(
        vb.is_storage()
            .then_some((&vb.resource, geom_access_before)),
        dest_as,
        as_access_before(),
    );
    if let Some(idx) = index.filter(|idx| idx.is_storage()) {
        pre.push(barriers::buffer_barrier_full(
            &idx.resource,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_ALL,
            geom_access_before,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ));
    }
    submit_barriers(env.cl7, &mut pre);
    super::super::compute::dump_info_queue(env.device, "BLAS pre-build barriers");

    geom_keep.push(Box::new(triangle_geometry(
        dest_as,
        source,
        &vb.resource,
        index,
    )));
    let Some(geom) = geom_keep.last() else {
        anyhow::bail!("geometry list empty after push");
    };
    issue_build(
        env,
        dest_as,
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: geom.as_ref(),
            },
        },
    );
    super::super::compute::dump_info_queue(env.device, "BLAS build");
    submit_barriers(env.cl7, &mut post_build_barriers(dest_as));
    super::super::compute::dump_info_queue(env.device, "BLAS post-build barriers");
    dest_as
        .built
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

fn pack_instance(
    inst: &crate::backend::AccelInstanceRecord,
    blas: &AccelState,
) -> D3D12_RAYTRACING_INSTANCE_DESC {
    D3D12_RAYTRACING_INSTANCE_DESC {
        Transform: inst.transform,
        _bitfield1: (inst.custom_index & 0x00ff_ffff) | (u32::from(inst.mask) << 24),
        _bitfield2: (D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE.0 as u32) << 24,
        AccelerationStructure: blas.gpu_va,
    }
}

fn upload_instances(
    device: &ID3D12Device10,
    packed: &[D3D12_RAYTRACING_INSTANCE_DESC],
) -> Result<ID3D12Resource> {
    let byte_len = std::mem::size_of_val(packed);
    let resource = create_committed(
        device,
        upload_heap(),
        buffer_desc(byte_len as u64, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    let mut mapped = std::ptr::null_mut();
    unsafe { resource.Map(0, None, Some(&raw mut mapped)) }?;
    unsafe {
        std::ptr::copy_nonoverlapping(packed.as_ptr().cast::<u8>(), mapped.cast::<u8>(), byte_len);
    }
    unsafe { resource.Unmap(0, None) };
    Ok(resource)
}

pub(super) fn record_tlas(
    env: &BuildEnv<'_>,
    dest: AccelerationStructureHandle,
    instances: &[crate::backend::AccelInstanceRecord],
    pending_deletions: &mut Vec<super::super::types::PendingDeletion>,
) -> Result<()> {
    let dest_as = env.accels.entries.get(&dest).context("invalid TLAS")?;
    anyhow::ensure!(dest_as.is_tlas, "build_tlas destination is a BLAS");
    anyhow::ensure!(
        saturating_u32(instances.len()) <= dest_as.max_primitives,
        "build_tlas instance count {} exceeds create-time max {}",
        instances.len(),
        dest_as.max_primitives
    );
    let blases = instances
        .iter()
        .map(|inst| {
            env.accels
                .entries
                .get(&inst.blas)
                .context("invalid instance BLAS")
        })
        .collect::<Result<Vec<_>>>()?;
    let packed: Vec<_> = instances
        .iter()
        .zip(&blases)
        .map(|(inst, blas)| pack_instance(inst, blas))
        .collect();
    let inst_res = upload_instances(env.device, &packed)?;
    let inst_va = unsafe { inst_res.GetGPUVirtualAddress() };

    // Upload-heap instance descriptors cannot transition; no input barrier.
    let mut pre = pre_build_barriers(None, dest_as, as_access_before());
    pre.extend(blases.iter().map(|blas| {
        barriers::buffer_barrier_full(
            &blas.resource,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        )
    }));
    submit_barriers(env.cl7, &mut pre);
    super::super::compute::dump_info_queue(env.device, "TLAS pre-build barriers");

    issue_build(
        env,
        dest_as,
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: saturating_u32(instances.len()),
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: inst_va,
            },
        },
    );
    super::super::compute::dump_info_queue(env.device, "TLAS build");
    submit_barriers(env.cl7, &mut post_build_barriers(dest_as));
    super::super::compute::dump_info_queue(env.device, "TLAS post-build barriers");
    dest_as
        .built
        .store(true, std::sync::atomic::Ordering::Relaxed);
    if rt_trace_enabled() {
        eprintln!(
            "[ngpu dx12 rt] tlas instances={} inst_va={inst_va:#x} blas_vas={:?}",
            instances.len(),
            blases.iter().map(|b| b.gpu_va).collect::<Vec<_>>()
        );
    }
    pending_deletions.push(super::super::types::PendingDeletion::StandaloneResource(
        inst_res,
    ));
    Ok(())
}

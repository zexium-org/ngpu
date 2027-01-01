use super::super::types::{AccelState, Dx12State};
use super::super::{AccelerationStructureHandle, DeviceHandle};
use super::common::{
    AccelPrebuild, buffer_desc, create_as_resource, create_committed, default_heap,
    prebuild_for_desc, rt_trace_enabled, write_as_srv,
};
use crate::backend::GpuAccelCreate;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
};

pub(in crate::backend::dx12) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    desc: &GpuAccelCreate,
) -> Result<AccelerationStructureHandle> {
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let raytracing_tier = state
        .adapters
        .iter()
        .find(|a| a.adapter_id == ld.adapter_id)
        .map_or(0, |a| a.gpu.raytracing_tier);
    anyhow::ensure!(
        state
            .adapters
            .iter()
            .find(|a| a.adapter_id == ld.adapter_id)
            .is_some_and(|a| a.gpu.has_dxr()),
        "DX12 adapter has no DXR acceleration structures (raytracing tier {raytracing_tier})"
    );

    let AccelPrebuild {
        is_tlas,
        sizes,
        max_primitives,
        max_vertices,
        vertex_stride,
    } = prebuild_for_desc(&ld.device, desc)?;

    let as_res = create_as_resource(&ld.device, sizes.ResultDataMaxSizeInBytes)?;
    let scratch = create_committed(
        &ld.device,
        default_heap(),
        buffer_desc(
            sizes.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    )?;
    let gpu_va = unsafe { as_res.GetGPUVirtualAddress() };
    if rt_trace_enabled() {
        eprintln!(
            "[ngpu dx12 rt] create {} tier={} result={} scratch={} va={gpu_va:#x}",
            if is_tlas { "tlas" } else { "blas" },
            raytracing_tier,
            sizes.ResultDataMaxSizeInBytes,
            sizes.ScratchDataSizeInBytes,
        );
    }

    let handle = state.resources.accels.write_unpoisoned().alloc_handle();
    let bindless_offset = {
        let offset = ld.resource_registry.register_accel(handle)?;
        write_as_srv(&ld, gpu_va, offset);
        Some(offset)
    };

    state.resources.accels.write_unpoisoned().entries.insert(
        handle,
        AccelState {
            device_handle,
            is_tlas,
            resource: as_res,
            gpu_va,
            bindless_offset,
            scratch,
            max_primitives,
            max_vertices,
            vertex_stride,
            built: std::sync::atomic::AtomicBool::new(false),
            estimated_bytes: sizes
                .ResultDataMaxSizeInBytes
                .saturating_add(sizes.ScratchDataSizeInBytes),
        },
    );
    super::super::compute::dump_info_queue(&ld.device, "accel create");
    Ok(handle)
}

pub(in crate::backend::dx12) fn destroy(state: &Dx12State, handle: AccelerationStructureHandle) {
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
        super::super::types::PendingDeletion::Accel {
            accel_handle: handle,
            resource: accel.resource,
            scratch: accel.scratch,
        },
        accel.estimated_bytes,
    );
}

pub(in crate::backend::dx12) fn bindless_index(
    state: &Dx12State,
    handle: AccelerationStructureHandle,
) -> Option<u32> {
    state
        .resources
        .accels
        .read_unpoisoned()
        .entries
        .get(&handle)
        .and_then(|a| a.bindless_offset)
}

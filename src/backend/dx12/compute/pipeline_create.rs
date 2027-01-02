use super::{
    ComputePipelineHandle, ComputePipelineState, D3D12_CACHED_PIPELINE_STATE,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_PIPELINE_STATE_FLAG_NONE, D3D12_SHADER_BYTECODE,
    DeviceHandle, Dx12State, ID3D12PipelineState, Result, ShaderHandle, pso_cache, shader,
};
use crate::sync::RwLockExt as _;
use anyhow::Context as _;

/// On failure with a cached blob, drops it and retries once without `CachedPSO`.
pub(in crate::backend::dx12) fn create_compute_pso(
    logical_device: &super::super::types::LogicalDevice,
    key: u64,
    cached_blob: Option<&[u8]>,
    mut pso_desc: D3D12_COMPUTE_PIPELINE_STATE_DESC,
    shader_debug_name: &str,
    device_handle: DeviceHandle,
) -> Result<ID3D12PipelineState> {
    let _tz = crate::tracy_zone!("ngpu.dx12.CreateComputePipelineState");
    let _st = crate::shader_timing::scope("dx12.CreateComputePipelineState", shader_debug_name);
    let mut try_drop_stale_cached_blob = cached_blob.is_some();
    loop {
        match unsafe {
            logical_device
                .device
                .CreateComputePipelineState(&raw const pso_desc)
        } {
            Ok(p) => return Ok(p),
            Err(e) if try_drop_stale_cached_blob => {
                let mut cache = logical_device.pso_cache.write_unpoisoned();
                cache.compute_blobs.remove(&key);
                let also_dropped = if pso_cache::is_driver_cache_mismatch(&e) {
                    pso_cache::drop_matching_driver_stamp(
                        &mut cache,
                        cached_blob.unwrap_or_default(),
                    )
                } else {
                    0
                };
                cache.dirty = true;
                drop(cache);
                tracing::warn!(
                    device = device_handle.raw(),
                    error = ?e,
                    also_dropped,
                    "discarding stale DX12 compute PSO blob; rebuilding without cache entry"
                );
                pso_desc.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
                try_drop_stale_cached_blob = false;
            }
            Err(e) => anyhow::bail!("Failed to create compute pipeline state: {e:?}"),
        }
    }
}

pub(in crate::backend::dx12) fn store_compute_pso_blob(
    logical_device: &super::super::types::LogicalDevice,
    key: u64,
    pipeline_state: &ID3D12PipelineState,
) -> Result<()> {
    let blob = unsafe {
        pipeline_state
            .GetCachedBlob()
            .context("GetCachedBlob (compute PSO)")?
    };
    let new_blob = unsafe { pso_cache::id3dblob_to_vec(&blob) };
    pso_cache::record_compute_blob(
        &mut logical_device.pso_cache.write_unpoisoned(),
        key,
        &new_blob,
    );
    Ok(())
}

pub(in crate::backend::dx12) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    compute_shader: ShaderHandle,
    debug_name: Option<&str>,
) -> Result<ComputePipelineHandle> {
    let cs_bytecode =
        shader::ensure_stage_compiled(state, compute_shader, crate::slang::SlangStage::Compute)?;

    let shader_debug_name =
        debug_name.map_or_else(|| format!("compute_shader#{compute_shader}"), str::to_owned);

    let key = pso_cache::compute_pso_key(&cs_bytecode);

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let root_signature = logical_device
        .bindless_root_signature
        .as_ref()
        .context("Bindless root signature not available")?
        .clone();

    tracing::debug!("Using shared bindless root signature for compute pipeline");

    let disk_blob_bytes: Option<Vec<u8>> = logical_device
        .pso_cache
        .read_unpoisoned()
        .compute_blobs
        .get(&key)
        .cloned();
    let cached_pso = disk_blob_bytes
        .as_ref()
        .map_or_default(|b| pso_cache::d3d12_cached_pso(b.as_slice()));

    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&root_signature) },
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: cs_bytecode.as_ptr().cast(),
            BytecodeLength: cs_bytecode.len(),
        },
        NodeMask: 0,
        CachedPSO: cached_pso,
        Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
    };

    let pipeline_state = create_compute_pso(
        logical_device,
        key,
        disk_blob_bytes.as_deref(),
        pso_desc,
        shader_debug_name.as_str(),
        device_handle,
    )?;
    store_compute_pso_blob(logical_device, key, &pipeline_state)?;

    let handle = state
        .resources
        .compute_pipelines
        .write_unpoisoned()
        .alloc_handle();

    let (cats, slot_kinds, strides) = state
        .resources
        .shaders
        .read_unpoisoned()
        .entries
        .get(&compute_shader)
        .and_then(|s| s.reflection.as_ref())
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.push_constant_slot_kinds.clone(),
                r.binding_element_strides.clone(),
            )
        });

    state
        .resources
        .compute_pipelines
        .write_unpoisoned()
        .entries
        .insert(
            handle,
            ComputePipelineState {
                device_handle,
                pipeline_state,
                root_signature,
                parameter_block_layouts: Vec::new(),
                push_constant_categories: cats.into(),
                push_constant_slot_kinds: slot_kinds,
                binding_element_strides: strides,
                shader_debug_name,
            },
        );

    tracing::debug!("Created compute pipeline {}", handle);
    Ok(handle)
}

pub(in crate::backend::dx12) fn destroy(state: &Dx12State, pipeline_handle: ComputePipelineHandle) {
    let Some(pipeline) = state
        .resources
        .compute_pipelines
        .write_unpoisoned()
        .entries
        .remove(&pipeline_handle)
    else {
        return;
    };
    super::super::context::queue_deferred_deletion(
        state,
        pipeline.device_handle,
        super::super::types::PendingDeletion::Pipeline {
            pso: pipeline.pipeline_state,
            root_signature: pipeline.root_signature,
        },
    );
}

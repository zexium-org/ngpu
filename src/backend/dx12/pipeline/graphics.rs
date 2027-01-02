use super::super::cast::saturating_u32;
use super::super::types::PipelineState;
use super::super::{Dx12State, PipelineHandle, pso_cache, shader, utils};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_CACHED_PIPELINE_STATE, D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
        D3D12_CULL_MODE_NONE, D3D12_FILL_MODE_SOLID, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, D3D12_INPUT_ELEMENT_DESC,
        D3D12_INPUT_LAYOUT_DESC, D3D12_RASTERIZER_DESC, D3D12_SHADER_BYTECODE, ID3D12PipelineState,
    },
    Dxgi::Common::DXGI_SAMPLE_DESC,
};
#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn create(
    state: &Dx12State,
    desc: &crate::backend::shared::GraphicsPipelineCreateDesc<'_>,
) -> Result<PipelineHandle> {
    let device_handle = desc.device_handle;
    let vertex_shader = desc.vertex_shader;
    let fragment_shader = desc.fragment_shader;
    let vertex_layout = desc.raster.vertex_layout;
    let topology = desc.raster.topology;
    let targets = desc.raster.targets;
    let vs_bytecode =
        shader::ensure_stage_compiled(state, vertex_shader, crate::slang::SlangStage::Vertex)?;
    let fs_bytecode =
        shader::ensure_stage_compiled(state, fragment_shader, crate::slang::SlangStage::Fragment)?;

    let shader_debug_name = desc.debug_name.map_or_else(
        || format!("shader(vs=#{vertex_shader}, fs=#{fragment_shader})"),
        str::to_owned,
    );

    let key = pso_cache::graphics_pso_key(
        &vs_bytecode,
        &fs_bytecode,
        vertex_layout,
        topology,
        targets,
        None,
        desc.raster.samples,
    );

    let (rtv_formats, rtv_count) = utils::rtv_formats_for_targets(targets);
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

    tracing::debug!("Using shared bindless root signature for graphics pipeline");

    let mut texcoord_index = 0u32;
    let input_elements: Vec<D3D12_INPUT_ELEMENT_DESC> = vertex_layout
        .attributes
        .iter()
        .map(|attr| {
            let (semantic_name, semantic_index) = if attr.location == 0 {
                (c"POSITION".as_ptr().cast::<u8>(), 0)
            } else {
                let is_color = match attr.format {
                    crate::types::VertexFormat::Float32x3
                    | crate::types::VertexFormat::Float32x4
                    | crate::types::VertexFormat::Unorm8x4
                    | crate::types::VertexFormat::Uint8x4 => attr.location == 1,
                    _ => false,
                };

                if is_color {
                    (c"COLOR".as_ptr().cast::<u8>(), 0)
                } else {
                    let idx = texcoord_index;
                    texcoord_index += 1;
                    (c"TEXCOORD".as_ptr().cast::<u8>(), idx)
                }
            };
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(semantic_name),
                SemanticIndex: semantic_index,
                Format: utils::vertex_format_to_dxgi(attr.format),
                InputSlot: 0,
                AlignedByteOffset: attr.offset,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            }
        })
        .collect();

    let pso_cache_arc = std::sync::Arc::clone(&logical_device.pso_cache);
    let disk_blob_bytes: Option<Vec<u8>> = pso_cache_arc
        .read_unpoisoned()
        .graphics_blobs
        .get(&key)
        .cloned();
    let mut try_drop_stale_cached_blob = disk_blob_bytes.is_some();
    let cached_pso = disk_blob_bytes
        .as_ref()
        .map_or_default(|b| pso_cache::d3d12_cached_pso(b.as_slice()));

    let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&root_signature) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs_bytecode.as_ptr().cast(),
            BytecodeLength: vs_bytecode.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: fs_bytecode.as_ptr().cast(),
            BytecodeLength: fs_bytecode.len(),
        },
        BlendState: utils::blend_desc_for_targets(targets),
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            FrontCounterClockwise: true.into(),
            DepthBias: 0,
            DepthBiasClamp: 0.0,
            SlopeScaledDepthBias: 0.0,
            DepthClipEnable: true.into(),
            MultisampleEnable: false.into(),
            AntialiasedLineEnable: false.into(),
            ForcedSampleCount: 0,
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
        },
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: input_elements.as_ptr(),
            NumElements: saturating_u32(input_elements.len()),
        },
        PrimitiveTopologyType: utils::topology_type_to_d3d12(topology),
        NumRenderTargets: rtv_count,
        RTVFormats: rtv_formats,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: desc.raster.samples.get(),
            Quality: 0,
        },
        CachedPSO: cached_pso,
        ..Default::default()
    };

    let pipeline_state: ID3D12PipelineState = loop {
        match unsafe {
            logical_device
                .device
                .CreateGraphicsPipelineState(&raw const pso_desc)
        } {
            Ok(p) => break p,
            Err(e) if try_drop_stale_cached_blob => {
                let mut cache = pso_cache_arc.write_unpoisoned();
                cache.graphics_blobs.remove(&key);
                let also_dropped = if pso_cache::is_driver_cache_mismatch(&e) {
                    pso_cache::drop_matching_driver_stamp(
                        &mut cache,
                        disk_blob_bytes.as_deref().unwrap_or_default(),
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
                    "discarding stale DX12 graphics PSO blob; rebuilding without cache entry"
                );
                pso_desc.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
                try_drop_stale_cached_blob = false;
            }
            Err(e) => anyhow::bail!("Failed to create DX12 graphics pipeline state: {e:?}"),
        }
    };

    let blob = unsafe {
        pipeline_state
            .GetCachedBlob()
            .context("GetCachedBlob (graphics PSO)")?
    };
    let new_blob = unsafe { pso_cache::id3dblob_to_vec(&blob) };

    pso_cache::record_graphics_blob(&mut pso_cache_arc.write_unpoisoned(), key, &new_blob);

    let handle = state.resources.pipelines.write_unpoisoned().alloc_handle();

    let shaders_read = state.resources.shaders.read_unpoisoned();
    let (cats, slot_kinds, strides) = shaders_read
        .entries
        .get(&fragment_shader)
        .and_then(|s| s.reflection.as_ref())
        .or_else(|| {
            shaders_read
                .entries
                .get(&vertex_shader)
                .and_then(|s| s.reflection.as_ref())
        })
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.push_constant_slot_kinds.clone(),
                r.binding_element_strides.clone(),
            )
        });
    drop(shaders_read);

    state.resources.pipelines.write_unpoisoned().entries.insert(
        handle,
        PipelineState {
            device_handle,
            pso: pipeline_state,
            root_signature,
            vertex_stride: vertex_layout.stride,
            topology,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: cats.into(),
            push_constant_slot_kinds: slot_kinds,
            binding_element_strides: strides,
            shader_debug_name,
            is_mesh: false,
        },
    );

    tracing::debug!("Created render pipeline {}", handle);
    Ok(handle)
}

#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn create_with_depth(
    state: &Dx12State,
    desc: &crate::backend::shared::GraphicsPipelineCreateDesc<'_>,
) -> Result<PipelineHandle> {
    let device_handle = desc.device_handle;
    let vertex_shader = desc.vertex_shader;
    let fragment_shader = desc.fragment_shader;
    let vertex_layout = desc.raster.vertex_layout;
    let topology = desc.raster.topology;
    let targets = desc.raster.targets;
    let depth_stencil = desc.raster.depth_stencil;
    let vs_bytecode =
        shader::ensure_stage_compiled(state, vertex_shader, crate::slang::SlangStage::Vertex)?;
    let fs_bytecode =
        shader::ensure_stage_compiled(state, fragment_shader, crate::slang::SlangStage::Fragment)?;

    let shader_debug_name = desc.debug_name.map_or_else(
        || format!("shader(vs=#{vertex_shader}, fs=#{fragment_shader})"),
        str::to_owned,
    );

    let key = pso_cache::graphics_pso_key(
        &vs_bytecode,
        &fs_bytecode,
        vertex_layout,
        topology,
        targets,
        depth_stencil,
        desc.raster.samples,
    );

    let (rtv_formats, rtv_count) = utils::rtv_formats_for_targets(targets);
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

    let mut texcoord_index = 0u32;
    let input_elements: Vec<D3D12_INPUT_ELEMENT_DESC> = vertex_layout
        .attributes
        .iter()
        .map(|attr| {
            let (semantic_name, semantic_index) = if attr.location == 0 {
                (c"POSITION".as_ptr().cast::<u8>(), 0)
            } else {
                let is_color = match attr.format {
                    crate::types::VertexFormat::Float32x3
                    | crate::types::VertexFormat::Float32x4
                    | crate::types::VertexFormat::Unorm8x4
                    | crate::types::VertexFormat::Uint8x4 => attr.location == 1,
                    _ => false,
                };
                if is_color {
                    (c"COLOR".as_ptr().cast::<u8>(), 0)
                } else {
                    let idx = texcoord_index;
                    texcoord_index += 1;
                    (c"TEXCOORD".as_ptr().cast::<u8>(), idx)
                }
            };
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(semantic_name),
                SemanticIndex: semantic_index,
                Format: utils::vertex_format_to_dxgi(attr.format),
                InputSlot: 0,
                AlignedByteOffset: attr.offset,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            }
        })
        .collect();

    let (depth_stencil_desc, dsv_format) = utils::depth_stencil_state(depth_stencil);

    let pso_cache_arc = std::sync::Arc::clone(&logical_device.pso_cache);
    let disk_blob_bytes: Option<Vec<u8>> = pso_cache_arc
        .read_unpoisoned()
        .graphics_blobs
        .get(&key)
        .cloned();
    let mut try_drop_stale_cached_blob = disk_blob_bytes.is_some();
    let cached_pso = disk_blob_bytes
        .as_ref()
        .map_or_default(|b| pso_cache::d3d12_cached_pso(b.as_slice()));

    let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&root_signature) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs_bytecode.as_ptr().cast(),
            BytecodeLength: vs_bytecode.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: fs_bytecode.as_ptr().cast(),
            BytecodeLength: fs_bytecode.len(),
        },
        BlendState: utils::blend_desc_for_targets(targets),
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            FrontCounterClockwise: true.into(),
            DepthBias: 0,
            DepthBiasClamp: 0.0,
            SlopeScaledDepthBias: 0.0,
            DepthClipEnable: true.into(),
            MultisampleEnable: false.into(),
            AntialiasedLineEnable: false.into(),
            ForcedSampleCount: 0,
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
        },
        DepthStencilState: depth_stencil_desc,
        DSVFormat: dsv_format,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: input_elements.as_ptr(),
            NumElements: saturating_u32(input_elements.len()),
        },
        PrimitiveTopologyType: utils::topology_type_to_d3d12(topology),
        NumRenderTargets: rtv_count,
        RTVFormats: rtv_formats,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: desc.raster.samples.get(),
            Quality: 0,
        },
        CachedPSO: cached_pso,
        ..Default::default()
    };

    let pipeline_state: ID3D12PipelineState = loop {
        match unsafe {
            logical_device
                .device
                .CreateGraphicsPipelineState(&raw const pso_desc)
        } {
            Ok(p) => break p,
            Err(e) if try_drop_stale_cached_blob => {
                let mut cache = pso_cache_arc.write_unpoisoned();
                cache.graphics_blobs.remove(&key);
                let also_dropped = if pso_cache::is_driver_cache_mismatch(&e) {
                    pso_cache::drop_matching_driver_stamp(
                        &mut cache,
                        disk_blob_bytes.as_deref().unwrap_or_default(),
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
                    "discarding stale DX12 graphics depth-PSO blob; rebuilding without cache entry"
                );
                pso_desc.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
                try_drop_stale_cached_blob = false;
            }
            Err(e) => anyhow::bail!("Failed to create DX12 depth graphics pipeline state: {e:?}"),
        }
    };

    let blob = unsafe {
        pipeline_state
            .GetCachedBlob()
            .context("GetCachedBlob (graphics depth PSO)")?
    };
    let new_blob = unsafe { pso_cache::id3dblob_to_vec(&blob) };

    pso_cache::record_graphics_blob(&mut pso_cache_arc.write_unpoisoned(), key, &new_blob);

    let handle = state.resources.pipelines.write_unpoisoned().alloc_handle();

    let shaders_read = state.resources.shaders.read_unpoisoned();
    let (cats, slot_kinds, strides) = shaders_read
        .entries
        .get(&fragment_shader)
        .and_then(|s| s.reflection.as_ref())
        .or_else(|| {
            shaders_read
                .entries
                .get(&vertex_shader)
                .and_then(|s| s.reflection.as_ref())
        })
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.push_constant_slot_kinds.clone(),
                r.binding_element_strides.clone(),
            )
        });
    drop(shaders_read);

    state.resources.pipelines.write_unpoisoned().entries.insert(
        handle,
        PipelineState {
            device_handle,
            pso: pipeline_state,
            root_signature,
            vertex_stride: vertex_layout.stride,
            topology,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: cats.into(),
            push_constant_slot_kinds: slot_kinds,
            binding_element_strides: strides,
            shader_debug_name,
            is_mesh: false,
        },
    );

    tracing::debug!("Created depth pipeline {}", handle);
    Ok(handle)
}

pub(in crate::backend::dx12) fn destroy(state: &Dx12State, pipeline_handle: PipelineHandle) {
    let Some(pipeline) = state
        .resources
        .pipelines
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
            pso: pipeline.pso,
            root_signature: pipeline.root_signature,
        },
    );
}

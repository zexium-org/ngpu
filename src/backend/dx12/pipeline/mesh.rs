use super::super::types::PipelineState;
use super::super::{DeviceHandle, Dx12State, PipelineHandle, shader, utils};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_BLEND_DESC, D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF, D3D12_CULL_MODE_NONE,
        D3D12_DEPTH_STENCIL_DESC, D3D12_FILL_MODE_SOLID, D3D12_PIPELINE_STATE_STREAM_DESC,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, D3D12_PRIMITIVE_TOPOLOGY_TYPE,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC, D3D12_RT_FORMAT_ARRAY,
        D3D12_SHADER_BYTECODE, ID3D12PipelineState,
    },
    Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC},
};

#[repr(C, align(8))]
struct PsoSubobject<T> {
    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    value: T,
}

#[repr(C)]
struct MeshPsoTail {
    ms: PsoSubobject<D3D12_SHADER_BYTECODE>,
    ps: PsoSubobject<D3D12_SHADER_BYTECODE>,
    blend: PsoSubobject<D3D12_BLEND_DESC>,
    rasterizer: PsoSubobject<D3D12_RASTERIZER_DESC>,
    depth_stencil: PsoSubobject<D3D12_DEPTH_STENCIL_DESC>,
    rtv: PsoSubobject<D3D12_RT_FORMAT_ARRAY>,
    dsv: PsoSubobject<DXGI_FORMAT>,
    sample_mask: PsoSubobject<u32>,
    sample_desc: PsoSubobject<DXGI_SAMPLE_DESC>,
    topology: PsoSubobject<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
}

#[repr(C)]
struct MeshPsoStream {
    root_signature: PsoSubobject<*mut core::ffi::c_void>,
    tail: MeshPsoTail,
}

#[repr(C)]
struct MeshPsoStreamWithAmp {
    root_signature: PsoSubobject<*mut core::ffi::c_void>,
    as_shader: PsoSubobject<D3D12_SHADER_BYTECODE>,
    tail: MeshPsoTail,
}

const fn shader_bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

const fn mesh_pso_tail(
    ms: &[u8],
    ps: &[u8],
    blend: &D3D12_BLEND_DESC,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth_stencil: D3D12_DEPTH_STENCIL_DESC,
    rtv: D3D12_RT_FORMAT_ARRAY,
    dsv: DXGI_FORMAT,
) -> MeshPsoTail {
    MeshPsoTail {
        ms: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
            value: shader_bytecode(ms),
        },
        ps: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            value: shader_bytecode(ps),
        },
        blend: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
            value: *blend,
        },
        rasterizer: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            value: rasterizer,
        },
        depth_stencil: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
            value: depth_stencil,
        },
        rtv: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            value: rtv,
        },
        dsv: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            value: dsv,
        },
        sample_mask: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            value: u32::MAX,
        },
        sample_desc: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            value: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        },
        topology: PsoSubobject {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            value: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        },
    }
}

fn mesh_rasterizer_desc() -> D3D12_RASTERIZER_DESC {
    D3D12_RASTERIZER_DESC {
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
    }
}

fn create_mesh_pso(
    logical_device: &super::super::types::LogicalDevice,
    root: PsoSubobject<*mut core::ffi::c_void>,
    tail: MeshPsoTail,
    amplification_bytecode: Option<&[u8]>,
) -> Result<ID3D12PipelineState> {
    if let Some(as_bytes) = amplification_bytecode {
        let mut stream = MeshPsoStreamWithAmp {
            root_signature: root,
            as_shader: PsoSubobject {
                ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
                value: shader_bytecode(as_bytes),
            },
            tail,
        };
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: std::mem::size_of_val(&stream),
            pPipelineStateSubobjectStream: std::ptr::addr_of_mut!(stream).cast(),
        };
        unsafe { logical_device.device.CreatePipelineState(&raw const desc) }
            .context("CreatePipelineState (mesh+amplification PSO)")
    } else {
        let mut stream = MeshPsoStream {
            root_signature: root,
            tail,
        };
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: std::mem::size_of_val(&stream),
            pPipelineStateSubobjectStream: std::ptr::addr_of_mut!(stream).cast(),
        };
        unsafe { logical_device.device.CreatePipelineState(&raw const desc) }
            .context("CreatePipelineState (mesh PSO)")
    }
}

#[expect(clippy::too_many_arguments)]
pub(in crate::backend::dx12) fn create_mesh(
    state: &Dx12State,
    device_handle: DeviceHandle,
    mesh_shader: super::super::ShaderHandle,
    fragment_shader: super::super::ShaderHandle,
    amplification_shader: Option<super::super::ShaderHandle>,
    raster: &crate::backend::shared::PipelineDesc<'_>,
    depth_stencil: Option<&crate::types::DepthStencilState>,
    debug_name: Option<&str>,
) -> Result<PipelineHandle> {
    let ms_bytecode =
        shader::ensure_stage_compiled(state, mesh_shader, crate::slang::SlangStage::Mesh)?;
    let ps_bytecode =
        shader::ensure_stage_compiled(state, fragment_shader, crate::slang::SlangStage::Fragment)?;
    let as_bytecode = match amplification_shader {
        Some(h) => Some(shader::ensure_stage_compiled(
            state,
            h,
            crate::slang::SlangStage::Amplification,
        )?),
        None => None,
    };
    let shader_debug_name =
        debug_name.map_or_else(|| format!("mesh_pipeline#{mesh_shader}"), str::to_owned);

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

    let (depth_stencil_desc, dsv_format) = utils::depth_stencil_state(depth_stencil);

    let blend = utils::blend_desc_for_targets(raster.targets);
    let rasterizer = mesh_rasterizer_desc();
    let (rtv_formats, rtv_count) = utils::rtv_formats_for_targets(raster.targets);
    let rtv = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: rtv_count,
        RTFormats: rtv_formats,
    };

    let root = PsoSubobject {
        ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        value: unsafe { std::mem::transmute_copy(&root_signature) },
    };
    let tail = mesh_pso_tail(
        &ms_bytecode,
        &ps_bytecode,
        &blend,
        rasterizer,
        depth_stencil_desc,
        rtv,
        dsv_format,
    );

    let pipeline_state = create_mesh_pso(logical_device, root, tail, as_bytecode.as_deref())?;

    let handle = state.resources.pipelines.write_unpoisoned().alloc_handle();
    let shaders_read = state.resources.shaders.read_unpoisoned();
    let (cats, slot_kinds, strides) = shaders_read
        .entries
        .get(&mesh_shader)
        .and_then(|s| s.reflection.as_ref())
        .or_else(|| {
            shaders_read
                .entries
                .get(&fragment_shader)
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
            vertex_stride: 0,
            topology: crate::types::PrimitiveTopology::TriangleList,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: cats.into(),
            push_constant_slot_kinds: slot_kinds,
            binding_element_strides: strides,
            shader_debug_name,
            is_mesh: true,
        },
    );
    tracing::debug!("Created mesh pipeline {}", handle);
    Ok(handle)
}

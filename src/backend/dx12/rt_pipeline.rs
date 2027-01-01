//! DXR state objects, shader-binding tables, and `DispatchRays`.

use super::cast::saturating_u32;
use super::shader;
use super::types::{Dx12State, RayTracingPipelineState};
use super::{DeviceHandle, RayTracingPipelineHandle, ShaderHandle};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_DISPATCH_RAYS_DESC, D3D12_DXIL_LIBRARY_DESC, D3D12_EXPORT_DESC, D3D12_EXPORT_FLAGS,
    D3D12_GLOBAL_ROOT_SIGNATURE, D3D12_GPU_VIRTUAL_ADDRESS_RANGE,
    D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_HIT_GROUP_DESC, D3D12_HIT_GROUP_TYPE_TRIANGLES, D3D12_RANGE,
    D3D12_RAYTRACING_PIPELINE_CONFIG, D3D12_RAYTRACING_SHADER_CONFIG,
    D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT, D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_SHADER_BYTECODE,
    D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES, D3D12_STATE_OBJECT_DESC,
    D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, D3D12_STATE_SUBOBJECT, D3D12_STATE_SUBOBJECT_TYPE,
    D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
    D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG,
    D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Device10, ID3D12GraphicsCommandList4, ID3D12Resource, ID3D12RootSignature,
    ID3D12StateObject, ID3D12StateObjectProperties,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
use windows::core::{Interface, PCWSTR};

/// Hit attributes are the built-in triangle barycentrics (`float2`)
/// only; see the contract on `RayTracingPipelineDesc`.
const MAX_ATTRIBUTE_SIZE_BYTES: u32 = 8;

/// Trace recursion depth is 1 by API contract: miss and closest-hit
/// shaders must not call `TraceRay`.
const MAX_TRACE_RECURSION_DEPTH: u32 = 1;

fn utf16(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Payload size from miss / closest-hit reflection. Both stages must
/// declare the same payload type; a size disagreement is a shader
/// contract violation, and no reflected size at all is an explicit
/// error rather than a guessed constant.
fn ray_payload_size(
    state: &Dx12State,
    miss: ShaderHandle,
    closest_hit: ShaderHandle,
) -> Result<u32> {
    let shaders = state.resources.shaders.read_unpoisoned();
    let size_of = |handle: ShaderHandle| {
        shaders
            .entries
            .get(&handle)
            .and_then(|shader| shader.reflection.as_ref())
            .and_then(|reflection| reflection.ray_payload_size)
    };
    match (size_of(miss), size_of(closest_hit)) {
        (Some(miss_size), Some(hit_size)) if miss_size != hit_size => anyhow::bail!(
            "ray payload size mismatch: miss declares {miss_size} bytes, \
             closest-hit declares {hit_size} bytes; all stages must use \
             the same payload type"
        ),
        (Some(size), _) | (_, Some(size)) => Ok(size),
        (None, None) => anyhow::bail!(
            "could not determine ray payload size from shader reflection; \
             miss and closest-hit must declare an inout payload parameter"
        ),
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    let a = a.max(1);
    v.div_ceil(a) * a
}

pub(super) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    raygen: ShaderHandle,
    miss: ShaderHandle,
    closest_hit: ShaderHandle,
    debug_name: Option<&str>,
) -> Result<RayTracingPipelineHandle> {
    anyhow::ensure!(
        supports_ray_tracing_pipelines(state, device_handle),
        "DX12 adapter has no DXR ray tracing pipelines"
    );

    let rgen_dxil =
        shader::ensure_stage_compiled(state, raygen, crate::slang::SlangStage::RayGeneration)?;
    let miss_dxil = shader::ensure_stage_compiled(state, miss, crate::slang::SlangStage::Miss)?;
    let chit_dxil =
        shader::ensure_stage_compiled(state, closest_hit, crate::slang::SlangStage::ClosestHit)?;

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

    let payload_size = ray_payload_size(state, miss, closest_hit)?;
    let names = ExportNames::new();
    let state_object = create_state_object(
        &logical_device.device,
        &root_signature,
        [&rgen_dxil, &miss_dxil, &chit_dxil],
        &names,
        payload_size,
    )?;

    let props: ID3D12StateObjectProperties =
        state_object.cast().context("ID3D12StateObjectProperties")?;
    let id_size = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES as usize;
    let rgen_id = copy_shader_identifier(&props, &names.rgen, id_size)?;
    let miss_id = copy_shader_identifier(&props, &names.miss, id_size)?;
    let hit_id = copy_shader_identifier(&props, &names.hit_group, id_size)?;

    let record = align_up(
        id_size as u64,
        u64::from(D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT),
    );
    let region = align_up(
        record,
        u64::from(D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT),
    );
    let sbt = build_shader_table(
        &logical_device.device,
        [&rgen_id, &miss_id, &hit_id],
        region,
    )?;

    let base = unsafe { sbt.GetGPUVirtualAddress() };
    let shader_debug_name =
        debug_name.map_or_else(|| format!("rt_pipeline#{raygen}"), str::to_owned);

    let mut table = state.resources.rt_pipelines.write_unpoisoned();
    let handle = table.alloc_handle();
    table.entries.insert(
        handle,
        RayTracingPipelineState {
            device_handle,
            state_object,
            root_signature,
            sbt,
            raygen_va: base,
            raygen_size: region,
            miss_va: base + region,
            miss_size: region,
            miss_stride: region,
            hit_va: base + region * 2,
            hit_size: region,
            hit_stride: region,
            push_constant_categories: std::sync::Arc::from(Vec::new()),
            push_constant_slot_kinds: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name,
        },
    );
    drop(table);
    Ok(handle)
}

fn supports_ray_tracing_pipelines(state: &Dx12State, device_handle: DeviceHandle) -> bool {
    state
        .devices
        .logical
        .get(&device_handle)
        .and_then(|ld| {
            state
                .adapters
                .iter()
                .find(|a| a.adapter_id == ld.adapter_id)
        })
        .is_some_and(|a| {
            a.gpu
                .caps
                .contains(super::types::AdapterCaps::RAY_TRACING_PIPELINES)
        })
}

struct ExportNames {
    rgen: Vec<u16>,
    miss: Vec<u16>,
    chit: Vec<u16>,
    hit_group: Vec<u16>,
}

impl ExportNames {
    fn new() -> Self {
        Self {
            rgen: utf16("rgen_main"),
            miss: utf16("rmiss_main"),
            chit: utf16("rchit_main"),
            hit_group: utf16("HitGroup"),
        }
    }
}

const fn export_desc(name: &[u16]) -> D3D12_EXPORT_DESC {
    D3D12_EXPORT_DESC {
        Name: PCWSTR(name.as_ptr()),
        ExportToRename: PCWSTR::null(),
        Flags: D3D12_EXPORT_FLAGS(0),
    }
}

const fn dxil_library(dxil: &[u8], export: &D3D12_EXPORT_DESC) -> D3D12_DXIL_LIBRARY_DESC {
    D3D12_DXIL_LIBRARY_DESC {
        DXILLibrary: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr().cast(),
            BytecodeLength: dxil.len(),
        },
        NumExports: 1,
        pExports: std::ptr::from_ref(export),
    }
}

const fn subobject<T>(ty: D3D12_STATE_SUBOBJECT_TYPE, desc: &T) -> D3D12_STATE_SUBOBJECT {
    D3D12_STATE_SUBOBJECT {
        Type: ty,
        pDesc: std::ptr::from_ref(desc).cast(),
    }
}

fn create_state_object(
    device: &ID3D12Device10,
    root_signature: &ID3D12RootSignature,
    [rgen_dxil, miss_dxil, chit_dxil]: [&[u8]; 3],
    names: &ExportNames,
    payload_size: u32,
) -> Result<ID3D12StateObject> {
    let export_rgen = export_desc(&names.rgen);
    let export_miss = export_desc(&names.miss);
    let export_chit = export_desc(&names.chit);
    let lib_rgen = dxil_library(rgen_dxil, &export_rgen);
    let lib_miss = dxil_library(miss_dxil, &export_miss);
    let lib_chit = dxil_library(chit_dxil, &export_chit);

    let hit_group = D3D12_HIT_GROUP_DESC {
        HitGroupExport: PCWSTR(names.hit_group.as_ptr()),
        Type: D3D12_HIT_GROUP_TYPE_TRIANGLES,
        AnyHitShaderImport: PCWSTR::null(),
        ClosestHitShaderImport: PCWSTR(names.chit.as_ptr()),
        IntersectionShaderImport: PCWSTR::null(),
    };
    let shader_config = D3D12_RAYTRACING_SHADER_CONFIG {
        MaxPayloadSizeInBytes: payload_size,
        MaxAttributeSizeInBytes: MAX_ATTRIBUTE_SIZE_BYTES,
    };
    let pipeline_config = D3D12_RAYTRACING_PIPELINE_CONFIG {
        MaxTraceRecursionDepth: MAX_TRACE_RECURSION_DEPTH,
    };
    let global_rs = D3D12_GLOBAL_ROOT_SIGNATURE {
        pGlobalRootSignature: unsafe { std::mem::transmute_copy(root_signature) },
    };

    let subobjects = [
        subobject(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_rgen),
        subobject(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_miss),
        subobject(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_chit),
        subobject(D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hit_group),
        subobject(
            D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG,
            &shader_config,
        ),
        subobject(
            D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG,
            &pipeline_config,
        ),
        subobject(D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &global_rs),
    ];
    let desc = D3D12_STATE_OBJECT_DESC {
        Type: D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
        NumSubobjects: saturating_u32(subobjects.len()),
        pSubobjects: subobjects.as_ptr(),
    };

    unsafe { device.CreateStateObject(&raw const desc) }.context("CreateStateObject (DXR pipeline)")
}

fn copy_shader_identifier(
    props: &ID3D12StateObjectProperties,
    name: &[u16],
    id_size: usize,
) -> Result<Vec<u8>> {
    let ptr = unsafe { props.GetShaderIdentifier(PCWSTR(name.as_ptr())) };
    anyhow::ensure!(!ptr.is_null(), "GetShaderIdentifier returned null");
    Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), id_size) }.to_vec())
}

fn build_shader_table(
    device: &ID3D12Device10,
    ids: [&[u8]; 3],
    region: u64,
) -> Result<ID3D12Resource> {
    let sbt_size = region * 3;
    let sbt_bytes = usize::try_from(sbt_size)?;
    let region_bytes = usize::try_from(region)?;
    let sbt = create_upload_buffer(device, sbt_size)?;

    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    unsafe { sbt.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .context("map DXR SBT")?;
    let bytes = unsafe { std::slice::from_raw_parts_mut(mapped.cast::<u8>(), sbt_bytes) };
    let filled = fill_shader_records(bytes, ids, region_bytes);
    unsafe { sbt.Unmap(0, None) };
    filled?;
    Ok(sbt)
}

fn fill_shader_records(bytes: &mut [u8], ids: [&[u8]; 3], region: usize) -> Result<()> {
    bytes.fill(0);
    for (slot, id) in ids.into_iter().enumerate() {
        let offset = slot * region;
        bytes
            .get_mut(offset..offset + id.len())
            .context("DXR SBT record out of range")?
            .copy_from_slice(id);
    }
    Ok(())
}

fn create_upload_buffer(device: &ID3D12Device10, size: u64) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut resource,
        )
    }
    .context("DXR SBT CreateCommittedResource")?;
    resource.context("DXR SBT resource is None")
}

pub(super) fn destroy(state: &Dx12State, handle: RayTracingPipelineHandle) {
    let Some(pipeline) = state
        .resources
        .rt_pipelines
        .write_unpoisoned()
        .entries
        .remove(&handle)
    else {
        return;
    };
    super::context::queue_deferred_deletion(
        state,
        pipeline.device_handle,
        super::types::PendingDeletion::RayTracingPipeline {
            state_object: pipeline.state_object,
            root_signature: pipeline.root_signature,
            sbt: pipeline.sbt,
        },
    );
}

pub(super) fn dispatch_rays(
    cl4: &ID3D12GraphicsCommandList4,
    ps: &RayTracingPipelineState,
    width: u32,
    height: u32,
    depth: u32,
) {
    let desc = D3D12_DISPATCH_RAYS_DESC {
        RayGenerationShaderRecord: D3D12_GPU_VIRTUAL_ADDRESS_RANGE {
            StartAddress: ps.raygen_va,
            SizeInBytes: ps.raygen_size,
        },
        MissShaderTable: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
            StartAddress: ps.miss_va,
            SizeInBytes: ps.miss_size,
            StrideInBytes: ps.miss_stride,
        },
        HitGroupTable: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
            StartAddress: ps.hit_va,
            SizeInBytes: ps.hit_size,
            StrideInBytes: ps.hit_stride,
        },
        CallableShaderTable: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE::default(),
        Width: width,
        Height: height,
        Depth: depth,
    };
    unsafe {
        cl4.SetPipelineState1(&ps.state_object);
        cl4.DispatchRays(&raw const desc);
    }
}

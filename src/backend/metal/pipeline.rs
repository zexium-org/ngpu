//! Graphics pipeline management logic.

use super::super::shared::GraphicsPipelineCreateDesc;
use super::super::{DeviceHandle, PipelineHandle, ShaderHandle};
use super::mtl;
use mtl::{MTLDevice as _, MTLLibrary as _};
use super::types::{MetalState, PipelineState, ShaderState};
use super::utils::{
    blend_factor_to_mtl, blend_op_to_mtl, compare_to_mtl, depth_format_to_mtl, format_to_mtl,
    topology_to_mtl, vertex_format_to_mtl,
};
use crate::backend::GpuMeshPipelineDesc;
use crate::slang::SlangStage;
use crate::types::{ColorTargetState, ColorWrites, DepthStencilState};
use anyhow::{Context, Result};

/// Enable blending on `attachment` per `blend`. `None` keeps Metal's default (blending disabled).
fn write_mask_to_mtl(mask: ColorWrites) -> mtl::MTLColorWriteMask {
    [
        (ColorWrites::RED, mtl::MTLColorWriteMask::Red),
        (ColorWrites::GREEN, mtl::MTLColorWriteMask::Green),
        (ColorWrites::BLUE, mtl::MTLColorWriteMask::Blue),
        (ColorWrites::ALPHA, mtl::MTLColorWriteMask::Alpha),
    ]
    .into_iter()
    .filter(|(channel, _)| mask.contains(*channel))
    .fold(mtl::MTLColorWriteMask::empty(), |flags, (_, flag)| {
        flags | flag
    })
}

/// Pixel format, blend, and write mask of color attachment `slot` for each target.
fn apply_color_targets(
    attachments: &mtl::RenderPipelineColorAttachmentDescriptorArrayRef,
    targets: &[ColorTargetState],
) -> Result<()> {
    for (slot, target) in targets.iter().enumerate() {
        // SAFETY: the receiver is a descriptor created in this function and not yet shared with Metal;
        // the argument is a plain value or a live object reference.
        let attachment = unsafe { attachments
            .objectAtIndexedSubscript(mtl::ns_uint(slot)) };
        attachment.setPixelFormat(format_to_mtl(target.format));
        attachment.setWriteMask(write_mask_to_mtl(target.write_mask));
        let Some(blend) = target.blend else {
            continue;
        };
        attachment.setBlendingEnabled(true);
        attachment.setSourceRGBBlendFactor(blend_factor_to_mtl(blend.color.src_factor));
        attachment.setDestinationRGBBlendFactor(blend_factor_to_mtl(blend.color.dst_factor));
        attachment.setRgbBlendOperation(blend_op_to_mtl(blend.color.op));
        attachment.setSourceAlphaBlendFactor(blend_factor_to_mtl(blend.alpha.src_factor));
        attachment.setDestinationAlphaBlendFactor(blend_factor_to_mtl(blend.alpha.dst_factor));
        attachment.setAlphaBlendOperation(blend_op_to_mtl(blend.alpha.op));
    }
    Ok(())
}

/// Entry function `entry` of the `stage` library of `shader`.
fn stage_function(shader: &ShaderState, stage: SlangStage, entry: &str) -> Result<mtl::Function> {
    let library = super::shader::stage_library(shader, stage)
        .with_context(|| format!("{stage:?} library missing after compile"))?;
    library
        .newFunctionWithName(&mtl::NSString::from_str(entry)).ok_or_else(|| anyhow::anyhow!("newFunctionWithName returned nil"))
        .map_err(|e| anyhow::anyhow!("Failed to get {stage:?} function `{entry}`: {e}"))
}

/// Vertex descriptor with one interleaved buffer at `VERTEX_BUFFER_START_SLOT`.
fn vertex_descriptor(
    vertex_layout: &crate::types::VertexBufferLayout,
) -> Result<mtl::VertexDescriptor> {
    let descriptor = mtl::MTLVertexDescriptor::new();
    // SAFETY: the receiver is a descriptor created in this function and not yet shared with Metal; the
    // argument is a plain value or a live object reference.
    let layout = unsafe { descriptor
        .layouts()
        .objectAtIndexedSubscript(mtl::ns_uint(super::types::VERTEX_BUFFER_START_SLOT)) };
    // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
    unsafe { layout.setStride(mtl::ns_uint(vertex_layout.stride)); }
    layout.setStepFunction(mtl::MTLVertexStepFunction::PerVertex);
    for attr in &vertex_layout.attributes {
        // SAFETY: the receiver is a descriptor created in this function and not yet shared with Metal;
        // the argument is a plain value or a live object reference.
        let attr_desc = unsafe { descriptor
            .attributes()
            .objectAtIndexedSubscript(mtl::ns_uint(attr.location)) };
        attr_desc.setFormat(vertex_format_to_mtl(attr.format));
        // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
        unsafe {
            attr_desc.setOffset(mtl::ns_uint(attr.offset));
            attr_desc.setBufferIndex(mtl::ns_uint(super::types::VERTEX_BUFFER_START_SLOT));
        }
    }
    Ok(descriptor)
}

fn new_depth_stencil_state(
    device: &mtl::DeviceRef,
    depth_stencil: &DepthStencilState,
) -> mtl::DepthStencilState {
    let descriptor = mtl::MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(compare_to_mtl(depth_stencil.depth_compare));
    descriptor.setDepthWriteEnabled(depth_stencil.depth_write_enabled);
    device.newDepthStencilStateWithDescriptor(&descriptor)
}

/// Push-constant categories and binding strides from the first of `shaders` with reflection.
fn reflection_tables(
    state: &MetalState,
    shaders: [ShaderHandle; 2],
) -> (
    Vec<Option<crate::types::ResourceCategory>>,
    Vec<Option<u32>>,
) {
    shaders
        .iter()
        .find_map(|handle| state.shaders.get(handle)?.reflection.as_ref())
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.binding_element_strides.clone(),
            )
        })
}

/// Create a graphics pipeline (with optional depth stencil).
pub(super) fn create_with_depth(
    state: &mut MetalState,
    desc: &GraphicsPipelineCreateDesc<'_>,
) -> Result<PipelineHandle> {
    let device_handle = desc.device_handle;
    let vertex_shader = desc.vertex_shader;
    let fragment_shader = desc.fragment_shader;
    let raster = &desc.raster;
    super::shader::ensure_stage_compiled(state, vertex_shader, SlangStage::Vertex)?;
    super::shader::ensure_stage_compiled(state, fragment_shader, SlangStage::Fragment)?;

    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let vs_shader = state
        .shaders
        .get(&vertex_shader)
        .context("Invalid vertex shader")?;
    let fs_shader = state
        .shaders
        .get(&fragment_shader)
        .context("Invalid fragment shader")?;
    let vs_function = stage_function(vs_shader, SlangStage::Vertex, "vs_main")?;
    let fs_function = stage_function(fs_shader, SlangStage::Fragment, "fs_main")?;

    let descriptor = mtl::MTLRenderPipelineDescriptor::new();
    descriptor.setVertexFunction(Some(vs_function.as_ref()));
    descriptor.setFragmentFunction(Some(fs_function.as_ref()));
    apply_color_targets(&descriptor.colorAttachments(), raster.targets)?;
    descriptor.setRasterSampleCount(mtl::ns_uint(raster.samples.get()));
    if !raster.vertex_layout.attributes.is_empty() {
        let vertex_desc = vertex_descriptor(raster.vertex_layout)?;
        descriptor.setVertexDescriptor(Some(vertex_desc.as_ref()));
    }
    let depth_stencil_state = raster.depth_stencil.map(|ds| {
        descriptor.setDepthAttachmentPixelFormat(depth_format_to_mtl(ds.format));
        new_depth_stencil_state(&logical_device.device, ds)
    });
    let pipeline = logical_device
        .device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .map_err(|e| anyhow::anyhow!("Failed to create render pipeline: {e}"))?;

    let (push_constant_categories, binding_element_strides) =
        reflection_tables(state, [fragment_shader, vertex_shader]);
    let handle = state.next_pipeline_handle;
    state.next_pipeline_handle += 1;
    state.pipelines.insert(
        handle,
        PipelineState {
            device_handle,
            pipeline,
            depth_stencil: depth_stencil_state,
            primitive_type: topology_to_mtl(raster.topology),
            push_constant_categories,
            binding_element_strides,
            shader_debug_name: format!("shader(vs=#{vertex_shader}, fs=#{fragment_shader})"),
            is_mesh: false,
            object_threadgroup: ZERO_THREADGROUP,
            mesh_threadgroup: ZERO_THREADGROUP,
        },
    );
    tracing::debug!(
        "Created render pipeline {} with topology {:?}",
        handle,
        raster.topology
    );
    Ok(handle)
}

/// Destroy a graphics pipeline.
pub(super) fn destroy(state: &mut MetalState, pipeline_handle: PipelineHandle) {
    state.pipelines.remove(&pipeline_handle);
}

const ZERO_THREADGROUP: mtl::MTLSize = mtl::MTLSize {
    width: 0,
    height: 0,
    depth: 0,
};

fn threadgroup_from_source(source: &str) -> mtl::MTLSize {
    let [x, y, z] = crate::slang::parse_numthreads(source).unwrap_or([1, 1, 1]);
    mtl::MTLSize {
        width: x as usize,
        height: y as usize,
        depth: z as usize,
    }
}

/// Create a mesh (+ optional object/amplification) graphics pipeline.
pub(super) fn create_mesh(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: GpuMeshPipelineDesc,
    raster: &crate::backend::shared::PipelineDesc<'_>,
    depth_stencil: Option<&DepthStencilState>,
    shader_debug_name: String,
) -> Result<PipelineHandle> {
    let GpuMeshPipelineDesc {
        mesh: mesh_shader,
        fragment: fragment_shader,
        amplification,
    } = desc;
    super::shader::ensure_stage_compiled(state, mesh_shader, SlangStage::Mesh)?;
    super::shader::ensure_stage_compiled(state, fragment_shader, SlangStage::Fragment)?;
    if let Some(amp) = amplification {
        super::shader::ensure_stage_compiled(state, amp, SlangStage::Amplification)?;
    }

    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let shader_of = |handle: ShaderHandle| {
        state
            .shaders
            .get(&handle)
            .with_context(|| format!("Invalid shader {handle}"))
    };
    let mesh_state = shader_of(mesh_shader)?;
    let mesh_function = super::objc_catch::catch_objc("get_function(mesh_main)", || {
        stage_function(mesh_state, SlangStage::Mesh, "mesh_main")
    })??;
    let fs_function = stage_function(shader_of(fragment_shader)?, SlangStage::Fragment, "fs_main")?;
    let object_function = amplification
        .map(|amp| stage_function(shader_of(amp)?, SlangStage::Amplification, "amp_main"))
        .transpose()?;

    let descriptor = mtl::MTLMeshRenderPipelineDescriptor::new();
    // SAFETY: the receiver is a descriptor created in this function and not yet shared with Metal; the
    // argument is a plain value or a live object reference.
    unsafe {
        descriptor.setMeshFunction(Some(mesh_function.as_ref()));
        descriptor.setFragmentFunction(Some(fs_function.as_ref()));
    }
    if let Some(obj) = &object_function {
        // SAFETY: the receiver is a descriptor created in this function and not yet shared with Metal;
        // the argument is a plain value or a live object reference.
        unsafe { descriptor.setObjectFunction(Some(obj.as_ref())); }
    }
    apply_color_targets(&descriptor.colorAttachments(), raster.targets)?;
    let depth_stencil_state = depth_stencil.map(|ds| {
        descriptor.setDepthAttachmentPixelFormat(depth_format_to_mtl(ds.format));
        new_depth_stencil_state(&logical_device.device, ds)
    });
    let pipeline = super::objc_catch::catch_objc("new_mesh_render_pipeline_state", || {
        logical_device
            .device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&descriptor, mtl::MTLPipelineOption::None, None)
            .map_err(|e| anyhow::anyhow!("Failed to create mesh render pipeline: {e}"))
    })??;

    let mesh_threadgroup = threadgroup_from_source(&mesh_state.slang_source);
    let object_threadgroup = amplification
        .and_then(|amp| state.shaders.get(&amp))
        .map_or(ZERO_THREADGROUP, |s| {
            threadgroup_from_source(&s.slang_source)
        });
    let (push_constant_categories, binding_element_strides) =
        reflection_tables(state, [mesh_shader, fragment_shader]);

    let handle = state.next_pipeline_handle;
    state.next_pipeline_handle += 1;
    state.pipelines.insert(
        handle,
        PipelineState {
            device_handle,
            pipeline,
            depth_stencil: depth_stencil_state,
            primitive_type: topology_to_mtl(raster.topology),
            push_constant_categories,
            binding_element_strides,
            shader_debug_name,
            is_mesh: true,
            object_threadgroup,
            mesh_threadgroup,
        },
    );
    tracing::debug!("Created mesh render pipeline {handle}");
    Ok(handle)
}

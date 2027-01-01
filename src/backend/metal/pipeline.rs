use super::super::shared::GraphicsPipelineCreateDesc;
use super::super::{DeviceHandle, PipelineHandle, ShaderHandle};
use super::mtl;
use super::types::{MetalState, PipelineState, ShaderState};
use super::utils::{
    blend_factor_to_mtl, blend_op_to_mtl, compare_to_mtl, depth_format_to_mtl, format_to_mtl,
    topology_to_mtl, vertex_format_to_mtl,
};
use crate::backend::GpuMeshPipelineDesc;
use crate::slang::SlangStage;
use crate::types::{ColorTargetState, ColorWrites, DepthStencilState};
use anyhow::{Context, Result};
use mtl::{MTLDevice as _, MTLLibrary as _};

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

/// `None` blend keeps Metal's default (disabled).
fn apply_color_targets(
    attachments: &mtl::RenderPipelineColorAttachmentDescriptorArrayRef,
    targets: &[ColorTargetState],
) {
    for (slot, target) in targets.iter().enumerate() {
        let attachment = unsafe { attachments.objectAtIndexedSubscript(mtl::ns_uint(slot)) };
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
}

fn stage_function(shader: &ShaderState, stage: SlangStage, entry: &str) -> Result<mtl::Function> {
    let library = super::shader::stage_library(shader, stage)
        .with_context(|| format!("{stage:?} library missing after compile"))?;
    library
        .newFunctionWithName(&mtl::NSString::from_str(entry))
        .ok_or_else(|| anyhow::anyhow!("newFunctionWithName returned nil"))
        .map_err(|e| anyhow::anyhow!("Failed to get {stage:?} function `{entry}`: {e}"))
}

/// Vertex descriptor with one interleaved buffer at `VERTEX_BUFFER_START_SLOT`.
fn vertex_descriptor(vertex_layout: &crate::types::VertexBufferLayout) -> mtl::VertexDescriptor {
    let descriptor = mtl::MTLVertexDescriptor::new();
    let layout = unsafe {
        descriptor
            .layouts()
            .objectAtIndexedSubscript(mtl::ns_uint(super::types::VERTEX_BUFFER_START_SLOT))
    };
    unsafe {
        layout.setStride(mtl::ns_uint(vertex_layout.stride));
    }
    layout.setStepFunction(mtl::MTLVertexStepFunction::PerVertex);
    for attr in &vertex_layout.attributes {
        let attr_desc = unsafe {
            descriptor
                .attributes()
                .objectAtIndexedSubscript(mtl::ns_uint(attr.location))
        };
        attr_desc.setFormat(vertex_format_to_mtl(attr.format));
        unsafe {
            attr_desc.setOffset(mtl::ns_uint(attr.offset));
            attr_desc.setBufferIndex(mtl::ns_uint(super::types::VERTEX_BUFFER_START_SLOT));
        }
    }
    descriptor
}

/// `None` yields the explicit no-depth state (Always, no write) so record
/// can set it unconditionally instead of inheriting the previous pipeline's.
fn new_depth_stencil_state(
    device: &mtl::DeviceRef,
    depth_stencil: Option<&DepthStencilState>,
) -> Result<mtl::DepthStencilState> {
    let descriptor = mtl::MTLDepthStencilDescriptor::new();
    if let Some(ds) = depth_stencil {
        descriptor.setDepthCompareFunction(compare_to_mtl(ds.depth_compare));
        descriptor.setDepthWriteEnabled(ds.depth_write_enabled);
    } else {
        descriptor.setDepthCompareFunction(mtl::MTLCompareFunction::Always);
        descriptor.setDepthWriteEnabled(false);
    }
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("newDepthStencilStateWithDescriptor returned nil")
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
        .find_map(|handle| state.resources.shaders.get(handle)?.reflection.as_ref())
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.binding_element_strides.clone(),
            )
        })
}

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
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let vs_shader = state
        .resources
        .shaders
        .get(&vertex_shader)
        .context("Invalid vertex shader")?;
    let fs_shader = state
        .resources
        .shaders
        .get(&fragment_shader)
        .context("Invalid fragment shader")?;
    let vs_function = stage_function(vs_shader, SlangStage::Vertex, "vs_main")?;
    let fs_function = stage_function(fs_shader, SlangStage::Fragment, "fs_main")?;

    let descriptor = mtl::MTLRenderPipelineDescriptor::new();
    descriptor.setVertexFunction(Some(vs_function.as_ref()));
    descriptor.setFragmentFunction(Some(fs_function.as_ref()));
    apply_color_targets(&descriptor.colorAttachments(), raster.targets);
    descriptor.setRasterSampleCount(mtl::ns_uint(raster.samples.get()));
    if !raster.vertex_layout.attributes.is_empty() {
        let vertex_desc = vertex_descriptor(raster.vertex_layout);
        descriptor.setVertexDescriptor(Some(vertex_desc.as_ref()));
    }
    if let Some(ds) = raster.depth_stencil {
        descriptor.setDepthAttachmentPixelFormat(depth_format_to_mtl(ds.format));
    }
    let depth_stencil_state =
        new_depth_stencil_state(&logical_device.device, raster.depth_stencil)?;
    let pipeline = logical_device
        .device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .map_err(|e| anyhow::anyhow!("Failed to create render pipeline: {e}"))?;

    let (push_constant_categories, binding_element_strides) =
        reflection_tables(state, [fragment_shader, vertex_shader]);
    let handle = state.resources.next_pipeline_handle;
    state.resources.next_pipeline_handle += 1;
    state.resources.pipelines.insert(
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

pub(super) fn destroy(state: &mut MetalState, pipeline_handle: PipelineHandle) {
    state.resources.pipelines.remove(&pipeline_handle);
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
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let shader_of = |handle: ShaderHandle| {
        state
            .resources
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
    unsafe {
        descriptor.setMeshFunction(Some(mesh_function.as_ref()));
        descriptor.setFragmentFunction(Some(fs_function.as_ref()));
    }
    if let Some(obj) = &object_function {
        unsafe {
            descriptor.setObjectFunction(Some(obj.as_ref()));
        }
    }
    apply_color_targets(&descriptor.colorAttachments(), raster.targets);
    if let Some(ds) = depth_stencil {
        descriptor.setDepthAttachmentPixelFormat(depth_format_to_mtl(ds.format));
    }
    let depth_stencil_state = new_depth_stencil_state(&logical_device.device, depth_stencil)?;
    let pipeline = super::objc_catch::catch_objc("new_mesh_render_pipeline_state", || {
        logical_device
            .device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                &descriptor,
                mtl::MTLPipelineOption::None,
                None,
            )
            .map_err(|e| anyhow::anyhow!("Failed to create mesh render pipeline: {e}"))
    })??;

    let mesh_threadgroup = threadgroup_from_source(&mesh_state.slang_source);
    let object_threadgroup = amplification
        .and_then(|amp| state.resources.shaders.get(&amp))
        .map_or(ZERO_THREADGROUP, |s| {
            threadgroup_from_source(&s.slang_source)
        });
    let (push_constant_categories, binding_element_strides) =
        reflection_tables(state, [mesh_shader, fragment_shader]);

    let handle = state.resources.next_pipeline_handle;
    state.resources.next_pipeline_handle += 1;
    state.resources.pipelines.insert(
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

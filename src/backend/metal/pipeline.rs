//! Graphics pipeline management logic.

use super::super::shared::GraphicsPipelineCreateDesc;
use super::super::{DeviceHandle, PipelineHandle, ShaderHandle};
use super::types::{MetalState, PipelineState, ShaderState};
use super::utils::{
    blend_factor_to_mtl, blend_op_to_mtl, compare_to_mtl, depth_format_to_mtl, format_to_mtl,
    topology_to_mtl, vertex_format_to_mtl,
};
use crate::backend::GpuMeshPipelineDesc;
use crate::slang::SlangStage;
use crate::types::{ColorTargetState, ColorWrites, DepthStencilState};
use ::metal as mtl;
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
        let attachment = attachments
            .object_at(u64::try_from(slot)?)
            .with_context(|| format!("color attachment slot {slot} unavailable"))?;
        attachment.set_pixel_format(format_to_mtl(target.format));
        attachment.set_write_mask(write_mask_to_mtl(target.write_mask));
        let Some(blend) = target.blend else {
            continue;
        };
        attachment.set_blending_enabled(true);
        attachment.set_source_rgb_blend_factor(blend_factor_to_mtl(blend.color.src_factor));
        attachment.set_destination_rgb_blend_factor(blend_factor_to_mtl(blend.color.dst_factor));
        attachment.set_rgb_blend_operation(blend_op_to_mtl(blend.color.op));
        attachment.set_source_alpha_blend_factor(blend_factor_to_mtl(blend.alpha.src_factor));
        attachment.set_destination_alpha_blend_factor(blend_factor_to_mtl(blend.alpha.dst_factor));
        attachment.set_alpha_blend_operation(blend_op_to_mtl(blend.alpha.op));
    }
    Ok(())
}

/// Entry function `entry` of the `stage` library of `shader`.
fn stage_function(shader: &ShaderState, stage: SlangStage, entry: &str) -> Result<mtl::Function> {
    let library = super::shader::stage_library(shader, stage)
        .with_context(|| format!("{stage:?} library missing after compile"))?;
    library
        .get_function(entry, None)
        .map_err(|e| anyhow::anyhow!("Failed to get {stage:?} function `{entry}`: {e}"))
}

/// Vertex descriptor with one interleaved buffer at `VERTEX_BUFFER_START_SLOT`.
fn vertex_descriptor(
    vertex_layout: &crate::types::VertexBufferLayout,
) -> Result<mtl::VertexDescriptor> {
    let descriptor = mtl::VertexDescriptor::new();
    let layout = descriptor
        .layouts()
        .object_at(super::types::VERTEX_BUFFER_START_SLOT)
        .context("vertex descriptor layout slot unavailable")?;
    layout.set_stride(u64::from(vertex_layout.stride));
    layout.set_step_function(mtl::MTLVertexStepFunction::PerVertex);
    for attr in &vertex_layout.attributes {
        let attr_desc = descriptor
            .attributes()
            .object_at(u64::from(attr.location))
            .with_context(|| format!("vertex attribute slot {} unavailable", attr.location))?;
        attr_desc.set_format(vertex_format_to_mtl(attr.format));
        attr_desc.set_offset(u64::from(attr.offset));
        attr_desc.set_buffer_index(super::types::VERTEX_BUFFER_START_SLOT);
    }
    Ok(descriptor.to_owned())
}

fn new_depth_stencil_state(
    device: &mtl::DeviceRef,
    depth_stencil: &DepthStencilState,
) -> mtl::DepthStencilState {
    let descriptor = mtl::DepthStencilDescriptor::new();
    descriptor.set_depth_compare_function(compare_to_mtl(depth_stencil.depth_compare));
    descriptor.set_depth_write_enabled(depth_stencil.depth_write_enabled);
    device.new_depth_stencil_state(&descriptor)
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

    let descriptor = mtl::RenderPipelineDescriptor::new();
    descriptor.set_vertex_function(Some(&vs_function));
    descriptor.set_fragment_function(Some(&fs_function));
    apply_color_targets(descriptor.color_attachments(), raster.targets)?;
    descriptor.set_sample_count(u64::from(raster.samples.get()));
    if !raster.vertex_layout.attributes.is_empty() {
        let vertex_desc = vertex_descriptor(raster.vertex_layout)?;
        descriptor.set_vertex_descriptor(Some(&vertex_desc));
    }
    let depth_stencil_state = raster.depth_stencil.map(|ds| {
        descriptor.set_depth_attachment_pixel_format(depth_format_to_mtl(ds.format));
        new_depth_stencil_state(&logical_device.device, ds)
    });
    let pipeline = logical_device
        .device
        .new_render_pipeline_state(&descriptor)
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
        width: u64::from(x),
        height: u64::from(y),
        depth: u64::from(z),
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

    let descriptor = mtl::MeshRenderPipelineDescriptor::new();
    descriptor.set_mesh_function(Some(&mesh_function));
    descriptor.set_fragment_function(Some(&fs_function));
    if let Some(obj) = &object_function {
        descriptor.set_object_function(Some(obj));
    }
    apply_color_targets(descriptor.color_attachments(), raster.targets)?;
    let depth_stencil_state = depth_stencil.map(|ds| {
        descriptor.set_depth_attachment_pixel_format(depth_format_to_mtl(ds.format));
        new_depth_stencil_state(&logical_device.device, ds)
    });
    let pipeline = super::objc_catch::catch_objc("new_mesh_render_pipeline_state", || {
        logical_device
            .device
            .new_mesh_render_pipeline_state(&descriptor)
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

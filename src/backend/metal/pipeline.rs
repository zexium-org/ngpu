use super::super::shared::GraphicsPipelineCreateDesc;
use super::super::{DeviceHandle, PipelineHandle, ShaderHandle};
use super::mtl;
use super::types::{MAX_VERTEX_STRIDE, MetalState, PipelineState, ShaderState};
use super::utils::{
    blend_factor_to_mtl, blend_op_to_mtl, compare_to_mtl, depth_format_to_mtl, format_to_mtl,
    topology_to_mtl, vertex_format_to_mtl,
};
use crate::backend::GpuMeshPipelineDesc;
use crate::slang::SlangStage;
use crate::types::{ColorTargetState, ColorWrites, DepthStencilState};
use anyhow::{Context, Result};
use mtl::{MTLDevice as _, MTLLibrary as _, MTLRenderPipelineState as _};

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

/// `Blend::Replace` keeps Metal's default (disabled).
fn apply_color_targets(
    attachments: &mtl::RenderPipelineColorAttachmentDescriptorArrayRef,
    targets: &[ColorTargetState],
) {
    for (slot, target) in targets.iter().enumerate() {
        let attachment = unsafe { attachments.objectAtIndexedSubscript(mtl::ns_uint(slot)) };
        attachment.setPixelFormat(format_to_mtl(target.format.get()));
        attachment.setWriteMask(write_mask_to_mtl(target.write_mask));
        let Some(blend) = target.blend.state() else {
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

/// Metal vertex descriptor limits: 31 attributes/layouts, stride at
/// most [`MAX_VERTEX_STRIDE`] (Apple Metal Feature Set Tables). An
/// out-of-range location subscript throws an `ObjC` exception
/// (abort), so reject before touching the descriptor arrays.
fn validate_vertex_layout(vertex_layout: &crate::types::VertexBufferLayout) -> Result<()> {
    if vertex_layout.attributes.is_empty() {
        return Ok(());
    }
    anyhow::ensure!(
        vertex_layout.stride > 0 && vertex_layout.stride <= MAX_VERTEX_STRIDE,
        "vertex stride {} is outside 1..={MAX_VERTEX_STRIDE}",
        vertex_layout.stride
    );
    let mut seen: u32 = 0;
    for attr in &vertex_layout.attributes {
        anyhow::ensure!(
            attr.location < 31,
            "vertex attribute location {} exceeds Metal limit 30",
            attr.location
        );
        anyhow::ensure!(
            seen & (1 << attr.location) == 0,
            "duplicate vertex attribute location {}",
            attr.location
        );
        seen |= 1 << attr.location;
        anyhow::ensure!(
            attr.offset
                .checked_add(attr.format.size())
                .is_some_and(|end| end <= vertex_layout.stride),
            "vertex attribute at location {} (offset {} + size {}) exceeds stride {}",
            attr.location,
            attr.offset,
            attr.format.size(),
            vertex_layout.stride
        );
    }
    Ok(())
}

/// Threadgroup from `[numthreads]` against the pipeline's device limit;
/// zero dimensions and over-limit totals are dispatch-time validation
/// aborts, so reject at pipeline creation.
pub(super) fn validate_threadgroup(size: mtl::MTLSize, max_total: u64, what: &str) -> Result<()> {
    let total = (size.width as u64)
        .checked_mul(size.height as u64)
        .and_then(|n| n.checked_mul(size.depth as u64));
    anyhow::ensure!(
        size.width > 0 && size.height > 0 && size.depth > 0,
        "{what} threadgroup dimensions must be non-zero, got {}x{}x{}",
        size.width,
        size.height,
        size.depth
    );
    anyhow::ensure!(
        total.is_some_and(|n| n <= max_total),
        "{what} threadgroup {}x{}x{} exceeds maxTotalThreadsPerThreadgroup {max_total}",
        size.width,
        size.height,
        size.depth
    );
    Ok(())
}

/// Vertex descriptor with one interleaved buffer at `VERTEX_BUFFER_START_SLOT`.
fn vertex_descriptor(
    vertex_layout: &crate::types::VertexBufferLayout,
) -> Result<mtl::VertexDescriptor> {
    validate_vertex_layout(vertex_layout)?;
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
    Ok(descriptor)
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
        descriptor.setDepthWriteEnabled(ds.depth_write.enabled());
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
    if let Some(label) = desc.debug_name {
        descriptor.setLabel(Some(&mtl::NSString::from_str(label)));
    }
    descriptor.setVertexFunction(Some(vs_function.as_ref()));
    descriptor.setFragmentFunction(Some(fs_function.as_ref()));
    anyhow::ensure!(
        raster.targets.len() <= crate::types::MAX_COLOR_TARGETS,
        "color target count {} exceeds Metal limit {}",
        raster.targets.len(),
        crate::types::MAX_COLOR_TARGETS
    );
    apply_color_targets(&descriptor.colorAttachments(), raster.targets);
    descriptor.setRasterSampleCount(mtl::ns_uint(raster.samples.get()));
    if !raster.vertex_layout.attributes.is_empty() {
        let vertex_desc = vertex_descriptor(raster.vertex_layout)?;
        descriptor.setVertexDescriptor(Some(vertex_desc.as_ref()));
    }
    if let Some(ds) = raster.depth_stencil {
        descriptor.setDepthAttachmentPixelFormat(depth_format_to_mtl(ds.format));
        if ds.format.has_stencil() {
            descriptor.setStencilAttachmentPixelFormat(depth_format_to_mtl(ds.format));
        }
    }
    anyhow::ensure!(
        logical_device
            .device
            .supportsTextureSampleCount(mtl::ns_uint(raster.samples.get())),
        "sample count {} is not supported by this Metal device",
        raster.samples.get()
    );
    let depth_stencil_state =
        new_depth_stencil_state(&logical_device.device, raster.depth_stencil)?;
    let pipeline = logical_device
        .device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .map_err(|e| anyhow::anyhow!("Failed to create render pipeline: {e}"))?;

    let (push_constant_categories, binding_element_strides) =
        reflection_tables(state, [fragment_shader, vertex_shader]);
    let handle = PipelineHandle::alloc(&mut state.resources.next_pipeline_handle);
    state.resources.pipelines.insert(
        handle,
        PipelineState {
            device_handle,
            pipeline,
            depth_stencil: depth_stencil_state,
            primitive_type: topology_to_mtl(raster.topology),
            vertex_stride: if raster.vertex_layout.attributes.is_empty() {
                0
            } else {
                raster.vertex_layout.stride
            },
            push_constant_categories,
            binding_element_strides,
            shader_debug_name: desc.debug_name.map_or_else(
                || format!("shader(vs=#{vertex_shader}, fs=#{fragment_shader})"),
                str::to_owned,
            ),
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

/// Threadgroup from `[numthreads]`; unparseable is an error, never
/// an invented size (dispatch geometry must match the shader).
fn threadgroup_from_source(source: &str) -> Result<mtl::MTLSize> {
    let [x, y, z] = crate::slang::parse_numthreads(source)
        .ok_or_else(|| anyhow::anyhow!("could not parse [numthreads] annotation"))?;
    Ok(mtl::MTLSize {
        width: x as usize,
        height: y as usize,
        depth: z as usize,
    })
}

fn mesh_threadgroups(
    state: &MetalState,
    mesh_state: &ShaderState,
    amplification: Option<ShaderHandle>,
    max_total: u64,
) -> Result<(mtl::MTLSize, mtl::MTLSize)> {
    let mesh_threadgroup = threadgroup_from_source(&mesh_state.slang_source)?;
    // Without an object shader, (1,1,1) is the documented filler
    // size; a named-but-missing amplification shader is an error.
    let object_threadgroup = match amplification {
        None => mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        Some(amp) => threadgroup_from_source(
            &state
                .resources
                .shaders
                .get(&amp)
                .with_context(|| format!("Invalid amplification shader {amp}"))?
                .slang_source,
        )?,
    };
    let max_total = if max_total == 0 {
        1024
    } else {
        max_total.min(1024)
    };
    validate_threadgroup(mesh_threadgroup, max_total, "mesh")?;
    if amplification.is_some() {
        validate_threadgroup(object_threadgroup, max_total, "object")?;
    }
    Ok((object_threadgroup, mesh_threadgroup))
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
    anyhow::ensure!(
        raster.targets.len() <= crate::types::MAX_COLOR_TARGETS,
        "color target count {} exceeds Metal limit {}",
        raster.targets.len(),
        crate::types::MAX_COLOR_TARGETS
    );
    apply_color_targets(&descriptor.colorAttachments(), raster.targets);
    if let Some(ds) = depth_stencil {
        descriptor.setDepthAttachmentPixelFormat(depth_format_to_mtl(ds.format));
        if ds.format.has_stencil() {
            descriptor.setStencilAttachmentPixelFormat(depth_format_to_mtl(ds.format));
        }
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

    let max_total = mtl::u64_from_ns(pipeline.maxTotalThreadsPerThreadgroup());
    let (object_threadgroup, mesh_threadgroup) =
        mesh_threadgroups(state, mesh_state, amplification, max_total)?;
    let (push_constant_categories, binding_element_strides) =
        reflection_tables(state, [mesh_shader, fragment_shader]);

    let handle = PipelineHandle::alloc(&mut state.resources.next_pipeline_handle);
    state.resources.pipelines.insert(
        handle,
        PipelineState {
            device_handle,
            pipeline,
            depth_stencil: depth_stencil_state,
            primitive_type: topology_to_mtl(raster.topology),
            vertex_stride: 0,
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

#[cfg(test)]
mod tests {
    use super::{threadgroup_from_source, validate_threadgroup, validate_vertex_layout};
    use crate::types::{VertexAttribute, VertexBufferLayout, VertexFormat};

    fn layout(stride: u32, attrs: &[(u32, u32)]) -> VertexBufferLayout {
        VertexBufferLayout {
            stride,
            attributes: attrs
                .iter()
                .map(|&(location, offset)| VertexAttribute {
                    location,
                    format: VertexFormat::Float32x4,
                    offset,
                })
                .collect(),
        }
    }

    #[test]
    fn vertex_layout_validation() {
        assert!(validate_vertex_layout(&VertexBufferLayout::empty()).is_ok());
        assert!(validate_vertex_layout(&layout(32, &[(0, 0), (1, 16)])).is_ok());
        assert!(validate_vertex_layout(&layout(32, &[(31, 0)])).is_err());
        assert!(validate_vertex_layout(&layout(32, &[(0, 0), (0, 16)])).is_err());
        assert!(validate_vertex_layout(&layout(16, &[(0, 4)])).is_err());
        assert!(validate_vertex_layout(&layout(0, &[(0, 0)])).is_err());
        assert!(validate_vertex_layout(&layout(4096, &[(0, 0)])).is_err());
    }

    #[test]
    fn threadgroup_validation() {
        let size = |width, height, depth| super::mtl::MTLSize {
            width,
            height,
            depth,
        };
        assert!(validate_threadgroup(size(8, 8, 1), 1024, "compute").is_ok());
        assert!(validate_threadgroup(size(0, 1, 1), 1024, "compute").is_err());
        assert!(validate_threadgroup(size(64, 64, 1), 1024, "compute").is_err());
    }

    #[test]
    fn threadgroup_from_source_requires_numthreads() {
        let size = threadgroup_from_source("[numthreads(8, 4, 2)] void ms_main() {}")
            .expect("parseable numthreads");
        assert_eq!((size.width, size.height, size.depth), (8, 4, 2));
        // No invented fallback size when absent or unparseable.
        assert!(threadgroup_from_source("void ms_main() {}").is_err());
        assert!(threadgroup_from_source("[numthreads(x, 1, 1)] void ms_main() {}").is_err());
    }
}

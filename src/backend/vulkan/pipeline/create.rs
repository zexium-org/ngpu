use super::super::types::{self, PipelineState, SharedPipelineTable};
use super::super::utils::{depth_format_to_vk, topology_to_vk};
use super::super::{DeviceHandle, PipelineHandle};
use super::state::{
    DYNAMIC_STATES, color_target_states, create_owned_bindless_layout, depth_state_for,
    multisample_state, rasterization_state, register_pipeline, robustness_info, shader_stage,
    submit_pipeline, vertex_input_descs, viewport_state,
};
use crate::backend::vulkan::sys;
use crate::types::{DepthFormat, DepthStencilState};
use anyhow::{Context, Result};

use std::collections::HashMap;

pub(in crate::backend::vulkan) struct VulkanGraphicsPipelineCreateBundle<'a> {
    pub(in super::super) devices: &'a HashMap<DeviceHandle, types::SharedLogicalDevice>,
    pub(in super::super) pipelines: &'a SharedPipelineTable,

    pub(in super::super) device_handle: DeviceHandle,
    pub(in super::super) vs_module: sys::ShaderModule,
    pub(in super::super) fs_module: sys::ShaderModule,
    pub(in super::super) raster: &'a crate::backend::shared::PipelineDesc<'a>,
    pub(in super::super) shader_debug_name: String,
}

/// Depth attachment the pipeline is built for. `Variant` is a no-depth
/// pipeline rebuilt for one target format (test/write off) so dynamic
/// rendering format compatibility holds over a depth target.
#[derive(Clone, Copy)]
enum DepthChoice<'a> {
    None,
    Declared(&'a DepthStencilState),
    Variant(DepthFormat),
}

impl DepthChoice<'_> {
    const fn format(self) -> Option<DepthFormat> {
        match self {
            Self::None => None,
            Self::Declared(ds) => Some(ds.format),
            Self::Variant(format) => Some(format),
        }
    }
}

fn build_pipeline(
    logical_device: &types::LogicalDevice,
    bundle: &VulkanGraphicsPipelineCreateBundle<'_>,
    layout: sys::PipelineLayout,
    depth: DepthChoice<'_>,
) -> Result<sys::Pipeline> {
    let raster_desc = bundle.raster;
    let shader_stages = [
        shader_stage(sys::ShaderStage::VERTEX, bundle.vs_module),
        shader_stage(sys::ShaderStage::FRAGMENT, bundle.fs_module),
    ];
    let (binding_descs, attribute_descs) = vertex_input_descs(raster_desc);
    let vertex_input = sys::vk_struct!(sys::VkPipelineVertexInputStateCreateInfo {
        vertexBindingDescriptionCount: sys::slice_len(&binding_descs),
        pVertexBindingDescriptions: sys::slice_ptr(&binding_descs),
        vertexAttributeDescriptionCount: sys::slice_len(&attribute_descs),
        pVertexAttributeDescriptions: sys::slice_ptr(&attribute_descs)
    });
    let input_assembly = sys::vk_struct!(sys::VkPipelineInputAssemblyStateCreateInfo {
        topology: topology_to_vk(raster_desc.topology),
        primitiveRestartEnable: 0
    });
    let viewport_state = viewport_state();
    let rasterization = rasterization_state();
    let multisampling = multisample_state(raster_desc.samples);
    let depth_stencil_state = depth_state_for(match depth {
        DepthChoice::Declared(ds) => Some(ds),
        DepthChoice::None | DepthChoice::Variant(_) => None,
    });
    let (color_blend_attachments, color_formats) = color_target_states(raster_desc.targets);
    let color_blending = sys::vk_struct!(sys::VkPipelineColorBlendStateCreateInfo {
        logicOpEnable: 0,
        attachmentCount: sys::slice_len(&color_blend_attachments),
        pAttachments: sys::slice_ptr(&color_blend_attachments)
    });
    let dynamic_state = sys::vk_struct!(sys::VkPipelineDynamicStateCreateInfo {
        dynamicStateCount: sys::slice_len(&DYNAMIC_STATES),
        pDynamicStates: sys::slice_ptr(&DYNAMIC_STATES)
    });
    // A stencil-bearing format needs the stencil attachment declared too,
    // or the pipeline is incompatible with the rendering instance.
    let depth_format_vk = depth
        .format()
        .map_or(sys::VkFormat::FORMAT_UNDEFINED, depth_format_to_vk);
    let stencil_format_vk = depth
        .format()
        .filter(DepthFormat::has_stencil)
        .map_or(sys::VkFormat::FORMAT_UNDEFINED, depth_format_to_vk);
    let mut rendering_info = sys::vk_struct!(sys::VkPipelineRenderingCreateInfo {
        colorAttachmentCount: sys::slice_len(&color_formats),
        pColorAttachmentFormats: sys::slice_ptr(&color_formats),
        depthAttachmentFormat: depth_format_vk,
        stencilAttachmentFormat: stencil_format_vk
    });
    let mut robustness = robustness_info();
    let mut pipeline_info = sys::chain!(sys::vk_struct!(sys::VkGraphicsPipelineCreateInfo { stageCount: sys::slice_len(&shader_stages), pStages: sys::slice_ptr(&shader_stages), pVertexInputState: &raw const vertex_input, pInputAssemblyState: &raw const input_assembly, pViewportState: &raw const viewport_state, pRasterizationState: &raw const rasterization, pMultisampleState: &raw const multisampling, pColorBlendState: &raw const color_blending, pDynamicState: &raw const dynamic_state, layout: layout.raw() }); &mut rendering_info);
    if depth.format().is_some() {
        pipeline_info.pDepthStencilState = &raw const depth_stencil_state;
    }
    let pipeline_info = pipeline_info.push(&mut robustness);
    submit_pipeline(logical_device, &pipeline_info, "pipeline")
}

/// Variants for every depth format; on failure the main pipeline and the
/// variants built so far are destroyed.
fn build_depth_variants(
    logical_device: &types::LogicalDevice,
    bundle: &VulkanGraphicsPipelineCreateBundle<'_>,
    layout: sys::PipelineLayout,
) -> Vec<(DepthFormat, sys::Pipeline)> {
    // A format this device cannot attach must not fail creation of a
    // pipeline that may never meet that format; binding over it falls
    // back to the main pipeline.
    let mut variants = Vec::new();
    for format in types::ALL_DEPTH_FORMATS {
        match build_pipeline(logical_device, bundle, layout, DepthChoice::Variant(format)) {
            Ok(pipeline) => variants.push((format, pipeline)),
            Err(error) => {
                tracing::warn!("depth variant {format:?} unavailable: {error:#}");
            }
        }
    }
    variants
}

pub(in crate::backend::vulkan) fn create(
    bundle: VulkanGraphicsPipelineCreateBundle<'_>,
) -> Result<PipelineHandle> {
    let logical_device = bundle
        .devices
        .get(&bundle.device_handle)
        .context("Invalid device handle")?;
    logical_device
        .limits
        .validate_color_targets(bundle.raster.targets)?;
    logical_device
        .limits
        .validate_vertex_input(bundle.raster.vertex_layout)?;
    let layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;
    let pipeline = build_pipeline(logical_device, &bundle, layout, DepthChoice::None)?;
    // The API allows a no-depth pipeline over a depth target; variants
    // keep that legal under dynamic rendering.
    let depth_variants = build_depth_variants(logical_device, &bundle, layout);
    let handle = register_pipeline(
        bundle.pipelines,
        PipelineState {
            device_handle: bundle.device_handle,
            pipeline,
            layout,
            owns_layout: false,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name: bundle.shader_debug_name,
            is_mesh: false,
            has_task: false,
            vertex_stride: if bundle.raster.vertex_layout.attributes.is_empty() {
                0
            } else {
                bundle.raster.vertex_layout.stride
            },
            depth_variants,
        },
    );
    tracing::debug!("Created render pipeline {}", handle);
    Ok(handle)
}

pub(in crate::backend::vulkan) fn create_with_depth(
    bundle: VulkanGraphicsPipelineCreateBundle<'_>,
) -> Result<PipelineHandle> {
    let logical_device = bundle
        .devices
        .get(&bundle.device_handle)
        .context("Invalid device handle")?;
    logical_device
        .limits
        .validate_color_targets(bundle.raster.targets)?;
    logical_device
        .limits
        .validate_vertex_input(bundle.raster.vertex_layout)?;
    let layout = create_owned_bindless_layout(logical_device)?;
    let depth = bundle
        .raster
        .depth_stencil
        .map_or(DepthChoice::None, DepthChoice::Declared);
    let pipeline = match build_pipeline(logical_device, &bundle, layout, depth) {
        Ok(pipeline) => pipeline,
        Err(error) => {
            unsafe { logical_device.device.destroy_pipeline_layout(layout) };
            return Err(error);
        }
    };
    let handle = register_pipeline(
        bundle.pipelines,
        PipelineState {
            device_handle: bundle.device_handle,
            pipeline,
            layout,
            owns_layout: true,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name: bundle.shader_debug_name,
            is_mesh: false,
            has_task: false,
            vertex_stride: if bundle.raster.vertex_layout.attributes.is_empty() {
                0
            } else {
                bundle.raster.vertex_layout.stride
            },
            depth_variants: Vec::new(),
        },
    );
    tracing::debug!("Created pipeline with depth stencil (handle={})", handle);
    Ok(handle)
}

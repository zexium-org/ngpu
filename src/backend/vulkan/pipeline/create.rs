use super::super::types::{self, PipelineState, SharedPipelineTable};
use super::super::utils::{depth_format_to_vk, topology_to_vk};
use super::super::{DeviceHandle, PipelineHandle};
use super::state::{
    DYNAMIC_STATES, color_target_states, create_owned_bindless_layout, depth_state_for,
    multisample_state, rasterization_state, register_pipeline, robustness_info, shader_stage,
    submit_pipeline, vertex_input_descs, viewport_state,
};
use crate::backend::vulkan::sys;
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

pub(in crate::backend::vulkan) fn create(
    bundle: VulkanGraphicsPipelineCreateBundle<'_>,
) -> Result<PipelineHandle> {
    let VulkanGraphicsPipelineCreateBundle {
        devices,
        pipelines,
        device_handle,
        vs_module,
        fs_module,
        raster: raster_desc,
        shader_debug_name,
    } = bundle;

    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let shader_stages = [
        shader_stage(sys::ShaderStage::VERTEX, vs_module),
        shader_stage(sys::ShaderStage::FRAGMENT, fs_module),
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

    let layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;
    let owns_layout = false;

    let mut rendering_info = sys::vk_struct!(sys::VkPipelineRenderingCreateInfo {
        colorAttachmentCount: sys::slice_len(&color_formats),
        pColorAttachmentFormats: sys::slice_ptr(&color_formats)
    });

    let mut robustness = robustness_info();

    let pipeline_info = sys::chain!(sys::vk_struct!(sys::VkGraphicsPipelineCreateInfo { stageCount: sys::slice_len(&shader_stages), pStages: sys::slice_ptr(&shader_stages), pVertexInputState: &raw const vertex_input, pInputAssemblyState: &raw const input_assembly, pViewportState: &raw const viewport_state, pRasterizationState: &raw const rasterization, pMultisampleState: &raw const multisampling, pColorBlendState: &raw const color_blending, pDynamicState: &raw const dynamic_state, layout: layout.raw() }); &mut rendering_info);
    let pipeline_info = if logical_device
        .enabled_extensions
        .contains(types::EnabledDeviceExtensions::PIPELINE_ROBUSTNESS)
    {
        pipeline_info.push(&mut robustness)
    } else {
        pipeline_info
    };

    let pipeline = submit_pipeline(logical_device, &pipeline_info, "pipeline")?;

    let handle = register_pipeline(
        pipelines,
        PipelineState {
            device_handle,
            pipeline,
            layout,
            owns_layout,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name,
            is_mesh: false,
        },
    );

    tracing::debug!("Created render pipeline {}", handle);
    Ok(handle)
}

pub(in crate::backend::vulkan) fn create_with_depth(
    bundle: VulkanGraphicsPipelineCreateBundle<'_>,
) -> Result<PipelineHandle> {
    let VulkanGraphicsPipelineCreateBundle {
        devices,
        pipelines,
        device_handle,
        vs_module,
        fs_module,
        raster: raster_desc,
        shader_debug_name,
    } = bundle;

    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let shader_stages = [
        shader_stage(sys::ShaderStage::VERTEX, vs_module),
        shader_stage(sys::ShaderStage::FRAGMENT, fs_module),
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

    let depth_stencil_state = depth_state_for(raster_desc.depth_stencil);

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

    let layout = create_owned_bindless_layout(logical_device)?;
    let owns_layout = true;

    let depth_format_vk = raster_desc
        .depth_stencil
        .map_or(sys::VkFormat::FORMAT_UNDEFINED, |ds| {
            depth_format_to_vk(ds.format)
        });

    let mut rendering_info = sys::vk_struct!(sys::VkPipelineRenderingCreateInfo {
        colorAttachmentCount: sys::slice_len(&color_formats),
        pColorAttachmentFormats: sys::slice_ptr(&color_formats),
        depthAttachmentFormat: depth_format_vk
    });

    let mut robustness = robustness_info();

    let pipeline_info = sys::chain!(sys::vk_struct!(sys::VkGraphicsPipelineCreateInfo { stageCount: sys::slice_len(&shader_stages), pStages: sys::slice_ptr(&shader_stages), pVertexInputState: &raw const vertex_input, pInputAssemblyState: &raw const input_assembly, pViewportState: &raw const viewport_state, pRasterizationState: &raw const rasterization, pMultisampleState: &raw const multisampling, pDepthStencilState: &raw const depth_stencil_state, pColorBlendState: &raw const color_blending, pDynamicState: &raw const dynamic_state, layout: layout.raw() }); &mut rendering_info);
    let pipeline_info = if logical_device
        .enabled_extensions
        .contains(types::EnabledDeviceExtensions::PIPELINE_ROBUSTNESS)
    {
        pipeline_info.push(&mut robustness)
    } else {
        pipeline_info
    };

    let pipeline = submit_pipeline(logical_device, &pipeline_info, "pipeline")?;

    let handle = register_pipeline(
        pipelines,
        PipelineState {
            device_handle,
            pipeline,
            layout,
            owns_layout,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name,
            is_mesh: false,
        },
    );

    tracing::debug!("Created pipeline with depth stencil (handle={})", handle);
    Ok(handle)
}

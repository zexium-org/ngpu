use super::super::types::{self, PipelineState, SharedPipelineTable};
use super::super::utils::{compare_to_vk, depth_format_to_vk};
use super::super::{DeviceHandle, PipelineHandle};
use super::state::{
    DYNAMIC_STATES, color_target_states, multisample_state, rasterization_state, register_pipeline,
    robustness_info, shader_stage, submit_pipeline, viewport_state,
};
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;
use crate::types::DepthFormat;
use anyhow::{Context, Result};

use std::collections::HashMap;

fn build_mesh_pipeline(
    logical_device: &types::LogicalDevice,
    mesh_module: sys::ShaderModule,
    fs_module: sys::ShaderModule,
    task_module: Option<sys::ShaderModule>,
    raster_desc: &crate::backend::shared::PipelineDesc<'_>,
    depth_stencil: Option<&crate::types::DepthStencilState>,
    variant_format: Option<DepthFormat>,
) -> Result<sys::Pipeline> {
    anyhow::ensure!(
        logical_device.rt_mesh.mesh.mesh_shaders && logical_device.mesh_ext.is_some(),
        "mesh shaders were not enabled on this Vulkan device"
    );

    let shader_stages: Vec<_> = task_module
        .map(|module| shader_stage(sys::ShaderStage::TASK_EXT, module))
        .into_iter()
        .chain([
            shader_stage(sys::ShaderStage::MESH_EXT, mesh_module),
            shader_stage(sys::ShaderStage::FRAGMENT, fs_module),
        ])
        .collect();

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
    let mut rendering_info = sys::vk_struct!(sys::VkPipelineRenderingCreateInfo {
        colorAttachmentCount: sys::slice_len(&color_formats),
        pColorAttachmentFormats: sys::slice_ptr(&color_formats)
    });
    let depth_format = depth_stencil.map(|ds| ds.format).or(variant_format);
    if let Some(format) = depth_format {
        rendering_info.depthAttachmentFormat = depth_format_to_vk(format);
        if format.has_stencil() {
            rendering_info.stencilAttachmentFormat = depth_format_to_vk(format);
        }
    }
    let depth_stencil_state =
        depth_stencil.map_or_else(sys::VkPipelineDepthStencilStateCreateInfo::default, |ds| {
            sys::vk_struct!(sys::VkPipelineDepthStencilStateCreateInfo {
                depthTestEnable: 1,
                depthWriteEnable: u32::from(ds.depth_write.enabled()),
                depthCompareOp: compare_to_vk(ds.depth_compare),
                depthBoundsTestEnable: 0,
                stencilTestEnable: 0
            })
        });

    let mut robustness = robustness_info();

    let mut pipeline_info = sys::chain!(sys::vk_struct!(sys::VkGraphicsPipelineCreateInfo { stageCount: sys::slice_len(&shader_stages), pStages: sys::slice_ptr(&shader_stages), pViewportState: &raw const viewport_state, pRasterizationState: &raw const rasterization, pMultisampleState: &raw const multisampling, pColorBlendState: &raw const color_blending, pDynamicState: &raw const dynamic_state, layout: layout.raw() }); &mut rendering_info);
    if depth_format.is_some() {
        pipeline_info.pDepthStencilState = &raw const depth_stencil_state;
    }
    let pipeline_info = pipeline_info.push(&mut robustness);

    submit_pipeline(logical_device, &pipeline_info, "mesh pipeline")
}

#[expect(clippy::too_many_arguments)]
pub(in crate::backend::vulkan) fn create_mesh(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    pipelines: &SharedPipelineTable,
    device_handle: DeviceHandle,
    mesh_module: sys::ShaderModule,
    fs_module: sys::ShaderModule,
    task_module: Option<sys::ShaderModule>,
    raster_desc: &crate::backend::shared::PipelineDesc<'_>,
    depth_stencil: Option<&crate::types::DepthStencilState>,
    shader_debug_name: String,
) -> Result<PipelineHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    logical_device
        .limits
        .validate_color_targets(raster_desc.targets)?;
    let layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;
    let pipeline = build_mesh_pipeline(
        logical_device,
        mesh_module,
        fs_module,
        task_module,
        raster_desc,
        depth_stencil,
        None,
    )?;
    // No-depth mesh pipeline over a depth target: per-format variants
    // (test/write off) keep dynamic rendering compatibility.
    let mut depth_variants = Vec::new();
    if depth_stencil.is_none() {
        for format in types::ALL_DEPTH_FORMATS {
            match build_mesh_pipeline(
                logical_device,
                mesh_module,
                fs_module,
                task_module,
                raster_desc,
                None,
                Some(format),
            ) {
                Ok(variant) => depth_variants.push((format, variant)),
                // Unattachable format on this device: skip the variant,
                // keep the pipeline (see graphics variant builder).
                Err(error) => {
                    tracing::warn!("depth variant {format:?} unavailable: {error:#}");
                }
            }
        }
    }
    let handle = register_pipeline(
        pipelines,
        PipelineState {
            device_handle,
            pipeline,
            layout,
            owns_layout: false,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name,
            is_mesh: true,
            has_task: task_module.is_some(),
            vertex_stride: 0,
            depth_variants,
        },
    );
    tracing::debug!("Created mesh pipeline {}", handle);
    Ok(handle)
}

pub(in crate::backend::vulkan) fn destroy(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    pipelines: &SharedPipelineTable,
    pipeline_handle: PipelineHandle,
) {
    if let Some(pipeline) = pipelines
        .write_unpoisoned()
        .entries
        .remove(&pipeline_handle)
        && let Some(device) = devices.get(&pipeline.device_handle)
    {
        unsafe {
            let _ = device.synchronized_device_wait_idle();
            pipeline.destroy_pipelines(&device.device);
            if pipeline.owns_layout && pipeline.layout != sys::PipelineLayout::NULL {
                device.device.destroy_pipeline_layout(pipeline.layout);
            }
        }
    }
}

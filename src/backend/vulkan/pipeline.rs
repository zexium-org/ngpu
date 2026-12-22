//! Graphics pipeline management logic.

use super::types::{self, PipelineState, SharedPipelineTable};
use super::utils::{
    blend_factor_to_vk, blend_op_to_vk, compare_to_vk, depth_format_to_vk, format_to_vk,
    topology_to_vk, vertex_format_to_vk,
};
use super::{DeviceHandle, PipelineHandle};
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use crate::sync::RwLockExt;
use crate::types::{ColorTargetState, ColorWrites, CompareFunction};
use anyhow::{Context, Result};

use std::collections::HashMap;

/// Shader modules plus raster state for Vulkan graphics pipeline creation.
pub(super) struct VulkanGraphicsPipelineCreateBundle<'a> {
    pub devices: &'a HashMap<DeviceHandle, types::SharedLogicalDevice>,
    pub pipelines: &'a SharedPipelineTable,

    pub device_handle: DeviceHandle,
    pub vs_module: sys::ShaderModule,
    pub fs_module: sys::ShaderModule,
    pub raster: &'a crate::backend::shared::PipelineDesc<'a>,
    pub shader_debug_name: String,
}

const DYNAMIC_STATES: [sys::VkDynamicState; 2] = [
    sys::VkDynamicState::DYNAMIC_STATE_VIEWPORT,
    sys::VkDynamicState::DYNAMIC_STATE_SCISSOR,
];

fn shader_stage(
    stage: sys::ShaderStage,
    module: sys::ShaderModule,
) -> sys::VkPipelineShaderStageCreateInfo {
    sys::vk_struct!(sys::VkPipelineShaderStageCreateInfo {
        stage: stage.bits(),
        module: module.raw(),
        pName: (c"main").as_ptr()
    })
}

fn robustness_info() -> sys::VkPipelineRobustnessCreateInfo {
    sys::vk_struct!(sys::VkPipelineRobustnessCreateInfo {
        storageBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        uniformBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        vertexInputs: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        images: sys::VkPipelineRobustnessImageBehavior::PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2
    })
}

fn rasterization_state() -> sys::VkPipelineRasterizationStateCreateInfo {
    sys::vk_struct!(sys::VkPipelineRasterizationStateCreateInfo {
        depthClampEnable: 0,
        rasterizerDiscardEnable: 0,
        polygonMode: sys::VkPolygonMode::POLYGON_MODE_FILL,
        lineWidth: 1.0,
        cullMode: sys::CullMode::NONE.bits(),
        frontFace: sys::VkFrontFace::FRONT_FACE_COUNTER_CLOCKWISE,
        depthBiasEnable: 0
    })
}

fn multisample_state(
    samples: crate::types::SampleCount,
) -> sys::VkPipelineMultisampleStateCreateInfo {
    sys::vk_struct!(sys::VkPipelineMultisampleStateCreateInfo {
        sampleShadingEnable: 0,
        rasterizationSamples: super::utils::samples_to_vk(samples).bits()
    })
}

fn viewport_state() -> sys::VkPipelineViewportStateCreateInfo {
    sys::vk_struct!(sys::VkPipelineViewportStateCreateInfo {
        viewportCount: 1,
        scissorCount: 1
    })
}

/// `None` writes the fragment output unmodified.
fn blend_attachment(target: ColorTargetState) -> sys::VkPipelineColorBlendAttachmentState {
    let mut attachment = sys::vk_plain!(sys::VkPipelineColorBlendAttachmentState {
        colorWriteMask: (color_write_mask_to_vk(target.write_mask)).bits()
    });
    let Some(blend) = target.blend else {
        return attachment;
    };
    attachment.blendEnable = 1;
    attachment.srcColorBlendFactor = blend_factor_to_vk(blend.color.src_factor);
    attachment.dstColorBlendFactor = blend_factor_to_vk(blend.color.dst_factor);
    attachment.colorBlendOp = blend_op_to_vk(blend.color.op);
    attachment.srcAlphaBlendFactor = blend_factor_to_vk(blend.alpha.src_factor);
    attachment.dstAlphaBlendFactor = blend_factor_to_vk(blend.alpha.dst_factor);
    attachment.alphaBlendOp = blend_op_to_vk(blend.alpha.op);
    attachment
}

fn color_write_mask_to_vk(mask: ColorWrites) -> sys::ColorComponent {
    [
        (ColorWrites::RED, sys::ColorComponent::R),
        (ColorWrites::GREEN, sys::ColorComponent::G),
        (ColorWrites::BLUE, sys::ColorComponent::B),
        (ColorWrites::ALPHA, sys::ColorComponent::A),
    ]
    .into_iter()
    .filter(|(channel, _)| mask.contains(*channel))
    .fold(sys::ColorComponent::empty(), |flags, (_, flag)| {
        flags | flag
    })
}

/// Blend attachments and attachment formats for `targets`, in pass-slot order.
fn color_target_states(
    targets: &[ColorTargetState],
) -> (
    Vec<sys::VkPipelineColorBlendAttachmentState>,
    Vec<sys::VkFormat>,
) {
    (
        targets.iter().copied().map(blend_attachment).collect(),
        targets
            .iter()
            .map(|target| format_to_vk(target.format))
            .collect(),
    )
}

/// 頂点レイアウトから binding 0 の入力記述を生成する。属性が空なら binding も空。
fn vertex_input_descs(
    raster_desc: &crate::backend::shared::PipelineDesc<'_>,
) -> (
    Vec<sys::VkVertexInputBindingDescription>,
    Vec<sys::VkVertexInputAttributeDescription>,
) {
    let layout = &raster_desc.vertex_layout;
    let bindings = if layout.attributes.is_empty() {
        Vec::new()
    } else {
        vec![sys::vk_plain!(sys::VkVertexInputBindingDescription {
            binding: 0,
            stride: layout.stride,
            inputRate: sys::VkVertexInputRate::VERTEX_INPUT_RATE_VERTEX
        })]
    };
    let attributes = layout
        .attributes
        .iter()
        .map(|attr| {
            sys::vk_plain!(sys::VkVertexInputAttributeDescription {
                binding: 0,
                location: attr.location,
                format: vertex_format_to_vk(attr.format),
                offset: attr.offset
            })
        })
        .collect();
    (bindings, attributes)
}

/// 単一のグラフィクスパイプラインを生成する。`what` はエラー文言用。
fn submit_pipeline(
    ld: &types::LogicalDevice,
    info: &sys::VkGraphicsPipelineCreateInfo,
    what: &str,
) -> Result<sys::Pipeline> {
    let created = unsafe {
        ld.device
            .create_graphics_pipelines(ld.pipeline_cache, std::slice::from_ref(info))
    }
    .map_err(|e| anyhow::anyhow!("Failed to create {what}: {:?}", e.1))?;
    Ok(*created.at(0)?)
}

/// bindless セットレイアウトと全ステージ共通 push constant 範囲から、所有権付きレイアウトを生成する。
/// 呼び出し側は `PipelineState::owns_layout = true` で登録し、破棄時に解放する。
fn create_owned_bindless_layout(ld: &types::LogicalDevice) -> Result<sys::PipelineLayout> {
    let set_layouts = [ld
        .bindless_descriptor_set_layout
        .context("Bindless descriptor set layout required")?];
    let slot_range = sys::vk_plain!(sys::VkPushConstantRange {
        stageFlags: sys::ShaderStage::ALL.bits(),
        offset: 0,
        size: sat_u32(types::TOTAL_PUSH_BYTES)
    });
    let layout_info = sys::vk_struct!(sys::VkPipelineLayoutCreateInfo {
        setLayoutCount: sys::slice_len(&set_layouts),
        pSetLayouts: sys::slice_ptr(&set_layouts).cast(),
        pushConstantRangeCount: sys::slice_len(std::slice::from_ref(&slot_range)),
        pPushConstantRanges: sys::slice_ptr(std::slice::from_ref(&slot_range))
    });
    unsafe { ld.device.create_pipeline_layout(&layout_info) }
        .context("Failed to create bindless pipeline layout")
}

fn depth_state_for(
    depth_stencil: Option<&crate::types::DepthStencilState>,
) -> sys::VkPipelineDepthStencilStateCreateInfo {
    depth_stencil.map_or_else(
        || {
            sys::vk_struct!(sys::VkPipelineDepthStencilStateCreateInfo {
                depthTestEnable: 0,
                depthWriteEnable: 0,
                depthCompareOp: sys::VkCompareOp::COMPARE_OP_ALWAYS
            })
        },
        |ds| {
            sys::vk_struct!(sys::VkPipelineDepthStencilStateCreateInfo {
                depthTestEnable: u32::from(
                    ds.depth_write_enabled || ds.depth_compare != CompareFunction::Always
                ),
                depthWriteEnable: u32::from(ds.depth_write_enabled),
                depthCompareOp: compare_to_vk(ds.depth_compare),
                depthBoundsTestEnable: 0,
                stencilTestEnable: 0
            })
        },
    )
}

fn register_pipeline(pipelines: &SharedPipelineTable, state: PipelineState) -> PipelineHandle {
    let mut table = pipelines.write_unpoisoned();
    let handle = table.alloc_handle();
    table.entries.insert(handle, state);
    handle
}

/// Create a graphics pipeline without depth testing.
pub(super) fn create(bundle: VulkanGraphicsPipelineCreateBundle<'_>) -> Result<PipelineHandle> {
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

/// Create a graphics pipeline with depth testing support.
pub(super) fn create_with_depth(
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

/// Create a mesh (+ optional task/amplification) graphics pipeline.
#[expect(clippy::too_many_arguments)]
pub(super) fn create_mesh(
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
    if let Some(ds) = depth_stencil {
        rendering_info.depthAttachmentFormat = depth_format_to_vk(ds.format);
    }
    let depth_stencil_state =
        depth_stencil.map_or_else(sys::VkPipelineDepthStencilStateCreateInfo::default, |ds| {
            sys::vk_struct!(sys::VkPipelineDepthStencilStateCreateInfo {
                depthTestEnable: 1,
                depthWriteEnable: u32::from(ds.depth_write_enabled),
                depthCompareOp: compare_to_vk(ds.depth_compare),
                depthBoundsTestEnable: 0,
                stencilTestEnable: 0
            })
        });

    let mut robustness = robustness_info();

    let mut pipeline_info = sys::chain!(sys::vk_struct!(sys::VkGraphicsPipelineCreateInfo { stageCount: sys::slice_len(&shader_stages), pStages: sys::slice_ptr(&shader_stages), pViewportState: &raw const viewport_state, pRasterizationState: &raw const rasterization, pMultisampleState: &raw const multisampling, pColorBlendState: &raw const color_blending, pDynamicState: &raw const dynamic_state, layout: layout.raw() }); &mut rendering_info);
    if depth_stencil.is_some() {
        pipeline_info.pDepthStencilState = &raw const depth_stencil_state;
    }
    let pipeline_info = if logical_device
        .enabled_extensions
        .contains(types::EnabledDeviceExtensions::PIPELINE_ROBUSTNESS)
    {
        pipeline_info.push(&mut robustness)
    } else {
        pipeline_info
    };

    let pipeline = submit_pipeline(logical_device, &pipeline_info, "mesh pipeline")?;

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
        },
    );
    tracing::debug!("Created mesh pipeline {}", handle);
    Ok(handle)
}

/// Destroy a graphics pipeline and clean up GPU resources.
pub(super) fn destroy(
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
            if pipeline.pipeline != sys::Pipeline::NULL {
                device.device.destroy_pipeline(pipeline.pipeline);
            }
            if pipeline.owns_layout && pipeline.layout != sys::PipelineLayout::NULL {
                device.device.destroy_pipeline_layout(pipeline.layout);
            }
        }
    }
}

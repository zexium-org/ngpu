use super::super::PipelineHandle;
use super::super::types::{self, PipelineState, SharedPipelineTable};
use super::super::utils::{
    blend_factor_to_vk, blend_op_to_vk, compare_to_vk, format_to_vk, vertex_format_to_vk,
};
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use crate::sync::RwLockExt;
use crate::types::{ColorTargetState, ColorWrites, CompareFunction};
use anyhow::{Context, Result};

pub(super) const DYNAMIC_STATES: [sys::VkDynamicState; 2] = [
    sys::VkDynamicState::DYNAMIC_STATE_VIEWPORT,
    sys::VkDynamicState::DYNAMIC_STATE_SCISSOR,
];

pub(super) fn shader_stage(
    stage: sys::ShaderStage,
    module: sys::ShaderModule,
) -> sys::VkPipelineShaderStageCreateInfo {
    sys::vk_struct!(sys::VkPipelineShaderStageCreateInfo {
        stage: stage.bits(),
        module: module.raw(),
        pName: (c"main").as_ptr()
    })
}

pub(super) fn robustness_info() -> sys::VkPipelineRobustnessCreateInfo {
    sys::vk_struct!(sys::VkPipelineRobustnessCreateInfo {
        storageBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        uniformBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        vertexInputs: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        images: sys::VkPipelineRobustnessImageBehavior::PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2
    })
}

pub(super) fn rasterization_state() -> sys::VkPipelineRasterizationStateCreateInfo {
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

pub(super) fn multisample_state(
    samples: crate::types::SampleCount,
) -> sys::VkPipelineMultisampleStateCreateInfo {
    sys::vk_struct!(sys::VkPipelineMultisampleStateCreateInfo {
        sampleShadingEnable: 0,
        rasterizationSamples: super::super::utils::samples_to_vk(samples).bits()
    })
}

pub(super) fn viewport_state() -> sys::VkPipelineViewportStateCreateInfo {
    sys::vk_struct!(sys::VkPipelineViewportStateCreateInfo {
        viewportCount: 1,
        scissorCount: 1
    })
}

/// `Blend::Replace` writes the fragment output unmodified.
fn blend_attachment(target: ColorTargetState) -> sys::VkPipelineColorBlendAttachmentState {
    let mut attachment = sys::vk_plain!(sys::VkPipelineColorBlendAttachmentState {
        colorWriteMask: (color_write_mask_to_vk(target.write_mask)).bits()
    });
    let Some(blend) = target.blend.state() else {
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

/// In pass-slot order.
pub(super) fn color_target_states(
    targets: &[ColorTargetState],
) -> (
    Vec<sys::VkPipelineColorBlendAttachmentState>,
    Vec<sys::VkFormat>,
) {
    (
        targets.iter().copied().map(blend_attachment).collect(),
        targets
            .iter()
            .map(|target| format_to_vk(target.format.get()))
            .collect(),
    )
}

/// Empty attributes yield no binding.
pub(super) fn vertex_input_descs(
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

/// `what` labels errors.
pub(super) fn submit_pipeline(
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

/// Caller registers `owns_layout = true` and frees the layout on destroy.
pub(super) fn create_owned_bindless_layout(
    ld: &types::LogicalDevice,
) -> Result<sys::PipelineLayout> {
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

pub(super) fn depth_state_for(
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
                    ds.depth_write.enabled() || ds.depth_compare != CompareFunction::Always
                ),
                depthWriteEnable: u32::from(ds.depth_write.enabled()),
                depthCompareOp: compare_to_vk(ds.depth_compare),
                depthBoundsTestEnable: 0,
                stencilTestEnable: 0
            })
        },
    )
}

pub(super) fn register_pipeline(
    pipelines: &SharedPipelineTable,
    state: PipelineState,
) -> PipelineHandle {
    let mut table = pipelines.write_unpoisoned();
    let handle = table.alloc_handle();
    table.entries.insert(handle, state);
    handle
}

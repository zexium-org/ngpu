//! Graphics pipeline management logic.

use super::types::{self, PipelineState, SharedPipelineTable};
use super::utils::{
    blend_factor_to_vk, blend_op_to_vk, compare_to_vk, depth_format_to_vk, format_to_vk,
    topology_to_vk, vertex_format_to_vk,
};
use super::{DeviceHandle, PipelineHandle};
use crate::checked::{CheckedAt, sat_u32};
use crate::sync::RwLockExt;
use crate::types::{ColorTargetState, ColorWrites, CompareFunction};
use anyhow::{Context, Result};
use ash::vk;
use std::collections::HashMap;

/// Shader modules plus raster state for Vulkan graphics pipeline creation.
pub(super) struct VulkanGraphicsPipelineCreateBundle<'a> {
    pub devices: &'a HashMap<DeviceHandle, types::SharedLogicalDevice>,
    pub pipelines: &'a SharedPipelineTable,

    pub device_handle: DeviceHandle,
    pub vs_module: vk::ShaderModule,
    pub fs_module: vk::ShaderModule,
    pub raster: &'a crate::backend::shared::PipelineDesc<'a>,
    pub shader_debug_name: String,
}

const DYNAMIC_STATES: [vk::DynamicState; 2] =
    [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];

fn shader_stage(
    stage: vk::ShaderStageFlags,
    module: vk::ShaderModule,
) -> vk::PipelineShaderStageCreateInfo<'static> {
    vk::PipelineShaderStageCreateInfo::default()
        .stage(stage)
        .module(module)
        .name(c"main")
}

fn robustness_info() -> vk::PipelineRobustnessCreateInfoEXT<'static> {
    vk::PipelineRobustnessCreateInfoEXT::default()
        .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2)
        .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2)
        .vertex_inputs(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2)
        .images(vk::PipelineRobustnessImageBehaviorEXT::ROBUST_IMAGE_ACCESS_2)
}

fn rasterization_state() -> vk::PipelineRasterizationStateCreateInfo<'static> {
    vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(false)
}

fn multisample_state(
    samples: crate::types::SampleCount,
) -> vk::PipelineMultisampleStateCreateInfo<'static> {
    vk::PipelineMultisampleStateCreateInfo::default()
        .sample_shading_enable(false)
        .rasterization_samples(super::utils::samples_to_vk(samples))
}

fn viewport_state() -> vk::PipelineViewportStateCreateInfo<'static> {
    vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1)
}

/// `None` writes the fragment output unmodified.
fn blend_attachment(target: ColorTargetState) -> vk::PipelineColorBlendAttachmentState {
    let attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(color_write_mask_to_vk(target.write_mask));
    let Some(blend) = target.blend else {
        return attachment.blend_enable(false);
    };
    attachment
        .blend_enable(true)
        .src_color_blend_factor(blend_factor_to_vk(blend.color.src_factor))
        .dst_color_blend_factor(blend_factor_to_vk(blend.color.dst_factor))
        .color_blend_op(blend_op_to_vk(blend.color.op))
        .src_alpha_blend_factor(blend_factor_to_vk(blend.alpha.src_factor))
        .dst_alpha_blend_factor(blend_factor_to_vk(blend.alpha.dst_factor))
        .alpha_blend_op(blend_op_to_vk(blend.alpha.op))
}

fn color_write_mask_to_vk(mask: ColorWrites) -> vk::ColorComponentFlags {
    [
        (ColorWrites::RED, vk::ColorComponentFlags::R),
        (ColorWrites::GREEN, vk::ColorComponentFlags::G),
        (ColorWrites::BLUE, vk::ColorComponentFlags::B),
        (ColorWrites::ALPHA, vk::ColorComponentFlags::A),
    ]
    .into_iter()
    .filter(|(channel, _)| mask.contains(*channel))
    .fold(vk::ColorComponentFlags::empty(), |flags, (_, flag)| {
        flags | flag
    })
}

/// Blend attachments and attachment formats for `targets`, in pass-slot order.
fn color_target_states(
    targets: &[ColorTargetState],
) -> (Vec<vk::PipelineColorBlendAttachmentState>, Vec<vk::Format>) {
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
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
) {
    let layout = &raster_desc.vertex_layout;
    let bindings = if layout.attributes.is_empty() {
        Vec::new()
    } else {
        vec![
            vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(layout.stride)
                .input_rate(vk::VertexInputRate::VERTEX),
        ]
    };
    let attributes = layout
        .attributes
        .iter()
        .map(|attr| {
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(attr.location)
                .format(vertex_format_to_vk(attr.format))
                .offset(attr.offset)
        })
        .collect();
    (bindings, attributes)
}

/// 単一のグラフィクスパイプラインを生成する。`what` はエラー文言用。
fn submit_pipeline(
    ld: &types::LogicalDevice,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
    what: &str,
) -> Result<vk::Pipeline> {
    let created = unsafe {
        ld.device
            .create_graphics_pipelines(ld.pipeline_cache, std::slice::from_ref(info), None)
    }
    .map_err(|e| anyhow::anyhow!("Failed to create {what}: {:?}", e.1))?;
    Ok(*created.at(0)?)
}

/// bindless セットレイアウトと全ステージ共通 push constant 範囲から、所有権付きレイアウトを生成する。
/// 呼び出し側は `PipelineState::owns_layout = true` で登録し、破棄時に解放する。
fn create_owned_bindless_layout(ld: &types::LogicalDevice) -> Result<vk::PipelineLayout> {
    let set_layouts = [ld
        .bindless_descriptor_set_layout
        .context("Bindless descriptor set layout required")?];
    let slot_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::ALL,
        offset: 0,
        size: sat_u32(types::TOTAL_PUSH_BYTES),
    };
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(std::slice::from_ref(&slot_range));
    unsafe { ld.device.create_pipeline_layout(&layout_info, None) }
        .context("Failed to create bindless pipeline layout")
}

fn depth_state_for(
    depth_stencil: Option<&crate::types::DepthStencilState>,
) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    depth_stencil.map_or_else(
        || {
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .depth_compare_op(vk::CompareOp::ALWAYS)
        },
        |ds| {
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(
                    ds.depth_write_enabled || ds.depth_compare != CompareFunction::Always,
                )
                .depth_write_enable(ds.depth_write_enabled)
                .depth_compare_op(compare_to_vk(ds.depth_compare))
                .depth_bounds_test_enable(false)
                .stencil_test_enable(false)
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
        shader_stage(vk::ShaderStageFlags::VERTEX, vs_module),
        shader_stage(vk::ShaderStageFlags::FRAGMENT, fs_module),
    ];

    let (binding_descs, attribute_descs) = vertex_input_descs(raster_desc);

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_descs)
        .vertex_attribute_descriptions(&attribute_descs);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology_to_vk(raster_desc.topology))
        .primitive_restart_enable(false);

    let viewport_state = viewport_state();

    let rasterization = rasterization_state();

    let multisampling = multisample_state(raster_desc.samples);

    let (color_blend_attachments, color_formats) = color_target_states(raster_desc.targets);

    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&color_blend_attachments);

    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&DYNAMIC_STATES);

    let layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;
    let owns_layout = false;

    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

    let mut robustness = robustness_info();

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&shader_stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info)
        .push_next(&mut robustness);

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
        shader_stage(vk::ShaderStageFlags::VERTEX, vs_module),
        shader_stage(vk::ShaderStageFlags::FRAGMENT, fs_module),
    ];

    let (binding_descs, attribute_descs) = vertex_input_descs(raster_desc);

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_descs)
        .vertex_attribute_descriptions(&attribute_descs);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology_to_vk(raster_desc.topology))
        .primitive_restart_enable(false);

    let viewport_state = viewport_state();

    let rasterization = rasterization_state();

    let multisampling = multisample_state(raster_desc.samples);

    let depth_stencil_state = depth_state_for(raster_desc.depth_stencil);

    let (color_blend_attachments, color_formats) = color_target_states(raster_desc.targets);

    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&color_blend_attachments);

    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&DYNAMIC_STATES);

    let layout = create_owned_bindless_layout(logical_device)?;
    let owns_layout = true;

    let depth_format_vk = raster_desc
        .depth_stencil
        .map_or(vk::Format::UNDEFINED, |ds| depth_format_to_vk(ds.format));

    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format_vk);

    let mut robustness = robustness_info();

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&shader_stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info)
        .push_next(&mut robustness);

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
    mesh_module: vk::ShaderModule,
    fs_module: vk::ShaderModule,
    task_module: Option<vk::ShaderModule>,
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
        .map(|module| shader_stage(vk::ShaderStageFlags::TASK_EXT, module))
        .into_iter()
        .chain([
            shader_stage(vk::ShaderStageFlags::MESH_EXT, mesh_module),
            shader_stage(vk::ShaderStageFlags::FRAGMENT, fs_module),
        ])
        .collect();

    let viewport_state = viewport_state();
    let rasterization = rasterization_state();
    let multisampling = multisample_state(raster_desc.samples);
    let (color_blend_attachments, color_formats) = color_target_states(raster_desc.targets);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&color_blend_attachments);
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&DYNAMIC_STATES);

    let layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    if let Some(ds) = depth_stencil {
        rendering_info = rendering_info.depth_attachment_format(depth_format_to_vk(ds.format));
    }
    let depth_stencil_state =
        depth_stencil.map_or_else(vk::PipelineDepthStencilStateCreateInfo::default, |ds| {
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(ds.depth_write_enabled)
                .depth_compare_op(compare_to_vk(ds.depth_compare))
                .depth_bounds_test_enable(false)
                .stencil_test_enable(false)
        });

    let mut robustness = robustness_info();

    let mut pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&shader_stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info)
        .push_next(&mut robustness);
    if depth_stencil.is_some() {
        pipeline_info = pipeline_info.depth_stencil_state(&depth_stencil_state);
    }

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
            if pipeline.pipeline != vk::Pipeline::null() {
                device.device.destroy_pipeline(pipeline.pipeline, None);
            }
            if pipeline.owns_layout && pipeline.layout != vk::PipelineLayout::null() {
                device.device.destroy_pipeline_layout(pipeline.layout, None);
            }
        }
    }
}

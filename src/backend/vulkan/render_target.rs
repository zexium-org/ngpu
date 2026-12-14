//! Render target management logic.
//!
//! Handles creation, destruction, rendering, and readback of off-screen render targets.

use super::types::{LogicalDevice, RenderTargetState, SharedRenderTargetTable};
use super::utils::{
    create_view_2d, depth_aspect_mask, depth_format_to_vk, find_memory_type, format_to_vk, with_image_sharing,
};
use super::{DeviceHandle, PipelineHandle, RenderTargetHandle};
use crate::backend::RenderCommand;
use crate::checked::f32_from_u32;
use crate::sync::RwLockExt;
use crate::types::{Color, TargetLoad, TextureFormat};
use anyhow::{Context, Result};
use ash::{Instance, vk};
use std::collections::HashMap;

/// 画像生成パラメータ（`label` はエラー文言用）。
struct AttachmentSpec {
    label: &'static str,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
}

/// DEVICE_LOCAL メモリへ束縛した 2D アタッチメント画像とそのビューを生成する。
fn create_attachment(
    instance: &Instance,
    ld: &LogicalDevice,
    (width, height): (u32, u32),
    spec: &AttachmentSpec,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
    let label = spec.label;
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(spec.format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .initial_layout(vk::ImageLayout::UNDEFINED),
        qf.as_ref(),
    );
    let image = unsafe { ld.device.create_image(&image_info, None) }
        .with_context(|| format!("Failed to create {label} image"))?;
    let reqs = unsafe { ld.device.get_image_memory_requirements(image) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .with_context(|| format!("Failed to find memory type for {label}"))?;
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(memory_type);
    let memory = unsafe { ld.device.allocate_memory(&alloc_info, None) }
        .with_context(|| format!("Failed to allocate {label} memory"))?;
    unsafe { ld.device.bind_image_memory(image, memory, 0) }
        .with_context(|| format!("Failed to bind {label} memory"))?;
    let view = create_view_2d(&ld.device, image, spec.format, spec.aspect, label)?;
    Ok((image, memory, view))
}

#[expect(clippy::too_many_arguments)]
pub(super) fn create_with_depth(
    instance: &Instance,
    devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    render_targets: &SharedRenderTargetTable,
    device_handle: DeviceHandle,
    width: u32,
    height: u32,
    color_format: TextureFormat,
    depth_format: Option<crate::types::DepthFormat>,
) -> Result<RenderTargetHandle> {
    let logical_device = devices.get(&device_handle).context("Invalid device handle")?;
    let extent = (width, height);

    let (image, image_memory, image_view) = create_attachment(
        instance,
        logical_device,
        extent,
        &AttachmentSpec {
            label: "render target",
            format: format_to_vk(color_format),
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;

    let depth = depth_format
        .map(|df| {
            create_attachment(
                instance,
                logical_device,
                extent,
                &AttachmentSpec {
                    label: "depth buffer",
                    format: depth_format_to_vk(df),
                    usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                    aspect: depth_aspect_mask(df),
                },
            )
        })
        .transpose()?;

    let (depth_image, depth_memory, depth_view) =
        depth.map_or((None, None, None), |(i, m, v)| (Some(i), Some(m), Some(v)));
    let command_buffer = logical_device.acquire_device_cmd_buffer()?;
    let handle = render_targets.write_unpoisoned().alloc_handle();

    render_targets.write_unpoisoned().entries.insert(
        handle,
        RenderTargetState {
            device_handle,
            width,
            height,
            image,
            image_memory,
            image_view,
            depth_format,
            depth_image,
            depth_memory,
            depth_view,
            command_buffer,
        },
    );

    tracing::debug!(
        "Created render target {}x{} with depth={:?} (handle={})",
        width,
        height,
        depth_format.is_some(),
        handle
    );
    Ok(handle)
}

/// Destroy a Vulkan offscreen render target and free its GPU resources.
pub(super) fn destroy(
    devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    render_targets: &SharedRenderTargetTable,
    target: RenderTargetHandle,
) {
    let Some(rt) = render_targets.write_unpoisoned().entries.remove(&target) else {
        return;
    };
    let Some(logical_device) = devices.get(&rt.device_handle) else {
        return;
    };
    unsafe {
        logical_device.device.destroy_image_view(rt.image_view, None);
        logical_device.device.destroy_image(rt.image, None);
        logical_device.device.free_memory(rt.image_memory, None);
        if let Some(depth_view) = rt.depth_view {
            logical_device.device.destroy_image_view(depth_view, None);
        }
        if let Some(depth_image) = rt.depth_image {
            logical_device.device.destroy_image(depth_image, None);
        }
        if let Some(depth_memory) = rt.depth_memory {
            logical_device.device.free_memory(depth_memory, None);
        }
    }
}

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// `TargetLoad` を load op / クリア色 / 遷移元レイアウトへ展開した値。
struct ColorLoadParams {
    op: vk::AttachmentLoadOp,
    clear_color: Color,
    old_layout: vk::ImageLayout,
}

impl From<TargetLoad> for ColorLoadParams {
    fn from(load: TargetLoad) -> Self {
        match load {
            TargetLoad::Load => Self {
                op: vk::AttachmentLoadOp::LOAD,
                clear_color: Color::BLACK,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            },
            TargetLoad::Clear(color) => Self {
                op: vk::AttachmentLoadOp::CLEAR,
                clear_color: color,
                old_layout: vk::ImageLayout::UNDEFINED,
            },
            TargetLoad::Discard => Self {
                op: vk::AttachmentLoadOp::DONT_CARE,
                clear_color: Color::BLACK,
                old_layout: vk::ImageLayout::UNDEFINED,
            },
        }
    }
}

/// カラー（および存在すれば深度）を描画可能レイアウトへ遷移させるバリアを記録する。
fn record_pre_pass_barriers(
    ld: &LogicalDevice,
    cmd: vk::CommandBuffer,
    color_image: vk::Image,
    color_old_layout: vk::ImageLayout,
    depth: Option<(vk::Image, crate::types::DepthFormat)>,
) {
    let mut barriers = vec![
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ)
            .old_layout(color_old_layout)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(color_image)
            .subresource_range(COLOR_RANGE),
    ];
    if let Some((depth_image, depth_format)) = depth {
        barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(depth_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: depth_aspect_mask(depth_format),
                    ..COLOR_RANGE
                }),
        );
    }
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { ld.device.cmd_pipeline_barrier2(cmd, &dep_info) };
}

/// 動的レンダリングを開始する。深度は `(view, clear_depth)` 指定時のみ有効。
fn begin_rendering(
    ld: &LogicalDevice,
    cmd: vk::CommandBuffer,
    (width, height): (u32, u32),
    (color_view, load): (vk::ImageView, &ColorLoadParams),
    depth: Option<(vk::ImageView, f32)>,
) {
    let clear = load.clear_color;
    let color_attachment = vk::RenderingAttachmentInfo::default()
        .image_view(color_view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(load.op)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [clear.r, clear.g, clear.b, clear.a],
            },
        });
    let depth_attachment = depth.map(|(view, clear_depth)| {
        vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: clear_depth,
                    stencil: 0,
                },
            })
    });
    let mut rendering_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        })
        .layer_count(1)
        .color_attachments(std::slice::from_ref(&color_attachment));
    if let Some(ref depth_att) = depth_attachment {
        rendering_info = rendering_info.depth_attachment(depth_att);
    }
    unsafe { ld.device.cmd_begin_rendering(cmd, &rendering_info) };
}

/// Y 反転ビューポートと全域シザーを設定する。
fn set_full_viewport_and_scissor(ld: &LogicalDevice, cmd: vk::CommandBuffer, width: u32, height: u32) {
    let viewport = vk::Viewport {
        x: 0.0,
        y: f32_from_u32(height),
        width: f32_from_u32(width),
        height: -f32_from_u32(height),
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
    };
    unsafe {
        ld.device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
        ld.device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
    }
}

/// 描画後にカラー画像を `TRANSFER_SRC_OPTIMAL` へ遷移させる。
fn record_color_to_transfer_src(ld: &LogicalDevice, cmd: vk::CommandBuffer, image: vk::Image) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .image(image)
        .subresource_range(COLOR_RANGE);
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe { ld.device.cmd_pipeline_barrier2(cmd, &dep_info) };
}

/// dynamic rendering, draw commands, and the post-render barrier
/// (`COLOR_ATTACHMENT_OPTIMAL` -> `TRANSFER_SRC_OPTIMAL`) into `cmd`.
/// Does NOT begin/end the command buffer and does NOT submit.
#[expect(clippy::too_many_arguments)]
pub(super) fn record_render_pass_to_buffer<F>(
    devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    render_targets: &SharedRenderTargetTable,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_load: TargetLoad,
    commands: &[RenderCommand],
    cmd: vk::CommandBuffer,
    record_commands_fn: F,
) -> Result<()>
where
    F: FnOnce(vk::CommandBuffer, &[RenderCommand], &LogicalDevice, &mut Option<PipelineHandle>) -> Result<()>,
{
    let logical_device = devices.get(&device_handle).context("Invalid device handle")?;

    // Field copies only: the read guard drops at the end of this statement, before `record_commands_fn` runs.
    let &RenderTargetState {
        device_handle: owner,
        width,
        height,
        image,
        image_view,
        depth_image,
        depth_view,
        depth_format,
        ..
    } = render_targets
        .read_unpoisoned()
        .entries
        .get(&target)
        .context("Invalid render target handle")?;

    if owner != device_handle {
        anyhow::bail!("Render target belongs to a different device");
    }

    let clear_depth = commands
        .iter()
        .find_map(|c| match c {
            RenderCommand::ClearDepth(depth) => Some(*depth),
            _ => None,
        })
        .unwrap_or(1.0);
    let load = ColorLoadParams::from(color_load);

    record_pre_pass_barriers(
        logical_device,
        cmd,
        image,
        load.old_layout,
        depth_image.zip(depth_format),
    );
    begin_rendering(
        logical_device,
        cmd,
        (width, height),
        (image_view, &load),
        depth_view.map(|dv| (dv, clear_depth)),
    );
    set_full_viewport_and_scissor(logical_device, cmd, width, height);

    let mut current_pipeline: Option<PipelineHandle> = None;
    record_commands_fn(cmd, commands, logical_device, &mut current_pipeline)?;

    unsafe { logical_device.device.cmd_end_rendering(cmd) };

    record_color_to_transfer_src(logical_device, cmd, image);

    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct RenderToResources<'a> {
    pub(super) devices: &'a HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    pub(super) frame_table: &'a super::types::SharedContextFrameTable,
    pub(super) buffers: &'a super::types::SharedBufferTable,
    pub(super) pipelines: &'a super::types::SharedPipelineTable,
    pub(super) validation: crate::Validation,
}

pub(super) fn render_to<F>(
    resources: RenderToResources<'_>,
    render_targets: &SharedRenderTargetTable,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_load: TargetLoad,
    commands: &[RenderCommand],
    record_commands_fn: F,
) -> Result<()>
where
    F: FnOnce(vk::CommandBuffer, &[RenderCommand], &LogicalDevice, &mut Option<PipelineHandle>) -> Result<()>,
{
    let logical_device = resources.devices.get(&device_handle).context("Invalid device handle")?;

    let (staging_data, lowered, has_bindings) = super::frame_table::prepare_render_commands(
        resources.validation,
        resources.buffers,
        resources.pipelines,
        commands,
    )?;

    let cmd = render_targets
        .read_unpoisoned()
        .entries
        .get(&target)
        .context("Invalid render target handle")?
        .command_buffer;

    let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe { logical_device.device.begin_command_buffer(cmd, &begin_info) }
        .context("Failed to begin command buffer")?;

    let mut row_guard = super::frame_table::RowReservation::new(resources.frame_table);
    if has_bindings {
        let row = super::frame_table::record_prologue_legacy(
            resources.frame_table,
            resources.buffers,
            logical_device,
            cmd,
            &staging_data,
        )?;
        row_guard.set(row);
    }

    record_render_pass_to_buffer(
        resources.devices,
        render_targets,
        device_handle,
        target,
        color_load,
        &lowered,
        cmd,
        record_commands_fn,
    )?;

    let logical_device = resources.devices.get(&device_handle).context("Invalid device handle")?;

    unsafe { logical_device.device.end_command_buffer(cmd) }.context("Failed to end command buffer")?;

    let submit_info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
    logical_device
        .synchronized_queue_submit(std::slice::from_ref(&submit_info), vk::Fence::null())
        .context("Failed to submit command buffer")?;

    logical_device
        .synchronized_queue_wait_idle()
        .context("Failed to wait for queue")?;
    row_guard.commit(0);

    Ok(())
}

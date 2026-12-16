//! Render target management logic.
//!
//! Handles creation, destruction, rendering, and readback of off-screen render targets.

use super::types::{
    LogicalDevice, MsaaAttachment, RenderTargetState, SharedRenderTargetTable, SharedTextureTable,
    TextureState, VulkanState,
};
use super::utils::{
    create_view_2d, depth_aspect_mask, depth_format_to_vk, find_memory_type, format_to_vk,
    samples_to_vk, with_image_sharing,
};
use super::{DeviceHandle, PipelineHandle, RenderTargetHandle, TextureHandle};
use crate::backend::RenderCommand;
use crate::checked::f32_from_u32;
use crate::sync::RwLockExt;
use crate::types::{ColorPassOps, LoadOp, RenderTargetSpec, StoreOp, TextureFlags, TextureKind};
use anyhow::{Context, Result};
use ash::{Instance, vk};
use std::collections::HashMap;

/// 画像生成パラメータ（`label` はエラー文言用）。
struct AttachmentSpec {
    label: &'static str,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    samples: vk::SampleCountFlags,
}

/// `DEVICE_LOCAL` メモリへ束縛した 2D アタッチメント画像とそのビューを生成する。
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
            .samples(spec.samples)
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

/// Create the single-sampled color textures. On error nothing stays allocated.
fn create_color_textures(
    state: &VulkanState,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<Vec<TextureHandle>> {
    let mut colors = Vec::with_capacity(spec.color_formats.len());
    for &format in spec.color_formats {
        let created = super::texture::create(
            &state.instance,
            &state.devices,
            &state.textures,
            device_handle,
            crate::backend::TextureExtent::single_level(spec.width, spec.height),
            format,
            TextureKind::Interpolated,
            TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
        );
        match created {
            Ok(handle) => colors.push(handle),
            Err(error) => {
                for handle in colors {
                    super::texture::destroy(state, &state.devices, &state.textures, handle);
                }
                return Err(error.context("Failed to create render target color attachment"));
            }
        }
    }
    Ok(colors)
}

/// Create one multisampled image per color format; none without MSAA.
/// On error nothing stays allocated.
fn create_msaa(
    instance: &Instance,
    ld: &LogicalDevice,
    spec: &RenderTargetSpec<'_>,
) -> Result<Vec<MsaaAttachment>> {
    if spec.samples == crate::types::SampleCount::X1 {
        return Ok(Vec::new());
    }
    let mut msaa = Vec::with_capacity(spec.color_formats.len());
    for &format in spec.color_formats {
        let attachment = AttachmentSpec {
            label: "multisampled color",
            format: format_to_vk(format),
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            aspect: vk::ImageAspectFlags::COLOR,
            samples: samples_to_vk(spec.samples),
        };
        match create_attachment(instance, ld, (spec.width, spec.height), &attachment) {
            Ok((image, memory, view)) => msaa.push(MsaaAttachment {
                image,
                memory,
                view,
                initialized: std::sync::atomic::AtomicBool::new(false),
            }),
            Err(error) => {
                destroy_msaa(ld, &msaa);
                return Err(error);
            }
        }
    }
    Ok(msaa)
}

pub(super) fn create_with_depth(
    state: &VulkanState,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<RenderTargetHandle> {
    let (instance, devices, render_targets) =
        (&state.instance, &state.devices, &state.render_targets);
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let (width, height) = (spec.width, spec.height);
    let extent = (width, height);

    let colors = create_color_textures(state, device_handle, spec)?;

    let depth = spec
        .depth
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
                    samples: samples_to_vk(spec.samples),
                },
            )
        })
        .transpose();
    let depth = match depth {
        Ok(depth) => depth,
        Err(error) => {
            for handle in colors {
                super::texture::destroy(state, devices, &state.textures, handle);
            }
            return Err(error);
        }
    };

    let msaa = match create_msaa(instance, logical_device, spec) {
        Ok(msaa) => msaa,
        Err(error) => {
            if let Some((image, memory, view)) = depth {
                destroy_image(logical_device, image, memory, view);
            }
            for handle in colors {
                super::texture::destroy(state, devices, &state.textures, handle);
            }
            return Err(error);
        }
    };

    let (depth_image, depth_memory, depth_view) =
        depth.map_or((None, None, None), |(i, m, v)| (Some(i), Some(m), Some(v)));
    let command_buffer = logical_device.acquire_device_cmd_buffer()?;
    let handle = render_targets.write_unpoisoned().alloc_handle();
    let color_count = colors.len();

    render_targets.write_unpoisoned().entries.insert(
        handle,
        RenderTargetState {
            device_handle,
            width,
            height,
            colors,
            msaa,
            depth_format: spec.depth,
            depth_image,
            depth_memory,
            depth_view,
            command_buffer,
        },
    );

    tracing::debug!(
        "Created render target {}x{} colors={} depth={:?} (handle={})",
        width,
        height,
        color_count,
        spec.depth,
        handle
    );
    Ok(handle)
}

/// Color attachment texture `index` of `target`.
pub(super) fn color_texture(
    render_targets: &SharedRenderTargetTable,
    target: RenderTargetHandle,
    index: u32,
) -> Option<TextureHandle> {
    let index = usize::try_from(index).ok()?;
    render_targets
        .read_unpoisoned()
        .entries
        .get(&target)?
        .colors
        .get(index)
        .copied()
}

/// Destroy a Vulkan offscreen render target and free its GPU resources.
pub(super) fn destroy(state: &VulkanState, target: RenderTargetHandle) {
    let Some(rt) = state
        .render_targets
        .write_unpoisoned()
        .entries
        .remove(&target)
    else {
        return;
    };
    for color in rt.colors {
        super::texture::destroy(state, &state.devices, &state.textures, color);
    }
    let Some(logical_device) = state.devices.get(&rt.device_handle) else {
        return;
    };
    destroy_msaa(logical_device, &rt.msaa);
    unsafe {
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

/// Destroy an image created by [`create_attachment`]. No pending GPU work may reference it.
fn destroy_image(
    ld: &LogicalDevice,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
) {
    // SAFETY: the handles were created by `ld`, are owned by the caller and are not used again.
    unsafe {
        ld.device.destroy_image_view(view, None);
        ld.device.destroy_image(image, None);
        ld.device.free_memory(memory, None);
    }
}

fn destroy_msaa(ld: &LogicalDevice, attachments: &[MsaaAttachment]) {
    for attachment in attachments {
        destroy_image(ld, attachment.image, attachment.memory, attachment.view);
    }
}

/// One color attachment resolved to Vulkan objects.
struct ResolvedColor {
    image: vk::Image,
    view: vk::ImageView,
    old_layout: vk::ImageLayout,
    ops: ColorPassOps,
    msaa: Option<ResolvedMsaa>,
}

#[derive(Clone, Copy)]
struct ResolvedMsaa {
    image: vk::Image,
    view: vk::ImageView,
    old_layout: vk::ImageLayout,
}

const fn load_op_to_vk(load: LoadOp<crate::types::Color>) -> (vk::AttachmentLoadOp, [f32; 4]) {
    match load {
        LoadOp::Load => (vk::AttachmentLoadOp::LOAD, [0.0; 4]),
        LoadOp::Clear(c) => (vk::AttachmentLoadOp::CLEAR, [c.r, c.g, c.b, c.a]),
        LoadOp::Discard => (vk::AttachmentLoadOp::DONT_CARE, [0.0; 4]),
    }
}

/// Snapshot the multisampled images, marking those used by `ops` as initialized.
fn color_ops_msaa(
    msaa: &[MsaaAttachment],
    ops: &[ColorPassOps],
) -> Vec<(vk::Image, vk::ImageView, bool)> {
    msaa.iter()
        .zip(0_u32..)
        .map(|(attachment, index)| {
            let used = ops.iter().any(|ops| ops.index == index);
            let initialized = if used {
                attachment
                    .initialized
                    .swap(true, std::sync::atomic::Ordering::Relaxed)
            } else {
                false
            };
            (attachment.image, attachment.view, initialized)
        })
        .collect()
}

/// Look up attachment images and the layouts they currently rest in.
/// Contents are irrelevant (`UNDEFINED`) when the load overwrites them.
fn resolve_colors(
    textures: &SharedTextureTable,
    colors: &[TextureHandle],
    msaa: &[(vk::Image, vk::ImageView, bool)],
    ops: &[ColorPassOps],
) -> Result<Vec<ResolvedColor>> {
    let textures = textures.read_unpoisoned();
    ops.iter()
        .map(|ops| {
            let handle = usize::try_from(ops.index)
                .ok()
                .and_then(|index| colors.get(index))
                .context("Color attachment index out of range")?;
            let texture = textures
                .entries
                .get(handle)
                .context("Render target color texture missing")?;
            let msaa = usize::try_from(ops.index)
                .ok()
                .and_then(|index| msaa.get(index))
                .map(|&(image, view, initialized)| ResolvedMsaa {
                    image,
                    view,
                    old_layout: if initialized && !ops.load.overwrites() {
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                });
            // A resolve target keeps its layout so the barrier waits for earlier readers.
            let old_layout = if msaa.is_none() && ops.load.overwrites() {
                vk::ImageLayout::UNDEFINED
            } else {
                texture.image_layout()
            };
            Ok(ResolvedColor {
                image: texture.image,
                view: texture.views.sampled,
                old_layout,
                ops: *ops,
                msaa,
            })
        })
        .collect()
}

/// Barriers moving every color (and the depth image) into attachment layouts.
fn record_pre_pass_barriers(
    ld: &LogicalDevice,
    cmd: vk::CommandBuffer,
    colors: &[ResolvedColor],
    depth: Option<(vk::Image, crate::types::DepthFormat)>,
) {
    let mut barriers: Vec<vk::ImageMemoryBarrier2> = colors
        .iter()
        .map(|color| {
            let (src_stage, src_access) = if color.old_layout == vk::ImageLayout::UNDEFINED {
                (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE)
            } else {
                (
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                )
            };
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
                )
                .old_layout(color.old_layout)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(color.image)
                .subresource_range(TextureState::full_range())
        })
        .collect();
    barriers.extend(colors.iter().filter_map(|color| color.msaa).map(|msaa| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
            )
            .old_layout(msaa.old_layout)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(msaa.image)
            .subresource_range(TextureState::full_range())
    }));
    if let Some((depth_image, depth_format)) = depth {
        barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(depth_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: depth_aspect_mask(depth_format),
                    ..TextureState::full_range()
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
    colors: &[ResolvedColor],
    depth: Option<(vk::ImageView, f32)>,
) {
    let color_attachments: Vec<vk::RenderingAttachmentInfo> = colors
        .iter()
        .map(|color| {
            let (load_op, clear) = load_op_to_vk(color.ops.load);
            let store_op = match color.ops.store {
                StoreOp::Store => vk::AttachmentStoreOp::STORE,
                StoreOp::Discard => vk::AttachmentStoreOp::DONT_CARE,
            };
            let attachment = color.msaa.map_or_else(
                || vk::RenderingAttachmentInfo::default().image_view(color.view),
                |msaa| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(msaa.view)
                        .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                        .resolve_image_view(color.view)
                        .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                },
            );
            attachment
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(load_op)
                .store_op(store_op)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: clear },
                })
        })
        .collect();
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
        .color_attachments(&color_attachments);
    if let Some(ref depth_att) = depth_attachment {
        rendering_info = rendering_info.depth_attachment(depth_att);
    }
    unsafe { ld.device.cmd_begin_rendering(cmd, &rendering_info) };
}

/// Y 反転ビューポートと全域シザーを設定する。
fn set_full_viewport_and_scissor(
    ld: &LogicalDevice,
    cmd: vk::CommandBuffer,
    width: u32,
    height: u32,
) {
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
        ld.device
            .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
        ld.device
            .cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
    }
}

/// 描画後に各カラー画像をサンプル可能レイアウトへ遷移させる。
fn record_colors_to_sampled(
    ld: &LogicalDevice,
    cmd: vk::CommandBuffer,
    colors: &[ResolvedColor],
    layout: vk::ImageLayout,
) {
    let barriers: Vec<vk::ImageMemoryBarrier2> = colors
        .iter()
        .map(|color| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::VERTEX_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(layout)
                .image(color.image)
                .subresource_range(TextureState::full_range())
        })
        .collect();
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { ld.device.cmd_pipeline_barrier2(cmd, &dep_info) };
}

/// dynamic rendering, draw commands, and the post-render barrier
/// (`COLOR_ATTACHMENT_OPTIMAL` -> sampled layout) into `cmd`.
/// Does NOT begin/end the command buffer and does NOT submit.
///
/// The recorded final layout is stored in each color texture so later passes, dispatches and
/// copies start from the layout the image rests in.
#[expect(clippy::too_many_arguments)]
pub(super) fn record_render_pass_to_buffer<F>(
    devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    render_targets: &SharedRenderTargetTable,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
    cmd: vk::CommandBuffer,
    record_commands_fn: F,
) -> Result<()>
where
    F: FnOnce(
        vk::CommandBuffer,
        &[RenderCommand],
        &LogicalDevice,
        &mut Option<PipelineHandle>,
    ) -> Result<()>,
{
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let (owner, width, height, color_textures, msaa, depth_image, depth_view, depth_format) = {
        let table = render_targets.read_unpoisoned();
        let rt = table
            .entries
            .get(&target)
            .context("Invalid render target handle")?;
        let snapshot = (
            rt.device_handle,
            rt.width,
            rt.height,
            rt.colors.clone(),
            color_ops_msaa(&rt.msaa, color_ops),
            rt.depth_image,
            rt.depth_view,
            rt.depth_format,
        );
        drop(table);
        snapshot
    };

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
    let colors = resolve_colors(textures, &color_textures, &msaa, color_ops)?;

    record_pre_pass_barriers(logical_device, cmd, &colors, depth_image.zip(depth_format));
    begin_rendering(
        logical_device,
        cmd,
        (width, height),
        &colors,
        depth_view.map(|dv| (dv, clear_depth)),
    );
    set_full_viewport_and_scissor(logical_device, cmd, width, height);

    let mut current_pipeline: Option<PipelineHandle> = None;
    record_commands_fn(cmd, commands, logical_device, &mut current_pipeline)?;

    unsafe { logical_device.device.cmd_end_rendering(cmd) };

    record_colors_to_sampled(
        logical_device,
        cmd,
        &colors,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let textures = textures.read_unpoisoned();
    for ops in color_ops {
        let texture = usize::try_from(ops.index)
            .ok()
            .and_then(|index| color_textures.get(index))
            .and_then(|handle| textures.entries.get(handle))
            .context("Render target color texture missing")?;
        texture.set_image_layout(texture.settled_shader_read_layout());
    }

    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct RenderToResources<'a> {
    pub(super) devices: &'a HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    pub(super) textures: &'a SharedTextureTable,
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
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
    record_commands_fn: F,
) -> Result<()>
where
    F: FnOnce(
        vk::CommandBuffer,
        &[RenderCommand],
        &LogicalDevice,
        &mut Option<PipelineHandle>,
    ) -> Result<()>,
{
    let logical_device = resources
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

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

    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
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
        resources.textures,
        device_handle,
        target,
        color_ops,
        &lowered,
        cmd,
        record_commands_fn,
    )?;

    let logical_device = resources
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    unsafe { logical_device.device.end_command_buffer(cmd) }
        .context("Failed to end command buffer")?;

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

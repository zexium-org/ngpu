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
use crate::backend::vulkan::sys;
use crate::checked::f32_from_u32;
use crate::sync::RwLockExt;
use crate::types::{ColorPassOps, LoadOp, RenderTargetSpec, StoreOp, TextureFlags, TextureKind};
use anyhow::{Context, Result};

use std::collections::HashMap;

/// 画像生成パラメータ（`label` はエラー文言用）。
struct AttachmentSpec {
    label: &'static str,
    format: sys::VkFormat,
    usage: sys::ImageUsage,
    aspect: sys::ImageAspect,
    samples: sys::SampleCount,
}

/// `DEVICE_LOCAL` メモリへ束縛した 2D アタッチメント画像とそのビューを生成する。
fn create_attachment(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    (width, height): (u32, u32),
    spec: &AttachmentSpec,
) -> Result<(sys::Image, sys::DeviceMemory, sys::ImageView)> {
    let label = spec.label;
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        sys::vk_struct!(sys::VkImageCreateInfo {
            imageType: sys::VkImageType::IMAGE_TYPE_2D,
            format: spec.format,
            extent: sys::vk_plain!(sys::VkExtent3D {
                width: width,
                height: height,
                depth: 1
            }),
            mipLevels: 1,
            arrayLayers: 1,
            samples: spec.samples.bits(),
            tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
            usage: spec.usage.bits(),
            initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        }),
        qf.as_ref(),
    );
    let image = unsafe { ld.device.create_image(&image_info) }
        .with_context(|| format!("Failed to create {label} image"))?;
    let reqs = unsafe { ld.device.get_image_memory_requirements(image) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        reqs.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .with_context(|| format!("Failed to find memory type for {label}"))?;
    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: reqs.size,
        memoryTypeIndex: memory_type
    });
    let memory = unsafe { ld.device.allocate_memory(&alloc_info) }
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
            &state.devices.logical,
            &state.resources.textures,
            device_handle,
            crate::backend::TextureExtent::single_level(spec.width, spec.height),
            format,
            TextureKind::Interpolated,
            (
                TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
                super::texture::Placement::Dedicated,
            ),
        );
        match created {
            Ok(handle) => colors.push(handle),
            Err(error) => {
                for handle in colors {
                    super::texture::destroy(
                        state,
                        &state.devices.logical,
                        &state.resources.textures,
                        handle,
                    );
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
    instance: &sys::Instance,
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
            usage: sys::ImageUsage::COLOR_ATTACHMENT,
            aspect: sys::ImageAspect::COLOR,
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
    let (instance, devices, render_targets) = (
        &state.instance,
        &state.devices.logical,
        &state.resources.render_targets,
    );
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
                    usage: sys::ImageUsage::DEPTH_STENCIL_ATTACHMENT,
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
                super::texture::destroy(state, devices, &state.resources.textures, handle);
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
                super::texture::destroy(state, devices, &state.resources.textures, handle);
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
            depth_initialized: std::sync::atomic::AtomicBool::new(false),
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
        .resources
        .render_targets
        .write_unpoisoned()
        .entries
        .remove(&target)
    else {
        return;
    };
    for color in rt.colors {
        super::texture::destroy(
            state,
            &state.devices.logical,
            &state.resources.textures,
            color,
        );
    }
    let Some(logical_device) = state.devices.logical.get(&rt.device_handle) else {
        return;
    };
    destroy_msaa(logical_device, &rt.msaa);
    unsafe {
        if let Some(depth_view) = rt.depth_view {
            logical_device.device.destroy_image_view(depth_view);
        }
        if let Some(depth_image) = rt.depth_image {
            logical_device.device.destroy_image(depth_image);
        }
        if let Some(depth_memory) = rt.depth_memory {
            logical_device.device.free_memory(depth_memory);
        }
    }
}

/// Destroy an image created by [`create_attachment`]. No pending GPU work may reference it.
fn destroy_image(
    ld: &LogicalDevice,
    image: sys::Image,
    memory: sys::DeviceMemory,
    view: sys::ImageView,
) {
    unsafe {
        ld.device.destroy_image_view(view);
        ld.device.destroy_image(image);
        ld.device.free_memory(memory);
    }
}

fn destroy_msaa(ld: &LogicalDevice, attachments: &[MsaaAttachment]) {
    for attachment in attachments {
        destroy_image(ld, attachment.image, attachment.memory, attachment.view);
    }
}

/// One color attachment resolved to Vulkan objects.
struct ResolvedColor {
    image: sys::Image,
    view: sys::ImageView,
    old_layout: sys::VkImageLayout,
    ops: ColorPassOps,
    msaa: Option<ResolvedMsaa>,
}

#[derive(Clone, Copy)]
struct ResolvedMsaa {
    image: sys::Image,
    view: sys::ImageView,
    old_layout: sys::VkImageLayout,
}

const fn load_op_to_vk(load: LoadOp<crate::types::Color>) -> (sys::VkAttachmentLoadOp, [f32; 4]) {
    match load {
        LoadOp::Load => (sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_LOAD, [0.0; 4]),
        LoadOp::Clear(c) => (
            sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_CLEAR,
            [c.r, c.g, c.b, c.a],
        ),
        LoadOp::Discard => (
            sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_DONT_CARE,
            [0.0; 4],
        ),
    }
}

/// Depth attachment load op for a pass: clear only when the pass recorded a
/// clear value; `None` (`depth_clear: None`) loads the previous depth.
const fn depth_load_op(clear_depth: Option<f32>) -> sys::VkAttachmentLoadOp {
    match clear_depth {
        Some(_) => sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_CLEAR,
        None => sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_LOAD,
    }
}

/// Layout the depth image transitions from at pass start.
///
/// Contents are discarded (`UNDEFINED`) when the pass clears, or when no
/// earlier pass has written the image yet. A load-style pass over an
/// initialized image starts from the layout the previous pass left it in,
/// `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, so its contents survive.
const fn depth_old_layout(clear_depth: Option<f32>, initialized: bool) -> sys::VkImageLayout {
    if clear_depth.is_none() && initialized {
        sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else {
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
    }
}

/// Snapshot the multisampled images, marking those used by `ops` as initialized.
fn color_ops_msaa(
    msaa: &[MsaaAttachment],
    ops: &[ColorPassOps],
) -> Vec<(sys::Image, sys::ImageView, bool)> {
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
    msaa: &[(sys::Image, sys::ImageView, bool)],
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
                        sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                    } else {
                        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
                    },
                });
            let old_layout = if msaa.is_none() && ops.load.overwrites() {
                sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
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
/// `depth` carries the layout the depth image currently rests in (see
/// [`depth_old_layout`]).
fn record_pre_pass_barriers(
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    colors: &[ResolvedColor],
    depth: Option<(sys::Image, crate::types::DepthFormat, sys::VkImageLayout)>,
) {
    let mut barriers: Vec<sys::VkImageMemoryBarrier2> = colors
        .iter()
        .map(|color| {
            let (src_stage, src_access) =
                if color.old_layout == sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED {
                    (
                        sys::PipelineStageFlags2::TOP_OF_PIPE,
                        sys::AccessFlags2::NONE,
                    )
                } else {
                    (
                        sys::PipelineStageFlags2::ALL_COMMANDS,
                        sys::AccessFlags2::MEMORY_READ | sys::AccessFlags2::MEMORY_WRITE,
                    )
                };
            sys::vk_struct!(sys::VkImageMemoryBarrier2 {
                srcStageMask: src_stage.bits(),
                srcAccessMask: src_access.bits(),
                dstStageMask: sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.bits(),
                dstAccessMask: (sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
                    | sys::AccessFlags2::COLOR_ATTACHMENT_READ)
                    .bits(),
                oldLayout: color.old_layout,
                newLayout: sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                image: color.image.raw(),
                subresourceRange: TextureState::full_range()
            })
        })
        .collect();
    barriers.extend(colors.iter().filter_map(|color| color.msaa).map(|msaa| {
        sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
            srcAccessMask: sys::AccessFlags2::MEMORY_WRITE.bits(),
            dstStageMask: sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.bits(),
            dstAccessMask: (sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | sys::AccessFlags2::COLOR_ATTACHMENT_READ)
                .bits(),
            oldLayout: msaa.old_layout,
            newLayout: sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            image: msaa.image.raw(),
            subresourceRange: TextureState::full_range()
        })
    }));
    if let Some((depth_image, depth_format, old_layout)) = depth {
        // Discarding contents needs no synchronization with earlier work;
        // preserving them must wait for the previous pass's depth accesses.
        let (src_stage, src_access) = if old_layout == sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED {
            (
                sys::PipelineStageFlags2::TOP_OF_PIPE,
                sys::AccessFlags2::NONE,
            )
        } else {
            (
                sys::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | sys::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )
        };
        barriers.push(sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: src_stage.bits(),
            srcAccessMask: src_access.bits(),
            dstStageMask: (sys::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | sys::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                .bits(),
            dstAccessMask: (sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .bits(),
            oldLayout: old_layout,
            newLayout: sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            image: depth_image.raw(),
            subresourceRange: sys::VkImageSubresourceRange {
                aspectMask: (depth_aspect_mask(depth_format)).bits(),
                ..TextureState::full_range()
            }
        }));
    }
    let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
        imageMemoryBarrierCount: sys::slice_len(&barriers),
        pImageMemoryBarriers: sys::slice_ptr(&barriers)
    });
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            ld.device.cmd_pipeline_barrier2(cmd, &dep_info),
            "cmd_pipeline_barrier2",
        );
    };
}

/// 動的レンダリングを開始する。深度は `(view, clear_depth)` 指定時のみ有効で、
/// `clear_depth` が `None` なら前回の深度をロードする。
fn begin_rendering(
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    (width, height): (u32, u32),
    colors: &[ResolvedColor],
    depth: Option<(sys::ImageView, Option<f32>)>,
) {
    let color_attachments: Vec<sys::VkRenderingAttachmentInfo> = colors
        .iter()
        .map(|color| {
            let (load_op, clear) = load_op_to_vk(color.ops.load);
            let store_op = match color.ops.store {
                StoreOp::Store => sys::VkAttachmentStoreOp::ATTACHMENT_STORE_OP_STORE,
                StoreOp::Discard => sys::VkAttachmentStoreOp::ATTACHMENT_STORE_OP_DONT_CARE,
            };
            let attachment = color.msaa.map_or_else(
                || {
                    sys::vk_struct!(sys::VkRenderingAttachmentInfo {
                        imageView: color.view.raw()
                    })
                },
                |msaa| {
                    sys::vk_struct!(sys::VkRenderingAttachmentInfo {
                        imageView: msaa.view.raw(),
                        resolveMode: sys::ResolveMode::AVERAGE.bits(),
                        resolveImageView: color.view.raw(),
                        resolveImageLayout:
                            sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                    })
                },
            );
            let mut attachment = attachment;
            attachment.imageLayout = sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachment.loadOp = load_op;
            attachment.storeOp = store_op;
            attachment.clearValue = sys::VkClearValue {
                color: sys::VkClearColorValue { float32: clear },
            };
            attachment
        })
        .collect();
    let depth_attachment = depth.map(|(view, clear_depth)| {
        sys::vk_struct!(sys::VkRenderingAttachmentInfo {
            imageView: view.raw(),
            imageLayout: sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            loadOp: depth_load_op(clear_depth),
            storeOp: sys::VkAttachmentStoreOp::ATTACHMENT_STORE_OP_STORE,
            clearValue: sys::VkClearValue {
                depthStencil: sys::vk_plain!(sys::VkClearDepthStencilValue {
                    // Ignored unless `loadOp` is `CLEAR`.
                    depth: clear_depth.unwrap_or(1.0),
                    stencil: 0
                })
            }
        })
    });
    let mut rendering_info = sys::vk_struct!(sys::VkRenderingInfo {
        renderArea: sys::vk_plain!(sys::VkRect2D {
            offset: sys::vk_plain!(sys::VkOffset2D { x: 0, y: 0 }),
            extent: sys::vk_plain!(sys::VkExtent2D {
                width: width,
                height: height
            })
        }),
        layerCount: 1,
        colorAttachmentCount: sys::slice_len(&color_attachments),
        pColorAttachments: sys::slice_ptr(&color_attachments)
    });
    if let Some(ref depth_att) = depth_attachment {
        rendering_info.pDepthAttachment = depth_att;
    }
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            ld.device.cmd_begin_rendering(cmd, &rendering_info),
            "cmd_begin_rendering",
        );
    };
}

/// Y 反転ビューポートと全域シザーを設定する。
fn set_full_viewport_and_scissor(
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    width: u32,
    height: u32,
) {
    let viewport = sys::vk_plain!(sys::VkViewport {
        x: 0.0,
        y: f32_from_u32(height),
        width: f32_from_u32(width),
        height: -f32_from_u32(height),
        minDepth: 0.0,
        maxDepth: 1.0
    });
    let scissor = sys::vk_plain!(sys::VkRect2D {
        offset: sys::vk_plain!(sys::VkOffset2D { x: 0, y: 0 }),
        extent: sys::vk_plain!(sys::VkExtent2D {
            width: width,
            height: height
        })
    });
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
    cmd: sys::CommandBuffer,
    colors: &[ResolvedColor],
    layout: sys::VkImageLayout,
) {
    let barriers: Vec<sys::VkImageMemoryBarrier2> = colors
        .iter()
        .map(|color| {
            sys::vk_struct!(sys::VkImageMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.bits(),
                srcAccessMask: sys::AccessFlags2::COLOR_ATTACHMENT_WRITE.bits(),
                dstStageMask: (sys::PipelineStageFlags2::VERTEX_SHADER
                    | sys::PipelineStageFlags2::FRAGMENT_SHADER
                    | sys::PipelineStageFlags2::COMPUTE_SHADER
                    | sys::PipelineStageFlags2::TRANSFER)
                    .bits(),
                dstAccessMask: (sys::AccessFlags2::SHADER_READ | sys::AccessFlags2::TRANSFER_READ)
                    .bits(),
                oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                newLayout: layout,
                image: color.image.raw(),
                subresourceRange: TextureState::full_range()
            })
        })
        .collect();
    let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
        imageMemoryBarrierCount: sys::slice_len(&barriers),
        pImageMemoryBarriers: sys::slice_ptr(&barriers)
    });
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            ld.device.cmd_pipeline_barrier2(cmd, &dep_info),
            "cmd_pipeline_barrier2",
        );
    };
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
    cmd: sys::CommandBuffer,
    record_commands_fn: F,
) -> Result<()>
where
    F: FnOnce(
        sys::CommandBuffer,
        &[RenderCommand],
        &LogicalDevice,
        &mut Option<PipelineHandle>,
    ) -> Result<()>,
{
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let (
        owner,
        width,
        height,
        color_textures,
        msaa,
        depth_image,
        depth_view,
        depth_format,
        depth_initialized,
    ) = {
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
            rt.depth_initialized
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        drop(table);
        snapshot
    };

    if owner != device_handle {
        anyhow::bail!("Render target belongs to a different device");
    }

    let clear_depth = crate::backend::clear_depth(commands);
    let colors = resolve_colors(textures, &color_textures, &msaa, color_ops)?;

    record_pre_pass_barriers(
        logical_device,
        cmd,
        &colors,
        depth_image.zip(depth_format).map(|(image, format)| {
            (
                image,
                format,
                depth_old_layout(clear_depth, depth_initialized),
            )
        }),
    );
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

    unsafe { logical_device.device.cmd_end_rendering(cmd)? };

    record_colors_to_sampled(
        logical_device,
        cmd,
        &colors,
        sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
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
    drop(textures);

    // The recorded pass leaves the depth image in
    // `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` with defined contents, so a later
    // load-style pass can preserve them. Only mark it once recording has
    // succeeded; a discarded command buffer must not claim the transition.
    if depth_view.is_some()
        && let Some(rt) = render_targets.read_unpoisoned().entries.get(&target)
    {
        rt.depth_initialized
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    Ok(())
}

#[derive(Clone, Copy)]
#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
    expect(
        dead_code,
        reason = "legacy render_to_target path retained for backend parity"
    )
)]
pub(super) struct RenderToResources<'a> {
    pub(super) devices: &'a HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    pub(super) textures: &'a SharedTextureTable,
    pub(super) frame_table: &'a super::types::SharedContextFrameTable,
    pub(super) buffers: &'a super::types::SharedBufferTable,
    pub(super) pipelines: &'a super::types::SharedPipelineTable,
    pub(super) validation: crate::validation_env::Validation,
}

#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
    expect(
        dead_code,
        reason = "legacy render_to_target path retained for backend parity"
    )
)]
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
        sys::CommandBuffer,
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

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });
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

    let submit_info = sys::vk_struct!(sys::VkSubmitInfo {
        commandBufferCount: sys::slice_len(std::slice::from_ref(&cmd)),
        pCommandBuffers: sys::slice_ptr(std::slice::from_ref(&cmd)).cast()
    });
    logical_device
        .synchronized_queue_submit(std::slice::from_ref(&submit_info), sys::Fence::NULL)
        .context("Failed to submit command buffer")?;

    logical_device
        .synchronized_queue_wait_idle()
        .context("Failed to wait for queue")?;
    row_guard.commit(0);

    Ok(())
}

#[cfg(test)]
mod depth_pass_tests {
    use super::{depth_load_op, depth_old_layout};
    use crate::backend::vulkan::sys;

    #[test]
    fn clear_value_clears_and_discards_previous_layout() {
        assert_eq!(
            depth_load_op(Some(0.5)),
            sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_CLEAR
        );
        for initialized in [false, true] {
            assert_eq!(
                depth_old_layout(Some(0.5), initialized),
                sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
            );
        }
    }

    #[test]
    fn no_clear_value_loads_previous_depth() {
        assert_eq!(
            depth_load_op(None),
            sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_LOAD
        );
        // Written by an earlier pass: transition from the resting layout so
        // the contents survive.
        assert_eq!(
            depth_old_layout(None, true),
            sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        // Never written: contents are undefined and the image still rests in
        // its creation layout.
        assert_eq!(
            depth_old_layout(None, false),
            sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        );
    }
}

use super::super::types::{
    LayoutJournal, LogicalDevice, SharedRenderTargetTable, SharedTextureTable, TextureState,
};
use super::super::utils::depth_aspect_mask;
use super::super::{DeviceHandle, PipelineHandle, RenderTargetHandle};
use super::ops::{
    ResolvedColor, color_ops_msaa, depth_load_op, depth_old_layout, load_op_to_vk, resolve_colors,
};
use crate::backend::RenderCommand;
use crate::backend::vulkan::sys;
use crate::checked::f32_from_u32;
use crate::sync::RwLockExt;
use crate::types::{ColorPassOps, StoreOp};
use anyhow::{Context, Result};
use std::collections::HashMap;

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
        // Discarding needs no synchronization; preserving must wait for prior depth accesses.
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
        ld.device.cmd_pipeline_barrier2(cmd, &dep_info);
    };
}

/// Depth is active only with `(view, clear_depth)`; `None` loads previous depth.
fn begin_rendering(
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    (width, height): (u32, u32),
    colors: &[ResolvedColor],
    depth: Option<(sys::ImageView, Option<f32>, bool)>,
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
    let has_stencil = depth.is_some_and(|(_, _, stencil)| stencil);
    let depth_attachment = depth.map(|(view, clear_depth, _)| {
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
        // Same view serves as the stencil attachment; without it a
        // stencil-bearing pipeline format is incompatible.
        if has_stencil {
            rendering_info.pStencilAttachment = depth_att;
        }
    }
    unsafe {
        ld.device.cmd_begin_rendering(cmd, &rendering_info);
    };
}

/// Y-flipped viewport, full scissor.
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

fn record_colors_to_sampled(ld: &LogicalDevice, cmd: sys::CommandBuffer, colors: &[ResolvedColor]) {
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
                newLayout: color.settled_layout,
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
        ld.device.cmd_pipeline_barrier2(cmd, &dep_info);
    };
}

/// Does not begin/end or submit the command buffer. The final layout is stored
/// per color texture for later passes, dispatches, and copies.
#[expect(clippy::too_many_arguments)]
pub(in crate::backend::vulkan) fn record_render_pass_to_buffer<F>(
    devices: &HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    render_targets: &SharedRenderTargetTable,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
    cmd: sys::CommandBuffer,
    journal: &mut LayoutJournal,
    record_commands_fn: F,
) -> Result<()>
where
    F: FnOnce(
        sys::CommandBuffer,
        &[RenderCommand],
        &LogicalDevice,
        &mut Option<PipelineHandle>,
        Option<crate::types::DepthFormat>,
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
        depth_view.map(|dv| {
            (
                dv,
                clear_depth,
                depth_format.is_some_and(|format| format.has_stencil()),
            )
        }),
    );
    set_full_viewport_and_scissor(logical_device, cmd, width, height);

    let mut current_pipeline: Option<PipelineHandle> = None;
    record_commands_fn(
        cmd,
        commands,
        logical_device,
        &mut current_pipeline,
        depth_format,
    )?;

    unsafe { logical_device.device.cmd_end_rendering(cmd) };

    record_colors_to_sampled(logical_device, cmd, &colors);
    let textures = textures.read_unpoisoned();
    for ops in color_ops {
        let texture = usize::try_from(ops.index)
            .ok()
            .and_then(|index| color_textures.get(index))
            .and_then(|handle| textures.entries.get(handle))
            .context("Render target color texture missing")?;
        journal.record(
            texture,
            texture.image_layout(),
            texture.settled_shader_read_layout(),
        );
        texture.set_image_layout(texture.settled_shader_read_layout());
    }
    drop(textures);

    // Mark initialized only after recording succeeds; a discarded command buffer
    // must not claim the transition.
    if depth_view.is_some()
        && let Some(rt) = render_targets.read_unpoisoned().entries.get(&target)
    {
        rt.depth_initialized
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    Ok(())
}

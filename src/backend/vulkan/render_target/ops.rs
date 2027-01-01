use super::super::TextureHandle;
use super::super::types::{MsaaAttachment, SharedTextureTable};
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;
use crate::types::{ColorPassOps, LoadOp};
use anyhow::{Context, Result};

pub(super) struct ResolvedColor {
    pub(super) image: sys::Image,
    pub(super) view: sys::ImageView,
    pub(super) old_layout: sys::VkImageLayout,
    /// Layout the pass leaves the color in (storage colors settle in
    /// `GENERAL`, sampled-only in `SHADER_READ_ONLY_OPTIMAL`).
    pub(super) settled_layout: sys::VkImageLayout,
    pub(super) ops: ColorPassOps,
    pub(super) msaa: Option<ResolvedMsaa>,
}

#[derive(Clone, Copy)]
pub(super) struct ResolvedMsaa {
    pub(super) image: sys::Image,
    pub(super) view: sys::ImageView,
    pub(super) old_layout: sys::VkImageLayout,
}

pub(super) const fn load_op_to_vk(
    load: LoadOp<crate::types::Color>,
) -> (sys::VkAttachmentLoadOp, [f32; 4]) {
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

/// Clear only when the pass recorded a clear value; `None` loads previous depth.
pub(super) const fn depth_load_op(clear_depth: Option<f32>) -> sys::VkAttachmentLoadOp {
    match clear_depth {
        Some(_) => sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_CLEAR,
        None => sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_LOAD,
    }
}

/// `UNDEFINED` when clearing or never written; otherwise the resting
/// `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, so contents survive a load pass.
pub(super) const fn depth_old_layout(
    clear_depth: Option<f32>,
    initialized: bool,
) -> sys::VkImageLayout {
    if clear_depth.is_none() && initialized {
        sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else {
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
    }
}

/// Marks images used by `ops` as initialized.
pub(super) fn color_ops_msaa(
    msaa: &[MsaaAttachment],
    ops: &[ColorPassOps],
) -> Vec<(sys::Image, sys::ImageView, bool)> {
    msaa.iter()
        .zip(0_u32..)
        .map(|(attachment, index)| {
            let used = ops.iter().any(|ops| ops.index == index);
            let initialized = used
                && attachment
                    .initialized
                    .swap(true, std::sync::atomic::Ordering::Relaxed);
            (attachment.image, attachment.view, initialized)
        })
        .collect()
}

/// Contents are `UNDEFINED` when the load overwrites them.
pub(super) fn resolve_colors(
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
                settled_layout: texture.settled_shader_read_layout(),
                ops: *ops,
                msaa,
            })
        })
        .collect()
}

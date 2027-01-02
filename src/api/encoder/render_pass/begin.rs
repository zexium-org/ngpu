use super::super::FrameCommandEncoder;
use super::super::passes::NoPipeline;
use super::{ColorAttachment, FrameRenderPass, RenderPassDesc, RenderPassInner, RenderPassState};
use crate::api::pipeline::{PassProof, RenderTargetN};
use crate::backend::RenderCommand;
use crate::handles::{RenderTargetHandle, TextureHandle};
use crate::types::{ColorPassOps, MAX_COLOR_TARGETS, SampleCount, TextureFormat};

/// Validate the descriptor; return shared target handle and slot formats.
fn validate_colors(
    colors: &[ColorAttachment<'_, '_>],
) -> Result<(RenderTargetHandle, Vec<TextureFormat>), String> {
    let first = colors
        .first()
        .ok_or("render pass requires at least one color attachment")?;
    if colors.len() > MAX_COLOR_TARGETS {
        return Err(format!(
            "render pass supports at most {MAX_COLOR_TARGETS} color attachments"
        ));
    }
    let target = first.target.raw();
    let mut used = 0_u32;
    let mut formats = Vec::with_capacity(colors.len());
    for attachment in colors {
        if attachment.target.raw() != target {
            return Err("all color attachments must belong to one render target".to_owned());
        }
        let format = usize::try_from(attachment.index)
            .ok()
            .and_then(|index| attachment.target.formats().get(index).copied())
            .ok_or_else(|| format!("color attachment index {} out of range", attachment.index))?;
        let bit = 1_u32 << attachment.index;
        if used & bit != 0 {
            return Err(format!(
                "color attachment index {} used twice",
                attachment.index
            ));
        }
        used |= bit;
        formats.push(format);
    }
    Ok((target, formats))
}

impl<'d, 'f> FrameCommandEncoder<'d, 'f> {
    /// Begin a render pass; dropping it finalizes the pass.
    pub fn begin_render_pass(
        &mut self,
        desc: &RenderPassDesc<'_, 'd>,
    ) -> FrameRenderPass<'_, 'd, 'f, super::super::passes::NoPipeline, 0> {
        tracing::trace!(label = ?desc.label, "begin render pass");
        let validated = validate_colors(desc.colors);
        let (target, slot_formats, attachments, valid) = match validated {
            Ok((target, formats)) => {
                if let Some(first) = desc.colors.first() {
                    self.hold(first.target.keepalive());
                }
                // Resolve attachment handles for barrier derivation; an unresolvable
                // attachment would leave later declared reads without barriers, so it
                // is a validation error.
                let attachments: Option<Vec<TextureHandle>> = desc
                    .colors
                    .iter()
                    .map(|attachment| attachment.target.color_texture_raw(attachment.index))
                    .collect();
                if let Some(attachments) = attachments {
                    (Some(target), formats, attachments, true)
                } else {
                    self.fail_validation(
                        "render target color attachment has no texture for barrier tracking",
                    );
                    (Some(target), formats, Vec::new(), false)
                }
            }
            Err(message) => {
                self.fail_validation(&message);
                (None, Vec::new(), Vec::new(), false)
            }
        };
        let commands = desc
            .depth_clear
            .map(RenderCommand::ClearDepth)
            .into_iter()
            .collect();
        let colors = desc
            .colors
            .iter()
            .map(|attachment| ColorPassOps {
                index: attachment.index,
                load: attachment.load,
                store: attachment.store,
            })
            .collect();
        let sample_count = desc
            .colors
            .first()
            .map_or(SampleCount::X1, |first| first.target.sample_count());
        // Depth belongs to the target and is always attached (load clear or
        // existing contents, store always Store).
        let mut state = RenderPassState::empty();
        state.set(
            RenderPassState::HAS_DEPTH,
            desc.colors
                .first()
                .is_some_and(|first| first.target.depth_format().is_some()),
        );
        state.set(RenderPassState::DEPTH_CLEAR, desc.depth_clear.is_some());
        state.set(RenderPassState::VALID, valid);
        FrameRenderPass {
            marker: std::marker::PhantomData,
            inner: RenderPassInner {
                depth_format: desc
                    .colors
                    .first()
                    .and_then(|first| first.target.depth_format()),
                sample_count,
                encoder: self,
                target,
                colors,
                attachments,
                state,
                slot_formats,
                commands,
                staged_uses: Vec::new(),
                declared_uses: Vec::new(),
                expected: Vec::new(),
                bound_resources: Vec::new(),
                vertex_buffer: None,
                index_buffer: None,
                bound_union: Vec::new(),
            },
        }
    }

    /// Begin a pass over a proven target with exactly `N` color
    /// attachments. Attachment count is compile-time; attachment
    /// indices and the proof's target identity still validate.
    /// Pair with `set_pipeline_proven` to skip the format, sample,
    /// and depth scan (checked once when the proof was minted).
    pub fn begin_render_pass_proven<const N: usize>(
        &mut self,
        target: &RenderTargetN<'d, N>,
        colors: &[ColorAttachment<'_, 'd>; N],
        depth_clear: Option<f32>,
        proof: &PassProof<'d, N>,
    ) -> FrameRenderPass<'_, 'd, 'f, NoPipeline, N> {
        if proof.target_raw != target.as_erased().raw() {
            self.fail_validation("pass proof was minted for a different render target");
        }
        // The proof binds target+pipeline specs in attachment order;
        // the pass must present the same attachments in the same
        // order, or pipeline target i would draw into attachment j.
        let ordered = colors.iter().enumerate().all(|(slot, color)| {
            color.index == u32::try_from(slot).unwrap_or(u32::MAX)
                && color.target.raw() == proof.target_raw
        });
        if !ordered {
            self.fail_validation("proven pass attachments must be the proof target in index order");
        }
        let pass = self.begin_render_pass(&RenderPassDesc {
            label: None,
            colors,
            depth_clear,
        });
        pass.transition()
    }
}

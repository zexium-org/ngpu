use super::super::super::encoder::FrameCommandEncoder;
use super::super::super::encoder::{ColorAttachment, FrameRenderPass, RenderPassDesc};
use super::super::passes::NoPipeline;
use super::{RenderPassInner, RenderPassState};
use crate::backend::RenderCommand;
use crate::handles::{RenderTargetHandle, TextureHandle};
use crate::types::{ColorPassOps, MAX_COLOR_TARGETS, SampleCount, TextureFormat};

/// Validate the descriptor; return shared target handle and slot formats.
fn validate_colors<const N: usize>(
    colors: &[ColorAttachment<'_, '_, N>; N],
) -> Result<(RenderTargetHandle, Vec<TextureFormat>), String> {
    if N == 0 {
        return Err("render pass requires at least one color attachment".to_owned());
    }
    if N > MAX_COLOR_TARGETS {
        return Err(format!(
            "render pass supports at most {MAX_COLOR_TARGETS} color attachments"
        ));
    }
    let first = &colors[0];
    let target = first.target.raw();
    let mut used = 0_u32;
    let mut formats = Vec::with_capacity(N);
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
    /// Begin a render pass over a target with exactly `N` color
    /// attachments; dropping it finalizes the pass. When
    /// `desc.proof` is present it must have been minted for this
    /// target with the attachments in index order, and
    /// `set_pipeline` then skips the compatibility scan.
    pub fn begin_render_pass<const N: usize>(
        &mut self,
        desc: &RenderPassDesc<'d, '_, N>,
    ) -> FrameRenderPass<'d, 'f, '_, NoPipeline, N> {
        tracing::trace!(label = ?desc.label, "begin render pass");
        if let Some(proof) = &desc.proof {
            // The proof binds target+pipeline specs in attachment
            // order; the pass must present the same attachments in
            // the same order, or pipeline target i would draw into
            // attachment j.
            let ordered = desc.colors.iter().enumerate().all(|(slot, color)| {
                color.index == u32::try_from(slot).unwrap_or(u32::MAX)
                    && color.target.raw() == proof.target_raw
            });
            if !ordered {
                self.fail_validation(
                    "proven pass attachments must be the proof target in index order",
                );
            }
        }
        let validated = validate_colors(desc.colors);
        let (target, slot_formats, attachments, valid) = match validated {
            Ok((target, formats)) => {
                self.hold(desc.colors[0].target.keepalive());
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
        let first = desc.colors.first();
        let sample_count = first.map_or(SampleCount::X1, |first| first.target.sample_count());
        // Depth belongs to the target and is always attached (load clear or
        // existing contents, store always Store).
        let mut state = RenderPassState::empty();
        state.set(
            RenderPassState::HAS_DEPTH,
            first.is_some_and(|first| first.target.depth_format().is_some()),
        );
        state.set(RenderPassState::DEPTH_CLEAR, desc.depth_clear.is_some());
        state.set(RenderPassState::VALID, valid);
        FrameRenderPass {
            marker: std::marker::PhantomData,
            inner: RenderPassInner {
                depth_format: first.and_then(|first| first.target.depth_format()),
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
                proof_pipeline: desc.proof.map(|proof| proof.pipeline_raw),
                bound_resources: Vec::new(),
                vertex_buffer: None,
                index_buffer: None,
                bound_union: Vec::new(),
            },
        }
    }
}

use super::super::Usage;
use super::{RenderPassInner, RenderPassState};
use crate::backend::{GpuCommand, GraphCommand};

impl Drop for RenderPassInner<'_, '_, '_> {
    fn drop(&mut self) {
        // Recorded bindings do not carry out of a render segment.
        self.encoder.bound_resources.clear();
        if !self.staged_uses.is_empty() {
            self.encoder
                .fail_validation("declared uses were not consumed by a draw");
        }
        // Declarations hoist and union over the pass, so a bound resource
        // declared for any draw is covered; one declared for none is a miss
        // (unless nothing was declared at all: explicit-barrier style).
        let bound_union = std::mem::take(&mut self.bound_union);
        self.encoder
            .check_declared_covers(&bound_union, &self.declared_uses, "draw");
        let Some(target) = self
            .target
            .filter(|_| self.state.contains(RenderPassState::VALID))
        else {
            return;
        };
        // Emit declared uses as a pre-pass marker so derived barriers land
        // before pass begin.
        if !self.declared_uses.is_empty() {
            let uses = std::mem::take(&mut self.declared_uses);
            self.encoder
                .commands
                .push(GraphCommand::Compute(GpuCommand::DeclaredUses(uses)));
        }
        let commands = std::mem::take(&mut self.commands);
        // Depth store is always Store; write if cleared or depth-written,
        // read if load plus depth test only.
        let depth_attachment = self.state.contains(RenderPassState::HAS_DEPTH).then_some(
            if self
                .state
                .intersects(RenderPassState::DEPTH_CLEAR | RenderPassState::DEPTH_WRITE)
            {
                Usage::DEPTH_ATTACHMENT_WRITE
            } else {
                Usage::DEPTH_ATTACHMENT_READ
            },
        );
        self.encoder.commands.push(GraphCommand::Render {
            target,
            colors: std::mem::take(&mut self.colors),
            attachments: std::mem::take(&mut self.attachments),
            depth_attachment,
            commands,
        });
    }
}

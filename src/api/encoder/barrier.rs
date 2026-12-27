use super::{CommandEncoder, ResourceBarrier, ResourceUse, Stage, Usage};
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand, coalesce_barriers};

impl CommandEncoder {
    /// Insert explicit barriers.
    ///
    /// Uses are validated; unspecified kinds are inferred from the resource. Adjacent
    /// barriers merge (same resource: oldest `before`, union `after`); read->read with
    /// unchanged kind drops.
    pub fn barrier(&mut self, barriers: &[ResourceBarrier<'_>]) {
        if barriers.is_empty() {
            return;
        }
        for barrier in barriers {
            let (valid, before, after) = match barrier {
                ResourceBarrier::Buffer {
                    buffer,
                    before,
                    after,
                } => (self.check_buffer(buffer), *before, *after),
                ResourceBarrier::Texture {
                    texture,
                    before,
                    after,
                } => (self.check_texture(texture), *before, *after),
            };
            if !valid {
                return;
            }
            for usage in [before, after] {
                if let Err(reason) = usage.validate() {
                    self.fail_validation(reason);
                    return;
                }
            }
        }
        let lowered: Vec<_> = barriers
            .iter()
            .map(|barrier| self.lower_barrier(barrier))
            .collect();
        if let Some(GraphCommand::Compute(GpuCommand::ResourceBarrier(existing))) =
            self.commands.last_mut()
        {
            coalesce_barriers(existing, lowered);
            return;
        }
        let mut batched = Vec::new();
        coalesce_barriers(&mut batched, lowered);
        if !batched.is_empty() {
            self.push(GpuCommand::ResourceBarrier(batched));
        }
    }

    fn lower_barrier(&mut self, barrier: &ResourceBarrier<'_>) -> crate::backend::ResourceBarrier {
        let (resource, keepalive, before, after) = match *barrier {
            ResourceBarrier::Buffer {
                buffer,
                before,
                after,
            } => (
                BarrierResource::Buffer(buffer.raw()),
                buffer.keepalive(),
                before,
                after,
            ),
            ResourceBarrier::Texture {
                texture,
                before,
                after,
            } => (
                BarrierResource::Texture(texture.raw()),
                texture.keepalive(),
                before,
                after,
            ),
        };
        self.hold(keepalive);
        let is_texture = resource.is_texture();
        crate::backend::ResourceBarrier {
            resource,
            before: before.resolved(is_texture),
            after: after.resolved(is_texture),
        }
    }

    /// Stage declared uses for the next dispatch/trace.
    pub(super) fn stage_declared_uses(&mut self, uses: &[ResourceUse<'_>], stage: Stage) {
        let mut staged = std::mem::take(&mut self.declared_uses);
        self.stage_declared_uses_into(&mut staged, uses, stage);
        self.declared_uses = staged;
    }

    /// Validate/resolve declared uses into `out`; render passes emit them
    /// as a pre-pass marker at finalization.
    pub(in super::super) fn stage_declared_uses_into(
        &mut self,
        out: &mut Vec<DeclaredUse>,
        uses: &[ResourceUse<'_>],
        stage: Stage,
    ) {
        for declared in uses {
            let (resource, keepalive, access) = match *declared {
                ResourceUse::Buffer { buffer, access } => {
                    if !self.check_buffer(buffer) {
                        return;
                    }
                    (
                        BarrierResource::Buffer(buffer.raw()),
                        buffer.keepalive(),
                        access,
                    )
                }
                ResourceUse::Texture { texture, access } => {
                    if !self.check_texture(texture) {
                        return;
                    }
                    (
                        BarrierResource::Texture(texture.raw()),
                        texture.keepalive(),
                        access,
                    )
                }
            };
            let usage = Usage { access, stage };
            if let Err(reason) = usage.validate() {
                self.fail_validation(reason);
                return;
            }
            self.hold(keepalive);
            out.push(DeclaredUse {
                resource,
                usage: usage.resolved(resource.is_texture()),
            });
        }
    }

    /// Record staged declared uses as a marker, just before dispatch/trace.
    pub(super) fn flush_declared_uses(&mut self) {
        if !self.declared_uses.is_empty() {
            let uses = std::mem::take(&mut self.declared_uses);
            self.push(GpuCommand::DeclaredUses(uses));
        }
    }
}

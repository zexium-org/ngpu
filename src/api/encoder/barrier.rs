use super::{CommandEncoder, ResourceBarrier, ResourceUse, Stage};
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand, coalesce_barriers};

impl<'d> CommandEncoder<'d> {
    /// Insert explicit barriers.
    ///
    /// Adjacent barriers merge (same resource: oldest `before`, union
    /// `after`); read->read with unchanged kind drops.
    pub fn barrier(&mut self, barriers: &[ResourceBarrier<'_, 'd>]) {
        if barriers.is_empty() {
            return;
        }
        for barrier in barriers {
            let valid = match barrier {
                ResourceBarrier::Buffer { buffer, .. } => self.check_buffer(buffer),
                ResourceBarrier::Texture { texture, .. } => self.check_texture(texture),
                #[cfg(feature = "graphics")]
                ResourceBarrier::SurfaceTexture { texture, .. } => {
                    self.check_surface_texture(texture)
                }
            };
            if !valid {
                return;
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

    fn lower_barrier(
        &mut self,
        barrier: &ResourceBarrier<'_, 'd>,
    ) -> crate::backend::ResourceBarrier {
        let (resource, keepalive, before, after) = match *barrier {
            ResourceBarrier::Buffer {
                buffer,
                before,
                after,
            } => (
                BarrierResource::Buffer(buffer.raw()),
                buffer.keepalive(),
                before.usage(),
                after.usage(),
            ),
            ResourceBarrier::Texture {
                texture,
                before,
                after,
            } => (
                BarrierResource::Texture(texture.raw()),
                texture.keepalive(),
                before.usage(),
                after.usage(),
            ),
            #[cfg(feature = "graphics")]
            ResourceBarrier::SurfaceTexture {
                texture,
                before,
                after,
            } => (
                BarrierResource::Texture(texture.texture().raw()),
                texture.texture().keepalive(),
                before.usage(),
                after.usage(),
            ),
        };
        self.hold(keepalive);
        crate::backend::ResourceBarrier {
            resource,
            before,
            after,
        }
    }

    /// Stage declared uses for the next dispatch/trace.
    pub(super) fn stage_declared_uses(&mut self, uses: &[ResourceUse<'_, 'd>], stage: Stage) {
        let mut staged = std::mem::take(&mut self.declared_uses);
        self.stage_declared_uses_into(&mut staged, uses, stage);
        self.declared_uses = staged;
    }

    /// Stage declared uses into `out` at the pass stage; render passes emit them
    /// as a pre-pass marker at finalization.
    pub(in super::super) fn stage_declared_uses_into(
        &mut self,
        out: &mut Vec<DeclaredUse>,
        uses: &[ResourceUse<'_, 'd>],
        stage: Stage,
    ) {
        for declared in uses {
            let (resource, keepalive, usage) = match *declared {
                ResourceUse::Buffer { buffer, usage } => {
                    if !self.check_buffer(buffer) {
                        return;
                    }
                    (
                        BarrierResource::Buffer(buffer.raw()),
                        buffer.keepalive(),
                        usage.at_stage(stage),
                    )
                }
                ResourceUse::Texture { texture, usage } => {
                    if !self.check_texture(texture) {
                        return;
                    }
                    (
                        BarrierResource::Texture(texture.raw()),
                        texture.keepalive(),
                        usage.at_stage(stage),
                    )
                }
                #[cfg(feature = "graphics")]
                ResourceUse::SurfaceTexture { texture, usage } => {
                    if !self.check_surface_texture(texture) {
                        return;
                    }
                    (
                        BarrierResource::Texture(texture.texture().raw()),
                        texture.texture().keepalive(),
                        usage.at_stage(stage),
                    )
                }
            };
            self.hold(keepalive);
            out.push(DeclaredUse { resource, usage });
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

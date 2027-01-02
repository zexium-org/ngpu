use super::super::encoder::{FrameCommandEncoder, ResourceBarrier, ResourceUse};
use super::Stage;
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand, coalesce_barriers};

impl<'d, 'f> FrameCommandEncoder<'d, 'f> {
    /// Insert explicit barriers.
    ///
    /// Adjacent barriers merge (same resource: oldest `before`, union
    /// `after`); read->read with unchanged kind drops.
    pub fn barrier<
        K: super::super::resource::BufferKindMarker,
        L: super::super::resource::TextureKindMarker,
    >(
        &mut self,
        barriers: &[ResourceBarrier<'d, '_, K, L>],
    ) {
        if barriers.is_empty() {
            return;
        }
        for barrier in barriers {
            let valid = match barrier {
                ResourceBarrier::Buffer { buffer, .. } => self.check_buffer(buffer),
                ResourceBarrier::Texture { texture, .. } => self.check_texture(texture),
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
        barrier: &ResourceBarrier<
            'd,
            '_,
            impl super::super::resource::BufferKindMarker,
            impl super::super::resource::TextureKindMarker,
        >,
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
        };
        self.hold(keepalive);
        crate::backend::ResourceBarrier {
            resource,
            before,
            after,
        }
    }

    /// Insert a barrier on the surface image. Only a
    /// frame-borrowed encoder can call this with a live frame
    /// texture: the reference lifetime must be the encoder's
    /// frame borrow `'f`.
    #[cfg(feature = "graphics")]
    pub fn barrier_surface(
        &mut self,
        texture: &'f super::super::surface::SurfaceTexture<'d, '_>,
        before: super::TextureUse,
        after: super::TextureUse,
    ) {
        if !self.check_surface_texture(texture) {
            return;
        }
        let inner = texture.texture();
        self.hold(inner.keepalive());
        let lowered = crate::backend::ResourceBarrier {
            resource: BarrierResource::Texture(inner.raw()),
            before: before.usage(),
            after: after.usage(),
        };
        if let Some(GraphCommand::Compute(GpuCommand::ResourceBarrier(existing))) =
            self.commands.last_mut()
        {
            coalesce_barriers(existing, vec![lowered]);
            return;
        }
        let mut batched = Vec::new();
        coalesce_barriers(&mut batched, vec![lowered]);
        if !batched.is_empty() {
            self.push(GpuCommand::ResourceBarrier(batched));
        }
    }

    /// Stage a declared surface-image use for the next
    /// dispatch/trace/draw; frame-borrowed as in
    /// [`Self::barrier_surface`].
    #[cfg(feature = "graphics")]
    pub(super) fn stage_surface_use(
        &mut self,
        texture: &'f super::super::surface::SurfaceTexture<'d, '_>,
        usage: super::TextureUse,
        stage: Stage,
    ) {
        if let Some(declared) = self.surface_declared_use(texture, usage, stage) {
            self.declared_uses.push(declared);
        }
    }

    #[cfg(feature = "graphics")]
    pub(in super::super) fn stage_surface_use_into(
        &mut self,
        out: &mut Vec<DeclaredUse>,
        texture: &'f super::super::surface::SurfaceTexture<'d, '_>,
        usage: super::TextureUse,
        stage: Stage,
    ) {
        if let Some(declared) = self.surface_declared_use(texture, usage, stage) {
            out.push(declared);
        }
    }

    #[cfg(feature = "graphics")]
    fn surface_declared_use(
        &mut self,
        texture: &'f super::super::surface::SurfaceTexture<'d, '_>,
        usage: super::TextureUse,
        stage: Stage,
    ) -> Option<DeclaredUse> {
        if !self.check_surface_texture(texture) {
            return None;
        }
        let inner = texture.texture();
        self.hold(inner.keepalive());
        Some(DeclaredUse {
            resource: BarrierResource::Texture(inner.raw()),
            usage: usage.at_stage(stage),
        })
    }

    /// Stage declared uses for the next dispatch/trace.
    pub(super) fn stage_declared_uses<
        K: super::super::resource::BufferKindMarker,
        L: super::super::resource::TextureKindMarker,
    >(
        &mut self,
        uses: &[ResourceUse<'d, '_, K, L>],
        stage: Stage,
    ) {
        let mut staged = std::mem::take(&mut self.declared_uses);
        self.stage_declared_uses_into(&mut staged, uses, stage);
        self.declared_uses = staged;
    }

    /// Stage declared uses into `out` at the pass stage; render passes emit them
    /// as a pre-pass marker at finalization.
    pub(in super::super) fn stage_declared_uses_into(
        &mut self,
        out: &mut Vec<DeclaredUse>,
        uses: &[ResourceUse<
            'd,
            '_,
            impl super::super::resource::BufferKindMarker,
            impl super::super::resource::TextureKindMarker,
        >],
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

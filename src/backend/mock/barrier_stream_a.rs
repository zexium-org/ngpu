use super::barrier_state::{
    BarrierEvent, BarrierKey, BarrierSnapshot, BarrierStreamBuilder, BoundRef, UseStage, merge_uses,
};

use super::{BarrierResource, GpuCommand, Usage};

impl BarrierStreamBuilder {
    pub(super) const fn new(snapshot: BarrierSnapshot) -> Self {
        Self {
            snapshot,
            events: Vec::new(),
            bindings: Vec::new(),
            declared_for_next_dispatch: false,
            declared_for_draws: false,
            last_declared: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
        }
    }

    pub(super) fn push_uses(&mut self, uses: Vec<(BarrierKey, Usage)>) {
        for (key, usage) in merge_uses(uses) {
            self.events.push(BarrierEvent::Use(key, usage));
        }
    }

    pub(super) fn push_implicit(&mut self, key: BarrierKey, usage: Usage) {
        self.events.push(BarrierEvent::ImplicitUse(key, usage));
    }

    /// Unless declared uses apply. Bindings are consumed either way.
    pub(super) fn dispatch_uses(&mut self, stage: UseStage) {
        let bindings = std::mem::take(&mut self.bindings);
        if !std::mem::take(&mut self.declared_for_next_dispatch) && !self.declared_for_draws {
            self.push_uses(
                bindings
                    .into_iter()
                    .map(|bound| (bound.key(), bound.usage(stage)))
                    .collect(),
            );
        }
    }

    pub(super) fn bind_indices(&mut self, indices: &[u32]) {
        self.bindings.extend(
            indices
                .iter()
                .filter_map(|index| self.snapshot.bindless.get(index))
                .map(|bindless| BoundRef::from_bindless(*bindless)),
        );
    }

    pub(super) fn gpu_command(&mut self, command: &GpuCommand) {
        if !matches!(command, GpuCommand::DeclaredUses(_)) {
            self.last_declared.clear();
        }
        let buffer = |handle| (BarrierResource::Buffer(handle), None);
        match command {
            GpuCommand::SetPipeline(_)
            | GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::FrameTableStaging { .. } => {}
            GpuCommand::BindResourcesRaw { indices, .. } => self.bind_indices(indices),
            GpuCommand::DeclaredUses(uses) => {
                self.last_declared = uses
                    .iter()
                    .map(|declared| (declared.resource, declared.usage))
                    .collect();
                self.push_uses(
                    uses.iter()
                        .map(|declared| {
                            (
                                (declared.resource, None),
                                declared.usage.resolved(declared.resource.is_texture()),
                            )
                        })
                        .collect(),
                );
                self.declared_for_next_dispatch = true;
            }
            GpuCommand::ResourceBarrier(barriers) => {
                for barrier in barriers {
                    let is_texture = barrier.resource.is_texture();
                    self.events.push(BarrierEvent::Barrier {
                        resource: barrier.resource,
                        before: barrier.before.resolved(is_texture),
                        after: barrier.after.resolved(is_texture),
                    });
                }
            }
            GpuCommand::Dispatch { .. } | GpuCommand::DispatchBatch { .. } => {
                self.dispatch_uses(UseStage::Compute);
            }
            GpuCommand::DispatchIndirect { buffer: args, .. } => {
                self.push_uses(vec![(buffer(*args), Usage::INDIRECT_READ)]);
                self.dispatch_uses(UseStage::Compute);
            }
            GpuCommand::TraceRays { .. } => self.dispatch_uses(UseStage::RayTracing),
            GpuCommand::ClearBuffer { .. }
            | GpuCommand::WriteBuffer { .. }
            | GpuCommand::WriteTexture { .. }
            | GpuCommand::WriteTextureRegion { .. }
            | GpuCommand::CopyBuffer { .. }
            | GpuCommand::CopyTexture { .. }
            | GpuCommand::CopyTextureRegion { .. }
            | GpuCommand::CopyRenderTarget { .. }
            | GpuCommand::CopyRenderTargetDepth { .. }
            | GpuCommand::CopyBufferToTexture { .. }
            | GpuCommand::CopyTextureToReadback { .. }
            | GpuCommand::CopyToCpuReadableTwin { .. }
            | GpuCommand::BuildAccelerationStructure(_) => {
                self.gpu_transfer_command(command);
            }
        }
    }

    /// Implicit-sync transfer arms, split out for the line budget. Remaining variants are listed
    /// so a new `GpuCommand` variant fails to compile here until classified.
    pub(super) fn gpu_transfer_command(&mut self, command: &GpuCommand) {
        let buffer = |handle| (BarrierResource::Buffer(handle), None);
        let texture = |handle| (BarrierResource::Texture(handle), None);
        match command {
            GpuCommand::ClearBuffer { buffer: target, .. }
            | GpuCommand::WriteBuffer { buffer: target, .. } => {
                self.push_implicit(buffer(*target), Usage::COPY_WRITE);
            }
            GpuCommand::WriteTexture {
                texture: target, ..
            } => {
                self.push_implicit(texture(*target), Usage::COPY_WRITE);
            }
            GpuCommand::WriteTextureRegion {
                texture: target,
                region,
                ..
            } => {
                self.push_implicit(
                    (BarrierResource::Texture(*target), Some(region.mip_level)),
                    Usage::COPY_WRITE,
                );
            }
            GpuCommand::CopyBuffer { src, dst, .. } => {
                self.push_implicit(buffer(*src), Usage::COPY_READ);
                self.push_implicit(buffer(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyTexture { src, dst } => {
                self.push_implicit(texture(*src), Usage::COPY_READ);
                self.push_implicit(texture(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyTextureRegion {
                src,
                src_region,
                dst,
                dst_region,
            } => {
                self.push_implicit(
                    (BarrierResource::Texture(*src), Some(src_region.mip_level)),
                    Usage::COPY_READ,
                );
                self.push_implicit(
                    (BarrierResource::Texture(*dst), Some(dst_region.mip_level)),
                    Usage::COPY_WRITE,
                );
            }
            GpuCommand::CopyRenderTarget { src, dst } => {
                #[cfg(feature = "graphics")]
                if let Some(attachment) = self
                    .snapshot
                    .render_targets
                    .get(src)
                    .and_then(|(textures, _)| textures.first())
                {
                    self.push_implicit(texture(*attachment), Usage::COPY_READ);
                }
                #[cfg(not(feature = "graphics"))]
                let _ = src;
                self.push_implicit(texture(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyRenderTargetDepth { src, dst } => {
                self.push_implicit(
                    (BarrierResource::DepthAttachment(*src), None),
                    Usage::COPY_READ,
                );
                self.push_implicit(buffer(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyBufferToTexture {
                src, dst, region, ..
            } => {
                self.push_implicit(buffer(*src), Usage::COPY_READ);
                self.push_implicit(
                    (BarrierResource::Texture(*dst), Some(region.mip_level)),
                    Usage::COPY_WRITE,
                );
            }
            GpuCommand::CopyTextureToReadback { src, dst, layout } => {
                self.push_implicit(
                    (BarrierResource::Texture(*src), Some(layout.mip_level)),
                    Usage::COPY_READ,
                );
                self.push_implicit(buffer(*dst), Usage::COPY_WRITE);
            }
            GpuCommand::CopyToCpuReadableTwin { src, .. } => {
                self.push_implicit(buffer(*src), Usage::COPY_READ);
            }
            GpuCommand::BuildAccelerationStructure(accel) => self.gpu_accel_command(accel),
            GpuCommand::SetPipeline(_)
            | GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::FrameTableStaging { .. }
            | GpuCommand::BindResourcesRaw { .. }
            | GpuCommand::DeclaredUses(_)
            | GpuCommand::ResourceBarrier(_)
            | GpuCommand::Dispatch { .. }
            | GpuCommand::DispatchBatch { .. }
            | GpuCommand::DispatchIndirect { .. }
            | GpuCommand::TraceRays { .. } => {}
        }
    }
}

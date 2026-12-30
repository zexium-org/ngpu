use super::barrier_state::{
    BarrierEvent, BarrierKey, BarrierStreamBuilder, BindlessRef, BoundRef, UseStage,
};

#[cfg(feature = "graphics")]
use super::RenderTargetHandle;
use super::{
    AccelBuildCommand, Access, BarrierResource, RenderCommand, Stage, TextureHandle, Usage,
};

impl BarrierStreamBuilder {
    pub(super) fn gpu_accel_command(&mut self, accel: &AccelBuildCommand) {
        if let AccelBuildCommand::BlasTriangles {
            vertex_buffer,
            index_buffer,
            ..
        } = accel
        {
            // Mirror the queue tracker's implicit AS-build read.
            let read = Usage {
                access: Access::Read,
                stage: Stage::ACCEL_BUILD,
            }
            .resolved(false);
            let buffer = |handle| (BarrierResource::Buffer(handle), None);
            self.push_implicit(buffer(*vertex_buffer), read);
            if let Some(index_buffer) = index_buffer {
                self.push_implicit(buffer(*index_buffer), read);
            }
        }
    }

    /// Attachments are implicit writes; a preceding marker makes declared uses authoritative.
    #[cfg(feature = "graphics")]
    pub(super) fn render_segment(
        &mut self,
        target: RenderTargetHandle,
        attachments: &[TextureHandle],
        depth_attachment: Option<Usage>,
        commands: &[RenderCommand],
    ) {
        self.bindings.clear();
        self.declared_for_draws = std::mem::take(&mut self.declared_for_next_dispatch);
        self.vertex_buffers.clear();
        self.index_buffer = None;
        for (resource, usage) in std::mem::take(&mut self.last_declared) {
            let own_attachment = match resource {
                BarrierResource::Texture(handle) => attachments.contains(&handle),
                BarrierResource::DepthAttachment(handle) => {
                    handle == target && depth_attachment.is_some()
                }
                BarrierResource::Buffer(_) => false,
            };
            if own_attachment && usage.access.intersects(Access::SAMPLED | Access::STORAGE) {
                self.events.push(BarrierEvent::FeedbackLoop(resource));
            }
        }
        for attachment in attachments {
            self.push_implicit(
                (BarrierResource::Texture(*attachment), None),
                Usage::COLOR_ATTACHMENT_WRITE,
            );
        }
        if let Some(usage) = depth_attachment {
            self.push_implicit((BarrierResource::DepthAttachment(target), None), usage);
        }
        for command in commands {
            self.render_command(command);
        }
        self.declared_for_draws = false;
        self.bindings.clear();
        self.vertex_buffers.clear();
        self.index_buffer = None;
    }

    #[cfg(feature = "graphics")]
    pub(super) fn render_command(&mut self, command: &RenderCommand) {
        match command {
            RenderCommand::ClearDepth(_)
            | RenderCommand::SetScissorRect { .. }
            | RenderCommand::SetPipeline(_)
            | RenderCommand::SetMeshPipeline(_) => {}
            RenderCommand::SetVertexBuffer { slot, buffer, .. } => {
                let slot = *slot as usize;
                if self.vertex_buffers.len() <= slot {
                    self.vertex_buffers.resize(slot + 1, None);
                }
                if let Some(entry) = self.vertex_buffers.get_mut(slot) {
                    *entry = Some(*buffer);
                }
            }
            RenderCommand::SetIndexBuffer { buffer, .. } => {
                self.index_buffer = Some(*buffer);
            }
            RenderCommand::BindResources { buffers } => {
                self.bindings
                    .extend(buffers.iter().map(|buffer| BoundRef::Buffer(*buffer)));
            }
            RenderCommand::BindResourcesRaw { indices, .. } => self.bind_indices(indices),
            RenderCommand::BindResourcesTyped { handles } => {
                use crate::types::ResourceCategory;
                for handle in handles {
                    let bound = match (
                        handle.category(),
                        self.snapshot.bindless.get(&handle.index()),
                    ) {
                        (ResourceCategory::Scattered, Some(BindlessRef::Buffer(buffer))) => {
                            Some(BoundRef::Buffer(*buffer))
                        }
                        (ResourceCategory::Broadcast, Some(BindlessRef::Buffer(buffer))) => {
                            Some(BoundRef::BufferUniform(*buffer))
                        }
                        (
                            ResourceCategory::StorageImage,
                            Some(BindlessRef::TextureStorage(texture, mip)),
                        ) => Some(BoundRef::TextureStorage(*texture, *mip)),
                        (ResourceCategory::Texture, Some(BindlessRef::TextureSampled(texture))) => {
                            Some(BoundRef::TextureSampled(*texture))
                        }
                        _ => None,
                    };
                    if let Some(bound) = bound {
                        self.bindings.push(bound);
                    }
                }
            }
            RenderCommand::Draw { .. } => self.draw_uses(false),
            RenderCommand::DrawIndexed { .. } => self.draw_uses(true),
            RenderCommand::DispatchMesh { .. } => self.dispatch_uses(UseStage::Mesh),
        }
    }

    /// Merged so one buffer bound both ways is one use.
    #[cfg(feature = "graphics")]
    pub(super) fn draw_uses(&mut self, indexed: bool) {
        let mut uses: Vec<(BarrierKey, Usage)> = self
            .vertex_buffers
            .iter()
            .flatten()
            .map(|buffer| {
                (
                    (BarrierResource::Buffer(*buffer), None),
                    Usage::VERTEX_FETCH,
                )
            })
            .collect();
        if indexed && let Some(index_buffer) = self.index_buffer {
            uses.push((
                (BarrierResource::Buffer(index_buffer), None),
                Usage::INDEX_FETCH,
            ));
        }
        let bindings = std::mem::take(&mut self.bindings);
        if !self.declared_for_draws {
            uses.extend(
                bindings
                    .into_iter()
                    .map(|bound| (bound.key(), bound.usage(UseStage::Fragment))),
            );
        }
        self.push_uses(uses);
    }
}

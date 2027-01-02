use super::super::passes::{Bound, Mesh, Raster};
use super::super::{Access, ResourceUse, Stage};
use super::{DrawKind, FrameRenderPass, RenderPassState};
use crate::api::encoder_pool::BindingSet;
use crate::api::pipeline::ProvenScissor;
use crate::api::pipeline::{PassProof, RenderPipelineN};
use crate::api::{Buffer, FrameBindlessId, MeshPipeline, RenderPipeline};
use crate::backend::{BarrierResource, RenderCommand};
use crate::types::{DrawRange, IndexFormat, PushWords, SampleCount, WorkgroupCount};

impl<'a, 'd, 'f, S, const N: usize> FrameRenderPass<'a, 'd, 'f, S, N> {
    /// Declare resources the next draw touches.
    ///
    /// Barriers derive and insert before pass begin at submit. Consumed by
    /// the next draw; unconsumed at pass end errors at finish. Declarations
    /// hoist before the pass and union per resource, so intra-pass hazards
    /// need separate passes. Attachments record automatically and must not
    /// be declared (feedback loop). Declare vertex/index buffers as
    /// `BufferUse::VERTEX_FETCH`/`BufferUse::INDEX_FETCH`.
    pub fn declare_uses(&mut self, uses: &[ResourceUse<'_, 'd>]) {
        // Feedback loop: reject declaring own color attachments for shader
        // read/write. Attachment-kind declarations are allowed for pre-pass
        // derivation. Depth is not exposed as a texture, so it cannot be
        // declared here.
        for declared in uses {
            if let ResourceUse::Texture { texture, usage } = *declared
                && self.inner.attachments.contains(&texture.raw())
                && usage
                    .usage()
                    .kind()
                    .intersects(Access::SAMPLED | Access::STORAGE)
            {
                self.inner.encoder.fail_validation(
                    "render pass declares a sampled/storage use of its own color attachment (feedback loop)",
                );
                return;
            }
        }
        let inner = &mut self.inner;
        inner.encoder.stage_declared_uses_into(
            &mut inner.staged_uses,
            uses,
            Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
        );
    }

    /// Declare a surface-image use of the next draw;
    /// frame-borrowed (see `FrameCommandEncoder::barrier_surface`).
    #[cfg(feature = "graphics")]
    pub fn declare_surface_use(
        &mut self,
        texture: &'f crate::api::SurfaceTexture<'_, 'd>,
        usage: super::super::TextureUse,
    ) {
        let inner = &mut self.inner;
        inner.encoder.stage_surface_use_into(
            &mut inner.staged_uses,
            texture,
            usage,
            Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
        );
    }

    /// Consume the staged declarations; record this draw's bound set into
    /// the pass union checked at pass end. Vertex buffers count only for
    /// vertex draws, the index buffer only for indexed draws.
    fn consume_declared_uses(&mut self, kind: DrawKind) {
        if self.inner.encoder.validate_declares {
            let mut bound = self.inner.bound_resources.clone();
            if kind != DrawKind::Mesh {
                bound.extend(self.inner.vertex_buffer);
            }
            if kind == DrawKind::Indexed {
                bound.extend(self.inner.index_buffer);
            }
            for resource in bound {
                if !self.inner.bound_union.contains(&resource) {
                    self.inner.bound_union.push(resource);
                }
            }
        }
        self.inner.declared_uses.append(&mut self.inner.staged_uses);
    }

    pub fn set_pipeline(
        mut self,
        pipeline: &RenderPipeline<'d>,
    ) -> FrameRenderPass<'a, 'd, 'f, Bound<Raster>, N> {
        let matches = pipeline.targets().len() == self.inner.slot_formats.len()
            && pipeline
                .targets()
                .iter()
                .zip(&self.inner.slot_formats)
                .all(|(target, format)| target.format.get() == *format);
        if self.inner.state.contains(RenderPassState::VALID)
            && pipeline.sample_count() != self.inner.sample_count
        {
            self.inner
                .encoder
                .fail_validation("pipeline sample count does not match the render target");
        }
        if self.inner.state.contains(RenderPassState::VALID) && !matches {
            self.inner
                .encoder
                .fail_validation("pipeline color targets do not match the pass color attachments");
        }
        // A pipeline with depth state requires a matching depth
        // attachment; no depth state over a depth target stays allowed
        // (depth test off, clear still applies).
        if self.inner.state.contains(RenderPassState::VALID)
            && pipeline
                .depth_format()
                .is_some_and(|format| Some(format) != self.inner.depth_format)
        {
            self.inner.encoder.fail_validation(
                "pipeline depth format does not match the render target depth attachment",
            );
        }
        self.inner.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.inner.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.inner
            .commands
            .push(RenderCommand::SetPipeline(pipeline.raw()));
        self.inner.expected = pipeline.interface().resources.expected();
        self.transition()
    }

    /// Bind a proven pipeline: format, sample-count, and depth
    /// compatibility were checked once when `proof` was minted, so
    /// only proof identity validates here.
    pub fn set_pipeline_proven(
        mut self,
        pipeline: &RenderPipelineN<'d, N>,
        proof: &PassProof<'d, N>,
    ) -> FrameRenderPass<'a, 'd, 'f, Bound<Raster>, N> {
        let pipeline = pipeline.as_erased();
        if proof.pipeline_raw != pipeline.raw() || self.inner.target != Some(proof.target_raw) {
            self.inner
                .encoder
                .fail_validation("pass proof was minted for a different target or pipeline");
        }
        self.inner.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.inner.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.inner
            .commands
            .push(RenderCommand::SetPipeline(pipeline.raw()));
        self.inner.expected = pipeline.interface().resources.expected();
        self.transition()
    }

    pub fn set_mesh_pipeline(
        mut self,
        pipeline: &MeshPipeline<'d>,
    ) -> FrameRenderPass<'a, 'd, 'f, Bound<Mesh>, N> {
        if self.inner.state.contains(RenderPassState::VALID)
            && self
                .inner
                .slot_formats
                .first()
                .is_none_or(|format| *format != pipeline.target_format())
        {
            self.inner
                .encoder
                .fail_validation("mesh pipeline target format does not match color attachment 0");
        }
        // Mesh pipelines are single-target, single-sample only.
        if self.inner.state.contains(RenderPassState::VALID) && self.inner.slot_formats.len() != 1 {
            self.inner
                .encoder
                .fail_validation("mesh pipeline requires exactly one color attachment");
        }
        if self.inner.state.contains(RenderPassState::VALID)
            && self.inner.sample_count != SampleCount::X1
        {
            self.inner
                .encoder
                .fail_validation("mesh pipeline does not support multisampled targets");
        }
        if self.inner.state.contains(RenderPassState::VALID)
            && pipeline
                .depth_format()
                .is_some_and(|format| Some(format) != self.inner.depth_format)
        {
            self.inner.encoder.fail_validation(
                "mesh pipeline depth format does not match the render target depth attachment",
            );
        }
        self.inner.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.inner.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.inner
            .commands
            .push(RenderCommand::SetMeshPipeline(pipeline.raw()));
        self.inner.expected = pipeline.interface().resources.expected();
        self.transition()
    }

    /// Limit later draws to a rectangle proven to fit this pass's
    /// target by [`RenderTarget::prove_scissor`](crate::api::RenderTarget::prove_scissor).
    /// A proof minted for another target is a validation error.
    pub fn set_scissor_rect(&mut self, proof: ProvenScissor<'d>) {
        if self.inner.target != Some(proof.target_raw) {
            self.inner
                .encoder
                .fail_validation("scissor proof was minted for a different render target");
            return;
        }
        let rect = proof.rect();
        let (x, y, width, height) = (rect.x(), rect.y(), rect.width(), rect.height());
        self.inner.commands.push(RenderCommand::SetScissorRect {
            x,
            y,
            width,
            height,
        });
    }

    /// Bind the vertex buffer. Pipelines declare one interleaved
    /// vertex binding on every backend, so there is no slot to pick.
    pub fn set_vertex_buffer(&mut self, buffer: &Buffer<'d>, offset: u64) {
        if !self.inner.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 0);
        if !self.inner.encoder.check(in_range) {
            return;
        }
        self.inner.encoder.hold(buffer.keepalive());
        if self.inner.encoder.validate_declares {
            self.inner.vertex_buffer = Some(BarrierResource::Buffer(buffer.raw()));
        }
        self.inner.commands.push(RenderCommand::SetVertexBuffer {
            buffer: buffer.raw(),
            offset,
        });
    }

    pub fn set_index_buffer(&mut self, buffer: &Buffer<'d>, offset: u64, format: IndexFormat) {
        if !self.inner.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 0);
        if !self.inner.encoder.check(in_range) {
            return;
        }
        self.inner.encoder.hold(buffer.keepalive());
        if self.inner.encoder.validate_declares {
            self.inner.index_buffer = Some(BarrierResource::Buffer(buffer.raw()));
        }
        self.inner.commands.push(RenderCommand::SetIndexBuffer {
            buffer: buffer.raw(),
            offset,
            format,
        });
    }
}

impl<'d, 'f, K, const C: usize> FrameRenderPass<'_, 'd, 'f, Bound<K>, C> {
    /// Set push constants (user words); empty records nothing. The
    /// word count is capped by [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        self.bind(&[], words.as_slice());
    }

    /// Set resources and user words; `resources` maps to declared slots in order.
    ///
    /// Kind-mismatched ids are validation errors returned by
    /// [`super::super::CommandEncoder::finish`](super::super::CommandEncoder::finish).
    pub fn set_bindings<const N: usize>(
        &mut self,
        resources: &[FrameBindlessId<'d, 'f, crate::api::AnyCategory, crate::api::AnyAccess>],
        words: PushWords<N>,
    ) {
        self.bind(resources, words.as_slice());
    }

    /// Apply a persistent [`BindingSet`]: its present slots in slot
    /// order plus its push words, exactly as [`Self::set_bindings`]
    /// with those resources and words. Neither updating the set nor
    /// applying it reallocates; an empty set records nothing.
    pub fn set_binding_set<const N: usize>(&mut self, set: &BindingSet<'d, N>) {
        self.bind(set.resources(), set.words());
    }

    fn bind(
        &mut self,
        resources: &[FrameBindlessId<'d, 'f, crate::api::AnyCategory, crate::api::AnyAccess>],
        words: &[u32],
    ) {
        let inner = &mut self.inner;
        if !inner.encoder.check_user_words(words)
            || !inner.encoder.validate_bindings(resources, &inner.expected)
        {
            return;
        }
        if inner.encoder.validate_declares && !resources.is_empty() {
            inner.bound_resources = inner.encoder.resolve_bound(resources);
        }
        if !resources.is_empty() || !words.is_empty() {
            inner.commands.push(RenderCommand::BindResourcesRaw {
                indices: resources.iter().map(|id| id.index()).collect(),
                user: words.to_vec(),
                frame_table_base: 0,
            });
        }
    }
}

impl<const N: usize> FrameRenderPass<'_, '_, '_, Bound<Mesh>, N> {
    /// Dispatch mesh workgroups. Each dimension is a
    /// [`WorkgroupCount`]; the Vulkan backend additionally checks
    /// queried mesh limits.
    pub fn draw_mesh_tasks(&mut self, x: WorkgroupCount, y: WorkgroupCount, z: WorkgroupCount) {
        self.consume_declared_uses(DrawKind::Mesh);
        self.inner.commands.push(RenderCommand::DispatchMesh {
            x: x.get(),
            y: y.get(),
            z: z.get(),
        });
    }
}

impl<const N: usize> FrameRenderPass<'_, '_, '_, Bound<Raster>, N> {
    /// Non-indexed draw.
    pub fn draw(&mut self, vertices: DrawRange, instances: DrawRange) {
        self.consume_declared_uses(DrawKind::Draw);
        self.inner.commands.push(RenderCommand::Draw {
            vertex_count: vertices.count_of(),
            instance_count: instances.count_of(),
            first_vertex: vertices.first(),
            first_instance: instances.first(),
        });
    }

    /// Indexed draw.
    pub fn draw_indexed(&mut self, indices: DrawRange, base_vertex: i32, instances: DrawRange) {
        self.consume_declared_uses(DrawKind::Indexed);
        self.inner.commands.push(RenderCommand::DrawIndexed {
            index_count: indices.count_of(),
            instance_count: instances.count_of(),
            first_index: indices.first(),
            base_vertex,
            first_instance: instances.first(),
        });
    }
}

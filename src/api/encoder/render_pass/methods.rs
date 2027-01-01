use super::super::{Access, ResourceUse, Stage};
use super::{DrawKind, RenderPass, RenderPassState};
use crate::api::{BindlessId, Buffer, MeshPipeline, RenderPipeline};
use crate::backend::{BarrierResource, RenderCommand};
use crate::types::{DrawRange, IndexFormat, PushWords, SampleCount, ScissorRect, WorkgroupCount};

impl RenderPass<'_> {
    /// Declare resources the next draw touches.
    ///
    /// Barriers derive and insert before pass begin at submit. Consumed by
    /// the next draw; unconsumed at pass end errors at finish. Declarations
    /// hoist before the pass and union per resource, so intra-pass hazards
    /// need separate passes. Attachments record automatically and must not
    /// be declared (feedback loop). Declare vertex/index buffers with kind,
    /// e.g. `Access::READ | Access::VERTEX_FETCH`.
    pub fn declare_uses(&mut self, uses: &[ResourceUse<'_>]) {
        // Feedback loop: reject declaring own color attachments for shader
        // read/write (unspecified kinds resolve to sampled/storage).
        // `ATTACHMENT`-kind declarations are allowed for pre-pass derivation.
        // Depth is not exposed as a texture, so it cannot be declared here.
        for declared in uses {
            if let ResourceUse::Texture { texture, access } = *declared
                && self.attachments.contains(&texture.raw())
                && ((access & Access::KIND).is_empty()
                    || access.intersects(Access::SAMPLED | Access::STORAGE))
            {
                self.encoder.fail_validation(
                    "render pass declares a sampled/storage use of its own color attachment (feedback loop)",
                );
                return;
            }
        }
        let staged = &mut self.staged_uses;
        self.encoder.stage_declared_uses_into(
            staged,
            uses,
            Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
        );
    }

    /// Consume the staged declarations; record this draw's bound set into
    /// the pass union checked at pass end. Vertex buffers count only for
    /// vertex draws, the index buffer only for indexed draws.
    fn consume_declared_uses(&mut self, kind: DrawKind) {
        if self.encoder.validate_declares {
            let mut bound = self.bound_resources.clone();
            if kind != DrawKind::Mesh {
                bound.extend(self.vertex_buffer);
            }
            if kind == DrawKind::Indexed {
                bound.extend(self.index_buffer);
            }
            for resource in bound {
                if !self.bound_union.contains(&resource) {
                    self.bound_union.push(resource);
                }
            }
        }
        self.declared_uses.append(&mut self.staged_uses);
    }

    fn require_pipeline(&mut self, operation: &str) -> bool {
        if !self.state.contains(RenderPassState::PIPELINE_BOUND) {
            self.encoder
                .fail_validation(&format!("{operation} before set_pipeline"));
        }
        self.state.contains(RenderPassState::PIPELINE_BOUND)
    }

    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        let matches = pipeline.targets().len() == self.slot_formats.len()
            && pipeline
                .targets()
                .iter()
                .zip(&self.slot_formats)
                .all(|(target, format)| target.format == *format);
        if self.state.contains(RenderPassState::VALID)
            && pipeline.sample_count() != self.sample_count
        {
            self.encoder
                .fail_validation("pipeline sample count does not match the render target");
        }
        if self.state.contains(RenderPassState::VALID) && !matches {
            self.encoder
                .fail_validation("pipeline color targets do not match the pass color attachments");
        }
        // A pipeline with depth state requires a matching depth
        // attachment; no depth state over a depth target stays allowed
        // (depth test off, clear still applies).
        if self.state.contains(RenderPassState::VALID)
            && pipeline
                .depth_format()
                .is_some_and(|format| Some(format) != self.depth_format)
        {
            self.encoder.fail_validation(
                "pipeline depth format does not match the render target depth attachment",
            );
        }
        self.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.commands
            .push(RenderCommand::SetPipeline(pipeline.raw()));
        self.state.insert(RenderPassState::PIPELINE_BOUND);
        self.expected = pipeline.interface().resources.expected();
    }

    pub fn set_mesh_pipeline(&mut self, pipeline: &MeshPipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        if self.state.contains(RenderPassState::VALID)
            && self
                .slot_formats
                .first()
                .is_none_or(|format| *format != pipeline.target_format())
        {
            self.encoder
                .fail_validation("mesh pipeline target format does not match color attachment 0");
        }
        // Mesh pipelines are single-target, single-sample only.
        if self.state.contains(RenderPassState::VALID) && self.slot_formats.len() != 1 {
            self.encoder
                .fail_validation("mesh pipeline requires exactly one color attachment");
        }
        if self.state.contains(RenderPassState::VALID) && self.sample_count != SampleCount::X1 {
            self.encoder
                .fail_validation("mesh pipeline does not support multisampled targets");
        }
        if self.state.contains(RenderPassState::VALID)
            && pipeline
                .depth_format()
                .is_some_and(|format| Some(format) != self.depth_format)
        {
            self.encoder.fail_validation(
                "mesh pipeline depth format does not match the render target depth attachment",
            );
        }
        self.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.commands
            .push(RenderCommand::SetMeshPipeline(pipeline.raw()));
        self.state.insert(RenderPassState::PIPELINE_BOUND);
        self.expected = pipeline.interface().resources.expected();
    }

    /// Limit later draws to a rectangle of the target, in pixels from the
    /// top left. A rectangle reaching past the target is a validation error.
    pub fn set_scissor_rect(&mut self, rect: ScissorRect) {
        let (x, y, width, height) = (rect.x(), rect.y(), rect.width(), rect.height());
        let [target_width, target_height] = self.extent;
        let fits = x.checked_add(width).is_some_and(|end| end <= target_width)
            && y.checked_add(height)
                .is_some_and(|end| end <= target_height);
        if !fits {
            self.encoder
                .fail_validation("scissor rectangle reaches past the render target");
            return;
        }
        self.commands.push(RenderCommand::SetScissorRect {
            x,
            y,
            width,
            height,
        });
    }

    /// Dispatch mesh workgroups. Each dimension is a
    /// [`WorkgroupCount`]; the Vulkan backend additionally checks
    /// queried mesh limits.
    pub fn draw_mesh_tasks(&mut self, x: WorkgroupCount, y: WorkgroupCount, z: WorkgroupCount) {
        if !self.require_pipeline("draw_mesh_tasks") {
            return;
        }
        self.consume_declared_uses(DrawKind::Mesh);
        self.commands.push(RenderCommand::DispatchMesh {
            x: x.get(),
            y: y.get(),
            z: z.get(),
        });
    }

    /// Set push constants (user words); empty records nothing. The
    /// word count is capped by [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        if !self.require_pipeline("set_push_constants") {
            return;
        }
        self.bind(&[], words.as_slice());
    }

    /// Set resources and user words; `resources` maps to declared slots in order.
    ///
    /// Foreign, kind-mismatched, or expired ids are validation errors
    /// returned by
    /// [`super::super::CommandEncoder::finish`](super::super::CommandEncoder::finish).
    pub fn set_bindings<const N: usize>(&mut self, resources: &[BindlessId], words: PushWords<N>) {
        if !self.require_pipeline("set_bindings") {
            return;
        }
        self.bind(resources, words.as_slice());
    }

    fn bind(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.encoder.check_user_words(words)
            || !self.encoder.validate_bindings(resources, &self.expected)
        {
            return;
        }
        if self.encoder.validate_declares && !resources.is_empty() {
            self.bound_resources = self.encoder.resolve_bound(resources);
        }
        if !resources.is_empty() || !words.is_empty() {
            self.commands.push(RenderCommand::BindResourcesRaw {
                indices: resources.iter().map(|id| id.get()).collect(),
                user: words.to_vec(),
                frame_table_base: 0,
            });
        }
    }

    /// Bind the vertex buffer. Pipelines declare one interleaved
    /// vertex binding on every backend, so there is no slot to pick.
    pub fn set_vertex_buffer(&mut self, buffer: &Buffer, offset: u64) {
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 0);
        if !self.encoder.check(in_range) {
            return;
        }
        self.encoder.hold(buffer.keepalive());
        if self.encoder.validate_declares {
            self.vertex_buffer = Some(BarrierResource::Buffer(buffer.raw()));
        }
        self.commands.push(RenderCommand::SetVertexBuffer {
            buffer: buffer.raw(),
            offset,
        });
    }

    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) {
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 0);
        if !self.encoder.check(in_range) {
            return;
        }
        self.encoder.hold(buffer.keepalive());
        if self.encoder.validate_declares {
            self.index_buffer = Some(BarrierResource::Buffer(buffer.raw()));
        }
        self.commands.push(RenderCommand::SetIndexBuffer {
            buffer: buffer.raw(),
            offset,
            format,
        });
    }

    /// Non-indexed draw.
    pub fn draw(&mut self, vertices: DrawRange, instances: DrawRange) {
        if !self.require_pipeline("draw") {
            return;
        }
        self.consume_declared_uses(DrawKind::Draw);
        self.commands.push(RenderCommand::Draw {
            vertex_count: vertices.count_of(),
            instance_count: instances.count_of(),
            first_vertex: vertices.first(),
            first_instance: instances.first(),
        });
    }

    /// Indexed draw.
    pub fn draw_indexed(&mut self, indices: DrawRange, base_vertex: i32, instances: DrawRange) {
        if !self.require_pipeline("draw_indexed") {
            return;
        }
        self.consume_declared_uses(DrawKind::Indexed);
        self.commands.push(RenderCommand::DrawIndexed {
            index_count: indices.count_of(),
            instance_count: instances.count_of(),
            first_index: indices.first(),
            base_vertex,
            first_instance: instances.first(),
        });
    }
}

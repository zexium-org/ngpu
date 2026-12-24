//! Render-pass recording; drop finalizes the pass as one draw segment.

use super::{Access, CommandEncoder, ResourceUse, Stage, Usage};
use crate::api::{BindlessId, Buffer, MeshPipeline, RenderPipeline, RenderTarget};
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand, RenderCommand};
use crate::types::{
    Color, ColorPassOps, IndexFormat, LoadOp, MAX_COLOR_TARGETS, ResourceAccess, ResourceCategory,
    SampleCount, StoreOp, TextureFormat,
};
use std::ops::Range;

/// One color output; `colors[i]` is pass slot `i` (pipeline `targets[i]`).
pub struct ColorAttachment<'a> {
    /// Destination; all attachments must share one render target.
    pub target: &'a RenderTarget,
    /// Attachment index in the render target.
    pub index: u32,
    pub load: LoadOp<Color>,
    pub store: StoreOp,
}

pub struct RenderPassDesc<'a> {
    pub label: Option<&'a str>,
    /// Color outputs (1 to [`MAX_COLOR_TARGETS`]).
    pub colors: &'a [ColorAttachment<'a>],
    /// Depth clear value; `None` does not clear.
    pub depth_clear: Option<f32>,
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    struct RenderPassState: u8 {
        /// Target has depth; recorded as implicit depth-attachment use.
        const HAS_DEPTH = 1 << 0;
        /// Depth is cleared (`depth_clear` is `Some`); clearing is a write.
        const DEPTH_CLEAR = 1 << 1;
        /// A depth-writing pipeline was bound.
        const DEPTH_WRITE = 1 << 2;
        const PIPELINE_BOUND = 1 << 3;
        const VALID = 1 << 4;
    }
}

/// Render pass; finalized on drop.
pub struct RenderPass<'a> {
    encoder: &'a mut CommandEncoder,
    target: u64,
    colors: Vec<ColorPassOps>,
    /// Color attachment handles in `colors` order, recorded as attachment
    /// writes for barrier derivation.
    attachments: Vec<u64>,
    state: RenderPassState,
    slot_formats: Vec<TextureFormat>,
    sample_count: SampleCount,
    commands: Vec<RenderCommand>,
    /// Declared uses consumed by the next draw.
    staged_uses: Vec<DeclaredUse>,
    /// Consumed declared uses, emitted as a pre-pass marker on drop.
    declared_uses: Vec<DeclaredUse>,
    /// Expected kind per slot of the current pipeline.
    expected: Vec<Option<(ResourceCategory, ResourceAccess)>>,
    /// Latest binding set, for declare-miss validation; empty unless enabled.
    bound_resources: Vec<BarrierResource>,
    /// Vertex buffers by slot, for declare-miss validation.
    vertex_buffers: Vec<Option<BarrierResource>>,
    /// Index buffer, for declare-miss validation.
    index_buffer: Option<BarrierResource>,
    /// Union of resources bound by any draw, for declare-miss validation.
    /// Declarations hoist before the pass and union, so the check at pass
    /// end compares unions, not per-draw sets.
    bound_union: Vec<BarrierResource>,
}

/// Which fixed-function buffers a draw reads, for declare-miss validation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DrawKind {
    /// Mesh dispatch: no vertex/index fetch.
    Mesh,
    Draw,
    Indexed,
}

/// Validate the descriptor; return shared target handle and slot formats.
fn validate_colors(colors: &[ColorAttachment<'_>]) -> Result<(u64, Vec<TextureFormat>), String> {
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

impl CommandEncoder {
    /// Begin a render pass; dropping it finalizes the pass.
    pub fn begin_render_pass(&mut self, desc: &RenderPassDesc<'_>) -> RenderPass<'_> {
        tracing::trace!(label = ?desc.label, "begin render pass");
        for attachment in desc.colors {
            let outcome = attachment.target.check_runtime(&self.runtime);
            if !self.check(outcome) {
                break;
            }
        }
        let validated = validate_colors(desc.colors);
        let (target, slot_formats, attachments, valid) = match validated {
            Ok((target, formats)) => {
                if let Some(first) = desc.colors.first() {
                    self.hold(first.target.keepalive());
                }
                // Resolve attachment handles for barrier derivation; an unresolvable
                // attachment would leave later declared reads without barriers, so it
                // is a validation error.
                let attachments: Option<Vec<u64>> = desc
                    .colors
                    .iter()
                    .map(|attachment| attachment.target.color_texture_raw(attachment.index))
                    .collect();
                if let Some(attachments) = attachments {
                    (target, formats, attachments, true)
                } else {
                    self.fail_validation(
                        "render target color attachment has no texture for barrier tracking",
                    );
                    (target, formats, Vec::new(), false)
                }
            }
            Err(message) => {
                self.fail_validation(&message);
                (0, Vec::new(), Vec::new(), false)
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
        RenderPass {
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
            vertex_buffers: Vec::new(),
            index_buffer: None,
            bound_union: Vec::new(),
        }
    }
}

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
                bound.extend(self.vertex_buffers.iter().flatten());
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

    fn count(&mut self, range: &Range<u32>, what: &str) -> Option<u32> {
        let count = range.end.checked_sub(range.start);
        if count.is_none() {
            self.encoder
                .fail_validation(&format!("{what} range is reversed"));
        }
        count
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
        self.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.commands
            .push(RenderCommand::SetMeshPipeline(pipeline.raw()));
        self.state.insert(RenderPassState::PIPELINE_BOUND);
        self.expected = pipeline.interface().resources.expected();
    }

    pub fn draw_mesh_tasks(&mut self, x: u32, y: u32, z: u32) {
        if !self.require_pipeline("draw_mesh_tasks") {
            return;
        }
        self.consume_declared_uses(DrawKind::Mesh);
        self.commands.push(RenderCommand::DispatchMesh { x, y, z });
    }

    /// Set push constants (user words); empty records nothing. At most 8
    /// words; more is a validation error at [`CommandEncoder::finish`].
    pub fn set_push_constants(&mut self, words: &[u32]) {
        if !self.require_pipeline("set_push_constants") {
            return;
        }
        self.bind(&[], words);
    }

    /// Set resources and user words; `resources` maps to declared slots in order.
    ///
    /// More than 8 user words, and foreign, kind-mismatched, or expired ids,
    /// are validation errors returned by
    /// [`CommandEncoder::finish`](super::CommandEncoder::finish).
    pub fn set_bindings(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.require_pipeline("set_bindings") {
            return;
        }
        self.bind(resources, words);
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

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &Buffer, offset: u64) {
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 0);
        if !self.encoder.check(in_range) {
            return;
        }
        self.encoder.hold(buffer.keepalive());
        if self.encoder.validate_declares
            && let Ok(index) = usize::try_from(slot)
        {
            if self.vertex_buffers.len() <= index {
                self.vertex_buffers.resize(index + 1, None);
            }
            if let Some(entry) = self.vertex_buffers.get_mut(index) {
                *entry = Some(BarrierResource::Buffer(buffer.raw()));
            }
        }
        self.commands.push(RenderCommand::SetVertexBuffer {
            slot,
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
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        if !self.require_pipeline("draw") {
            return;
        }
        if let (Some(vertex_count), Some(instance_count)) = (
            self.count(&vertices, "vertex"),
            self.count(&instances, "instance"),
        ) {
            self.consume_declared_uses(DrawKind::Draw);
            self.commands.push(RenderCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex: vertices.start,
                first_instance: instances.start,
            });
        }
    }

    /// Indexed draw.
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        if !self.require_pipeline("draw_indexed") {
            return;
        }
        if let (Some(index_count), Some(instance_count)) = (
            self.count(&indices, "index"),
            self.count(&instances, "instance"),
        ) {
            self.consume_declared_uses(DrawKind::Indexed);
            self.commands.push(RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index: indices.start,
                base_vertex,
                first_instance: instances.start,
            });
        }
    }
}

impl Drop for RenderPass<'_> {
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
        if !self.state.contains(RenderPassState::VALID) {
            return;
        }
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
            target: self.target,
            colors: std::mem::take(&mut self.colors),
            attachments: std::mem::take(&mut self.attachments),
            depth_attachment,
            commands,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Access, Usage};
    use super::*;
    use crate::api::{
        ComputePipeline, ComputePipelineDesc, Device, Queue, RenderPipelineDesc, RenderTargetDesc,
        Result, ShaderDesc, Texture, TextureDesc,
    };
    use crate::backend::BarrierResource;
    use crate::types::{
        Color, ColorTargetState, DepthFormat, DepthStencilState, PrimitiveTopology, ResourceAccess,
        SampleCount, TextureFlags, TextureFormat, TextureKind, VertexBufferLayout,
    };

    struct Fixture {
        device: Device,
        queue: Queue,
        target: RenderTarget,
        render_pipeline: RenderPipeline,
        compute_pipeline: ComputePipeline,
    }

    fn make_fixture() -> Result<Fixture> {
        make_fixture_with(crate::validation_env::Validation::from_env())
    }

    fn make_fixture_with(validation: crate::validation_env::Validation) -> Result<Fixture> {
        let (device, queue) =
            Device::new((*crate::test_support::mock_runtime_with_validation(validation)).clone())?;
        let target = device.create_render_target(&RenderTargetDesc {
            width: 8,
            height: 8,
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth: None,
            sample_count: SampleCount::X1,
        })?;
        let shader = device.create_shader(&ShaderDesc {
            label: None,
            source: crate::shaders::TRIANGLE,
            gpu_types: &[],
        })?;
        let render_pipeline = device.create_render_pipeline(&RenderPipelineDesc {
            vertex: &shader,
            fragment: &shader,
            vertex_layout: VertexBufferLayout::empty(),
            topology: PrimitiveTopology::TriangleList,
            targets: &[ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                ..Default::default()
            }],
            depth_stencil: None,
            sample_count: SampleCount::X1,
        })?;
        // Pipeline matching the sampled id kind (Texture); mip generation
        // (StorageImage x2) would now fail kind validation.
        let compute_shader = device.create_shader(&ShaderDesc {
            label: None,
            source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                     void cs_main(Interpolated<float4> tex, ThreadId id) {}",
            gpu_types: &[],
        })?;
        let compute_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: None,
            shader: &compute_shader,
        })?;
        Ok(Fixture {
            device,
            queue,
            target,
            render_pipeline,
            compute_pipeline,
        })
    }

    fn texture(device: &Device) -> Result<Texture> {
        device.create_texture(&TextureDesc {
            label: None,
            width: 8,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::empty(),
            mip_levels: 1,
        })
    }

    impl Fixture {
        /// Record a one-draw pass, optionally declaring/binding sampled use.
        fn record_draw(
            &self,
            encoder: &mut CommandEncoder,
            declared: Option<&Texture>,
            bound: Option<&Texture>,
        ) {
            let colors = [ColorAttachment {
                target: &self.target,
                index: 0,
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            }];
            let desc = RenderPassDesc {
                label: None,
                colors: &colors,
                depth_clear: None,
            };
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&self.render_pipeline);
            if let Some(texture) = declared {
                pass.declare_uses(&[ResourceUse::texture(texture, Access::Read)]);
            }
            if let Some(texture) = bound {
                let id = texture
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("sampled bindless id");
                pass.set_bindings(&[id], &[]);
            }
            pass.draw(0..3, 0..1);
        }

        fn record_dispatch(
            &self,
            encoder: &mut CommandEncoder,
            declared: Option<(&Texture, Access)>,
            bound: Option<&Texture>,
        ) {
            let mut pass = encoder.begin_compute_pass(None);
            pass.set_pipeline(&self.compute_pipeline);
            if let Some((texture, access)) = declared {
                pass.declare_uses(&[ResourceUse::texture(texture, access)]);
            }
            if let Some(texture) = bound {
                let id = texture
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("sampled bindless id");
                pass.set_bindings(&[id], &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    #[test]
    fn user_words_over_limit_are_validation_errors() -> Result<()> {
        let fixture = make_fixture()?;
        let record = |words: &[u32], push_only: bool| -> Result<crate::api::CommandBuffer> {
            let mut encoder = fixture.device.create_command_encoder(None);
            {
                let colors = [ColorAttachment {
                    target: &fixture.target,
                    index: 0,
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                }];
                let desc = RenderPassDesc {
                    label: None,
                    colors: &colors,
                    depth_clear: None,
                };
                let mut pass = encoder.begin_render_pass(&desc);
                pass.set_pipeline(&fixture.render_pipeline);
                if push_only {
                    pass.set_push_constants(words);
                } else {
                    pass.set_bindings(&[], words);
                }
                pass.draw(0..3, 0..1);
            }
            encoder.finish()
        };
        let limit = crate::backend::shared::MAX_USER_SLOTS;
        record(&vec![0; limit], false)?;
        record(&vec![0; limit], true)?;
        for push_only in [false, true] {
            let error = record(&vec![0; limit + 1], push_only)
                .err()
                .expect("user-word overflow must be rejected, not dropped");
            assert!(
                error.to_string().contains("set_bindings uses 9 user words"),
                "unexpected error: {error}"
            );
        }
        Ok(())
    }

    #[test]
    fn declare_uses_emits_marker_before_segment_with_attachments() -> Result<()> {
        let fixture = make_fixture()?;
        let sampled = texture(&fixture.device)?;
        let attachment = fixture.target.texture(0)?;

        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
        let recorded = encoder.finish()?;
        assert!(matches!(
            recorded.commands.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::DeclaredUses(uses)),
                GraphCommand::Render { attachments, .. },
            ] if uses.len() == 1
                && uses[0].resource == BarrierResource::Texture(sampled.raw())
                && uses[0].usage
                    == (Usage {
                        access: Access::READ | Access::SAMPLED,
                        stage: Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
                    })
                && attachments.as_slice() == [attachment.raw()]
        ));

        // Unconsumed declarations error at finish.
        let mut encoder = fixture.device.create_command_encoder(None);
        {
            let colors = [ColorAttachment {
                target: &fixture.target,
                index: 0,
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            }];
            let desc = RenderPassDesc {
                label: None,
                colors: &colors,
                depth_clear: None,
            };
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&fixture.render_pipeline);
            pass.declare_uses(&[ResourceUse::texture(&sampled, Access::Read)]);
        }
        assert!(encoder.finish().is_err());
        Ok(())
    }

    #[test]
    fn declare_miss_partial_declaration_is_validation_error() -> Result<()> {
        use crate::validation_env::Validation;
        // Bound sampled texture missing from the declarations.
        let fixture = make_fixture_with(Validation::DECLARE)?;
        let sampled = texture(&fixture.device)?;
        let other = texture(&fixture.device)?;
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, Some(&other), Some(&sampled));
        let error = encoder
            .finish()
            .err()
            .expect("partial declaration must be rejected");
        assert!(
            error
                .to_string()
                .contains("was not declared via declare_uses"),
            "unexpected error: {error}"
        );

        // Declaring the bound texture records cleanly.
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
        encoder.finish()?;

        // Validation off: the same partial declaration records cleanly.
        let fixture = make_fixture_with(Validation::empty())?;
        let sampled = texture(&fixture.device)?;
        let other = texture(&fixture.device)?;
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, Some(&other), Some(&sampled));
        encoder.finish()?;
        Ok(())
    }

    #[test]
    fn declare_miss_render_checks_pass_union() -> Result<()> {
        use crate::validation_env::Validation;
        let fixture = make_fixture_with(Validation::DECLARE)?;
        let sampled = texture(&fixture.device)?;
        let other = texture(&fixture.device)?;
        // Two draws binding sampled then other; the second declares only
        // sampled. Covered iff the first draw also declared other, since
        // declarations hoist and union over the pass.
        let record = |declare_other_first: bool| -> Result<crate::api::CommandBuffer> {
            let mut encoder = fixture.device.create_command_encoder(None);
            {
                let colors = [ColorAttachment {
                    target: &fixture.target,
                    index: 0,
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                }];
                let desc = RenderPassDesc {
                    label: None,
                    colors: &colors,
                    depth_clear: None,
                };
                let mut pass = encoder.begin_render_pass(&desc);
                pass.set_pipeline(&fixture.render_pipeline);
                let mut uses = vec![ResourceUse::texture(&sampled, Access::Read)];
                if declare_other_first {
                    uses.push(ResourceUse::texture(&other, Access::Read));
                }
                pass.declare_uses(&uses);
                let id = sampled
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("sampled bindless id");
                pass.set_bindings(&[id], &[]);
                pass.draw(0..3, 0..1);
                pass.declare_uses(&[ResourceUse::texture(&sampled, Access::Read)]);
                let id = other
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("other bindless id");
                pass.set_bindings(&[id], &[]);
                pass.draw(0..3, 0..1);
            }
            encoder.finish()
        };
        record(true)?;
        assert!(record(false).is_err());
        Ok(())
    }

    #[test]
    fn submit_render_then_compute_sampled_read_derives_barrier() -> Result<()> {
        let fixture = make_fixture()?;
        let attachment = fixture.target.texture(0)?;

        // Declared read after attachment write needs no explicit barrier.
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, None, None);
        fixture.record_dispatch(
            &mut encoder,
            Some((&attachment, Access::READ | Access::SAMPLED)),
            Some(&attachment),
        );
        fixture.queue.submit([encoder.finish()?])?;
        Ok(())
    }

    #[test]
    fn submit_compute_write_then_render_declared_read_derives_barrier() -> Result<()> {
        let fixture = make_fixture()?;
        let sampled = texture(&fixture.device)?;

        // Compute write -> render declared read -> compute declared read.
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_dispatch(&mut encoder, Some((&sampled, Access::Write)), None);
        fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
        fixture.record_dispatch(
            &mut encoder,
            Some((&sampled, Access::READ | Access::SAMPLED)),
            Some(&sampled),
        );
        fixture.queue.submit([encoder.finish()?])?;
        Ok(())
    }

    #[test]
    fn submit_missing_declaration_is_rejected_by_mock_validation() -> Result<()> {
        // Sampling an attachment with no declaration/barrier is rejected.
        let fixture = make_fixture()?;
        let attachment = fixture.target.texture(0)?;
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, None, None);
        fixture.record_dispatch(&mut encoder, None, Some(&attachment));
        assert!(fixture.queue.submit([encoder.finish()?]).is_err());

        // Binding after compute write without declaring is also rejected.
        let fixture = make_fixture()?;
        let sampled = texture(&fixture.device)?;
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_dispatch(&mut encoder, Some((&sampled, Access::Write)), None);
        fixture.record_draw(&mut encoder, None, Some(&sampled));
        assert!(fixture.queue.submit([encoder.finish()?]).is_err());
        Ok(())
    }

    /// Depth target plus depth-writing and non-writing pipelines.
    fn depth_fixture() -> Result<(Device, Queue, RenderTarget, RenderPipeline, RenderPipeline)> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let target = device.create_render_target(&RenderTargetDesc {
            width: 8,
            height: 8,
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth: Some(DepthFormat::Depth32Float),
            sample_count: SampleCount::X1,
        })?;
        let shader = device.create_shader(&ShaderDesc {
            label: None,
            source: crate::shaders::TRIANGLE,
            gpu_types: &[],
        })?;
        let pipeline = |depth_write_enabled: bool| {
            device.create_render_pipeline(&RenderPipelineDesc {
                vertex: &shader,
                fragment: &shader,
                vertex_layout: VertexBufferLayout::empty(),
                topology: PrimitiveTopology::TriangleList,
                targets: &[ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    ..Default::default()
                }],
                depth_stencil: Some(DepthStencilState {
                    format: DepthFormat::Depth32Float,
                    depth_write_enabled,
                    ..Default::default()
                }),
                sample_count: SampleCount::X1,
            })
        };
        let writing = pipeline(true)?;
        let read_only = pipeline(false)?;
        Ok((device, queue, target, writing, read_only))
    }

    fn record_depth_pass(
        device: &Device,
        target: &RenderTarget,
        pipeline: &RenderPipeline,
        depth_clear: Option<f32>,
    ) -> Result<Option<Usage>> {
        let colors = [ColorAttachment {
            target,
            index: 0,
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        }];
        let desc = RenderPassDesc {
            label: None,
            colors: &colors,
            depth_clear,
        };
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
        }
        let recorded = encoder.finish()?;
        match recorded.commands.as_slice() {
            [
                GraphCommand::Render {
                    depth_attachment, ..
                },
            ] => Ok(*depth_attachment),
            other => panic!("expected one render segment, got {other:?}"),
        }
    }

    #[test]
    fn depth_attachment_usage_follows_clear_and_depth_write() -> Result<()> {
        let (device, _queue, target, writing, read_only) = depth_fixture()?;
        // Clear/write combinations are writes.
        assert_eq!(
            record_depth_pass(&device, &target, &writing, Some(1.0))?,
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        assert_eq!(
            record_depth_pass(&device, &target, &writing, None)?,
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        assert_eq!(
            record_depth_pass(&device, &target, &read_only, Some(1.0))?,
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        // Load plus depth test only is a read.
        assert_eq!(
            record_depth_pass(&device, &target, &read_only, None)?,
            Some(Usage::DEPTH_ATTACHMENT_READ)
        );
        // No depth target records nothing.
        let fixture = make_fixture()?;
        assert_eq!(
            record_depth_pass(
                &fixture.device,
                &fixture.target,
                &fixture.render_pipeline,
                Some(1.0)
            )?,
            None
        );
        Ok(())
    }

    #[test]
    fn submit_depth_pass_tracks_and_forgets_on_target_drop() -> Result<()> {
        let (device, queue, target, writing, _read_only) = depth_fixture()?;
        let depth = BarrierResource::DepthAttachment(target.raw());
        let colors = [ColorAttachment {
            target: &target,
            index: 0,
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        }];
        let desc = RenderPassDesc {
            label: None,
            colors: &colors,
            depth_clear: Some(1.0),
        };
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&writing);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()?])?;
        assert_eq!(
            queue.context().lock_usage_tracker().synced_usage(&depth),
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        drop(target);
        assert_eq!(
            queue.context().lock_usage_tracker().synced_usage(&depth),
            None,
            "target drop must forget the depth attachment usage"
        );
        Ok(())
    }

    #[test]
    fn declare_own_color_attachment_sampled_is_feedback_loop() -> Result<()> {
        let fixture = make_fixture()?;
        let attachment = fixture.target.texture(0)?;
        let colors = [ColorAttachment {
            target: &fixture.target,
            index: 0,
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        }];
        let desc = RenderPassDesc {
            label: None,
            colors: &colors,
            depth_clear: None,
        };
        let mut encoder = fixture.device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&fixture.render_pipeline);
            pass.declare_uses(&[ResourceUse::texture(&attachment, Access::Read)]);
            pass.draw(0..3, 0..1);
        }
        assert!(encoder.finish().is_err());
        Ok(())
    }
}

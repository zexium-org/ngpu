//! Order-preserving command recording; no analysis, hashing, or barrier
//! inference. The first invalid recording is kept and returned by
//! [`CommandEncoder::finish`].

use super::Result;
use super::frame::FrameSlice;
use super::pipeline::{
    ComputePipeline, ComputePipelineDesc, ExpectedCategories, RayTracingPipeline,
};
use super::resource::{BindlessId, Buffer, Texture, TextureDataLayout, TextureLease};
use crate::backend::{
    BarrierResource, DeclaredUse, GpuCommand, GraphCommand, TextureRegion, coalesce_barriers,
};
pub use crate::barrier::{Access, Stage, Usage};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::types::{ResourceAccess, ResourceCategory, TextureKind};
use crate::use_stamp::StampGuard;
use std::any::Any;
use std::sync::{Arc, OnceLock};

mod accel;
#[cfg(feature = "graphics")]
mod render_pass;

pub use accel::AccelBuild;
#[cfg(feature = "graphics")]
pub use render_pass::{ColorAttachment, RenderPass, RenderPassDesc};

/// Keeps resources referenced by recorded commands alive until submission.
pub(super) type Keepalive = Arc<dyn Any + Send + Sync>;

/// Explicit resource barrier.
pub enum ResourceBarrier<'a> {
    Buffer {
        buffer: &'a Buffer,
        /// Use before the barrier.
        before: Usage,
        /// Use after the barrier.
        after: Usage,
    },
    Texture {
        texture: &'a Texture,
        /// Use before the barrier.
        before: Usage,
        /// Use after the barrier.
        after: Usage,
    },
}

/// Declared resource use of a dispatch/trace/draw.
///
/// Via `declare_uses`, the queue derives barriers at submit (before
/// render-pass begin). `access` may give direction only; kind is inferred
/// from stage/resource, or specify e.g. `Access::READ | Access::SAMPLED`.
///
/// With `NGPU_VALIDATION=declare` (or `all`), a dispatch/trace/draw that
/// declares some but not all bound resources is a validation error: barriers
/// derive only for declared resources, so the rest would race unsynchronized.
/// The bound set is the latest `set_bindings` (plus vertex/index/indirect
/// buffers); render passes check the union over the pass, matching how their
/// declarations hoist. Declaring nothing stays legal (explicit-barrier
/// style), as do samplers and acceleration structures, which cannot be
/// declared. Off, the check costs one flag test per bind/dispatch and
/// tracks nothing.
pub enum ResourceUse<'a> {
    Buffer {
        buffer: &'a Buffer,
        /// Access direction, optionally with kind.
        access: Access,
    },
    Texture {
        texture: &'a Texture,
        /// Access direction, optionally with kind.
        access: Access,
    },
}

impl<'a> ResourceUse<'a> {
    #[must_use]
    pub const fn buffer(buffer: &'a Buffer, access: Access) -> Self {
        Self::Buffer { buffer, access }
    }

    #[must_use]
    pub const fn texture(texture: &'a Texture, access: Access) -> Self {
        Self::Texture { texture, access }
    }
}

/// Rectangle for texture-to-texture copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureCopyRegion {
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub width: u32,
    pub height: u32,
}

/// Command encoder; [`Self::finish`] yields a [`CommandBuffer`].
pub struct CommandEncoder {
    runtime: Runtime,
    commands: Vec<GraphCommand>,
    keepalive: Vec<Keepalive>,
    leases: Vec<Arc<TextureLease>>,
    stamps: Vec<StampGuard>,
    error: Option<NgpuError>,
    mip_pipeline: Arc<OnceLock<ComputePipeline>>,
    /// Declared uses consumed by the next dispatch/trace.
    declared_uses: Vec<DeclaredUse>,
    /// `Validation::DECLARE` at creation; gates all bound-resource tracking.
    validate_declares: bool,
    /// Resources of the latest non-empty `set_bindings`, for declare-miss
    /// validation. Empty unless `validate_declares`.
    bound_resources: Vec<BarrierResource>,
}

/// First bound resource absent from `declared`, if any. No declarations at
/// all is explicit-barrier style, not a miss.
fn declare_miss(bound: &[BarrierResource], declared: &[DeclaredUse]) -> Option<BarrierResource> {
    if declared.is_empty() {
        return None;
    }
    bound
        .iter()
        .find(|resource| !declared.iter().any(|use_| use_.resource == **resource))
        .copied()
}

fn declare_miss_message(resource: BarrierResource, operation: &str) -> String {
    let (kind, handle) = match resource {
        BarrierResource::Buffer(handle) => ("buffer", handle),
        BarrierResource::Texture(handle) => ("texture", handle),
        BarrierResource::DepthAttachment(handle) => ("depth attachment", handle),
    };
    format!(
        "bound {kind} {handle} was not declared via declare_uses for this {operation}; \
         barriers are derived only for declared resources"
    )
}

/// Recorded commands ready to submit.
pub struct CommandBuffer {
    pub(super) runtime: Runtime,
    pub(super) commands: Vec<GraphCommand>,
    pub(super) leases: Vec<Arc<TextureLease>>,
    pub(super) stamps: Vec<StampGuard>,
    /// Retained by `Queue::submit` until derivation and submission finish,
    /// so a dropped resource is not destroy-requested (tracker-forgotten)
    /// before the referencing submission is derived.
    pub(super) keepalive: Vec<Keepalive>,
}

impl CommandEncoder {
    pub(super) fn new(
        runtime: &Runtime,
        label: Option<&str>,
        mip_pipeline: Arc<OnceLock<ComputePipeline>>,
    ) -> Self {
        tracing::trace!(?label, "begin command encoder");
        Self {
            runtime: runtime.clone(),
            commands: Vec::new(),
            keepalive: Vec::new(),
            leases: Vec::new(),
            stamps: Vec::new(),
            error: None,
            mip_pipeline,
            declared_uses: Vec::new(),
            validate_declares: runtime
                .validation()
                .contains(crate::validation_env::Validation::DECLARE),
            bound_resources: Vec::new(),
        }
    }

    fn push(&mut self, command: GpuCommand) {
        self.commands.push(GraphCommand::Compute(command));
    }

    fn hold(&mut self, resource: Keepalive) {
        self.keepalive.push(resource);
    }

    fn check(&mut self, outcome: Result<()>) -> bool {
        match outcome {
            Ok(()) => true,
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    fn fail(&mut self, error: NgpuError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    fn fail_validation(&mut self, message: &str) {
        self.fail(NgpuError::Validation(message.to_owned()));
    }

    pub(super) fn check_buffer(&mut self, buffer: &Buffer) -> bool {
        let outcome = buffer.check_runtime(&self.runtime);
        self.check(outcome)
    }

    pub(super) fn check_texture(&mut self, texture: &Texture) -> bool {
        let outcome = texture.check_runtime(&self.runtime);
        if !self.check(outcome) {
            return false;
        }
        if let Some(lease) = texture.lease() {
            self.hold_lease(lease);
        }
        if let Some(guard) = texture.stamp_guard() {
            self.add_stamp(guard);
        }
        true
    }

    fn add_stamp(&mut self, guard: StampGuard) {
        if !self.stamps.iter().any(|held| held.same_stamp(&guard)) {
            self.stamps.push(guard);
        }
    }

    /// Declare that this recording references `slice`.
    ///
    /// Declared recordings block frame-slot reuse until submission completes (also
    /// while neither submitted nor dropped); undeclared references are unprotected.
    pub fn use_frame_slice(&mut self, slice: &FrameSlice<'_>) {
        if self.check_buffer(slice.buffer()) {
            self.hold(slice.buffer().keepalive());
            self.add_stamp(slice.stamp_guard());
        }
    }

    /// Add a lease to submit-time revalidation (deduplicated).
    pub(super) fn hold_lease(&mut self, lease: Arc<TextureLease>) {
        if !self.leases.iter().any(|held| Arc::ptr_eq(held, &lease)) {
            self.leases.push(lease);
        }
    }

    /// Validate `resources` and record the binding.
    ///
    /// Foreign-device, kind-mismatched, or expired surface ids are validation errors
    /// and record nothing. Unknown/out-of-range slots skip kind validation; device and
    /// expiry are always validated.
    pub(super) fn validate_bindings(
        &mut self,
        resources: &[BindlessId],
        expected: &[Option<(ResourceCategory, crate::types::ResourceAccess)>],
    ) -> bool {
        for (slot, id) in resources.iter().enumerate() {
            let expected = expected.get(slot).copied().flatten();
            match id.validate(&self.runtime, slot, expected) {
                Ok(Some(lease)) => self.hold_lease(lease),
                Ok(None) => {}
                Err(error) => {
                    self.fail(error);
                    return false;
                }
            }
        }
        true
    }

    /// Reject user words past the fixed push-constant slots; recording
    /// nothing and failing at [`CommandEncoder::finish`], like other
    /// binding validation. Shared by compute, ray-tracing, and render binds.
    fn check_user_words(&mut self, words: &[u32]) -> bool {
        let outcome = crate::backend::shared::check_user_word_count(words.len(), "set_bindings");
        self.check(outcome)
    }

    fn bind(
        &mut self,
        resources: &[BindlessId],
        words: &[u32],
        expected: &[Option<(ResourceCategory, crate::types::ResourceAccess)>],
    ) {
        if !self.check_user_words(words) || !self.validate_bindings(resources, expected) {
            return;
        }
        self.track_bound(resources);
        if !resources.is_empty() || !words.is_empty() {
            self.push(GpuCommand::BindResourcesRaw {
                indices: resources.iter().map(|id| id.get()).collect(),
                user: words.to_vec(),
                frame_table_base: 0,
            });
        }
    }

    /// Resources behind `resources`, for declare-miss validation. Callers
    /// gate on `validate_declares`; samplers/accel resolve to nothing.
    pub(super) fn resolve_bound(&self, resources: &[BindlessId]) -> Vec<BarrierResource> {
        let slots: Vec<_> = resources
            .iter()
            .map(|id| (id.category(), id.get()))
            .collect();
        self.runtime.bindless_resources(&slots)
    }

    /// Remember the latest binding set for declare-miss validation.
    /// Words-only binds (push constants) keep the previous set.
    fn track_bound(&mut self, resources: &[BindlessId]) {
        if self.validate_declares && !resources.is_empty() {
            self.bound_resources = self.resolve_bound(resources);
        }
    }

    /// Flag a partial declaration: bound resources the staged declared uses
    /// do not cover. Render passes check against their own bound set.
    pub(super) fn check_declared_covers(
        &mut self,
        bound: &[BarrierResource],
        declared: &[DeclaredUse],
        operation: &str,
    ) {
        if self.validate_declares
            && let Some(missing) = declare_miss(bound, declared)
        {
            self.fail_validation(&declare_miss_message(missing, operation));
        }
    }

    /// `extra` is a resource the operation reads outside `set_bindings`
    /// (the indirect-arguments buffer).
    fn check_dispatch_declares(&mut self, operation: &str, extra: Option<BarrierResource>) {
        if !self.validate_declares {
            return;
        }
        // The bound set persists across dispatches until the next non-empty
        // `set_bindings`, matching recorded binding state.
        let mut bound = self.bound_resources.clone();
        bound.extend(extra);
        let missing = declare_miss(&bound, &self.declared_uses);
        if let Some(missing) = missing {
            self.fail_validation(&declare_miss_message(missing, operation));
        }
    }

    /// Begin a compute pass.
    pub fn begin_compute_pass(&mut self, label: Option<&str>) -> ComputePass<'_> {
        tracing::trace!(?label, "begin compute pass");
        ComputePass {
            encoder: self,
            pipeline_bound: false,
            expected: Arc::from([]),
        }
    }

    /// Begin a ray-tracing pass.
    pub fn begin_ray_tracing_pass(&mut self, label: Option<&str>) -> RayTracingPass<'_> {
        tracing::trace!(?label, "begin ray tracing pass");
        RayTracingPass {
            encoder: self,
            pipeline_bound: false,
            expected: Arc::from([]),
        }
    }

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
    fn stage_declared_uses(&mut self, uses: &[ResourceUse<'_>], stage: Stage) {
        let mut staged = std::mem::take(&mut self.declared_uses);
        self.stage_declared_uses_into(&mut staged, uses, stage);
        self.declared_uses = staged;
    }

    /// Validate/resolve declared uses into `out`; render passes emit them
    /// as a pre-pass marker at finalization.
    pub(super) fn stage_declared_uses_into(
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
    fn flush_declared_uses(&mut self) {
        if !self.declared_uses.is_empty() {
            let uses = std::mem::take(&mut self.declared_uses);
            self.push(GpuCommand::DeclaredUses(uses));
        }
    }

    /// Copy buffer to buffer.
    pub fn copy_buffer_to_buffer(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        dst: &Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        if !self.check_buffer(src) || !self.check_buffer(dst) {
            return;
        }
        let in_range = src
            .check_range(src_offset, size)
            .and_then(|()| dst.check_range(dst_offset, size));
        if !self.check(in_range) {
            return;
        }
        if size == 0 {
            self.fail_validation("copy_buffer_to_buffer size must be non-zero");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.raw(),
            src_offset,
            dst: dst.raw(),
            dst_offset,
            size,
        });
    }

    /// Zero a buffer range with the backend's native fill.
    ///
    /// `size: None` clears to the end of the buffer. `offset` and the
    /// resolved size must be multiples of 4 (the Vulkan fill granularity);
    /// a zero size is invalid. Synchronization is implicit: the clear is
    /// tracked as a copy write, so a following dispatch only needs its
    /// usual `declare_uses` and no explicit barrier.
    pub fn clear_buffer(&mut self, buffer: &Buffer, offset: u64, size: Option<u64>) {
        if !self.check_buffer(buffer) {
            return;
        }
        let size = size.unwrap_or_else(|| buffer.size().saturating_sub(offset));
        if size == 0 {
            self.fail_validation("clear_buffer size must be non-zero");
            return;
        }
        if !offset.is_multiple_of(4) || !size.is_multiple_of(4) {
            self.fail_validation("clear_buffer offset and size must be multiples of 4");
            return;
        }
        if !self.check(buffer.check_range(offset, size)) {
            return;
        }
        self.hold(buffer.keepalive());
        self.push(GpuCommand::ClearBuffer {
            buffer: buffer.raw(),
            offset,
            size,
        });
    }

    /// Copy a tightly packed buffer into a texture rectangle.
    pub fn copy_buffer_to_texture(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        dst: &Texture,
        region: &TextureDataLayout,
    ) {
        if !self.check_buffer(src) || !self.check_texture(dst) {
            return;
        }
        let valid = dst
            .check_region(region)
            .and_then(|()| src.check_range(src_offset, dst.region_bytes(region)));
        if !self.check(valid) {
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyBufferToTexture {
            src: src.raw(),
            src_offset,
            src_row_pitch: 0,
            dst: dst.raw(),
            region: region.into(),
        });
    }

    /// Copy texture to texture; same-texture copies are invalid.
    pub fn copy_texture_to_texture(
        &mut self,
        src: &Texture,
        dst: &Texture,
        region: &TextureCopyRegion,
    ) {
        if !self.check_texture(src) || !self.check_texture(dst) {
            return;
        }
        let src_rect = TextureDataLayout {
            mip_level: 0,
            x: region.src_x,
            y: region.src_y,
            width: region.width,
            height: region.height,
        };
        let dst_rect = TextureDataLayout {
            mip_level: 0,
            x: region.dst_x,
            y: region.dst_y,
            width: region.width,
            height: region.height,
        };
        let valid = src
            .check_region(&src_rect)
            .and_then(|()| dst.check_region(&dst_rect));
        if !self.check(valid) {
            return;
        }
        if src.raw() == dst.raw() {
            self.fail_validation("copy_texture_to_texture requires distinct textures");
            return;
        }
        if src.format() != dst.format() {
            self.fail_validation("copy_texture_to_texture requires equal formats");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyTextureRegion {
            src: src.raw(),
            src_region: TextureRegion::base_level(
                region.src_x,
                region.src_y,
                region.width,
                region.height,
            ),
            dst: dst.raw(),
            dst_region: TextureRegion::base_level(
                region.dst_x,
                region.dst_y,
                region.width,
                region.height,
            ),
        });
    }

    /// Generate all mip levels from mip 0 by 2x2 box averaging (Slang compute, all
    /// backends).
    ///
    /// Target must be `Direct`/`DirectInterpolated`; barriers between levels are
    /// automatic, odd edges clamp to the last texel. Readers afterwards must insert
    /// their own barrier.
    pub fn generate_mipmaps(&mut self, texture: &Texture) {
        if !self.check_texture(texture) {
            return;
        }
        if !matches!(
            texture.kind(),
            TextureKind::Direct | TextureKind::DirectInterpolated
        ) {
            self.fail_validation(
                "generate_mipmaps requires a Direct or DirectInterpolated texture",
            );
            return;
        }
        if texture.mip_levels() < 2 {
            return;
        }
        let pipeline = match self.mip_pipeline() {
            Ok(pipeline) => pipeline,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        self.hold(texture.keepalive());
        for level in 1..texture.mip_levels() {
            let slots = (
                texture.bindless_id(ResourceAccess::ReadWrite, level - 1),
                texture.bindless_id(ResourceAccess::Write, level),
                texture.mip_extent(level),
            );
            let (Some(src), Some(dst), Some((width, height))) = slots else {
                self.fail_validation(
                    "generate_mipmaps: texture lacks a storage slot for a mip level",
                );
                return;
            };
            // Both mip operands are storage and the barrier is whole-texture, so
            // `after` must stay Write; Compute/Read would move the texture to a
            // sampled layout (DX12 SRV) just before the UAV dispatch writes dst.
            self.barrier(&[ResourceBarrier::Texture {
                texture,
                before: Usage::COMPUTE_STORAGE_WRITE,
                after: Usage::COMPUTE_STORAGE_WRITE,
            }]);
            let mut pass = self.begin_compute_pass(Some("generate_mipmaps"));
            pass.set_pipeline(&pipeline);
            pass.set_bindings(&[src, dst], &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
    }

    fn mip_pipeline(&self) -> Result<ComputePipeline> {
        if let Some(pipeline) = self.mip_pipeline.get() {
            return Ok(pipeline.clone());
        }
        let shader = crate::shader::ShaderModule::from_slang_with_gpu_types(
            &self.runtime,
            crate::shaders::GENERATE_MIPMAP,
            &[],
        )?;
        let created = ComputePipeline::create(
            &self.runtime,
            &ComputePipelineDesc {
                label: Some("generate_mipmap"),
                shader: &shader,
            },
        )?;
        Ok(self.mip_pipeline.get_or_init(|| created).clone())
    }

    /// Copy a completed render target to a texture; size and format must match.
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_to_texture(
        &mut self,
        src: &super::pipeline::RenderTarget,
        dst: &Texture,
    ) {
        if !self.check(src.check_runtime(&self.runtime)) || !self.check_texture(dst) {
            return;
        }
        if src.width() != dst.width()
            || src.height() != dst.height()
            || src.format() != dst.format()
        {
            self.fail_validation("copy_render_target_to_texture requires equal extent and format");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyRenderTarget {
            src: src.raw(),
            dst: dst.raw(),
        });
    }

    /// Record a texture copy to host-visible staging (for `ReadbackRing`).
    pub(crate) fn copy_texture_to_staging(
        &mut self,
        src: &Texture,
        staging: u64,
        layout: crate::texture::TextureCopyFootprint,
    ) {
        if !self.check_texture(src) {
            return;
        }
        self.hold(src.keepalive());
        self.push(GpuCommand::CopyTextureToReadback {
            src: src.raw(),
            dst: staging,
            layout,
        });
    }

    /// Record a buffer-range copy to host-visible staging (for
    /// `Queue::read_buffer`); caller validates the range.
    pub(super) fn copy_buffer_to_staging(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        staging: u64,
        size: u64,
    ) {
        if !self.check_buffer(src) {
            return;
        }
        self.hold(src.keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.raw(),
            src_offset,
            dst: staging,
            dst_offset: 0,
            size,
        });
    }

    /// Finish recording.
    ///
    /// # Errors
    /// Returns the first invalid recording detected, if any.
    pub fn finish(self) -> Result<CommandBuffer> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if !self.declared_uses.is_empty() {
            return Err(NgpuError::Validation(
                "declared uses were not consumed by a dispatch, trace, or draw".to_owned(),
            ));
        }
        for lease in &self.leases {
            lease.check()?;
        }
        Ok(CommandBuffer {
            runtime: self.runtime,
            commands: self.commands,
            leases: self.leases,
            stamps: self.stamps,
            keepalive: self.keepalive,
        })
    }
}

pub struct ComputePass<'a> {
    encoder: &'a mut CommandEncoder,
    pipeline_bound: bool,
    /// Expected kind per slot of the current pipeline.
    expected: ExpectedCategories,
}

impl ComputePass<'_> {
    /// Declare resources the next dispatch touches.
    ///
    /// The queue derives and inserts barriers just before it at submit. Consumed by the
    /// next dispatch (including indirect); unconsumed at [`CommandEncoder::finish`] is
    /// a validation error.
    pub fn declare_uses(&mut self, uses: &[ResourceUse<'_>]) {
        self.encoder.stage_declared_uses(uses, Stage::COMPUTE);
    }

    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        self.encoder.hold(pipeline.keepalive());
        self.encoder.push(GpuCommand::SetPipeline(pipeline.raw()));
        self.pipeline_bound = true;
        self.expected = pipeline.expected_categories();
    }

    /// Set push constants (user words, e.g. `BindlessId::get` values).
    /// Empty records nothing; persists until the next set. At most 8 words;
    /// more is a validation error returned by [`CommandEncoder::finish`].
    pub fn set_push_constants(&mut self, words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_push_constants before set_pipeline");
            return;
        }
        self.encoder.bind(&[], words, &[]);
    }

    /// Set resources and user words.
    ///
    /// `resources` maps to shader-declared slots in order; frame-table placement
    /// happens at submit. Both empty records nothing. More than 8 user words,
    /// and foreign, kind-mismatched, or expired ids, are validation errors
    /// returned by [`CommandEncoder::finish`].
    pub fn set_bindings(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_bindings before set_pipeline");
            return;
        }
        self.encoder.bind(resources, words, &self.expected);
    }

    /// Dispatch with explicit workgroup counts.
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("dispatch_workgroups before set_pipeline");
            return;
        }
        self.encoder.check_dispatch_declares("dispatch", None);
        self.encoder.flush_declared_uses();
        self.encoder.push(GpuCommand::Dispatch {
            label: None,
            workgroups_x: x,
            workgroups_y: y,
            workgroups_z: z,
        });
    }

    /// Dispatch with workgroup counts from 3x`u32` (x, y, z) in `buffer`.
    pub fn dispatch_workgroups_indirect(&mut self, buffer: &Buffer, offset: u64) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("dispatch_workgroups_indirect before set_pipeline");
            return;
        }
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 12);
        if !self.encoder.check(in_range) {
            return;
        }
        self.encoder.hold(buffer.keepalive());
        self.encoder
            .check_dispatch_declares("dispatch", Some(BarrierResource::Buffer(buffer.raw())));
        self.encoder.flush_declared_uses();
        self.encoder.push(GpuCommand::DispatchIndirect {
            label: None,
            buffer: buffer.raw(),
            offset,
        });
    }
}

pub struct RayTracingPass<'a> {
    encoder: &'a mut CommandEncoder,
    pipeline_bound: bool,
    /// Expected kind per slot of the current pipeline.
    expected: ExpectedCategories,
}

impl RayTracingPass<'_> {
    /// Declare resources the next trace touches.
    ///
    /// The queue derives and inserts barriers just before it at submit. Consumed by the
    /// next [`Self::trace_rays`]; unconsumed at [`CommandEncoder::finish`] is a
    /// validation error.
    pub fn declare_uses(&mut self, uses: &[ResourceUse<'_>]) {
        self.encoder.stage_declared_uses(uses, Stage::RAY_TRACING);
    }

    pub fn set_pipeline(&mut self, pipeline: &RayTracingPipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        self.encoder.hold(pipeline.keepalive());
        self.encoder
            .push(GpuCommand::SetRayTracingPipeline(pipeline.raw()));
        self.pipeline_bound = true;
        self.expected = pipeline.expected_categories();
    }

    /// Set push constants (user words). At most 8 words; more is a
    /// validation error returned by [`CommandEncoder::finish`].
    pub fn set_push_constants(&mut self, words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_push_constants before set_pipeline");
            return;
        }
        self.encoder.bind(&[], words, &[]);
    }

    /// Set resources and user words.
    ///
    /// `resources` maps to shader-declared slots in order; frame-table placement
    /// happens at submit. Both empty records nothing. More than 8 user words,
    /// and foreign, kind-mismatched, or expired ids, are validation errors
    /// returned by [`CommandEncoder::finish`].
    pub fn set_bindings(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_bindings before set_pipeline");
            return;
        }
        self.encoder.bind(resources, words, &self.expected);
    }

    /// `TraceRays` with ray counts (not workgroups).
    pub fn trace_rays(&mut self, width: u32, height: u32, depth: u32) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("trace_rays before set_pipeline");
            return;
        }
        self.encoder.check_dispatch_declares("trace", None);
        self.encoder.flush_declared_uses();
        self.encoder.push(GpuCommand::TraceRays {
            label: None,
            width,
            height,
            depth,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{BufferDesc, Device};
    use crate::types::{BufferFlags, BufferKind};

    fn device() -> Result<Device> {
        Ok(Device::new((*crate::test_support::mock_runtime()).clone())?.0)
    }

    fn buffer(device: &Device, size: u64) -> Result<Buffer> {
        device.create_buffer(&BufferDesc {
            label: None,
            size,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::COPY_SRC | BufferFlags::COPY_DST,
        })
    }

    #[test]
    fn records_in_order_and_defers_validation_errors() -> Result<()> {
        let device = device()?;
        let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);

        let mut encoder = device.create_command_encoder(None);
        encoder.copy_buffer_to_buffer(&a, 0, &b, 0, 64);
        encoder.barrier(&[ResourceBarrier::Buffer {
            buffer: &b,
            before: Usage {
                access: Access::Write,
                stage: Stage::Transfer,
            },
            after: Usage {
                access: Access::Read,
                stage: Stage::Compute,
            },
        }]);
        let recorded = encoder.finish()?;
        assert!(matches!(
            recorded.commands.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::CopyBuffer { size: 64, .. }),
                GraphCommand::Compute(GpuCommand::ResourceBarrier(_))
            ]
        ));

        let mut invalid = device.create_command_encoder(None);
        invalid.copy_buffer_to_buffer(&a, 32, &b, 0, 64);
        assert!(invalid.finish().is_err());
        Ok(())
    }

    #[test]
    fn clear_buffer_records_and_validates() -> Result<()> {
        let device = device()?;
        let a = buffer(&device, 64)?;

        let mut encoder = device.create_command_encoder(None);
        encoder.clear_buffer(&a, 16, None);
        encoder.clear_buffer(&a, 0, Some(8));
        let recorded = encoder.finish()?;
        assert!(matches!(
            recorded.commands.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::ClearBuffer {
                    offset: 16,
                    size: 48,
                    ..
                }),
                GraphCommand::Compute(GpuCommand::ClearBuffer {
                    offset: 0,
                    size: 8,
                    ..
                })
            ]
        ));

        for (offset, size) in [(2, Some(8)), (0, Some(6)), (0, Some(0)), (32, Some(64))] {
            let mut invalid = device.create_command_encoder(None);
            invalid.clear_buffer(&a, offset, size);
            assert!(invalid.finish().is_err(), "offset {offset} size {size:?}");
        }
        Ok(())
    }

    #[test]
    fn rejects_resources_and_submission_indices_from_another_device() -> Result<()> {
        let (device_a, queue_a) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let (device_b, queue_b) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let buffer_a = buffer(&device_a, 64)?;
        let buffer_b = buffer(&device_b, 64)?;

        assert!(queue_b.write_buffer(&buffer_a, 0, &[0; 4]).is_err());
        let mut encoder = device_b.create_command_encoder(None);
        encoder.copy_buffer_to_buffer(&buffer_a, 0, &buffer_b, 0, 64);
        assert!(encoder.finish().is_err());

        let index = queue_a.submit([])?;
        assert!(!queue_b.is_complete(index));
        assert!(
            queue_b
                .poll(crate::api::Maintain::WaitForSubmission(index))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn adjacent_barriers_coalesce_and_read_read_drops() -> Result<()> {
        let device = device()?;
        let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);
        let mut encoder = device.create_command_encoder(None);
        // Read->read with unchanged kind is dropped.
        encoder.barrier(&[ResourceBarrier::Buffer {
            buffer: &a,
            before: Usage::COMPUTE_STORAGE_READ,
            after: Usage::VERTEX_STORAGE_READ,
        }]);
        encoder.barrier(&[ResourceBarrier::Buffer {
            buffer: &a,
            before: Usage::COPY_WRITE,
            after: Usage::COMPUTE_STORAGE_READ,
        }]);
        // Adjacent barriers merge: oldest before, union after.
        encoder.barrier(&[
            ResourceBarrier::Buffer {
                buffer: &a,
                before: Usage::COMPUTE_STORAGE_READ,
                after: Usage::VERTEX_STORAGE_READ,
            },
            ResourceBarrier::Buffer {
                buffer: &b,
                before: Usage::COPY_WRITE,
                after: Usage::COMPUTE_STORAGE_WRITE,
            },
        ]);
        let recorded = encoder.finish()?;
        let [GraphCommand::Compute(GpuCommand::ResourceBarrier(barriers))] =
            recorded.commands.as_slice()
        else {
            panic!(
                "expected one coalesced barrier command: {:?}",
                recorded.commands.len()
            );
        };
        assert_eq!(barriers.len(), 2);
        assert_eq!(barriers[0].before, Usage::COPY_WRITE);
        assert_eq!(
            barriers[0].after,
            Usage::COMPUTE_STORAGE_READ.union(Usage::VERTEX_STORAGE_READ)
        );
        assert_eq!(barriers[1].after, Usage::COMPUTE_STORAGE_WRITE);

        // Invalid usage is a validation error.
        let mut invalid = device.create_command_encoder(None);
        invalid.barrier(&[ResourceBarrier::Buffer {
            buffer: &a,
            before: Usage {
                access: Access::READ | Access::WRITE | Access::SAMPLED,
                stage: Stage::COMPUTE,
            },
            after: Usage::COMPUTE_STORAGE_READ,
        }]);
        assert!(invalid.finish().is_err());
        Ok(())
    }

    #[test]
    fn declared_uses_emit_marker_before_dispatch() -> Result<()> {
        let device = device()?;
        let target = buffer(&device, 64)?;
        let shader = device.create_shader(&crate::api::ShaderDesc {
            label: None,
            source: crate::shaders::GENERATE_MIPMAP,
            gpu_types: &[],
        })?;
        let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: None,
            shader: &shader,
        })?;

        let mut encoder = device.create_command_encoder(None);
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(&pipeline);
        pass.declare_uses(&[ResourceUse::buffer(&target, Access::Write)]);
        pass.dispatch_workgroups(1, 1, 1);
        let _ = &pass;
        let recorded = encoder.finish()?;
        assert!(matches!(
            recorded.commands.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::SetPipeline(_)),
                GraphCommand::Compute(GpuCommand::DeclaredUses(uses)),
                GraphCommand::Compute(GpuCommand::Dispatch { .. }),
            ] if uses.len() == 1
                && uses[0].usage == Usage::COMPUTE_STORAGE_WRITE
        ));

        // Unconsumed declarations error at finish.
        let mut encoder = device.create_command_encoder(None);
        let mut pass = encoder.begin_compute_pass(None);
        pass.declare_uses(&[ResourceUse::buffer(&target, Access::Read)]);
        let _ = &pass;
        assert!(encoder.finish().is_err());
        Ok(())
    }

    fn mip_texture(device: &Device, kind: TextureKind, mip_levels: u32) -> Result<Texture> {
        device.create_texture(&crate::api::TextureDesc {
            label: None,
            width: 8,
            height: 4,
            format: crate::types::TextureFormat::Rgba8Unorm,
            kind,
            flags: crate::types::TextureFlags::empty(),
            mip_levels,
        })
    }

    #[test]
    fn generate_mipmaps_records_one_dispatch_and_barrier_per_level() -> Result<()> {
        let device = device()?;
        let texture = mip_texture(&device, TextureKind::Direct, 0)?;
        assert_eq!(texture.mip_levels(), 4);
        let mut encoder = device.create_command_encoder(None);
        encoder.generate_mipmaps(&texture);
        let recorded = encoder.finish()?;
        let count = |matches: fn(&GpuCommand) -> bool| {
            recorded
                .commands
                .iter()
                .filter(|command| matches!(command, GraphCommand::Compute(c) if matches(c)))
                .count()
        };
        assert_eq!(count(|c| matches!(c, GpuCommand::Dispatch { .. })), 3);
        assert_eq!(count(|c| matches!(c, GpuCommand::ResourceBarrier(_))), 3);
        // Barriers must keep storage-write state: a Compute/Read `after` would
        // move dst to a sampled layout (DX12 SRV) right before it is written.
        let compute_write = Usage::COMPUTE_STORAGE_WRITE;
        let mut barriers = 0;
        for command in &recorded.commands {
            let GraphCommand::Compute(GpuCommand::ResourceBarrier(list)) = command else {
                continue;
            };
            for barrier in list {
                assert_eq!(barrier.before, compute_write);
                assert_eq!(barrier.after, compute_write);
                barriers += 1;
            }
        }
        assert_eq!(barriers, 3);
        Ok(())
    }

    #[test]
    fn generate_mipmaps_rejects_sampled_only_and_skips_single_level() -> Result<()> {
        let device = device()?;
        let sampled = mip_texture(&device, TextureKind::Interpolated, 3)?;
        let mut encoder = device.create_command_encoder(None);
        encoder.generate_mipmaps(&sampled);
        assert!(encoder.finish().is_err());

        let single = mip_texture(&device, TextureKind::Direct, 1)?;
        let mut encoder = device.create_command_encoder(None);
        encoder.generate_mipmaps(&single);
        assert!(encoder.finish()?.commands.is_empty());
        Ok(())
    }

    #[test]
    fn texture_slots_are_per_mip_and_region_checks_use_mip_extent() -> Result<()> {
        let device = device()?;
        let texture = mip_texture(&device, TextureKind::DirectInterpolated, 3)?;
        let ids: Vec<_> = (0..3)
            .map(|mip| texture.bindless_id(ResourceAccess::Write, mip))
            .collect();
        assert!(ids.iter().all(Option::is_some));
        assert_eq!(
            ids.iter()
                .flatten()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            3
        );
        assert_eq!(texture.bindless_id(ResourceAccess::Write, 3), None);
        assert_ne!(texture.bindless_id(ResourceAccess::Read, 0), ids[0]);
        let layout = |mip_level, width| TextureDataLayout {
            mip_level,
            x: 0,
            y: 0,
            width,
            height: 1,
        };
        assert!(texture.check_region(&layout(1, 4)).is_ok());
        assert!(texture.check_region(&layout(1, 5)).is_err());
        assert!(texture.check_region(&layout(3, 1)).is_err());
        assert!(mip_texture(&device, TextureKind::Direct, 5).is_err());
        Ok(())
    }

    fn scattered_pipeline(device: &Device) -> Result<ComputePipeline> {
        let shader = device.create_shader(&crate::api::ShaderDesc {
            label: None,
            source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                     void cs_main(Scattered<uint> data, ThreadId id) {}",
            gpu_types: &[],
        })?;
        device.create_compute_pipeline(&ComputePipelineDesc {
            label: None,
            shader: &shader,
        })
    }

    fn record_binding(
        device: &Device,
        pipeline: &ComputePipeline,
        id: BindlessId,
    ) -> Result<CommandBuffer> {
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_compute_pass(None);
            pass.set_pipeline(pipeline);
            pass.set_bindings(&[id], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.finish()
    }

    #[test]
    fn set_bindings_accepts_valid_id_and_rejects_wrong_kind() -> Result<()> {
        let device = device()?;
        let pipeline = scattered_pipeline(&device)?;
        let scattered = buffer(&device, 64)?;
        let id = scattered
            .bindless_id(ResourceAccess::ReadWrite)
            .expect("scattered bindless id");
        assert_eq!(id.category(), ResourceCategory::Scattered);
        record_binding(&device, &pipeline, id)?;

        // Broadcast (CBV) into a Scattered slot is a kind mismatch.
        let broadcast = device.create_buffer(&BufferDesc {
            label: None,
            size: 64,
            kind: BufferKind::Broadcast,
            element_stride: None,
            flags: BufferFlags::empty(),
        })?;
        let wrong = broadcast
            .bindless_id(ResourceAccess::Read)
            .expect("broadcast bindless id");
        assert_eq!(wrong.category(), ResourceCategory::Broadcast);
        let error = record_binding(&device, &pipeline, wrong)
            .err()
            .expect("wrong-kind bindless id must be rejected");
        assert!(
            error.to_string().contains("kind mismatch"),
            "unexpected error: {error}"
        );

        // Read (SRV) id into a Scattered (UAV) slot: same category,
        // wrong descriptor kind; reads zeros on DX12/WARP.
        let srv = scattered
            .bindless_id(ResourceAccess::Read)
            .expect("scattered SRV bindless id");
        let error = record_binding(&device, &pipeline, srv)
            .err()
            .expect("SRV id in Scattered slot must be rejected");
        assert!(
            error.to_string().contains("access mismatch"),
            "unexpected error: {error}"
        );

        // Same for samplers.
        let sampler = device.create_sampler(&crate::types::SamplerDesc::default())?;
        let wrong = sampler.bindless_id().expect("sampler bindless id");
        assert!(record_binding(&device, &pipeline, wrong).is_err());
        Ok(())
    }

    fn device_with(validation: crate::validation_env::Validation) -> Result<Device> {
        Ok(
            Device::new((*crate::test_support::mock_runtime_with_validation(validation)).clone())?
                .0,
        )
    }

    #[test]
    fn declare_miss_partial_declaration_is_validation_error() -> Result<()> {
        use crate::validation_env::Validation;
        // Record one dispatch binding a+b, declaring the first `declared`.
        let record = |validation: Validation, declared: usize| -> Result<CommandBuffer> {
            let device = device_with(validation)?;
            let pipeline = scattered_pipeline(&device)?;
            let buffers = [buffer(&device, 64)?, buffer(&device, 64)?];
            let ids: Vec<_> = buffers
                .iter()
                .map(|buffer| {
                    buffer
                        .bindless_id(ResourceAccess::ReadWrite)
                        .expect("bindless id")
                })
                .collect();
            let mut encoder = device.create_command_encoder(None);
            {
                let mut pass = encoder.begin_compute_pass(None);
                pass.set_pipeline(&pipeline);
                pass.set_bindings(&ids, &[]);
                if declared > 0 {
                    let uses: Vec<_> = buffers
                        .iter()
                        .take(declared)
                        .map(|buffer| ResourceUse::buffer(buffer, Access::Write))
                        .collect();
                    pass.declare_uses(&uses);
                }
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.finish()
        };

        // Partial declaration: b is bound but undeclared, so no barrier
        // would be derived for it.
        let error = record(Validation::DECLARE, 1)
            .err()
            .expect("partial declaration must be rejected");
        assert!(
            error
                .to_string()
                .contains("was not declared via declare_uses"),
            "unexpected error: {error}"
        );
        // Full declaration, no declaration (explicit-barrier style), and
        // validation off all record cleanly.
        record(Validation::DECLARE, 2)?;
        record(Validation::DECLARE, 0)?;
        record(Validation::empty(), 1)?;
        Ok(())
    }

    #[test]
    fn declare_miss_bound_set_persists_across_dispatches() -> Result<()> {
        let device = device_with(crate::validation_env::Validation::DECLARE)?;
        let pipeline = scattered_pipeline(&device)?;
        let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);
        let ids = [
            a.bindless_id(ResourceAccess::ReadWrite)
                .expect("a bindless id"),
            b.bindless_id(ResourceAccess::ReadWrite)
                .expect("b bindless id"),
        ];
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_compute_pass(None);
            pass.set_pipeline(&pipeline);
            pass.set_bindings(&ids, &[]);
            pass.declare_uses(&[
                ResourceUse::buffer(&a, Access::Write),
                ResourceUse::buffer(&b, Access::Write),
            ]);
            pass.dispatch_workgroups(1, 1, 1);
            // Bindings persist; declaring only a for the second dispatch
            // leaves b undeclared.
            pass.declare_uses(&[ResourceUse::buffer(&a, Access::Write)]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        assert!(encoder.finish().is_err());
        Ok(())
    }

    #[test]
    fn declare_miss_indirect_buffer_must_be_declared() -> Result<()> {
        let device = device_with(crate::validation_env::Validation::DECLARE)?;
        let pipeline = scattered_pipeline(&device)?;
        let (data, args) = (buffer(&device, 64)?, buffer(&device, 64)?);
        let id = data
            .bindless_id(ResourceAccess::ReadWrite)
            .expect("data bindless id");
        let record = |declare_args: bool| -> Result<CommandBuffer> {
            let mut encoder = device.create_command_encoder(None);
            {
                let mut pass = encoder.begin_compute_pass(None);
                pass.set_pipeline(&pipeline);
                pass.set_bindings(&[id], &[]);
                let mut uses = vec![ResourceUse::buffer(&data, Access::Write)];
                if declare_args {
                    uses.push(ResourceUse::buffer(&args, Access::READ | Access::INDIRECT));
                }
                pass.declare_uses(&uses);
                pass.dispatch_workgroups_indirect(&args, 0);
            }
            encoder.finish()
        };
        assert!(record(false).is_err());
        record(true)?;
        Ok(())
    }

    #[test]
    fn user_words_over_limit_are_validation_errors() -> Result<()> {
        let device = device()?;
        let pipeline = scattered_pipeline(&device)?;
        let scattered = buffer(&device, 64)?;
        let id = scattered
            .bindless_id(ResourceAccess::ReadWrite)
            .expect("scattered bindless id");
        let record = |words: &[u32], push_only: bool| -> Result<CommandBuffer> {
            let mut encoder = device.create_command_encoder(None);
            {
                let mut pass = encoder.begin_compute_pass(None);
                pass.set_pipeline(&pipeline);
                if push_only {
                    pass.set_push_constants(words);
                } else {
                    pass.set_bindings(&[id], words);
                }
                pass.dispatch_workgroups(1, 1, 1);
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
                matches!(&error, NgpuError::Validation(message)
                    if message.contains("set_bindings uses 9 user words")),
                "unexpected error: {error}"
            );
        }
        Ok(())
    }

    #[test]
    fn set_bindings_rejects_id_from_another_device() -> Result<()> {
        let (device_a, _queue_a) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let (device_b, _queue_b) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let pipeline = scattered_pipeline(&device_a)?;

        // The id outlives the resource but is rejected on another device.
        let foreign = buffer(&device_b, 64)?
            .bindless_id(ResourceAccess::ReadWrite)
            .expect("foreign bindless id");
        let error = record_binding(&device_a, &pipeline, foreign)
            .err()
            .expect("cross-device bindless id must be rejected");
        assert!(
            error.to_string().contains("different device"),
            "unexpected error: {error}"
        );

        // Same-device ids pass even when raw slots collide.
        let own_buffer = buffer(&device_a, 64)?;
        let own = own_buffer
            .bindless_id(ResourceAccess::ReadWrite)
            .expect("own bindless id");
        assert_ne!(own, foreign);
        record_binding(&device_a, &pipeline, own)?;
        Ok(())
    }
}

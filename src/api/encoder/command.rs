use super::super::Result;
use super::super::frame::FrameSlice;
use super::super::pipeline::ComputePipeline;
use super::super::resource::{BindlessId, Buffer, Texture, TextureLease};
use super::{
    CommandEncoder, ComputePass, EncoderCapacity, Keepalive, RayTracingPass, declare_miss,
    declare_miss_message,
};
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::types::ResourceCategory;
use crate::use_stamp::StampGuard;
use std::sync::{Arc, OnceLock};

impl<'d> CommandEncoder<'d> {
    pub(in super::super) fn new(
        runtime: &Runtime,
        label: Option<&str>,
        mip_pipeline: Arc<OnceLock<ComputePipeline<'d>>>,
    ) -> Self {
        tracing::trace!(?label, "begin command encoder");
        Self {
            runtime: runtime.clone(),
            commands: Vec::new(),
            keepalive: Vec::new(),
            leases: Vec::new(),
            stamps: Vec::new(),
            stamp_seen: std::collections::HashSet::new(),
            error: None,
            mip_pipeline,
            declared_uses: Vec::new(),
            validate_declares: runtime
                .validation()
                .contains(crate::validation_env::Validation::DECLARE),
            bound_resources: Vec::new(),
            _brand: super::super::brand::Brand::new(),
        }
    }

    /// Erase the device brand: the `'static` form, checked at
    /// runtime wherever it is used. Recorded commands and leases
    /// carry over; the lazily created mip pipeline does not.
    pub fn erase(self) -> CommandEncoder<'static> {
        CommandEncoder {
            runtime: self.runtime,
            commands: self.commands,
            keepalive: self.keepalive,
            leases: self.leases,
            stamps: self.stamps,
            stamp_seen: self.stamp_seen,
            error: self.error,
            mip_pipeline: std::sync::Arc::new(std::sync::OnceLock::new()),
            declared_uses: self.declared_uses,
            validate_declares: self.validate_declares,
            bound_resources: self.bound_resources,
            _brand: super::super::brand::Brand::new(),
        }
    }

    /// Reserve recording-vector capacity for a recording of `capacity`
    /// entries, so recording up to that size does not reallocate.
    /// Existing contents and behaviour are unchanged.
    pub(in super::super) fn reserve_capacity(&mut self, capacity: EncoderCapacity) {
        self.commands
            .reserve(capacity.commands.saturating_sub(self.commands.len()));
        self.keepalive
            .reserve(capacity.keepalive.saturating_sub(self.keepalive.len()));
        self.leases
            .reserve(capacity.leases.saturating_sub(self.leases.len()));
        self.stamps
            .reserve(capacity.stamps.saturating_sub(self.stamps.len()));
        self.stamp_seen
            .reserve(capacity.stamps.saturating_sub(self.stamp_seen.len()));
        self.declared_uses.reserve(
            capacity
                .declared_uses
                .saturating_sub(self.declared_uses.len()),
        );
        self.bound_resources.reserve(
            capacity
                .bound_resources
                .saturating_sub(self.bound_resources.len()),
        );
    }

    /// Current recording-vector lengths: what this recording used.
    pub(in super::super) fn usage_capacity(&self) -> EncoderCapacity {
        EncoderCapacity {
            commands: self.commands.len(),
            keepalive: self.keepalive.len(),
            leases: self.leases.len(),
            stamps: self.stamps.len(),
            declared_uses: self.declared_uses.len(),
            bound_resources: self.bound_resources.len(),
        }
    }

    /// Current recording-vector capacities: what is reserved.
    pub(in super::super) fn reserved_capacity(&self) -> EncoderCapacity {
        EncoderCapacity {
            commands: self.commands.capacity(),
            keepalive: self.keepalive.capacity(),
            leases: self.leases.capacity(),
            stamps: self.stamps.capacity(),
            declared_uses: self.declared_uses.capacity(),
            bound_resources: self.bound_resources.capacity(),
        }
    }

    /// Discard the recording, keeping vector capacities for reuse.
    /// The encoder pool returns dropped encoders through here; a
    /// finished encoder's vectors move into its `CommandBuffer`
    /// instead, so only its recorded usage carries over.
    pub(in super::super) fn reset_for_reuse(&mut self) {
        self.commands.clear();
        self.keepalive.clear();
        self.leases.clear();
        self.stamps.clear();
        self.stamp_seen.clear();
        self.declared_uses.clear();
        self.bound_resources.clear();
        self.error = None;
    }

    pub(super) fn push(&mut self, command: GpuCommand) {
        self.commands.push(GraphCommand::Compute(command));
    }

    pub(super) fn hold(&mut self, resource: Keepalive) {
        self.keepalive.push(resource);
    }

    pub(super) fn check(&mut self, outcome: Result<()>) -> bool {
        match outcome {
            Ok(()) => true,
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    pub(super) fn fail(&mut self, error: NgpuError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    pub(super) fn fail_validation(&mut self, message: &str) {
        self.fail(NgpuError::Validation(message.to_owned()));
    }

    pub(in super::super) fn check_buffer(&mut self, buffer: &Buffer<'d>) -> bool {
        let outcome = buffer.check_runtime(&self.runtime);
        if !self.check(outcome) {
            return false;
        }
        if let Some(guard) = buffer.stamp_guard() {
            self.add_stamp(guard);
        }
        true
    }

    pub(in super::super) fn check_texture<K: super::super::resource::TextureKindMarker>(
        &mut self,
        texture: &Texture<'d, K>,
    ) -> bool {
        let outcome = texture.check_runtime(&self.runtime);
        if !self.check(outcome) {
            return false;
        }
        if let Some(guard) = texture.stamp_guard() {
            self.add_stamp(guard);
        }
        true
    }

    /// Surface image: runtime identity (erased path) plus lease
    /// held into the recording for submit-time revalidation.
    #[cfg(feature = "graphics")]
    pub(in super::super) fn check_surface_texture(
        &mut self,
        texture: &super::super::SurfaceTexture<'_, 'd>,
    ) -> bool {
        if !self.check_texture(texture.texture()) {
            return false;
        }
        self.hold_lease(texture.lease());
        true
    }

    fn add_stamp(&mut self, guard: StampGuard) {
        if self.stamp_seen.insert(guard.stamp_ptr()) {
            self.stamps.push(guard);
        }
    }

    /// Declare that this recording references `slice`.
    ///
    /// Declared recordings block frame-slot reuse until submission completes (also
    /// while neither submitted nor dropped); undeclared references are unprotected.
    pub fn use_frame_slice(&mut self, slice: &FrameSlice<'_, 'd>) {
        if self.check_buffer(slice.buffer()) {
            self.hold(slice.buffer().keepalive());
            self.add_stamp(slice.stamp_guard());
        }
    }

    /// Add a lease to submit-time revalidation (deduplicated).
    pub(in super::super) fn hold_lease(&mut self, lease: Arc<TextureLease>) {
        if !self.leases.iter().any(|held| Arc::ptr_eq(held, &lease)) {
            self.leases.push(lease);
        }
    }

    /// Validate `resources` and record the binding.
    ///
    /// Foreign-device, kind-mismatched, or expired surface ids are validation errors
    /// and record nothing. Unknown/out-of-range slots skip kind validation; device and
    /// expiry are always validated.
    pub(in super::super) fn validate_bindings(
        &mut self,
        resources: &[BindlessId<'d>],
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
    pub(super) fn check_user_words(&mut self, words: &[u32]) -> bool {
        let outcome = crate::backend::shared::check_user_word_count(words.len(), "set_bindings");
        self.check(outcome)
    }

    pub(super) fn bind(
        &mut self,
        resources: &[BindlessId<'d>],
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
    pub(in super::super) fn resolve_bound(
        &self,
        resources: &[BindlessId<'d>],
    ) -> Vec<BarrierResource> {
        let slots: Vec<_> = resources
            .iter()
            .map(|id| (id.category(), id.get()))
            .collect();
        self.runtime.bindless_resources(&slots)
    }

    /// Remember the latest binding set for declare-miss validation.
    /// Words-only binds (push constants) keep the previous set.
    fn track_bound(&mut self, resources: &[BindlessId<'d>]) {
        if self.validate_declares && !resources.is_empty() {
            self.bound_resources = self.resolve_bound(resources);
        }
    }

    /// Flag a partial declaration: bound resources the staged declared uses
    /// do not cover. Render passes check against their own bound set.
    pub(in super::super) fn check_declared_covers(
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
    pub(super) fn check_dispatch_declares(
        &mut self,
        operation: &str,
        extra: Option<BarrierResource>,
    ) {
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
    ///
    /// The pass borrows the encoder exclusively; a second pass cannot begin
    /// while the first is alive.
    ///
    /// ```no_run
    /// use ngpu::api::CommandEncoder;
    /// fn sequential(encoder: &mut CommandEncoder<'_>) {
    ///     drop(encoder.begin_compute_pass(None));
    ///     drop(encoder.begin_compute_pass(None));
    /// }
    /// ```
    ///
    /// Dispatch before `set_pipeline` does not compile:
    ///
    /// ```compile_fail
    /// use ngpu::api::{CommandEncoder, WorkgroupCount};
    /// fn unbound(encoder: &mut CommandEncoder<'_>) {
    ///     let mut pass = encoder.begin_compute_pass(None);
    ///     pass.dispatch_workgroups(WorkgroupCount::ONE, WorkgroupCount::ONE, WorkgroupCount::ONE);
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use ngpu::api::CommandEncoder;
    /// fn overlapping(encoder: &mut CommandEncoder<'_>) {
    ///     let first = encoder.begin_compute_pass(None);
    ///     let second = encoder.begin_compute_pass(None);
    ///     drop((first, second));
    /// }
    /// ```
    pub fn begin_compute_pass(&mut self, label: Option<&str>) -> ComputePass<'_, 'd> {
        tracing::trace!(?label, "begin compute pass");
        ComputePass {
            encoder: self,
            expected: Arc::from([]),
            state: std::marker::PhantomData,
        }
    }

    /// Begin a ray-tracing pass.
    pub fn begin_ray_tracing_pass(&mut self, label: Option<&str>) -> RayTracingPass<'_, 'd> {
        tracing::trace!(?label, "begin ray tracing pass");
        RayTracingPass {
            encoder: self,
            expected: Arc::from([]),
            state: std::marker::PhantomData,
        }
    }
}

use super::super::encoder_pool::BindingSet;
use super::super::pipeline::{ComputePipeline, ExpectedCategories, RayTracingPipeline};
use super::super::resource::{BindlessId, Buffer};
use super::{CommandEncoder, ResourceUse, Stage};
use crate::backend::{BarrierResource, GpuCommand};
use crate::types::{PushWords, WorkgroupCount};
use std::marker::PhantomData;

/// Pass state: no pipeline bound yet. Binding and dispatch methods
/// do not exist in this state, so recording before `set_pipeline`
/// is a compile error instead of a validation error.
pub struct NoPipeline;

/// Pass state: a pipeline is bound. `K` distinguishes draw kinds
/// for render passes (`Raster` vs `Mesh`); compute and ray-tracing
/// passes use `Bound<()>` through the [`BoundPipeline`] alias.
pub struct Bound<K>(PhantomData<K>);

/// Bound state for passes with a single draw kind.
pub type BoundPipeline = Bound<()>;

/// Render-pass draw kind: vertex/index draws.
pub struct Raster;

/// Render-pass draw kind: mesh-task dispatch.
pub struct Mesh;

macro_rules! pass_struct {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[must_use = "bind the pass to a variable; dropping it immediately records nothing"]
        pub struct $name<'a, 'd, S = NoPipeline> {
            pub(super) encoder: &'a mut CommandEncoder<'d>,
            /// Expected kind per slot of the current pipeline.
            pub(super) expected: ExpectedCategories,
            pub(super) state: PhantomData<S>,
        }
    };
}

pass_struct!(
    ComputePass,
    "Compute pass. `set_pipeline` consumes it and returns the bound pass; only the bound pass can bind or dispatch."
);
pass_struct!(
    RayTracingPass,
    "Ray-tracing pass. `set_pipeline` consumes it and returns the bound pass; only the bound pass can bind or trace."
);

impl<'a, 'd, S> ComputePass<'a, 'd, S> {
    /// Declare resources the next dispatch touches.
    ///
    /// The queue derives and inserts barriers just before it at submit. Consumed by the
    /// next dispatch (including indirect); unconsumed at [`CommandEncoder::finish`] is
    /// a validation error.
    pub fn declare_uses(&mut self, uses: &[ResourceUse<'_, 'd>]) {
        self.encoder.stage_declared_uses(uses, Stage::COMPUTE);
    }

    /// Bind `pipeline`, returning the bound pass. Rebinding a bound
    /// pass replaces the pipeline the same way.
    pub fn set_pipeline<Sig: super::super::PipelineSignature<'d>>(
        mut self,
        pipeline: &ComputePipeline<'d, Sig>,
    ) -> ComputePass<'a, 'd, Bound<Sig>> {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if self.encoder.check(outcome) {
            self.encoder.hold(pipeline.keepalive());
            self.encoder.push(GpuCommand::SetPipeline(pipeline.raw()));
            self.expected = pipeline.expected_categories();
        }
        ComputePass {
            encoder: self.encoder,
            expected: self.expected,
            state: PhantomData,
        }
    }
}

impl<'d, Sig: super::super::PipelineSignature<'d>> ComputePass<'_, 'd, Bound<Sig>> {
    /// Set push constants (user words, e.g. `BindlessId::get` values).
    /// Empty records nothing; persists until the next set. The word
    /// count is capped by [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        self.encoder.bind(&[], words.as_slice(), &[]);
    }

    /// Set resources and user words.
    ///
    /// `resources` maps to shader-declared slots in order; frame-table placement
    /// happens at submit. Both empty records nothing. Foreign,
    /// kind-mismatched, or expired ids are validation errors returned
    /// by [`CommandEncoder::finish`].
    pub fn set_bindings<const N: usize>(
        &mut self,
        resources: &[BindlessId<'d>],
        words: PushWords<N>,
    ) {
        self.encoder
            .bind(resources, words.as_slice(), &self.expected);
    }

    /// Apply a persistent [`BindingSet`]: its present slots in slot
    /// order plus its push words, exactly as [`Self::set_bindings`]
    /// with those resources and words. Neither updating the set nor
    /// applying it reallocates; an empty set records nothing.
    pub fn set_binding_set<const N: usize>(&mut self, set: &BindingSet<'d, N>) {
        self.encoder
            .bind(set.resources(), set.words(), &self.expected);
    }

    /// Set bindings matching the pipeline signature proven at
    /// creation. No category/access branches run; device identity
    /// is proven by the brand and lease expiry is still validated
    /// (erased ids are checked at record time). For the erased
    /// signature this falls back to record-time kind validation.
    pub fn set_bindings_typed<const N: usize>(
        &mut self,
        resources: Sig::Bindings,
        words: PushWords<N>,
    ) {
        let erased = Sig::erase_kind(resources);
        let expected: &[Option<(crate::types::ResourceCategory, crate::types::ResourceAccess)>] =
            if Sig::PROVEN { &[] } else { &self.expected };
        self.encoder.bind(&erased, words.as_slice(), expected);
    }

    /// Dispatch with explicit workgroup counts.
    ///
    /// Each dimension is a [`WorkgroupCount`], so the portable
    /// per-dimension limit is enforced by the type.
    pub fn dispatch_workgroups(&mut self, x: WorkgroupCount, y: WorkgroupCount, z: WorkgroupCount) {
        self.encoder.check_dispatch_declares("dispatch", None);
        self.encoder.flush_declared_uses();
        self.encoder.push(GpuCommand::Dispatch {
            label: None,
            workgroups_x: x.get(),
            workgroups_y: y.get(),
            workgroups_z: z.get(),
        });
    }

    /// Dispatch with workgroup counts from 3x`u32` (x, y, z) in `buffer`.
    /// Indirect dispatch from a slice proven 4-byte aligned and at
    /// least 12 bytes (the 3×`u32` counts); no alignment or range
    /// check remains.
    pub fn dispatch_workgroups_indirect_slice<K: super::super::resource::BufferKindMarker>(
        &mut self,
        slice: &super::super::range::BufferSlice<'_, 'd, K, 4>,
    ) {
        let buffer = slice.buffer();
        if !self
            .encoder
            .check(buffer.check_runtime(&self.encoder.runtime))
        {
            return;
        }
        if slice.len() < 12 {
            self.encoder
                .fail_validation("dispatch_workgroups_indirect_slice needs at least 12 bytes");
            return;
        }
        self.encoder.hold(buffer.keepalive());
        self.encoder
            .check_dispatch_declares("dispatch", Some(BarrierResource::Buffer(buffer.raw())));
        self.encoder.flush_declared_uses();
        self.encoder.push(GpuCommand::DispatchIndirect {
            label: None,
            buffer: buffer.raw(),
            offset: slice.offset(),
        });
    }

    pub fn dispatch_workgroups_indirect(&mut self, buffer: &Buffer<'d>, offset: u64) {
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        if !offset.is_multiple_of(4) {
            self.encoder
                .fail_validation("dispatch_workgroups_indirect offset must be 4-byte aligned");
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

impl<'a, 'd, S> RayTracingPass<'a, 'd, S> {
    /// Declare resources the next trace touches.
    ///
    /// The queue derives and inserts barriers just before it at submit. Consumed by the
    /// next trace; unconsumed at [`CommandEncoder::finish`] is a
    /// validation error.
    pub fn declare_uses(&mut self, uses: &[ResourceUse<'_, 'd>]) {
        self.encoder.stage_declared_uses(uses, Stage::RAY_TRACING);
    }

    /// Bind `pipeline`, returning the bound pass. Rebinding a bound
    /// pass replaces the pipeline the same way.
    pub fn set_pipeline(
        mut self,
        pipeline: &RayTracingPipeline<'d>,
    ) -> RayTracingPass<'a, 'd, BoundPipeline> {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if self.encoder.check(outcome) {
            self.encoder.hold(pipeline.keepalive());
            self.encoder
                .push(GpuCommand::SetRayTracingPipeline(pipeline.raw()));
            self.expected = pipeline.expected_categories();
        }
        RayTracingPass {
            encoder: self.encoder,
            expected: self.expected,
            state: PhantomData,
        }
    }
}

impl<'d> RayTracingPass<'_, 'd, BoundPipeline> {
    /// Set push constants (user words). The word count is capped by
    /// [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        self.encoder.bind(&[], words.as_slice(), &[]);
    }

    /// Set resources and user words.
    ///
    /// `resources` maps to shader-declared slots in order; frame-table placement
    /// happens at submit. Both empty records nothing. Foreign,
    /// kind-mismatched, or expired ids are validation errors returned
    /// by [`CommandEncoder::finish`].
    pub fn set_bindings<const N: usize>(
        &mut self,
        resources: &[BindlessId<'d>],
        words: PushWords<N>,
    ) {
        self.encoder
            .bind(resources, words.as_slice(), &self.expected);
    }

    /// Apply a persistent [`BindingSet`]: its present slots in slot
    /// order plus its push words, exactly as [`Self::set_bindings`]
    /// with those resources and words. Neither updating the set nor
    /// applying it reallocates; an empty set records nothing.
    pub fn set_binding_set<const N: usize>(&mut self, set: &BindingSet<'d, N>) {
        self.encoder
            .bind(set.resources(), set.words(), &self.expected);
    }

    /// `TraceRays` with ray counts (not workgroups). Each dimension is
    /// at least 1 and the total invocation count at most 2^30: the
    /// portable limit (Vulkan required `maxRayDispatchInvocationCount`
    /// is 2^30; D3D12 `DispatchRays` caps width*height*depth at
    /// 2^30). A portable contract, not a queried device limit.
    pub fn trace_rays(&mut self, width: u32, height: u32, depth: u32) {
        let total = u64::from(width) * u64::from(height) * u64::from(depth);
        if width == 0 || height == 0 || depth == 0 || total > 1 << 30 {
            self.encoder.fail_validation(
                "trace_rays dimensions must be nonzero with at most 2^30 invocations",
            );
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

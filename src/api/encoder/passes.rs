use super::super::encoder::BindingSet;
use super::super::encoder::{FrameCommandEncoder, ResourceUse};
use super::super::pipeline::{AnySignature, PipelineSignature};
use super::super::pipeline::{ComputePipeline, RayTracingPipeline};
use super::super::pipeline_impl::ExpectedCategories;
use super::super::resource::BufferKindMarker;
use super::super::resource::BufferSlice;
use super::Stage;
use crate::backend::{BarrierResource, GpuCommand};
use crate::types::{PushWords, WorkgroupCount};
use std::marker::PhantomData;

/// Pass state: no pipeline bound yet. Binding and dispatch methods
/// do not exist in this state, so recording before `set_pipeline`
/// is a compile error instead of a validation error.
pub struct NoPipeline;

/// Pass state: a pipeline with signature `Sig` is bound (compute
/// and ray-tracing passes). `set_bindings` takes `Sig::Bindings`.
pub struct BoundSignature<Sig>(PhantomData<Sig>);

/// Render-pass state: a pipeline of draw kind `Kind` (`Raster` or
/// `Mesh`) with signature `Sig` is bound.
pub struct BoundDraw<Kind, Sig>(PhantomData<(Kind, Sig)>);

/// Render-pass draw kind: vertex/index draws.
pub struct Raster;

/// Render-pass draw kind: mesh-task dispatch.
pub struct Mesh;

/// Compute pass creation descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComputePassDesc<'a> {
    /// Optional label.
    pub label: Option<&'a str>,
}

/// Ray-tracing pass creation descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RayTracingPassDesc<'a> {
    /// Optional label.
    pub label: Option<&'a str>,
}

macro_rules! pass_struct {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[must_use = "bind the pass to a variable; dropping it immediately records nothing"]
        pub struct $name<'d, 'f, 'a, S> {
            pub(super) encoder: &'a mut FrameCommandEncoder<'d, 'f>,
            /// Expected kind per slot of the current pipeline.
            pub(super) expected: ExpectedCategories,
            pub(super) state: PhantomData<S>,
        }
    };
}

pass_struct!(
    FrameComputePass,
    "Compute pass. `set_pipeline` consumes it and returns the bound pass; only the bound pass can bind or dispatch. Lifetime order is brand, frame borrow, encoder borrow."
);
pass_struct!(
    FrameRayTracingPass,
    "Ray-tracing pass. `set_pipeline` consumes it and returns the bound pass; only the bound pass can bind or trace. Lifetime order is brand, frame borrow, encoder borrow."
);

/// Ordinary compute pass: no frame borrow.
pub type ComputePass<'d, 'a, S> = FrameComputePass<'d, 'static, 'a, S>;

/// Ordinary ray-tracing pass: no frame borrow.
pub type RayTracingPass<'d, 'a, S> = FrameRayTracingPass<'d, 'static, 'a, S>;

impl<'d, 'f, 'a, S> FrameComputePass<'d, 'f, 'a, S> {
    /// Declare resources the next dispatch touches.
    ///
    /// The queue derives and inserts barriers just before it at submit. Consumed by the
    /// next dispatch (including indirect); unconsumed at [`FrameCommandEncoder::finish`] is
    /// a validation error.
    pub fn declare_uses<
        K: super::super::resource::BufferKindMarker,
        L: super::super::resource::TextureKindMarker,
    >(
        &mut self,
        uses: &[ResourceUse<'d, '_, K, L>],
    ) {
        self.encoder.stage_declared_uses(uses, Stage::COMPUTE);
    }

    /// Declare a surface-image use of the next dispatch;
    /// frame-borrowed (see `FrameCommandEncoder::barrier_surface`).
    #[cfg(feature = "graphics")]
    pub fn declare_surface_use(
        &mut self,
        texture: &'f super::super::surface::SurfaceTexture<'d, '_>,
        usage: super::TextureUse,
    ) {
        self.encoder
            .stage_surface_use(texture, usage, Stage::COMPUTE);
    }

    /// Bind `pipeline`, returning the bound pass. Rebinding a bound
    /// pass replaces the pipeline the same way.
    pub fn set_pipeline<Sig: PipelineSignature<'d>>(
        mut self,
        pipeline: &ComputePipeline<'d, Sig>,
    ) -> FrameComputePass<'d, 'f, 'a, BoundSignature<Sig>> {
        {
            self.encoder.hold(pipeline.keepalive());
            self.encoder.push(GpuCommand::SetPipeline(pipeline.raw()));
            self.expected = pipeline.expected_categories();
        }
        FrameComputePass {
            encoder: self.encoder,
            expected: self.expected,
            state: PhantomData,
        }
    }
}

impl<'d, 'f, Sig: PipelineSignature<'d>> FrameComputePass<'d, 'f, '_, BoundSignature<Sig>> {
    /// Set push constants (typed user words; a `BindlessId` is one).
    /// Empty records nothing; persists until the next set. The word
    /// count is capped by [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        self.encoder.bind(&[], words.as_slice(), &[]);
    }

    /// Set resources and user words. `resources` is
    /// `Sig::Bindings`: a tuple of typed ids for a proven
    /// signature (no category/access branches run), or a slice of
    /// erased ids for `AnySignature` (kind-mismatched ids are
    /// validation errors returned by
    /// [`FrameCommandEncoder::finish`]). Foreign or expired ids
    /// cannot be expressed (brand and frame borrow).
    pub fn set_bindings<const N: usize>(
        &mut self,
        resources: Sig::Bindings<'_, 'f>,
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

    /// Dispatch with workgroup counts from 3x`u32` (x, y, z) in
    /// `slice`, proven 4-byte aligned at construction; at least
    /// 12 bytes (the 3×`u32` counts) are required.
    pub fn dispatch_workgroups_indirect<K: BufferKindMarker>(
        &mut self,
        slice: &BufferSlice<'d, '_, K, 4>,
    ) {
        let buffer = slice.buffer();
        self.encoder.check_buffer(buffer);
        if slice.len() < 12 {
            self.encoder
                .fail_validation("dispatch_workgroups_indirect needs at least 12 bytes");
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
}

impl<'d> FrameComputePass<'d, '_, '_, BoundSignature<AnySignature>> {
    /// Apply a persistent [`BindingSet`]: its present slots in
    /// slot order plus its push words, exactly as
    /// [`Self::set_bindings`] with those resources and words.
    /// Only the erased signature accepts a binding set; a proven
    /// signature binds its typed tuple directly. Neither updating
    /// the set nor applying it reallocates; an empty set records
    /// nothing.
    pub fn set_binding_set<const N: usize>(&mut self, set: &BindingSet<'d, N>) {
        self.encoder
            .bind(set.resources(), set.words(), &self.expected);
    }
}

impl<'d, 'f, 'a, S> FrameRayTracingPass<'d, 'f, 'a, S> {
    /// Declare resources the next trace touches.
    ///
    /// The queue derives and inserts barriers just before it at submit. Consumed by the
    /// next trace; unconsumed at [`FrameCommandEncoder::finish`] is
    /// a validation error.
    pub fn declare_uses<
        K: super::super::resource::BufferKindMarker,
        L: super::super::resource::TextureKindMarker,
    >(
        &mut self,
        uses: &[ResourceUse<'d, '_, K, L>],
    ) {
        self.encoder.stage_declared_uses(uses, Stage::RAY_TRACING);
    }

    /// Declare a surface-image use of the next trace;
    /// frame-borrowed (see `FrameCommandEncoder::barrier_surface`).
    #[cfg(feature = "graphics")]
    pub fn declare_surface_use(
        &mut self,
        texture: &'f super::super::surface::SurfaceTexture<'d, '_>,
        usage: super::TextureUse,
    ) {
        self.encoder
            .stage_surface_use(texture, usage, Stage::RAY_TRACING);
    }

    /// Bind `pipeline`, returning the bound pass. Rebinding a bound
    /// pass replaces the pipeline the same way.
    pub fn set_pipeline<Sig: PipelineSignature<'d>>(
        mut self,
        pipeline: &RayTracingPipeline<'d, Sig>,
    ) -> FrameRayTracingPass<'d, 'f, 'a, BoundSignature<Sig>> {
        {
            self.encoder.hold(pipeline.keepalive());
            self.encoder
                .push(GpuCommand::SetRayTracingPipeline(pipeline.raw()));
            self.expected = pipeline.expected_categories();
        }
        FrameRayTracingPass {
            encoder: self.encoder,
            expected: self.expected,
            state: PhantomData,
        }
    }
}

impl<'d, 'f, Sig: PipelineSignature<'d>> FrameRayTracingPass<'d, 'f, '_, BoundSignature<Sig>> {
    /// Set push constants (user words). The word count is capped by
    /// [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        self.encoder.bind(&[], words.as_slice(), &[]);
    }

    /// Set resources and user words; see
    /// `FrameComputePass::set_bindings` for the two signature
    /// forms.
    pub fn set_bindings<const N: usize>(
        &mut self,
        resources: Sig::Bindings<'_, 'f>,
        words: PushWords<N>,
    ) {
        let erased = Sig::erase_kind(resources);
        let expected: &[Option<(crate::types::ResourceCategory, crate::types::ResourceAccess)>] =
            if Sig::PROVEN { &[] } else { &self.expected };
        self.encoder.bind(&erased, words.as_slice(), expected);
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

impl<'d> FrameRayTracingPass<'d, '_, '_, BoundSignature<AnySignature>> {
    /// Apply a persistent [`BindingSet`]; see
    /// `FrameComputePass::set_binding_set`.
    pub fn set_binding_set<const N: usize>(&mut self, set: &BindingSet<'d, N>) {
        self.encoder
            .bind(set.resources(), set.words(), &self.expected);
    }
}

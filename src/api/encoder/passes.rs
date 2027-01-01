use super::super::pipeline::{ComputePipeline, ExpectedCategories, RayTracingPipeline};
use super::super::resource::{BindlessId, Buffer};
use super::{CommandEncoder, ResourceUse, Stage};
use crate::backend::{BarrierResource, GpuCommand};
use crate::types::{PushWords, WorkgroupCount};

#[must_use = "bind the pass to a variable; dropping it immediately records nothing"]
pub struct ComputePass<'a> {
    pub(super) encoder: &'a mut CommandEncoder,
    pub(super) pipeline_bound: bool,
    /// Expected kind per slot of the current pipeline.
    pub(super) expected: ExpectedCategories,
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
    /// Empty records nothing; persists until the next set. The word
    /// count is capped by [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_push_constants before set_pipeline");
            return;
        }
        self.encoder.bind(&[], words.as_slice(), &[]);
    }

    /// Set resources and user words.
    ///
    /// `resources` maps to shader-declared slots in order; frame-table placement
    /// happens at submit. Both empty records nothing. Foreign,
    /// kind-mismatched, or expired ids are validation errors returned
    /// by [`CommandEncoder::finish`].
    pub fn set_bindings<const N: usize>(&mut self, resources: &[BindlessId], words: PushWords<N>) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_bindings before set_pipeline");
            return;
        }
        self.encoder
            .bind(resources, words.as_slice(), &self.expected);
    }

    /// Dispatch with explicit workgroup counts.
    ///
    /// Each dimension is a [`WorkgroupCount`], so the portable
    /// per-dimension limit is enforced by the type.
    pub fn dispatch_workgroups(&mut self, x: WorkgroupCount, y: WorkgroupCount, z: WorkgroupCount) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("dispatch_workgroups before set_pipeline");
            return;
        }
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
    pub fn dispatch_workgroups_indirect(&mut self, buffer: &Buffer, offset: u64) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("dispatch_workgroups_indirect before set_pipeline");
            return;
        }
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

#[must_use = "bind the pass to a variable; dropping it immediately records nothing"]
pub struct RayTracingPass<'a> {
    pub(super) encoder: &'a mut CommandEncoder,
    pub(super) pipeline_bound: bool,
    /// Expected kind per slot of the current pipeline.
    pub(super) expected: ExpectedCategories,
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

    /// Set push constants (user words). The word count is capped by
    /// [`PushWords`] at compile time.
    pub fn set_push_constants<const N: usize>(&mut self, words: PushWords<N>) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_push_constants before set_pipeline");
            return;
        }
        self.encoder.bind(&[], words.as_slice(), &[]);
    }

    /// Set resources and user words.
    ///
    /// `resources` maps to shader-declared slots in order; frame-table placement
    /// happens at submit. Both empty records nothing. Foreign,
    /// kind-mismatched, or expired ids are validation errors returned
    /// by [`CommandEncoder::finish`].
    pub fn set_bindings<const N: usize>(&mut self, resources: &[BindlessId], words: PushWords<N>) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_bindings before set_pipeline");
            return;
        }
        self.encoder
            .bind(resources, words.as_slice(), &self.expected);
    }

    /// `TraceRays` with ray counts (not workgroups). Each dimension is
    /// at least 1 and the total invocation count at most 2^30: the
    /// portable limit (Vulkan required `maxRayDispatchInvocationCount`
    /// is 2^30; D3D12 `DispatchRays` caps width*height*depth at
    /// 2^30). A portable contract, not a queried device limit.
    pub fn trace_rays(&mut self, width: u32, height: u32, depth: u32) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("trace_rays before set_pipeline");
            return;
        }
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

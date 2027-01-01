use super::super::pipeline::{ComputePipeline, ExpectedCategories, RayTracingPipeline};
use super::super::resource::{BindlessId, Buffer};
use super::{CommandEncoder, ResourceUse, Stage};
use crate::backend::{BarrierResource, GpuCommand};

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

    /// Dispatch with explicit workgroup counts. Each dimension is at
    /// most 65535: the portable per-dimension limit (Vulkan required
    /// `maxComputeWorkGroupCount` is 65535 per dimension; D3D12
    /// `D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION` is 65535).
    /// A portable contract, not a queried device limit.
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("dispatch_workgroups before set_pipeline");
            return;
        }
        if x > 65535 || y > 65535 || z > 65535 {
            self.encoder
                .fail_validation("dispatch workgroup count exceeds 65535 per dimension");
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

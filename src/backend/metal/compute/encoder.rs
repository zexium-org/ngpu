use super::{
    Arc, ComputePipelineState, Context, ContextHandle, MTLBuffer, MTLCommandBuffer,
    MTLComputeCommandEncoder, MTLSize, MetalState, MutexExt, Result, mtl,
};

pub(in super::super) fn resolve_context_residency(
    state: &MetalState,
    ctx: ContextHandle,
    logical_device: &super::super::types::LogicalDevice,
) -> Arc<super::super::residency::ResidencyLists> {
    state.contexts.map.get(&ctx).map_or_else(
        || logical_device.residency.snapshot(),
        |sc_arc| {
            sc_arc
                .lock_unpoisoned()
                .residency
                .resolve(&logical_device.residency)
        },
    )
}

/// Per-resource `useResources` gives hazard tracking (`use_heap` alone is only
/// residency; validation rejects argument-buffer access without it), batched
/// to O(1) `msg_send`s. `pass` carries timing samples when enabled.
pub(in super::super) fn begin_compute_encoder(
    command_buffer: &mtl::CommandBufferRef,
    pass: Option<&mtl::ComputePassDescriptorRef>,
    state: &MetalState,
    ctx: ContextHandle,
    logical_device: &super::super::types::LogicalDevice,
    snapshot: Option<&super::super::frame_table::FrameTableSnapshot>,
) -> Result<mtl::ComputeCommandEncoder> {
    const _: () = assert!(std::mem::size_of::<&mtl::ResourceRef>() == std::mem::size_of::<usize>());

    super::super::frame_table::stage_bindless_uploads(logical_device, command_buffer, snapshot)?;
    let encoder = pass
        .map_or_else(
            || command_buffer.computeCommandEncoder(),
            |pass| command_buffer.computeCommandEncoderWithDescriptor(pass),
        )
        .context("computeCommandEncoder returned nil")?;
    logical_device
        .heap_allocator
        .lock_unpoisoned()
        .use_heaps_for_compute(&encoder);
    logical_device
        .texture_heap
        .lock_unpoisoned()
        .use_heaps_for_compute(&encoder);

    // Resolve residency at encoder-open time, not once per submission:
    // recording can create/destroy resources (staging, accel scratch,
    // slot reuse) after a submission-level snapshot, and declaring a
    // stale list leaves argument-buffer accesses non-resident (reads
    // return zero, writes drop, varying by run). The context cache makes
    // this a dirty-flag check in steady state.
    let residency = resolve_context_residency(state, ctx, logical_device);
    unsafe {
        residency.declare_for_compute(&encoder);
    }

    // The snapshot blit above wrote the GPU argument buffer and frame
    // table; declare both (and the selector encoded at slot 0) on this
    // encoder so hazard tracking orders those writes before dispatch
    // reads. Only the table was declared before, as read-only.
    let frame_table = logical_device.frame_table.lock_unpoisoned();
    let bindless_resources: [&mtl::ResourceRef; 3] = [
        mtl::as_resource(&**logical_device.gpu_argument_buffer()),
        mtl::as_resource(frame_table.table_buffer()),
        mtl::as_resource(frame_table.selector_buffer()),
    ];
    unsafe {
        encoder.useResources_count_usage(
            std::ptr::NonNull::from(&bindless_resources).cast(),
            bindless_resources.len(),
            mtl::MTLResourceUsage::Read,
        );
    }
    drop(frame_table);

    unsafe {
        encoder.setBuffer_offset_atIndex(Some(logical_device.gpu_argument_buffer()), 0, 0);
    }
    Ok(encoder)
}

pub(in super::super) const fn thread_group_size(pipeline: &ComputePipelineState) -> MTLSize {
    let [width, height, depth] = pipeline.workgroup_size;
    MTLSize {
        width: width as usize,
        height: height as usize,
        depth: depth as usize,
    }
}

/// Copy into host-mapped `buffer`; `false` if unmapped. Caller guarantees
/// `offset + data.len() <= buffer.length()`.
///
/// # Errors
/// `offset` does not fit in `usize`.
pub(in super::super) fn write_host_mapped(
    buffer: &mtl::BufferRef,
    offset: u64,
    data: &[u8],
) -> Result<bool> {
    let ptr = buffer.contents();
    let offset = usize::try_from(offset)?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr(),
            ptr.cast::<u8>().add(offset).as_ptr(),
            data.len(),
        );
    }
    Ok(true)
}

//! Barrier derivation and submission resource collection.

use super::super::Result;
use crate::backend::{
    AccelBuildCommand, BarrierResource, GpuCommand, GraphCommand, RenderCommand, ResourceBarrier,
    coalesce_barriers,
};
use crate::barrier::{Access, Usage, UsageTracker};
use crate::checked::sat_u32;
use crate::error::NgpuError;
use crate::frame_table::FrameTableStaging;

/// Build one frame-table staging for the submission and fix compute
/// binding bases; the backend merges render bindings into it.
pub(super) fn lower_compute_bindings(commands: &mut Vec<GraphCommand>) -> Result<()> {
    let mut staging = FrameTableStaging::new();
    for command in commands.iter_mut() {
        if let GraphCommand::Compute(GpuCommand::BindResourcesRaw {
            indices,
            frame_table_base,
            ..
        }) = command
            && !indices.is_empty()
        {
            *frame_table_base = staging.alloc_dispatch(sat_u32(indices.len()));
            staging.write_dispatch_indices(*frame_table_base, indices);
        }
    }
    staging.check()?;
    if staging.has_bindings() {
        commands.insert(
            0,
            GraphCommand::Compute(GpuCommand::FrameTableStaging {
                data: staging.as_arc(),
            }),
        );
    }
    Ok(())
}

/// Append barriers, merging into a preceding barrier command.
pub(super) fn push_barriers(commands: &mut Vec<GraphCommand>, barriers: Vec<ResourceBarrier>) {
    if barriers.is_empty() {
        return;
    }
    if let Some(GraphCommand::Compute(GpuCommand::ResourceBarrier(existing))) = commands.last_mut()
    {
        coalesce_barriers(existing, barriers);
        return;
    }
    let mut batched = Vec::new();
    coalesce_barriers(&mut batched, barriers);
    if !batched.is_empty() {
        commands.push(GraphCommand::Compute(GpuCommand::ResourceBarrier(batched)));
    }
}

/// Derive and insert barriers for declared uses.
///
/// Explicit barriers/implicit-sync copies only update the tracker; a
/// `before` mismatch does not fail submission. Render uses are a
/// pre-segment marker, so barriers land before pass begin. Attachments
/// record as implicit-sync uses; declaring own attachments sampled/storage
/// fails (feedback loop, `ATTACHMENT` allowed). Unsynced uses persist.
pub(super) fn derive_barriers(
    commands: Vec<GraphCommand>,
    tracker: &mut UsageTracker<BarrierResource>,
) -> Result<Vec<GraphCommand>> {
    let mut derived = Vec::with_capacity(commands.len());
    let mut commands = commands.into_iter().peekable();
    while let Some(command) = commands.next() {
        match command {
            GraphCommand::Compute(GpuCommand::ResourceBarrier(barriers)) => {
                for barrier in &barriers {
                    if let Err(violation) =
                        tracker.check_barrier(barrier.resource, barrier.before, barrier.after)
                    {
                        tracing::debug!(%violation, "explicit barrier before mismatch");
                    }
                }
                push_barriers(&mut derived, barriers);
            }
            GraphCommand::Compute(GpuCommand::DeclaredUses(uses)) => {
                // Feedback loop: reject sampled/storage declaration of own attachments.
                if let Some(GraphCommand::Render {
                    target,
                    attachments,
                    depth_attachment,
                    ..
                }) = commands.peek()
                {
                    for declared in &uses {
                        let own_attachment = match declared.resource {
                            BarrierResource::Texture(handle) => attachments.contains(&handle),
                            BarrierResource::DepthAttachment(handle) => {
                                handle == *target && depth_attachment.is_some()
                            }
                            BarrierResource::Buffer(_) => false,
                        };
                        if own_attachment
                            && declared
                                .usage
                                .access
                                .intersects(Access::SAMPLED | Access::STORAGE)
                        {
                            return Err(NgpuError::Validation(
                                "render pass declares a sampled/storage use of its own attachment (feedback loop)"
                                    .to_owned(),
                            ));
                        }
                    }
                }
                // Union same-resource declarations, then judge once.
                let mut merged: Vec<(BarrierResource, Usage)> = Vec::new();
                for declared in &uses {
                    if let Some((_, usage)) = merged
                        .iter_mut()
                        .find(|(resource, _)| *resource == declared.resource)
                    {
                        *usage = usage.union(declared.usage);
                    } else {
                        merged.push((declared.resource, declared.usage));
                    }
                }
                let mut barriers = Vec::new();
                for (resource, usage) in merged {
                    if let Some((before, after)) = tracker.needed_barrier(&resource, usage) {
                        barriers.push(ResourceBarrier {
                            resource,
                            before,
                            after,
                        });
                        let _ = tracker.check_barrier(resource, before, after);
                    }
                    tracker
                        .check_use(resource, usage)
                        .map_err(|violation| NgpuError::Validation(violation.to_string()))?;
                }
                push_barriers(&mut derived, barriers);
                derived.push(GraphCommand::Compute(GpuCommand::DeclaredUses(uses)));
            }
            GraphCommand::Compute(ref gpu) => {
                record_implicit_uses(gpu, tracker);
                derived.push(command);
            }
            GraphCommand::Render {
                target,
                ref attachments,
                depth_attachment,
                ..
            } => {
                for attachment in attachments {
                    tracker.record_implicit_use(
                        BarrierResource::Texture(*attachment),
                        Usage::COLOR_ATTACHMENT_WRITE,
                    );
                }
                if let Some(usage) = depth_attachment {
                    tracker.record_implicit_use(BarrierResource::DepthAttachment(target), usage);
                }
                derived.push(command);
            }
        }
    }
    Ok(derived)
}

/// Collect resources named by a compute command.
pub(super) fn collect_compute_resources(gpu: &GpuCommand, resources: &mut Vec<BarrierResource>) {
    let buffer = BarrierResource::Buffer;
    let texture = BarrierResource::Texture;
    match gpu {
        GpuCommand::DeclaredUses(uses) => {
            resources.extend(uses.iter().map(|declared| declared.resource));
        }
        GpuCommand::ResourceBarrier(barriers) => {
            resources.extend(barriers.iter().map(|barrier| barrier.resource));
        }
        GpuCommand::DispatchIndirect {
            buffer: indirect, ..
        } => {
            resources.push(buffer(*indirect));
        }
        GpuCommand::ClearBuffer { buffer: target, .. }
        | GpuCommand::WriteBuffer { buffer: target, .. }
        | GpuCommand::CopyToCpuReadableTwin { src: target, .. } => {
            resources.push(buffer(*target));
        }
        GpuCommand::WriteTexture {
            texture: target, ..
        }
        | GpuCommand::WriteTextureRegion {
            texture: target, ..
        } => resources.push(texture(*target)),
        GpuCommand::CopyTexture { src, dst } | GpuCommand::CopyTextureRegion { src, dst, .. } => {
            resources.push(texture(*src));
            resources.push(texture(*dst));
        }
        GpuCommand::CopyRenderTarget { dst, .. } => resources.push(texture(*dst)),
        GpuCommand::CopyRenderTargetDepth { src, dst } => {
            resources.push(BarrierResource::DepthAttachment(*src));
            resources.push(buffer(*dst));
        }
        GpuCommand::CopyBuffer { src, dst, .. } => {
            resources.push(buffer(*src));
            resources.push(buffer(*dst));
        }
        GpuCommand::CopyBufferToTexture { src, dst, .. } => {
            resources.push(buffer(*src));
            resources.push(texture(*dst));
        }
        GpuCommand::CopyTextureToReadback { src, dst, .. } => {
            resources.push(texture(*src));
            resources.push(buffer(*dst));
        }
        GpuCommand::BuildAccelerationStructure(AccelBuildCommand::BlasTriangles {
            vertex_buffer,
            index_buffer,
            ..
        }) => {
            resources.push(buffer(*vertex_buffer));
            resources.extend(index_buffer.map(buffer));
        }
        GpuCommand::BuildAccelerationStructure(AccelBuildCommand::Tlas { .. })
        | GpuCommand::SetPipeline(_)
        | GpuCommand::BindResourcesRaw { .. }
        | GpuCommand::Dispatch { .. }
        | GpuCommand::DispatchBatch { .. }
        | GpuCommand::FrameTableStaging { .. }
        | GpuCommand::SetRayTracingPipeline(_)
        | GpuCommand::TraceRays { .. } => {}
    }
}

/// Every resource a submission names observably (declared uses, explicit barriers,
/// implicit-sync ops, indirect/accel buffers, attachments, vertex/index/bind buffers).
///
/// Bindless-slot-only resources are covered by declared uses. Sorted/deduped for global
/// lock ordering.
pub(super) fn submit_resources(commands: &[GraphCommand]) -> Vec<BarrierResource> {
    let buffer = BarrierResource::Buffer;
    let texture = BarrierResource::Texture;
    let mut resources = Vec::new();
    for command in commands {
        match command {
            GraphCommand::Compute(gpu) => collect_compute_resources(gpu, &mut resources),
            GraphCommand::Render {
                target,
                attachments,
                depth_attachment,
                commands: render_commands,
                ..
            } => {
                resources.extend(attachments.iter().copied().map(texture));
                if depth_attachment.is_some() {
                    resources.push(BarrierResource::DepthAttachment(*target));
                }
                for render in render_commands {
                    match render {
                        RenderCommand::SetVertexBuffer { buffer: vertex, .. }
                        | RenderCommand::SetIndexBuffer { buffer: vertex, .. } => {
                            resources.push(buffer(*vertex));
                        }
                        RenderCommand::BindResources { buffers } => {
                            resources.extend(buffers.iter().copied().map(buffer));
                        }
                        RenderCommand::ClearDepth(_)
                        | RenderCommand::SetPipeline(_)
                        | RenderCommand::SetMeshPipeline(_)
                        | RenderCommand::BindResourcesRaw { .. }
                        | RenderCommand::BindResourcesTyped { .. }
                        | RenderCommand::Draw { .. }
                        | RenderCommand::DrawIndexed { .. }
                        | RenderCommand::DispatchMesh { .. }
                        | RenderCommand::SetScissorRect { .. } => {}
                    }
                }
            }
        }
    }
    resources.sort_unstable_by_key(|resource| match resource {
        BarrierResource::Buffer(handle) => (0, *handle),
        BarrierResource::Texture(handle) => (1, *handle),
        BarrierResource::DepthAttachment(handle) => (2, *handle),
    });
    resources.dedup();
    resources
}

/// Record implicit-sync command uses into the tracker.
pub(super) fn record_implicit_uses(
    command: &GpuCommand,
    tracker: &mut UsageTracker<BarrierResource>,
) {
    let buffer = BarrierResource::Buffer;
    let texture = BarrierResource::Texture;
    match *command {
        GpuCommand::CopyBuffer { src, dst, .. } => {
            tracker.record_implicit_use(buffer(src), Usage::COPY_READ);
            tracker.record_implicit_use(buffer(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyTexture { src, dst } | GpuCommand::CopyTextureRegion { src, dst, .. } => {
            tracker.record_implicit_use(texture(src), Usage::COPY_READ);
            tracker.record_implicit_use(texture(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyBufferToTexture { src, dst, .. } => {
            tracker.record_implicit_use(buffer(src), Usage::COPY_READ);
            tracker.record_implicit_use(texture(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyTextureToReadback { src, dst, .. } => {
            tracker.record_implicit_use(texture(src), Usage::COPY_READ);
            tracker.record_implicit_use(buffer(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyRenderTarget { dst, .. } => {
            tracker.record_implicit_use(texture(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyRenderTargetDepth { src, dst } => {
            tracker.record_implicit_use(BarrierResource::DepthAttachment(src), Usage::COPY_READ);
            tracker.record_implicit_use(buffer(dst), Usage::COPY_WRITE);
        }
        GpuCommand::WriteBuffer { buffer: target, .. }
        | GpuCommand::ClearBuffer { buffer: target, .. } => {
            tracker.record_implicit_use(buffer(target), Usage::COPY_WRITE);
        }
        GpuCommand::WriteTexture {
            texture: target, ..
        }
        | GpuCommand::WriteTextureRegion {
            texture: target, ..
        } => {
            tracker.record_implicit_use(texture(target), Usage::COPY_WRITE);
        }
        GpuCommand::BuildAccelerationStructure(AccelBuildCommand::BlasTriangles {
            vertex_buffer,
            index_buffer,
            ..
        }) => {
            let read = Usage {
                access: crate::barrier::Access::Read,
                stage: crate::barrier::Stage::ACCEL_BUILD,
            }
            .resolved(false);
            tracker.record_implicit_use(buffer(vertex_buffer), read);
            if let Some(index_buffer) = index_buffer {
                tracker.record_implicit_use(buffer(index_buffer), read);
            }
        }
        _ => {}
    }
}

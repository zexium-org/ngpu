use super::super::derive::derive_barriers;
use super::*;

use crate::barrier::{Access, Stage};

/// Resolved use for a texture read declared in a render pass.
const RENDER_SAMPLED_READ: Usage = Usage::new(
    Access::READ.union(Access::SAMPLED),
    Stage::VERTEX.union(Stage::FRAGMENT).union(Stage::MESH),
);
/// Resolved use for a buffer write declared in a render pass.
const RENDER_STORAGE_WRITE: Usage = Usage::new(
    Access::READ.union(Access::WRITE).union(Access::STORAGE),
    Stage::VERTEX.union(Stage::FRAGMENT).union(Stage::MESH),
);

fn declared(resource: BarrierResource, usage: Usage) -> GraphCommand {
    GraphCommand::Compute(GpuCommand::DeclaredUses(vec![DeclaredUse {
        resource,
        usage,
    }]))
}

fn dispatch() -> GraphCommand {
    GraphCommand::Compute(GpuCommand::Dispatch {
        label: None,
        workgroups_x: 1,
        workgroups_y: 1,
        workgroups_z: 1,
    })
}

fn render_segment(attachments: Vec<crate::handles::TextureHandle>) -> GraphCommand {
    render_segment_depth(attachments, None)
}

fn render_segment_depth(
    attachments: Vec<crate::handles::TextureHandle>,
    depth_attachment: Option<Usage>,
) -> GraphCommand {
    GraphCommand::Render {
        target: crate::handles::RenderTargetHandle::from_raw(1),
        colors: Vec::new(),
        attachments,
        depth_attachment,
        commands: Vec::new(),
    }
}

fn barriers(commands: &[GraphCommand]) -> Vec<ResourceBarrier> {
    commands
        .iter()
        .filter_map(|command| match command {
            GraphCommand::Compute(GpuCommand::ResourceBarrier(list)) => Some(list.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}

#[test]
fn derive_render_attachment_then_compute_sampled_read() -> Result<()> {
    let attachment = BarrierResource::Texture(crate::handles::TextureHandle::from_raw(10));
    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            render_segment(vec![crate::handles::TextureHandle::from_raw(10)]),
            declared(attachment, Usage::COMPUTE_SAMPLED_READ),
            dispatch(),
        ],
        &mut tracker,
    )?;
    // Attachment write -> compute sampled-read barrier before dispatch.
    assert!(matches!(
        derived.as_slice(),
        [
            GraphCommand::Render { .. },
            GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
            GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
            GraphCommand::Compute(GpuCommand::Dispatch { .. }),
        ]
    ));
    assert_eq!(
        barriers(&derived),
        vec![ResourceBarrier {
            resource: attachment,
            before: Usage::COLOR_ATTACHMENT_WRITE,
            after: Usage::COMPUTE_SAMPLED_READ,
        }]
    );
    Ok(())
}

#[test]
fn derive_compute_write_then_render_declared_read() -> Result<()> {
    let texture = BarrierResource::Texture(crate::handles::TextureHandle::from_raw(11));
    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            declared(texture, Usage::COMPUTE_STORAGE_WRITE),
            dispatch(),
            declared(texture, RENDER_SAMPLED_READ),
            render_segment(vec![crate::handles::TextureHandle::from_raw(10)]),
        ],
        &mut tracker,
    )?;
    // Initial barrier before the first dispatch; the write->read
    // barrier lands before the render segment's declared marker.
    assert!(matches!(
        derived.as_slice(),
        [
            GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
            GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
            GraphCommand::Compute(GpuCommand::Dispatch { .. }),
            GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
            GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
            GraphCommand::Render { .. },
        ]
    ));
    assert_eq!(
        barriers(&derived),
        vec![
            ResourceBarrier {
                resource: texture,
                before: Usage::PRESENT_READ,
                after: Usage::COMPUTE_STORAGE_WRITE,
            },
            ResourceBarrier {
                resource: texture,
                before: Usage::COMPUTE_STORAGE_WRITE,
                after: RENDER_SAMPLED_READ,
            },
        ]
    );
    Ok(())
}

#[test]
fn derive_render_read_then_compute_read_needs_no_barrier() -> Result<()> {
    let texture = BarrierResource::Texture(crate::handles::TextureHandle::from_raw(11));
    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            declared(texture, RENDER_SAMPLED_READ),
            render_segment(vec![crate::handles::TextureHandle::from_raw(10)]),
            declared(texture, Usage::COMPUTE_SAMPLED_READ),
            dispatch(),
        ],
        &mut tracker,
    )?;
    assert!(barriers(&derived).is_empty(), "{derived:?}");
    Ok(())
}

#[test]
fn derive_render_declared_write_then_compute_read() -> Result<()> {
    // Declared write persists across the render segment.
    let buffer = BarrierResource::Buffer(crate::handles::BufferHandle::from_raw(20));
    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            declared(buffer, RENDER_STORAGE_WRITE),
            render_segment(vec![crate::handles::TextureHandle::from_raw(10)]),
            declared(buffer, Usage::COMPUTE_STORAGE_READ),
            dispatch(),
        ],
        &mut tracker,
    )?;
    assert_eq!(
        barriers(&derived),
        vec![
            ResourceBarrier {
                resource: buffer,
                before: Usage::PRESENT_READ,
                after: RENDER_STORAGE_WRITE,
            },
            ResourceBarrier {
                resource: buffer,
                before: RENDER_STORAGE_WRITE,
                after: Usage::COMPUTE_STORAGE_READ,
            },
        ]
    );
    Ok(())
}

#[test]
fn derive_depth_write_then_compute_sampled_read() -> Result<()> {
    // Depth write -> compute sampled-read barrier before the marker.
    let depth = BarrierResource::DepthAttachment(crate::handles::RenderTargetHandle::from_raw(1));
    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            render_segment_depth(
                vec![crate::handles::TextureHandle::from_raw(10)],
                Some(Usage::DEPTH_ATTACHMENT_WRITE),
            ),
            declared(depth, Usage::COMPUTE_SAMPLED_READ),
            dispatch(),
        ],
        &mut tracker,
    )?;
    assert!(matches!(
        derived.as_slice(),
        [
            GraphCommand::Render { .. },
            GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
            GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
            GraphCommand::Compute(GpuCommand::Dispatch { .. }),
        ]
    ));
    assert_eq!(
        barriers(&derived),
        vec![ResourceBarrier {
            resource: depth,
            before: Usage::DEPTH_ATTACHMENT_WRITE,
            after: Usage::COMPUTE_SAMPLED_READ,
        }]
    );
    Ok(())
}

#[test]
fn derive_depth_write_then_render_sampled_read() -> Result<()> {
    // Depth write -> next pass declared read: barrier before pass begin.
    let depth = BarrierResource::DepthAttachment(crate::handles::RenderTargetHandle::from_raw(1));
    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            render_segment_depth(
                vec![crate::handles::TextureHandle::from_raw(10)],
                Some(Usage::DEPTH_ATTACHMENT_WRITE),
            ),
            declared(depth, RENDER_SAMPLED_READ),
            render_segment(vec![crate::handles::TextureHandle::from_raw(11)]),
        ],
        &mut tracker,
    )?;
    assert!(matches!(
        derived.as_slice(),
        [
            GraphCommand::Render { .. },
            GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
            GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
            GraphCommand::Render { .. },
        ]
    ));
    assert_eq!(
        barriers(&derived),
        vec![ResourceBarrier {
            resource: depth,
            before: Usage::DEPTH_ATTACHMENT_WRITE,
            after: RENDER_SAMPLED_READ,
        }]
    );
    Ok(())
}

#[test]
fn derive_depth_read_then_sampled_read_needs_no_barrier() -> Result<()> {
    // Depth read -> sampled read needs no barrier; declared write does.
    let depth = BarrierResource::DepthAttachment(crate::handles::RenderTargetHandle::from_raw(1));
    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            render_segment_depth(
                vec![crate::handles::TextureHandle::from_raw(10)],
                Some(Usage::DEPTH_ATTACHMENT_READ),
            ),
            declared(depth, Usage::COMPUTE_SAMPLED_READ),
            dispatch(),
        ],
        &mut tracker,
    )?;
    assert!(barriers(&derived).is_empty(), "{derived:?}");

    let mut tracker = UsageTracker::new();
    let derived = derive_barriers(
        vec![
            render_segment_depth(
                vec![crate::handles::TextureHandle::from_raw(10)],
                Some(Usage::DEPTH_ATTACHMENT_READ),
            ),
            declared(depth, Usage::COMPUTE_STORAGE_WRITE),
            dispatch(),
        ],
        &mut tracker,
    )?;
    assert_eq!(
        barriers(&derived),
        vec![ResourceBarrier {
            resource: depth,
            before: Usage::DEPTH_ATTACHMENT_READ,
            after: Usage::COMPUTE_STORAGE_WRITE,
        }]
    );
    Ok(())
}

#[test]
fn derive_feedback_loop_declaration_is_rejected() {
    // Declaring own depth/color attachments sampled is rejected.
    let depth = BarrierResource::DepthAttachment(crate::handles::RenderTargetHandle::from_raw(1));
    let mut tracker = UsageTracker::new();
    assert!(
        derive_barriers(
            vec![
                declared(depth, RENDER_SAMPLED_READ),
                render_segment_depth(
                    vec![crate::handles::TextureHandle::from_raw(10)],
                    Some(Usage::DEPTH_ATTACHMENT_WRITE)
                ),
            ],
            &mut tracker,
        )
        .is_err()
    );
    let mut tracker = UsageTracker::new();
    assert!(
        derive_barriers(
            vec![
                declared(
                    BarrierResource::Texture(crate::handles::TextureHandle::from_raw(10)),
                    RENDER_SAMPLED_READ
                ),
                render_segment(vec![crate::handles::TextureHandle::from_raw(10)]),
            ],
            &mut tracker,
        )
        .is_err()
    );
    // `ATTACHMENT`-kind declarations are allowed for pre-pass derivation.
    let mut tracker = UsageTracker::new();
    assert!(
        derive_barriers(
            vec![
                declared(
                    BarrierResource::Texture(crate::handles::TextureHandle::from_raw(10)),
                    Usage::COLOR_ATTACHMENT_WRITE
                ),
                render_segment(vec![crate::handles::TextureHandle::from_raw(10)]),
            ],
            &mut tracker,
        )
        .is_ok()
    );
}

#[test]
fn wait_timeout_returns_submit_timeout_for_incomplete_submission() -> Result<()> {
    crate::test_support::with_mock_device(|_device, queue| {
        let completed = queue.submit([])?;
        queue.wait_timeout(completed, Duration::ZERO)?;

        let incomplete = SubmissionIndex::new(queue.context.id(), u64::MAX);
        let error = queue
            .wait_timeout(incomplete, Duration::from_millis(1))
            .expect_err("future submission cannot complete");
        assert!(matches!(
            error,
            NgpuError::SubmitTimeout { timeout } if timeout == Duration::from_millis(1)
        ));
        Ok(())
    })
}

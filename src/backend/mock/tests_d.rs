use super::tests_common::*;
use crate::types::RenderTargetSpec;

use super::*;
#[cfg(feature = "graphics")]
#[test]
fn barrier_read_then_write_needs_barrier() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, READ),
                dispatch(),
                declared(buffer, WRITE),
                dispatch(),
            ],
            None,
        )
        .expect_err("read -> write without barrier must fail");
    backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, READ),
                dispatch(),
                barrier_cmd(buffer, READ, WRITE),
                declared(buffer, WRITE),
                dispatch(),
            ],
            None,
        )
        .expect("read -> barrier -> write");
}

#[test]
fn barrier_read_then_read_is_ok() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, READ),
                dispatch(),
                declared(buffer, READ),
                dispatch(),
            ],
            None,
        )
        .expect("read -> read in one submit");
    backend
        .submit_standalone(ctx, vec![declared(buffer, READ), dispatch()], None)
        .expect("read -> read across submits");
}

#[test]
fn barrier_before_mismatch_fails() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    let err = backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, WRITE),
                dispatch(),
                // `before` claims the prior use was a copy write; it was not.
                barrier_cmd(buffer, Usage::COPY_WRITE, READ),
                declared(buffer, READ),
                dispatch(),
            ],
            None,
        )
        .expect_err("barrier before mismatch must fail");
    assert!(err.to_string().contains("BarrierBeforeMismatch"), "{err}");
}

#[test]
fn barrier_copy_then_declared_read_needs_barrier() {
    let (mut backend, device, ctx, dst) = barrier_setup();
    let src = backend
        .create_buffer(
            device,
            64,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();
    let copy = GpuCommand::CopyBuffer {
        src,
        src_offset: 0,
        dst,
        dst_offset: 0,
        size: 64,
    };
    backend
        .submit_standalone(
            ctx,
            vec![copy.clone(), declared(dst, READ), dispatch()],
            None,
        )
        .expect_err("copy write -> declared read without barrier must fail");
    backend
        .submit_standalone(
            ctx,
            vec![
                copy,
                barrier_cmd(dst, Usage::COPY_WRITE, READ),
                declared(dst, READ),
                dispatch(),
            ],
            None,
        )
        .expect("copy -> barrier -> declared read");
}

#[test]
fn barrier_cross_submit_synced_mismatch_fails() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    backend
        .submit_standalone(ctx, vec![declared(buffer, WRITE), dispatch()], None)
        .expect("first submit writes");
    // The submit boundary syncs the write, but a differing next use still needs a barrier.
    let err = backend
        .submit_standalone(ctx, vec![declared(buffer, READ), dispatch()], None)
        .expect_err("synced write -> read without barrier must fail");
    assert!(err.to_string().contains("SyncedMismatch"), "{err}");
    backend
        .submit_standalone(
            ctx,
            vec![
                barrier_cmd(buffer, WRITE, READ),
                declared(buffer, READ),
                dispatch(),
            ],
            None,
        )
        .expect("barrier at the start of the next submit");
    backend
        .submit_standalone(ctx, vec![declared(buffer, WRITE), dispatch()], None)
        .expect_err("synced read -> write without barrier must fail");
}

#[test]
fn barrier_bindless_inference_is_conservative_for_buffers() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    let index = backend.buffer_bindless_index(buffer).unwrap();
    let bind = GpuCommand::BindResourcesRaw {
        indices: vec![index],
        user: Vec::new(),
        frame_table_base: 0,
    };
    // No declaration: the bound buffer infers as a storage write, so rebinding needs a barrier.
    backend
        .submit_standalone(ctx, vec![bind.clone(), dispatch(), bind, dispatch()], None)
        .expect_err("inferred write -> inferred write must fail");
}

#[test]
fn barrier_host_write_forgets_state() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    backend
        .submit_standalone(ctx, vec![declared(buffer, WRITE), dispatch()], None)
        .unwrap();
    backend.write_buffer(buffer, 0, &[1, 2, 3, 4]).unwrap();
    backend
        .submit_standalone(ctx, vec![declared(buffer, READ), dispatch()], None)
        .expect("host write forgets the synced write");
}

/// Destroy forgets barrier state, so a reused handle starts clean yet its own transitions
/// still validate. Mock handles are monotonic; reuse is simulated via the destroyed handle.
#[test]
fn barrier_destroy_forgets_state_for_reused_buffer_handle() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    backend
        .submit_standalone(ctx, vec![declared(buffer, WRITE), dispatch()], None)
        .unwrap();
    backend.destroy_buffer(buffer);
    backend
        .submit_standalone(ctx, vec![declared(buffer, READ), dispatch()], None)
        .expect("reused handle starts clean: read after old write");
    let err = backend
        .submit_standalone(ctx, vec![declared(buffer, WRITE), dispatch()], None)
        .expect_err("new incarnation read->write without barrier must fail");
    assert!(err.to_string().contains("SyncedMismatch"), "{err}");
    backend
        .submit_standalone(
            ctx,
            vec![
                barrier_cmd(buffer, READ, WRITE),
                declared(buffer, WRITE),
                dispatch(),
            ],
            None,
        )
        .expect("barrier for the new incarnation's transition");
}

#[test]
fn barrier_destroy_forgets_state_for_reused_texture_handle() {
    let (mut backend, device, ctx, _buffer) = barrier_setup();
    let texture = backend
        .create_texture(
            device,
            crate::backend::TextureExtent::single_level(4, 4),
            crate::types::TextureFormat::Rgba8Unorm,
            TextureKind::Direct,
            TextureFlags::empty(),
        )
        .unwrap();
    let declared_tex = |usage: Usage| {
        GpuCommand::DeclaredUses(vec![crate::backend::DeclaredUse {
            resource: BarrierResource::Texture(texture),
            usage,
        }])
    };
    backend
        .submit_standalone(ctx, vec![declared_tex(WRITE), dispatch()], None)
        .unwrap();
    backend.destroy_texture(texture);
    backend
        .submit_standalone(ctx, vec![declared_tex(READ), dispatch()], None)
        .expect("reused handle starts clean: read after old write");
    backend
        .submit_standalone(ctx, vec![declared_tex(WRITE), dispatch()], None)
        .expect_err("new incarnation read->write without barrier must fail");
}

#[cfg(feature = "graphics")]
#[cfg(feature = "graphics")]
#[test]
fn barrier_render_attachment_then_compute_sampled_read() {
    let (mut backend, device, ctx, _buffer) = barrier_setup();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(8, 8))
        .unwrap();
    let attachment = backend.render_target_texture(target, 0).unwrap();
    let segment = || render_segment_cmd(target, attachment, vec![draw_cmd()]);

    // No barrier: rejected and uncommitted, so the corrected stream succeeds.
    backend
        .submit_graph(
            ctx,
            vec![
                segment(),
                GraphCommand::Compute(declared_texture(attachment, Usage::COMPUTE_SAMPLED_READ)),
                GraphCommand::Compute(dispatch()),
            ],
            None,
        )
        .expect_err("attachment write -> sampled read without barrier must fail");
    backend
        .submit_graph(
            ctx,
            vec![
                segment(),
                GraphCommand::Compute(barrier_texture_cmd(
                    attachment,
                    Usage::COLOR_ATTACHMENT_WRITE,
                    Usage::COMPUTE_SAMPLED_READ,
                )),
                GraphCommand::Compute(declared_texture(attachment, Usage::COMPUTE_SAMPLED_READ)),
                GraphCommand::Compute(dispatch()),
            ],
            None,
        )
        .expect("attachment write -> barrier -> declared sampled read");

    // Binding the attachment sampled with no declaration or barrier infers and is rejected.
    let sampled = backend.texture_bindless_sampled_index(attachment).unwrap();
    backend
        .submit_graph(
            ctx,
            vec![
                segment(),
                GraphCommand::Compute(GpuCommand::BindResourcesRaw {
                    indices: vec![sampled],
                    user: Vec::new(),
                    frame_table_base: 0,
                }),
                GraphCommand::Compute(dispatch()),
            ],
            None,
        )
        .expect_err("undeclared sampled read after attachment write must fail");
}

#[cfg(feature = "graphics")]
#[test]
fn barrier_depth_attachment_then_compute_sampled_read() {
    let (mut backend, device, ctx, _buffer) = barrier_setup();
    let target = backend
        .create_render_target_with_depth(
            device,
            &RenderTargetSpec {
                depth: Some(DepthFormat::Depth32Float),
                ..rgba_target(8, 8)
            },
        )
        .unwrap();
    let attachment = backend.render_target_texture(target, 0).unwrap();
    let depth = BarrierResource::DepthAttachment(target);
    let segment =
        |usage| render_segment_depth_cmd(target, attachment, Some(usage), vec![draw_cmd()]);
    let declared_depth = |usage| {
        GraphCommand::Compute(GpuCommand::DeclaredUses(vec![
            crate::backend::DeclaredUse {
                resource: depth,
                usage,
            },
        ]))
    };

    backend
        .submit_graph(
            ctx,
            vec![
                segment(Usage::DEPTH_ATTACHMENT_WRITE),
                declared_depth(Usage::COMPUTE_SAMPLED_READ),
                GraphCommand::Compute(dispatch()),
            ],
            None,
        )
        .expect_err("depth write -> sampled read without barrier must fail");
    backend
        .submit_graph(
            ctx,
            vec![
                segment(Usage::DEPTH_ATTACHMENT_WRITE),
                GraphCommand::Compute(GpuCommand::ResourceBarrier(vec![
                    crate::backend::ResourceBarrier {
                        resource: depth,
                        before: Usage::DEPTH_ATTACHMENT_WRITE,
                        after: Usage::COMPUTE_SAMPLED_READ,
                    },
                ])),
                declared_depth(Usage::COMPUTE_SAMPLED_READ),
                GraphCommand::Compute(dispatch()),
            ],
            None,
        )
        .expect("depth write -> barrier -> declared sampled read");

    // Read-only depth pass needs no barrier before a sampled read.
    backend
        .submit_graph(
            ctx,
            vec![
                segment(Usage::DEPTH_ATTACHMENT_READ),
                declared_depth(Usage::COMPUTE_SAMPLED_READ),
                GraphCommand::Compute(dispatch()),
            ],
            None,
        )
        .expect("depth read -> sampled read needs no barrier");

    let render_read = Usage {
        access: Access::READ | Access::SAMPLED,
        stage: Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
    };
    backend
        .submit_graph(
            ctx,
            vec![
                declared_depth(render_read),
                segment(Usage::DEPTH_ATTACHMENT_WRITE),
            ],
            None,
        )
        .expect_err("declaring own depth attachment sampled must fail");
}

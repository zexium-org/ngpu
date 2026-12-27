use super::super::super::{Access, ResourceUse, Stage, Usage};
use super::super::*;
use super::{make_fixture, make_fixture_with, texture};
use crate::api::Result;
use crate::backend::{BarrierResource, GpuCommand, GraphCommand};
use crate::types::{Color, LoadOp, ResourceAccess, StoreOp};

#[test]
fn user_words_over_limit_are_validation_errors() -> Result<()> {
    let fixture = make_fixture()?;
    let record = |words: &[u32], push_only: bool| -> Result<crate::api::CommandBuffer> {
        let mut encoder = fixture.device.create_command_encoder(None);
        {
            let colors = [ColorAttachment {
                target: &fixture.target,
                index: 0,
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            }];
            let desc = RenderPassDesc {
                label: None,
                colors: &colors,
                depth_clear: None,
            };
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&fixture.render_pipeline);
            if push_only {
                pass.set_push_constants(words);
            } else {
                pass.set_bindings(&[], words);
            }
            pass.draw(0..3, 0..1);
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
            error.to_string().contains("set_bindings uses 9 user words"),
            "unexpected error: {error}"
        );
    }
    Ok(())
}

#[test]
fn declare_uses_emits_marker_before_segment_with_attachments() -> Result<()> {
    let fixture = make_fixture()?;
    let sampled = texture(&fixture.device)?;
    let attachment = fixture.target.texture(0)?;

    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
    let recorded = encoder.finish()?;
    assert!(matches!(
        recorded.commands.as_slice(),
        [
            GraphCommand::Compute(GpuCommand::DeclaredUses(uses)),
            GraphCommand::Render { attachments, .. },
        ] if uses.len() == 1
            && uses[0].resource == BarrierResource::Texture(sampled.raw())
            && uses[0].usage
                == (Usage {
                    access: Access::READ | Access::SAMPLED,
                    stage: Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
                })
            && attachments.as_slice() == [attachment.raw()]
    ));

    // Unconsumed declarations error at finish.
    let mut encoder = fixture.device.create_command_encoder(None);
    {
        let colors = [ColorAttachment {
            target: &fixture.target,
            index: 0,
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        }];
        let desc = RenderPassDesc {
            label: None,
            colors: &colors,
            depth_clear: None,
        };
        let mut pass = encoder.begin_render_pass(&desc);
        pass.set_pipeline(&fixture.render_pipeline);
        pass.declare_uses(&[ResourceUse::texture(&sampled, Access::Read)]);
    }
    assert!(encoder.finish().is_err());
    Ok(())
}

#[test]
fn declare_miss_partial_declaration_is_validation_error() -> Result<()> {
    use crate::validation_env::Validation;
    // Bound sampled texture missing from the declarations.
    let fixture = make_fixture_with(Validation::DECLARE)?;
    let sampled = texture(&fixture.device)?;
    let other = texture(&fixture.device)?;
    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_draw(&mut encoder, Some(&other), Some(&sampled));
    let error = encoder
        .finish()
        .err()
        .expect("partial declaration must be rejected");
    assert!(
        error
            .to_string()
            .contains("was not declared via declare_uses"),
        "unexpected error: {error}"
    );

    // Declaring the bound texture records cleanly.
    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
    encoder.finish()?;

    // Validation off: the same partial declaration records cleanly.
    let fixture = make_fixture_with(Validation::empty())?;
    let sampled = texture(&fixture.device)?;
    let other = texture(&fixture.device)?;
    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_draw(&mut encoder, Some(&other), Some(&sampled));
    encoder.finish()?;
    Ok(())
}

#[test]
fn declare_miss_render_checks_pass_union() -> Result<()> {
    use crate::validation_env::Validation;
    let fixture = make_fixture_with(Validation::DECLARE)?;
    let sampled = texture(&fixture.device)?;
    let other = texture(&fixture.device)?;
    // Two draws binding sampled then other; the second declares only
    // sampled. Covered iff the first draw also declared other, since
    // declarations hoist and union over the pass.
    let record = |declare_other_first: bool| -> Result<crate::api::CommandBuffer> {
        let mut encoder = fixture.device.create_command_encoder(None);
        {
            let colors = [ColorAttachment {
                target: &fixture.target,
                index: 0,
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            }];
            let desc = RenderPassDesc {
                label: None,
                colors: &colors,
                depth_clear: None,
            };
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&fixture.render_pipeline);
            let mut uses = vec![ResourceUse::texture(&sampled, Access::Read)];
            if declare_other_first {
                uses.push(ResourceUse::texture(&other, Access::Read));
            }
            pass.declare_uses(&uses);
            let id = sampled
                .bindless_id(ResourceAccess::Read, 0)
                .expect("sampled bindless id");
            pass.set_bindings(&[id], &[]);
            pass.draw(0..3, 0..1);
            pass.declare_uses(&[ResourceUse::texture(&sampled, Access::Read)]);
            let id = other
                .bindless_id(ResourceAccess::Read, 0)
                .expect("other bindless id");
            pass.set_bindings(&[id], &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.finish()
    };
    record(true)?;
    assert!(record(false).is_err());
    Ok(())
}

#[test]
fn submit_render_then_compute_sampled_read_derives_barrier() -> Result<()> {
    let fixture = make_fixture()?;
    let attachment = fixture.target.texture(0)?;

    // Declared read after attachment write needs no explicit barrier.
    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_draw(&mut encoder, None, None);
    fixture.record_dispatch(
        &mut encoder,
        Some((&attachment, Access::READ | Access::SAMPLED)),
        Some(&attachment),
    );
    fixture.queue.submit([encoder.finish()?])?;
    Ok(())
}

#[test]
fn submit_compute_write_then_render_declared_read_derives_barrier() -> Result<()> {
    let fixture = make_fixture()?;
    let sampled = texture(&fixture.device)?;

    // Compute write -> render declared read -> compute declared read.
    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_dispatch(&mut encoder, Some((&sampled, Access::Write)), None);
    fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
    fixture.record_dispatch(
        &mut encoder,
        Some((&sampled, Access::READ | Access::SAMPLED)),
        Some(&sampled),
    );
    fixture.queue.submit([encoder.finish()?])?;
    Ok(())
}

#[test]
fn submit_missing_declaration_is_rejected_by_mock_validation() -> Result<()> {
    // Sampling an attachment with no declaration/barrier is rejected.
    let fixture = make_fixture()?;
    let attachment = fixture.target.texture(0)?;
    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_draw(&mut encoder, None, None);
    fixture.record_dispatch(&mut encoder, None, Some(&attachment));
    assert!(fixture.queue.submit([encoder.finish()?]).is_err());

    // Binding after compute write without declaring is also rejected.
    let fixture = make_fixture()?;
    let sampled = texture(&fixture.device)?;
    let mut encoder = fixture.device.create_command_encoder(None);
    fixture.record_dispatch(&mut encoder, Some((&sampled, Access::Write)), None);
    fixture.record_draw(&mut encoder, None, Some(&sampled));
    assert!(fixture.queue.submit([encoder.finish()?]).is_err());
    Ok(())
}

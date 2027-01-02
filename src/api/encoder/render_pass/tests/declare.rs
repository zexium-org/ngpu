use super::super::super::super::encoder::{ResourceUse, TextureUse};
use super::super::super::Stage;
use super::super::*;
use super::{texture, with_fixture, with_fixture_with};
use crate::api::encoder::CommandEncoderDesc;
use crate::api::error::Result;
use crate::backend::{BarrierResource, GpuCommand, GraphCommand};
use crate::types::{Color, LoadOp, ResourceAccess, StoreOp};

#[test]
fn user_words_at_limit_are_accepted() -> Result<()> {
    with_fixture(|fixture| -> Result<()> {
        for push_only in [false, true] {
            let mut encoder = fixture
                .device
                .create_command_encoder(&CommandEncoderDesc { label: None });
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
                    proof: None,
                };
                let pass = encoder.begin_render_pass(&desc);
                let mut pass = pass.set_pipeline(&fixture.render_pipeline);
                if push_only {
                    pass.set_push_constants(crate::types::PushWords::new([0; 8]));
                } else {
                    pass.set_bindings(&[], crate::types::PushWords::new([0; 8]));
                }
                pass.draw(
                    crate::types::DrawRange::count(3),
                    crate::types::DrawRange::count(1),
                );
            }
            let _ = encoder.finish()?;
        }
        Ok(())
    })
}

#[test]
fn declare_uses_emits_marker_before_segment_with_attachments() -> Result<()> {
    with_fixture(|fixture| -> Result<()> {
        let sampled = texture(&fixture.device)?;
        let attachment = fixture.target.texture(0)?;

        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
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
                    == TextureUse::FRAGMENT_SAMPLED_READ
                        .at_stage(Stage::VERTEX | Stage::FRAGMENT | Stage::MESH)
                && attachments.as_slice() == [attachment.raw()]
        ));

        // Unconsumed declarations error at finish.
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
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
                proof: None,
            };
            let pass = encoder.begin_render_pass(&desc);
            let mut pass = pass.set_pipeline(&fixture.render_pipeline);
            pass.declare_uses(&[ResourceUse::texture(
                &sampled,
                TextureUse::FRAGMENT_SAMPLED_READ,
            )]);
        }
        assert!(encoder.finish().is_err());
        Ok(())
    })
}

#[test]
fn declare_miss_partial_declaration_is_validation_error() -> Result<()> {
    use crate::validation_env::Validation;
    // Bound sampled texture missing from the declarations.
    with_fixture_with(Validation::DECLARE, |fixture| -> Result<()> {
        let sampled = texture(&fixture.device)?;
        let other = texture(&fixture.device)?;
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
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
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
        fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
        let _ = encoder.finish()?;
        Ok(())
    })?;
    // Validation off: the same partial declaration records cleanly.
    with_fixture_with(Validation::empty(), |fixture| -> Result<()> {
        let sampled = texture(&fixture.device)?;
        let other = texture(&fixture.device)?;
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
        fixture.record_draw(&mut encoder, Some(&other), Some(&sampled));
        let _ = encoder.finish()?;
        Ok(())
    })
}

#[test]
fn declare_miss_render_checks_pass_union() -> Result<()> {
    use crate::validation_env::Validation;
    with_fixture_with(Validation::DECLARE, |fixture| -> Result<()> {
        let sampled = texture(&fixture.device)?;
        let other = texture(&fixture.device)?;
        // Two draws binding sampled then other; the second declares only
        // sampled. Covered iff the first draw also declared other, since
        // declarations hoist and union over the pass.
        let record = |declare_other_first: bool| -> Result<()> {
            let mut encoder = fixture
                .device
                .create_command_encoder(&CommandEncoderDesc { label: None });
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
                    proof: None,
                };
                let pass = encoder.begin_render_pass(&desc);
                let mut pass = pass.set_pipeline(&fixture.render_pipeline);
                let mut uses = vec![ResourceUse::texture(
                    &sampled,
                    TextureUse::FRAGMENT_SAMPLED_READ,
                )];
                if declare_other_first {
                    uses.push(ResourceUse::texture(
                        &other,
                        TextureUse::FRAGMENT_SAMPLED_READ,
                    ));
                }
                pass.declare_uses(&uses);
                let id = sampled
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("sampled bindless id");
                pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
                pass.draw(
                    crate::types::DrawRange::count(3),
                    crate::types::DrawRange::count(1),
                );
                pass.declare_uses(&[ResourceUse::texture(
                    &sampled,
                    TextureUse::FRAGMENT_SAMPLED_READ,
                )]);
                let id = other
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("other bindless id");
                pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
                pass.draw(
                    crate::types::DrawRange::count(3),
                    crate::types::DrawRange::count(1),
                );
            }
            encoder.finish().map(|_| ())
        };
        record(true)?;
        assert!(record(false).is_err());
        Ok(())
    })
}

#[test]
fn submit_render_then_compute_sampled_read_derives_barrier() -> Result<()> {
    with_fixture(|fixture| -> Result<()> {
        let attachment = fixture.target.texture(0)?;

        // Declared read after attachment write needs no explicit barrier.
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
        fixture.record_draw::<crate::api::resource::DirectInterpolatedKind>(
            &mut encoder,
            None,
            None,
        );
        fixture.record_dispatch(
            &mut encoder,
            Some((&attachment, TextureUse::COMPUTE_SAMPLED_READ)),
            Some(&attachment),
        );
        let _ = fixture.queue.submit([encoder.finish()?])?;
        Ok(())
    })
}

#[test]
fn submit_compute_write_then_render_declared_read_derives_barrier() -> Result<()> {
    with_fixture(|fixture| -> Result<()> {
        let sampled = texture(&fixture.device)?;

        // Compute write -> render declared read -> compute declared read.
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
        fixture.record_dispatch(
            &mut encoder,
            Some((&sampled, TextureUse::COMPUTE_STORAGE_WRITE)),
            None,
        );
        fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
        fixture.record_dispatch(
            &mut encoder,
            Some((&sampled, TextureUse::COMPUTE_SAMPLED_READ)),
            Some(&sampled),
        );
        let _ = fixture.queue.submit([encoder.finish()?])?;
        Ok(())
    })
}

#[test]
fn submit_missing_declaration_is_rejected_by_mock_validation() -> Result<()> {
    // Sampling an attachment with no declaration/barrier is rejected.
    with_fixture(|fixture| -> Result<()> {
        let attachment = fixture.target.texture(0)?;
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
        fixture.record_draw::<crate::api::resource::DirectInterpolatedKind>(
            &mut encoder,
            None,
            None,
        );
        fixture.record_dispatch(&mut encoder, None, Some(&attachment));
        assert!(fixture.queue.submit([encoder.finish()?]).is_err());
        Ok(())
    })?;
    // Binding after compute write without declaring is also rejected.
    with_fixture(|fixture| -> Result<()> {
        let sampled = texture(&fixture.device)?;
        let mut encoder = fixture
            .device
            .create_command_encoder(&CommandEncoderDesc { label: None });
        fixture.record_dispatch(
            &mut encoder,
            Some((&sampled, TextureUse::COMPUTE_STORAGE_WRITE)),
            None,
        );
        fixture.record_draw(&mut encoder, None, Some(&sampled));
        assert!(fixture.queue.submit([encoder.finish()?]).is_err());
        Ok(())
    })
}

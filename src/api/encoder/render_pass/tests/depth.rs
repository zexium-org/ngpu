use super::super::super::{ResourceUse, TextureUse, Usage};
use super::super::*;
use super::make_fixture;
use crate::api::{
    Device, Extent2D, Queue, RenderPipeline, RenderPipelineDesc, RenderTarget, RenderTargetDesc,
    Result, ShaderDesc,
};
use crate::backend::{BarrierResource, GraphCommand};
use crate::types::{
    Color, ColorTargetState, DepthFormat, DepthStencilState, DepthWrite, LoadOp, PrimitiveTopology,
    RenderFormat, SampleCount, StoreOp, VertexBufferLayout,
};

/// Depth target plus depth-writing and non-writing pipelines.
fn depth_fixture() -> Result<(
    Device<'static>,
    Queue<'static>,
    RenderTarget<'static>,
    RenderPipeline<'static>,
    RenderPipeline<'static>,
)> {
    let (device, queue) = Device::new_for_test((*crate::test_support::mock_runtime()).clone())?;
    let target = device.create_render_target(&RenderTargetDesc {
        extent: Extent2D::new(
            crate::types::nonzero_u32::<8>(),
            crate::types::nonzero_u32::<8>(),
        ),
        color_formats: vec![RenderFormat::Rgba8Unorm],
        depth: Some(DepthFormat::Depth32Float),
        sample_count: SampleCount::X1,
    })?;
    let shader = device.create_shader(&ShaderDesc {
        label: None,
        source: crate::shaders::TRIANGLE,
        gpu_types: &[],
    })?;
    let pipeline = |depth_write: DepthWrite| {
        device.create_render_pipeline(&RenderPipelineDesc {
            vertex: &shader.view()?,
            fragment: &shader.view()?,
            vertex_layout: VertexBufferLayout::empty(),
            topology: PrimitiveTopology::TriangleList,
            targets: &[ColorTargetState {
                format: RenderFormat::Rgba8Unorm,
                ..Default::default()
            }],
            depth_stencil: Some(DepthStencilState {
                format: DepthFormat::Depth32Float,
                depth_write,
                ..Default::default()
            }),
            sample_count: SampleCount::X1,
        })
    };
    let writing = pipeline(DepthWrite::Enabled)?;
    let read_only = pipeline(DepthWrite::Disabled)?;
    Ok((device, queue, target, writing, read_only))
}

fn record_depth_pass(
    device: &Device<'static>,
    target: &RenderTarget<'static>,
    pipeline: &RenderPipeline<'static>,
    depth_clear: Option<f32>,
) -> Result<Option<Usage>> {
    let colors = [ColorAttachment {
        target,
        index: 0,
        load: LoadOp::Clear(Color::BLACK),
        store: StoreOp::Store,
    }];
    let desc = RenderPassDesc {
        label: None,
        colors: &colors,
        depth_clear,
    };
    let mut encoder = device.create_command_encoder(None);
    {
        let pass = encoder.begin_render_pass(&desc);
        let mut pass = pass.set_pipeline(pipeline);
        pass.draw(
            crate::types::DrawRange::count(3),
            crate::types::DrawRange::count(1),
        );
    }
    let recorded = encoder.finish()?;
    match recorded.commands.as_slice() {
        [
            GraphCommand::Render {
                depth_attachment, ..
            },
        ] => Ok(*depth_attachment),
        other => panic!("expected one render segment, got {other:?}"),
    }
}

#[test]
fn depth_attachment_usage_follows_clear_and_depth_write() -> Result<()> {
    let (device, _queue, target, writing, read_only) = depth_fixture()?;
    // Clear/write combinations are writes.
    assert_eq!(
        record_depth_pass(&device, &target, &writing, Some(1.0))?,
        Some(Usage::DEPTH_ATTACHMENT_WRITE)
    );
    assert_eq!(
        record_depth_pass(&device, &target, &writing, None)?,
        Some(Usage::DEPTH_ATTACHMENT_WRITE)
    );
    assert_eq!(
        record_depth_pass(&device, &target, &read_only, Some(1.0))?,
        Some(Usage::DEPTH_ATTACHMENT_WRITE)
    );
    // Load plus depth test only is a read.
    assert_eq!(
        record_depth_pass(&device, &target, &read_only, None)?,
        Some(Usage::DEPTH_ATTACHMENT_READ)
    );
    // No depth target records nothing.
    let fixture = make_fixture()?;
    assert_eq!(
        record_depth_pass(
            &fixture.device,
            &fixture.target,
            &fixture.render_pipeline,
            Some(1.0)
        )?,
        None
    );
    Ok(())
}

#[test]
fn submit_depth_pass_tracks_and_forgets_on_target_drop() -> Result<()> {
    let (device, queue, target, writing, _read_only) = depth_fixture()?;
    let depth = BarrierResource::DepthAttachment(target.raw());
    let colors = [ColorAttachment {
        target: &target,
        index: 0,
        load: LoadOp::Clear(Color::BLACK),
        store: StoreOp::Store,
    }];
    let desc = RenderPassDesc {
        label: None,
        colors: &colors,
        depth_clear: Some(1.0),
    };
    let mut encoder = device.create_command_encoder(None);
    {
        let pass = encoder.begin_render_pass(&desc);
        let mut pass = pass.set_pipeline(&writing);
        pass.draw(
            crate::types::DrawRange::count(3),
            crate::types::DrawRange::count(1),
        );
    }
    let _ = queue.submit([encoder.finish()?])?;
    assert_eq!(
        queue.context().lock_usage_tracker().synced_usage(&depth),
        Some(Usage::DEPTH_ATTACHMENT_WRITE)
    );
    drop(target);
    assert_eq!(
        queue.context().lock_usage_tracker().synced_usage(&depth),
        None,
        "target drop must forget the depth attachment usage"
    );
    Ok(())
}

#[test]
fn declare_own_color_attachment_sampled_is_feedback_loop() -> Result<()> {
    let fixture = make_fixture()?;
    let attachment = fixture.target.texture(0)?;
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
    let mut encoder = fixture.device.create_command_encoder(None);
    {
        let pass = encoder.begin_render_pass(&desc);
        let mut pass = pass.set_pipeline(&fixture.render_pipeline);
        pass.declare_uses(&[ResourceUse::texture(
            &attachment,
            TextureUse::FRAGMENT_SAMPLED_READ,
        )]);
        pass.draw(
            crate::types::DrawRange::count(3),
            crate::types::DrawRange::count(1),
        );
    }
    assert!(encoder.finish().is_err());
    Ok(())
}

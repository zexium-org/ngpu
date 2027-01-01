mod declare;
mod depth;

use super::super::{Access, CommandEncoder, ResourceUse};
use super::*;
use crate::api::{
    ComputePipeline, ComputePipelineDesc, Device, Queue, RenderPipeline, RenderPipelineDesc,
    RenderTarget, RenderTargetDesc, Result, ShaderDesc, Texture, TextureDesc,
};
use crate::types::{
    Color, ColorTargetState, PrimitiveTopology, ResourceAccess, SampleCount, TextureFlags,
    TextureFormat, TextureKind, VertexBufferLayout,
};

pub(super) struct Fixture {
    pub(super) device: Device,
    pub(super) queue: Queue,
    pub(super) target: RenderTarget,
    pub(super) render_pipeline: RenderPipeline,
    pub(super) compute_pipeline: ComputePipeline,
}

pub(super) fn make_fixture() -> Result<Fixture> {
    make_fixture_with(crate::validation_env::Validation::from_env())
}

pub(super) fn make_fixture_with(validation: crate::validation_env::Validation) -> Result<Fixture> {
    let (device, queue) =
        Device::new((*crate::test_support::mock_runtime_with_validation(validation)).clone())?;
    let target = device.create_render_target(&RenderTargetDesc {
        width: crate::types::nonzero_u32::<8>(),
        height: crate::types::nonzero_u32::<8>(),
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth: None,
        sample_count: SampleCount::X1,
    })?;
    let shader = device.create_shader(&ShaderDesc {
        label: None,
        source: crate::shaders::TRIANGLE,
        gpu_types: &[],
    })?;
    let render_pipeline = device.create_render_pipeline(&RenderPipelineDesc {
        vertex: &shader,
        fragment: &shader,
        vertex_layout: VertexBufferLayout::empty(),
        topology: PrimitiveTopology::TriangleList,
        targets: &[ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            ..Default::default()
        }],
        depth_stencil: None,
        sample_count: SampleCount::X1,
    })?;
    // Pipeline matching the sampled id kind (Texture); mip generation
    // (StorageImage x2) would now fail kind validation.
    let compute_shader = device.create_shader(&ShaderDesc {
        label: None,
        source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                 void cs_main(Interpolated<float4> tex, ThreadId id) {}",
        gpu_types: &[],
    })?;
    let compute_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        label: None,
        shader: &compute_shader,
    })?;
    Ok(Fixture {
        device,
        queue,
        target,
        render_pipeline,
        compute_pipeline,
    })
}

pub(super) fn texture(device: &Device) -> Result<Texture> {
    device.create_texture(&TextureDesc {
        label: None,
        width: crate::types::nonzero_u32::<8>(),
        height: crate::types::nonzero_u32::<8>(),
        format: TextureFormat::Rgba8Unorm,
        kind: TextureKind::DirectInterpolated,
        flags: TextureFlags::empty(),
        mip_levels: 1,
    })
}

impl Fixture {
    /// Record a one-draw pass, optionally declaring/binding sampled use.
    pub(super) fn record_draw(
        &self,
        encoder: &mut CommandEncoder,
        declared: Option<&Texture>,
        bound: Option<&Texture>,
    ) {
        let colors = [ColorAttachment {
            target: &self.target,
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
        pass.set_pipeline(&self.render_pipeline);
        if let Some(texture) = declared {
            pass.declare_uses(&[ResourceUse::texture(texture, Access::Read)]);
        }
        if let Some(texture) = bound {
            let id = texture
                .bindless_id(ResourceAccess::Read, 0)
                .expect("sampled bindless id");
            pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
        }
        pass.draw(
            crate::types::DrawRange::count(3),
            crate::types::DrawRange::count(1),
        );
    }

    pub(super) fn record_dispatch(
        &self,
        encoder: &mut CommandEncoder,
        declared: Option<(&Texture, Access)>,
        bound: Option<&Texture>,
    ) {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(&self.compute_pipeline);
        if let Some((texture, access)) = declared {
            pass.declare_uses(&[ResourceUse::texture(texture, access)]);
        }
        if let Some(texture) = bound {
            let id = texture
                .bindless_id(ResourceAccess::Read, 0)
                .expect("sampled bindless id");
            pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
        }
        pass.dispatch_workgroups(
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
        );
    }
}

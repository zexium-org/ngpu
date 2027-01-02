#[path = "tests/declare.rs"]
mod declare;
#[path = "tests/depth.rs"]
mod depth;

use super::super::super::encoder::{CommandEncoder, ResourceUse, TextureUse};
use super::*;
use crate::api::device::{Device, Queue, SlotPolicy};
use crate::api::encoder::ComputePassDesc;
use crate::api::error::Result;
use crate::api::pipeline::AnySignature;
use crate::api::pipeline::{
    ComputePipeline, ComputePipelineDesc, RenderPipeline, RenderPipelineDesc, RenderTarget,
    RenderTargetDesc,
};
use crate::api::resource::{
    DirectInterpolatedKind, Extent2D, MipLevels, StorageFormat, Texture, TextureDesc,
};
use crate::api::shader::{ComputeStage, ShaderDesc, Unstaged};
use crate::types::{
    Color, ColorTargetState, PrimitiveTopology, RenderFormat, ResourceAccess, SampleCount,
    TextureFlags, VertexBufferLayout,
};

pub(super) struct Fixture<'d> {
    pub(super) device: Device<'d>,
    pub(super) queue: Queue<'d>,
    pub(super) target: RenderTarget<'d, 1>,
    pub(super) render_pipeline: RenderPipeline<'d, 1, AnySignature>,
    pub(super) compute_pipeline: ComputePipeline<'d, AnySignature>,
}

/// Run `f` with a fresh fixture inside its device's brand.
pub(super) fn with_fixture<R>(f: impl for<'d> FnOnce(Fixture<'d>) -> R) -> R {
    with_fixture_with(crate::validation_env::Validation::from_env(), f)
}

/// [`with_fixture`] over a validation-configured mock runtime.
pub(super) fn with_fixture_with<R>(
    validation: crate::validation_env::Validation,
    f: impl for<'d> FnOnce(Fixture<'d>) -> R,
) -> R {
    crate::test_support::with_device(
        (*crate::test_support::mock_runtime_with_validation(validation)).clone(),
        |device, queue| f(build_fixture(device, queue).expect("render pass fixture")),
    )
}

fn build_fixture<'d>(device: Device<'d>, queue: Queue<'d>) -> Result<Fixture<'d>> {
    let target = device.create_render_target(
        SlotPolicy::Wait,
        &RenderTargetDesc {
            label: None,
            extent: Extent2D::new(
                crate::types::nonzero_u32::<8>(),
                crate::types::nonzero_u32::<8>(),
            ),
            color_formats: [RenderFormat::Rgba8Unorm],
            depth: None,
            sample_count: SampleCount::X1,
        },
    )?;
    let shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
        label: None,
        source: crate::shaders::TRIANGLE,
        gpu_types: &[],
    })?;
    let render_pipeline = device.create_render_pipeline(
        None,
        &RenderPipelineDesc {
            label: None,
            vertex: &shader.stage()?,
            fragment: &shader.stage()?,
            vertex_layout: VertexBufferLayout::empty(),
            topology: PrimitiveTopology::TriangleList,
            targets: [ColorTargetState {
                format: RenderFormat::Rgba8Unorm,
                ..Default::default()
            }],
            depth_stencil: None,
            sample_count: SampleCount::X1,
        },
    )?;
    // Pipeline matching the sampled id kind (Texture); mip generation
    // (StorageImage x2) would now fail kind validation.
    let compute_shader = device.create_shader_as::<ComputeStage>(&ShaderDesc {
        label: None,
        source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                 void cs_main(Interpolated<float4> tex, ThreadId id) {}",
        gpu_types: &[],
    })?;
    let compute_pipeline = device.create_compute_pipeline(
        (),
        None,
        &ComputePipelineDesc {
            label: None,
            shader: &compute_shader,
        },
    )?;
    Ok(Fixture {
        device,
        queue,
        target,
        render_pipeline,
        compute_pipeline,
    })
}

pub(super) fn texture<'d>(device: &Device<'d>) -> Result<Texture<'d, DirectInterpolatedKind>> {
    device.create_texture(
        SlotPolicy::Wait,
        &TextureDesc {
            label: None,
            extent: Extent2D::new(
                crate::types::nonzero_u32::<8>(),
                crate::types::nonzero_u32::<8>(),
            ),
            kind: DirectInterpolatedKind {
                format: StorageFormat::Rgba8Unorm,
            },
            flags: TextureFlags::empty(),
            mip_levels: MipLevels::ONE,
        },
    )
}

impl<'d> Fixture<'d> {
    /// Record a one-draw pass, optionally declaring/binding sampled use.
    pub(super) fn record_draw<K: crate::api::resource::TextureKindMarker>(
        &self,
        encoder: &mut CommandEncoder<'d>,
        declared: Option<&Texture<'d, K>>,
        bound: Option<&Texture<'d, K>>,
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
            proof: None,
        };
        let pass = encoder.begin_render_pass(&desc);
        let mut pass = pass.set_pipeline(&self.render_pipeline);
        if let Some(texture) = declared {
            pass.declare_uses(&[ResourceUse::texture(
                texture,
                TextureUse::FRAGMENT_SAMPLED_READ,
            )]);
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

    pub(super) fn record_dispatch<K: crate::api::resource::TextureKindMarker>(
        &self,
        encoder: &mut CommandEncoder<'d>,
        declared: Option<(&Texture<'d, K>, TextureUse)>,
        bound: Option<&Texture<'d, K>>,
    ) {
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        let mut pass = pass.set_pipeline(&self.compute_pipeline);
        if let Some((texture, usage)) = declared {
            pass.declare_uses(&[ResourceUse::texture(texture, usage)]);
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

mod common;

use bytemuck::cast_slice;
use common::{Gpu, with_gpu};
use ngpu::api::device::{Device, SlotPolicy};
use ngpu::api::encoder::{
    Color, ColorAttachment, CommandEncoderDesc, LoadOp, RenderPassDesc, StoreOp,
};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{
    ColorTargetState, DepthStencilState, DepthWrite, PrimitiveTopology, RenderPipelineDesc,
    RenderTarget, RenderTargetDesc, SampleCount, Vertex2D,
};
use ngpu::api::resource::{
    Buffer, BufferDesc, BufferInitDesc, BufferUsage, CompareFunction, DepthFormat, Extent2D,
    MemoryPlacement, RenderFormat, ScatteredKind,
};
use ngpu::api::shader::{ShaderDesc, Unstaged};
use ngpu::api::shaders;

const SIZE: u32 = 4;
const SCISSOR: [u32; 4] = [1, 2, 2, 1];
const BLACK: Color = Color::from_rgb(0, 0, 0);

fn create_target_and_depth<'d>(
    device: &Device<'d>,
) -> Result<(RenderTarget<'d, 1>, Buffer<'d, ScatteredKind>, u32)> {
    let target = device.create_render_target(
        SlotPolicy::Wait,
        &RenderTargetDesc {
            label: None,
            extent: Extent2D::new(
                ngpu::api::resource::nonzero_u32::<SIZE>(),
                ngpu::api::resource::nonzero_u32::<SIZE>(),
            ),
            color_formats: [RenderFormat::Rgba8Unorm],
            depth: Some(DepthFormat::Depth32Float),
            sample_count: SampleCount::X1,
        },
    )?;
    let row = target.depth_row_bytes();
    let depth = device.create_buffer(
        SlotPolicy::Wait,
        &BufferDesc {
            label: Some("depth"),
            size: std::num::NonZeroU64::new(u64::from(row * SIZE))
                .unwrap_or(std::num::NonZeroU64::MIN),
            kind: ScatteredKind {
                element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        },
    )?;
    Ok((target, depth, row))
}

fn check_scissored_depth(words: &[f32], row_words: usize) -> Result<()> {
    let [left, top, width, height] = SCISSOR;
    for (y, line) in (0..SIZE).zip(words.chunks_exact(row_words)) {
        for (x, &value) in (0..SIZE).zip(line) {
            let inside = (left..left + width).contains(&x) && (top..top + height).contains(&y);
            let written = value < 0.5;
            if written != inside {
                return Err(NgpuError::Validation(format!(
                    "depth at ({x}, {y}) is {value}, inside scissor: {inside}"
                )));
            }
        }
    }
    Ok(())
}

/// A full screen draw limited by a scissor writes depth only inside it, and the
/// depth copy returns those values row by row.
#[test]
fn scissored_depth_is_read_back() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let Gpu { device, queue, .. } = gpu;
        let shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
            label: Some("depth_scissor"),
            source: shaders::VERTEX_COLOR_2D,
            gpu_types: &[],
        })?;
        let pipeline = device.create_render_pipeline::<ngpu::api::pipeline::AnySignature, _>(
            None,
            &RenderPipelineDesc {
                label: None,
                vertex: &shader.stage()?,
                fragment: &shader.stage()?,
                vertex_layout: Vertex2D::layout(),
                topology: PrimitiveTopology::TriangleList,
                targets: [ColorTargetState {
                    format: RenderFormat::Rgba8Unorm,
                    ..Default::default()
                }],
                depth_stencil: Some(DepthStencilState {
                    format: DepthFormat::Depth32Float,
                    depth_write: DepthWrite::Enabled,
                    depth_compare: CompareFunction::LessEqual,
                }),
                sample_count: SampleCount::X1,
            },
        )?;
        let corner = |x, y| Vertex2D::new(x, y, BLACK);
        let vertices = [corner(-1.0, -1.0), corner(3.0, -1.0), corner(-1.0, 3.0)];
        let vertex_buffer = device.create_buffer_init_sync(
            SlotPolicy::Wait,
            &BufferInitDesc {
                label: Some("fullscreen"),
                contents: cast_slice(&vertices),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::stride_of::<Vertex2D>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;
        let (target, depth, row) = create_target_and_depth(&device)?;

        let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
            label: Some("depth_scissor"),
        });
        {
            let pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("depth_scissor"),
                colors: &[ColorAttachment {
                    target: &target,
                    index: 0,
                    load: LoadOp::Clear(BLACK),
                    store: StoreOp::Store,
                }],
                depth_clear: Some(1.0),
                proof: None,
            });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(&vertex_buffer, 0);
            let [x, y, width, height] = SCISSOR;
            pass.set_scissor_rect(
                target
                    .prove_scissor(ngpu::api::encoder::ScissorRect::new(x, y, width, height))
                    .expect("scissor fits target"),
            );
            pass.draw(
                ngpu::api::encoder::DrawRange::count(3),
                ngpu::api::encoder::DrawRange::count(1),
            );
        }
        encoder.copy_render_target_depth_to_buffer(
            &target,
            &ngpu::api::resource::BufferSlice::whole(&depth),
        );
        let _ = queue.submit([encoder.finish()?])?;

        let row_words = (row / 4) as usize;
        let mut words = vec![0_f32; row_words * SIZE as usize];
        queue.read_buffer(&depth, 0, bytemuck::cast_slice_mut(&mut words))?;
        check_scissored_depth(&words, row_words)?;
        Ok(())
    })
    .transpose()?;
    Ok(())
}

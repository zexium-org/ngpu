mod common;

use bytemuck::cast_slice;
use common::{Gpu, with_gpu};
use ngpu::api::device::Maintain;
use ngpu::api::device::{Device, SlotPolicy};
use ngpu::api::encoder::{Color, CommandEncoderDesc, LoadOp, StoreOp};
use ngpu::api::encoder::{ColorAttachment, RenderPassDesc};
use ngpu::api::error::Result;
use ngpu::api::pipeline::{
    AnySignature, Blend, BlendState, ColorTargetState, PrimitiveTopology, SampleCount, Vertex2D,
};
use ngpu::api::pipeline::{RenderPipeline, RenderPipelineDesc, RenderTargetDesc};
use ngpu::api::readback::ReadbackRing;
use ngpu::api::resource::{BufferInitDesc, TextureDesc};
use ngpu::api::resource::{
    BufferUsage, DirectKind, Extent2D, MemoryPlacement, MipLevels, RenderFormat, ScatteredKind,
    StorageFormat, TextureFlags, TextureFormat,
};
use ngpu::api::shader::Unstaged;
use ngpu::api::shader::{ShaderDesc, ShaderModule};
use ngpu::api::shaders;

const SIZE: u32 = 4;
const CHANNELS: usize = 4;
const ALPHA_CHANNEL: usize = 3;
const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
/// Allowed error in 8-bit units from UNORM8 quantization and intermediate rounding.
const TOLERANCE: f32 = 2.0;
const UNORM8_MAX: f32 = 255.0;

const BACKGROUND: Color = Color {
    r: 0.0,
    g: 0.0,
    b: 1.0,
    a: 1.0,
};
const RECT_A: Color = Color {
    r: 1.0,
    g: 0.0,
    b: 0.0,
    a: 0.5,
};
const RECT_B: Color = Color {
    r: 0.0,
    g: 1.0,
    b: 0.0,
    a: 0.5,
};

type Rgba = [f32; CHANNELS];

fn color_rgba(color: Color) -> Rgba {
    [color.r, color.g, color.b, color.a]
}

/// `BlendState::ALPHA` CPU reference: `src.rgb*a + dst.rgb*(1-a)`, `a + dst.a*(1-a)`.
fn alpha_reference(src: Rgba, dst: Rgba) -> Rgba {
    let a = src[3];
    std::array::from_fn(|i| {
        if i < ALPHA_CHANNEL {
            dst[i].mul_add(1.0 - a, src[i] * a)
        } else {
            dst[i].mul_add(1.0 - a, a)
        }
    })
}

/// `BlendState::ADDITIVE` CPU reference: `src.rgb*a + dst.rgb`, `a + dst.a` (saturating).
fn additive_reference(src: Rgba, dst: Rgba) -> Rgba {
    let a = src[3];
    std::array::from_fn(|i| {
        let sum = if i < ALPHA_CHANNEL {
            src[i].mul_add(a, dst[i])
        } else {
            a + dst[i]
        };
        sum.min(1.0)
    })
}

fn rect(x0: f32, x1: f32, color: Color) -> [Vertex2D; 6] {
    let corner = |x, y| Vertex2D::new(x, y, color);
    [
        corner(x0, -1.0),
        corner(x1, -1.0),
        corner(x1, 1.0),
        corner(x0, -1.0),
        corner(x1, 1.0),
        corner(x0, 1.0),
    ]
}

/// Column 0: A only; 1-2: A then B overlap; 3: B only.
fn expected_columns(blend: fn(Rgba, Rgba) -> Rgba) -> [Rgba; SIZE as usize] {
    let background = color_rgba(BACKGROUND);
    let (a, b) = (color_rgba(RECT_A), color_rgba(RECT_B));
    let a_over_background = blend(a, background);
    let both = blend(b, a_over_background);
    [a_over_background, both, both, blend(b, background)]
}

fn create_blend_pipeline<'d>(
    device: &Device<'d>,
    blend: BlendState,
    samples: SampleCount,
) -> Result<(
    ShaderModule<'d, Unstaged>,
    RenderPipeline<'d, 1, AnySignature>,
)> {
    let shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
        label: Some("render_blend"),
        source: shaders::VERTEX_COLOR_2D,
        gpu_types: &[],
    })?;
    let pipeline: RenderPipeline<'d, 1, AnySignature> = device.create_render_pipeline(
        None,
        &RenderPipelineDesc {
            label: None,
            vertex: &shader.stage()?,
            fragment: &shader.stage()?,
            vertex_layout: Vertex2D::layout(),
            topology: PrimitiveTopology::TriangleList,
            targets: [ColorTargetState {
                format: RenderFormat::Rgba8Unorm,
                blend: Blend::State(blend),
                ..Default::default()
            }],
            depth_stencil: None,
            sample_count: samples,
        },
    )?;
    Ok((shader, pipeline))
}

fn render_and_read(gpu: &Gpu<'_>, blend: BlendState, samples: SampleCount) -> Result<Vec<u8>> {
    let device = &gpu.device;
    let queue = &gpu.queue;

    let (_shader, pipeline) = create_blend_pipeline(device, blend, samples)?;

    let vertices: Vec<Vertex2D> = [rect(-1.0, 0.5, RECT_A), rect(-0.5, 1.0, RECT_B)].concat();
    let vertex_buffer = device.create_buffer_init_sync(
        SlotPolicy::Wait,
        &BufferInitDesc {
            label: Some("render_blend_vertices"),
            contents: cast_slice(&vertices),
            kind: ScatteredKind {
                element_stride: Some(ngpu::api::resource::stride_of::<Vertex2D>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::empty(),
        },
    )?;

    let target = device.create_render_target(
        SlotPolicy::Wait,
        &RenderTargetDesc {
            label: None,
            extent: Extent2D::new(
                ngpu::api::resource::nonzero_u32::<SIZE>(),
                ngpu::api::resource::nonzero_u32::<SIZE>(),
            ),
            color_formats: [RenderFormat::Rgba8Unorm],
            depth: None,
            sample_count: samples,
        },
    )?;
    let readable = device.create_texture(
        SlotPolicy::Wait,
        &TextureDesc {
            label: Some("render_blend_readable"),
            extent: Extent2D::new(
                ngpu::api::resource::nonzero_u32::<SIZE>(),
                ngpu::api::resource::nonzero_u32::<SIZE>(),
            ),
            kind: DirectKind {
                format: StorageFormat::Rgba8Unorm,
            },
            flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
            mip_levels: MipLevels::ONE,
        },
    )?;
    let mut ring = ReadbackRing::new(
        device,
        queue,
        SIZE,
        SIZE,
        FORMAT,
        std::num::NonZeroUsize::new(3).expect("non-zero"),
    )?;

    let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
        label: Some("render_blend"),
    });
    {
        let pass = encoder.begin_render_pass(&RenderPassDesc {
            label: Some("render_blend"),
            colors: &[ColorAttachment {
                target: &target,
                index: 0,
                load: LoadOp::Clear(BACKGROUND),
                store: StoreOp::Store,
            }],
            depth_clear: None,
            proof: None,
        });
        let mut pass = pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(&vertex_buffer, 0);
        pass.draw(
            ngpu::api::encoder::DrawRange::count(6),
            ngpu::api::encoder::DrawRange::count(1),
        );
        pass.draw(
            ngpu::api::encoder::DrawRange::new(6, 6),
            ngpu::api::encoder::DrawRange::count(1),
        );
    }
    encoder.copy_render_target_to_texture(&target, &readable);
    let ticket = ring.record_copy(&mut encoder, &readable.clone().erase_kind())?;
    let index = queue.submit([encoder.finish()?])?;
    let ticket = ring.commit(ticket, index)?;
    queue.poll(Maintain::WaitForSubmission(index))?;

    let mut pixels = vec![0; ring.byte_len()?];
    if matches!(
        ring.try_read(ticket, &mut pixels)?,
        ngpu::api::readback::ReadbackOutcome::Pending(_)
    ) {
        return Err(ngpu::api::error::NgpuError::Validation(
            "readback not ready".to_string(),
        ));
    }
    Ok(pixels)
}

fn assert_matches_reference(blend: BlendState, reference: fn(Rgba, Rgba) -> Rgba) -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let pixels = render_and_read(&gpu, blend, SampleCount::X1)?;
        let columns = expected_columns(reference);
        let row_bytes = SIZE as usize * CHANNELS;
        if pixels.len() != row_bytes * SIZE as usize {
            return Err(ngpu::api::error::NgpuError::Validation(format!(
                "unexpected readback size {}",
                pixels.len()
            )));
        }

        for (y, row) in pixels.chunks_exact(row_bytes).enumerate() {
            let (texels, _) = row.as_chunks::<CHANNELS>();
            for (x, actual) in texels.iter().enumerate() {
                for (channel, (&got, &want)) in actual.iter().zip(&columns[x]).enumerate() {
                    let want = want.clamp(0.0, 1.0) * UNORM8_MAX;
                    if !matches!(
                        (f32::from(got) - want).abs().partial_cmp(&TOLERANCE),
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    ) {
                        return Err(ngpu::api::error::NgpuError::Validation(format!(
                            "pixel ({x}, {y}) channel {channel}: got {got}, expected {want:.1}"
                        )));
                    }
                }
            }
        }
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn alpha_blend_matches_cpu_reference() -> Result<()> {
    assert_matches_reference(BlendState::ALPHA, alpha_reference)
}

#[test]
fn additive_blend_matches_cpu_reference() -> Result<()> {
    assert_matches_reference(BlendState::ADDITIVE, additive_reference)
}

#[test]
fn msaa_resolve_matches_single_sample() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let single = render_and_read(&gpu, BlendState::ALPHA, SampleCount::X1)?;
        let resolved = render_and_read(&gpu, BlendState::ALPHA, SampleCount::X4)?;
        if single != resolved {
            return Err(ngpu::api::error::NgpuError::Validation(
                "4x resolve differs from single sample".to_string(),
            ));
        }
        Ok(())
    })
    .transpose()?;
    Ok(())
}

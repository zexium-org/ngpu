//! ブレンド状態の統合テスト。2 枚の半透明矩形を重ねて描き、読み戻した画素を CPU 計算と比較する。

mod common;

use bytemuck::cast_slice;
use common::Gpu;
use ngpu::api::Result;
use ngpu::api::builtins;
use ngpu::api::readback::ReadbackRing;
use ngpu::api::{
    BlendState, BufferFlags, BufferKind, Color, ColorTargetState, LoadOp, PrimitiveTopology,
    SampleCount, StoreOp, TextureFlags, TextureFormat, TextureKind, Vertex2D,
};
use ngpu::api::{
    BufferInitDesc, ColorAttachment, Maintain, RenderPassDesc, RenderPipeline, RenderPipelineDesc,
    RenderTargetDesc, ShaderDesc, TextureDesc,
};

const SIZE: u32 = 4;
const CHANNELS: usize = 4;
const ALPHA_CHANNEL: usize = 3;
const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
/// UNORM8 量子化と中間パスの丸めで許容する 8bit 単位の誤差。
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

/// `BlendState::ALPHA` の CPU 参照: color = `src.rgb * a + dst.rgb * (1 - a)`、alpha = `a + dst.a * (1 - a)`。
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

/// `BlendState::ADDITIVE` の CPU 参照: color = `src.rgb * a + dst.rgb`、alpha = `a + dst.a`（飽和）。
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

/// 矩形 `x0..x1` × 全高を 2 三角形で表す（NDC）。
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

/// 列 0 は A のみ、列 1・2 は A→B の重なり、列 3 は B のみが覆う。
fn expected_columns(blend: fn(Rgba, Rgba) -> Rgba) -> [Rgba; SIZE as usize] {
    let background = color_rgba(BACKGROUND);
    let (a, b) = (color_rgba(RECT_A), color_rgba(RECT_B));
    let a_over_background = blend(a, background);
    let both = blend(b, a_over_background);
    [a_over_background, both, both, blend(b, background)]
}

fn render_and_read(gpu: &Gpu, blend: BlendState, samples: SampleCount) -> Result<Vec<u8>> {
    let device = &gpu.device;
    let queue = &gpu.queue;

    let shader = device.create_shader(&ShaderDesc {
        label: Some("render_blend"),
        source: builtins::VERTEX_COLOR_2D,
        gpu_types: &[],
    })?;
    let pipeline: RenderPipeline = device.create_render_pipeline(&RenderPipelineDesc {
        vertex: &shader,
        fragment: &shader,
        vertex_layout: Vertex2D::layout(),
        topology: PrimitiveTopology::TriangleList,
        targets: &[ColorTargetState {
            format: FORMAT,
            blend: Some(blend),
            ..Default::default()
        }],
        depth_stencil: None,
        sample_count: samples,
    })?;

    let vertices: Vec<Vertex2D> = [rect(-1.0, 0.5, RECT_A), rect(-0.5, 1.0, RECT_B)].concat();
    let vertex_buffer = device.create_buffer_init(&BufferInitDesc {
        label: Some("render_blend_vertices"),
        contents: cast_slice(&vertices),
        kind: BufferKind::Scattered,
        element_stride: u32::try_from(size_of::<Vertex2D>()).ok(),
        flags: BufferFlags::empty(),
    })?;

    let target = device.create_render_target(&RenderTargetDesc {
        width: SIZE,
        height: SIZE,
        color_formats: vec![FORMAT],
        depth: None,
        sample_count: samples,
    })?;
    let readable = device.create_texture(&TextureDesc {
        label: Some("render_blend_readable"),
        width: SIZE,
        height: SIZE,
        format: FORMAT,
        kind: TextureKind::Direct,
        flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
        mip_levels: 1,
    })?;
    let mut ring = ReadbackRing::new(device, queue, SIZE, SIZE, FORMAT)?;

    let mut encoder = device.create_command_encoder(Some("render_blend"));
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDesc {
            label: Some("render_blend"),
            colors: &[ColorAttachment {
                target: &target,
                index: 0,
                load: LoadOp::Clear(BACKGROUND),
                store: StoreOp::Store,
            }],
            depth_clear: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(0, &vertex_buffer, 0);
        pass.draw(0..6, 0..1);
        pass.draw(6..12, 0..1);
    }
    encoder.copy_render_target_to_texture(&target, &readable);
    let ticket = ring.record_copy(&mut encoder, &readable)?;
    let index = queue.submit([encoder.finish()?])?;
    ring.commit(ticket, index)?;
    queue.poll(Maintain::WaitForSubmission(index))?;

    let mut pixels = vec![0; ring.byte_len()?];
    if !(ring.try_read(ticket, &mut pixels)?) {
        return Err(ngpu::api::NgpuError::Validation(
            "readback not ready".to_string(),
        ));
    };
    Ok(pixels)
}

fn assert_matches_reference(blend: BlendState, reference: fn(Rgba, Rgba) -> Rgba) -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let pixels = render_and_read(&gpu, blend, SampleCount::X1)?;
    let columns = expected_columns(reference);
    let row_bytes = SIZE as usize * CHANNELS;
    if !(pixels.len() == row_bytes * SIZE as usize) {
        return Err(ngpu::api::NgpuError::Validation(format!(
            "unexpected readback size {}",
            pixels.len()
        )));
    };

    for (y, row) in pixels.chunks_exact(row_bytes).enumerate() {
        let (texels, _) = row.as_chunks::<CHANNELS>();
        for (x, actual) in texels.iter().enumerate() {
            for (channel, (&got, &want)) in actual.iter().zip(&columns[x]).enumerate() {
                let want = want.clamp(0.0, 1.0) * UNORM8_MAX;
                if !matches!(
                    (f32::from(got) - want).abs().partial_cmp(&TOLERANCE),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                ) {
                    return Err(ngpu::api::NgpuError::Validation(format!(
                        "pixel ({x}, {y}) channel {channel}: got {got}, expected {want:.1}"
                    )));
                };
            }
        }
    }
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

/// 画素境界に沿う矩形では、resolve 結果が単一サンプルと一致する。
#[test]
fn msaa_resolve_matches_single_sample() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let single = render_and_read(&gpu, BlendState::ALPHA, SampleCount::X1)?;
    let resolved = render_and_read(&gpu, BlendState::ALPHA, SampleCount::X4)?;
    if !(single == resolved) {
        return Err(ngpu::api::NgpuError::Validation(
            "4x resolve differs from single sample".to_string(),
        ));
    };
    Ok(())
}

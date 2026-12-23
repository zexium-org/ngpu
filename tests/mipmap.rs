mod common;

use std::fmt::Write as _;

use common::Gpu;
use ngpu::api::Result;
use ngpu::api::readback::ReadbackRing;
use ngpu::api::{
    BufferDesc, BufferFlags, BufferKind, ComputePipelineDesc, Maintain, NgpuError, ResourceAccess,
    ShaderDesc, TextureDataLayout, TextureDesc,
};
use ngpu::api::{TextureFlags, TextureFormat, TextureKind};

const SIZE: u32 = 8;
const CHANNELS: usize = 4;
/// Allowed error in 8-bit units from UNORM8 quantization.
const TOLERANCE: i32 = 1;

fn base_pixels() -> Vec<u8> {
    (0..SIZE * SIZE)
        .flat_map(|index| {
            let (x, y) = (index % SIZE, index / SIZE);
            [
                u8::try_from(x * 30).unwrap_or(u8::MAX),
                u8::try_from(y * 30).unwrap_or(u8::MAX),
                u8::try_from((x + y) * 15).unwrap_or(u8::MAX),
                u8::MAX,
            ]
        })
        .collect()
}

fn reduce(level: &[u8], size: usize) -> Vec<u8> {
    let next = (size / 2).max(1);
    let texel = |x: usize, y: usize, channel: usize| {
        i32::from(level[(y.min(size - 1) * size + x.min(size - 1)) * CHANNELS + channel])
    };
    (0..next * next * CHANNELS)
        .map(|offset| {
            let (channel, pixel) = (offset % CHANNELS, offset / CHANNELS);
            let (x, y) = ((pixel % next) * 2, (pixel / next) * 2);
            let sum = texel(x, y, channel)
                + texel(x + 1, y, channel)
                + texel(x, y + 1, channel)
                + texel(x + 1, y + 1, channel);
            u8::try_from((sum + 2) / 4).unwrap_or(u8::MAX)
        })
        .collect()
}

#[test]
fn generated_levels_match_box_filter() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let texture = device.create_texture(&TextureDesc {
        label: Some("mipmap_test"),
        width: SIZE,
        height: SIZE,
        format: TextureFormat::Rgba8Unorm,
        kind: TextureKind::Direct,
        flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
        mip_levels: 0,
    })?;
    if texture.mip_levels() != 4 {
        return Err(ngpu::api::NgpuError::Validation(format!(
            "expected 4 levels, got {}",
            texture.mip_levels()
        )));
    }
    queue.write_texture(
        &texture,
        &base_pixels(),
        &TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: SIZE,
            height: SIZE,
        },
    )?;
    let mut encoder = device.create_command_encoder(Some("generate_mipmaps"));
    encoder.generate_mipmaps(&texture);
    queue.poll(Maintain::WaitForSubmission(
        queue.submit([encoder.finish()?])?,
    ))?;

    let mut expected = base_pixels();
    let mut size = SIZE as usize;
    for level in 0..texture.mip_levels() {
        let mut ring = ReadbackRing::for_mip(device, queue, &texture, level)?;
        let mut copy = device.create_command_encoder(Some("readback"));
        let ticket = ring.record_copy(&mut copy, &texture)?;
        let index = queue.submit([copy.finish()?])?;
        ring.commit(ticket, index)?;
        queue.poll(Maintain::WaitForSubmission(index))?;
        let mut actual = vec![0; ring.byte_len()?];
        if !(ring.try_read(ticket, &mut actual)?) {
            return Err(ngpu::api::NgpuError::Validation(
                "readback not ready".to_string(),
            ));
        }
        if actual.len() != expected.len() {
            return Err(ngpu::api::NgpuError::Validation(format!(
                "level {level}: size mismatch"
            )));
        }
        for (offset, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            if (i32::from(got) - i32::from(want)).abs() > TOLERANCE {
                return Err(ngpu::api::NgpuError::Validation(format!(
                    "level {level} byte {offset}: got {got}, expected {want}"
                )));
            }
        }
        expected = reduce(&expected, size);
        size = (size / 2).max(1);
    }
    Ok(())
}

const WRITE_CONST_SHADER: &str = r"
import ngpu_std;

[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(DirectSpatial<float4> DST, ThreadId id) {
    uint width, height;
    DST.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    DST[id.xy] = float4(0.25, 0.5, 0.75, 1.0);
}
";

const PROBE_SHADER: &str = r"
import ngpu_std;

[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(DirectSpatial<float4> SRC, DirectSpatial<float4> DST,
             Scattered<uint> OUT, ThreadId id) {
    uint src_width, src_height, dst_width, dst_height;
    SRC.GetDimensions(src_width, src_height);
    DST.GetDimensions(dst_width, dst_height);
    if (id.x == 0 && id.y == 0) {
        OUT[0] = src_width;
        OUT[1] = src_height;
        OUT[2] = dst_width;
        OUT[3] = dst_height;
        float4 texel = SRC[uint2(0, 0)];
        OUT[4] = uint(texel.x * 255.0 + 0.5);
        OUT[5] = uint(texel.y * 255.0 + 0.5);
        OUT[6] = uint(texel.z * 255.0 + 0.5);
        OUT[7] = uint(texel.w * 255.0 + 0.5);
    }
    if (id.x >= dst_width || id.y >= dst_height) return;
    DST[id.xy] = SRC[min(id.xy * 2, uint2(src_width - 1, src_height - 1))];
}
";

fn diag_texture(gpu: &Gpu, size: u32, mip_levels: u32) -> Result<ngpu::api::Texture> {
    gpu.device.create_texture(&TextureDesc {
        label: Some("mip_diag"),
        width: size,
        height: size,
        format: TextureFormat::Rgba8Unorm,
        kind: TextureKind::Direct,
        flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
        mip_levels,
    })
}

fn diag_read_level(gpu: &Gpu, texture: &ngpu::api::Texture, level: u32) -> Result<Vec<u8>> {
    let mut ring = ReadbackRing::for_mip(&gpu.device, &gpu.queue, texture, level)?;
    let mut copy = gpu.device.create_command_encoder(Some("diag_readback"));
    let ticket = ring.record_copy(&mut copy, texture)?;
    let index = gpu.queue.submit([copy.finish()?])?;
    ring.commit(ticket, index)?;
    gpu.queue.poll(Maintain::WaitForSubmission(index))?;
    let mut actual = vec![0; ring.byte_len()?];
    if !ring.try_read(ticket, &mut actual)? {
        return Err(NgpuError::Validation("diag readback not ready".to_string()));
    }
    Ok(actual)
}

fn diag_dispatch(gpu: &Gpu, source: &str, bindings: &[ngpu::api::BindlessId]) -> Result<()> {
    let shader = gpu.device.create_shader(&ShaderDesc {
        label: Some("mip_diag"),
        source,
        gpu_types: &[],
    })?;
    let pipeline = gpu.device.create_compute_pipeline(&ComputePipelineDesc {
        label: Some("mip_diag"),
        shader: &shader,
    })?;
    let mut encoder = gpu.device.create_command_encoder(Some("mip_diag"));
    {
        let mut pass = encoder.begin_compute_pass(Some("mip_diag"));
        pass.set_pipeline(&pipeline);
        pass.set_bindings(bindings, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let index = gpu.queue.submit([encoder.finish()?])?;
    gpu.queue.poll(Maintain::WaitForSubmission(index))
}

fn diag_slot(
    texture: &ngpu::api::Texture,
    access: ResourceAccess,
    level: u32,
) -> Result<ngpu::api::BindlessId> {
    texture
        .bindless_id(access, level)
        .ok_or_else(|| NgpuError::Validation(format!("no storage slot for level {level}")))
}

fn first_texel(bytes: &[u8]) -> [u8; CHANNELS] {
    let mut texel = [0; CHANNELS];
    let head = bytes.get(..CHANNELS.min(bytes.len())).unwrap_or(&[]);
    texel
        .get_mut(..head.len())
        .unwrap_or(&mut [])
        .copy_from_slice(head);
    texel
}

/// Stage-by-stage probe for the Metal mipmap failure (level 1 read back as
/// zero after the residency fix in #76). Each stage isolates one suspect:
/// plain storage write, mip-view write, mip-view read + dimensions, and
/// `generate_mipmaps` itself. Fails with the full stage report only when
/// the generated level is wrong, so a passing backend stays green and a
/// failing CI log names the first broken stage.
#[test]
fn mip_stage_diagnostics() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let mut report = String::new();

    // Stage A: single-level storage write (no mip view involved).
    let single = diag_texture(&gpu, 4, 1)?;
    diag_dispatch(
        &gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&single, ResourceAccess::Write, 0)?],
    )?;
    let a = first_texel(&diag_read_level(&gpu, &single, 0)?);
    let _ = write!(
        report,
        "A single-level write texel={a:?} expect=[64, 128, 191, 255]; "
    );

    // Stage B: constant write into the level-1 mip view only.
    let mipped = diag_texture(&gpu, SIZE, 0)?;
    diag_dispatch(
        &gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&mipped, ResourceAccess::Write, 1)?],
    )?;
    let b = first_texel(&diag_read_level(&gpu, &mipped, 1)?);
    let _ = write!(
        report,
        "B mip-view write texel={b:?} expect=[64, 128, 191, 255]; "
    );

    // Stage C: read level 0 through its view, report dimensions and texel,
    // and copy texel (0,0) into level 1.
    let probed = diag_texture(&gpu, SIZE, 0)?;
    gpu.queue.write_texture(
        &probed,
        &base_pixels(),
        &TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: SIZE,
            height: SIZE,
        },
    )?;
    let out = gpu.device.create_buffer(&BufferDesc {
        label: Some("mip_diag_out"),
        size: 32,
        kind: BufferKind::Scattered,
        element_stride: Some(4),
        flags: BufferFlags::COPY_SRC,
    })?;
    let out_slot = out
        .bindless_id(ResourceAccess::ReadWrite)
        .ok_or_else(|| NgpuError::Validation("no storage slot for probe buffer".to_string()))?;
    diag_dispatch(
        &gpu,
        PROBE_SHADER,
        &[
            diag_slot(&probed, ResourceAccess::ReadWrite, 0)?,
            diag_slot(&probed, ResourceAccess::Write, 1)?,
            out_slot,
        ],
    )?;
    let mut words = [0u32; 8];
    gpu.queue
        .read_buffer(&out, 0, bytemuck::cast_slice_mut(&mut words))?;
    let c = first_texel(&diag_read_level(&gpu, &probed, 1)?);
    let _ = write!(
        report,
        "C probe words={words:?} expect=[8, 8, 4, 4, 0, 0, 0, 255] level1={c:?}; "
    );

    // Stage D: generate_mipmaps on a fresh texture.
    let generated = diag_texture(&gpu, SIZE, 0)?;
    gpu.queue.write_texture(
        &generated,
        &base_pixels(),
        &TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: SIZE,
            height: SIZE,
        },
    )?;
    let mut encoder = gpu.device.create_command_encoder(Some("diag_generate"));
    encoder.generate_mipmaps(&generated);
    let index = gpu.queue.submit([encoder.finish()?])?;
    gpu.queue.poll(Maintain::WaitForSubmission(index))?;
    let d0 = first_texel(&diag_read_level(&gpu, &generated, 0)?);
    let d1 = first_texel(&diag_read_level(&gpu, &generated, 1)?);
    let _ = write!(
        report,
        "D generate level0={d0:?} expect=[0, 0, 0, 255] level1={d1:?} expect=[15, 15, 15, 255]"
    );

    if d1[0].abs_diff(15) > 1 {
        return Err(NgpuError::Validation(format!(
            "mip stage diagnostics: {report}"
        )));
    }
    Ok(())
}

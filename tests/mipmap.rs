//! ミップ生成の統合テスト。全段を生成し、各段を読み戻して 2×2 平均の CPU 参照と比較する。

mod common;

use common::Gpu;
use ngpu::api::Result;
use ngpu::api::readback::ReadbackRing;
use ngpu::api::{Maintain, TextureDataLayout, TextureDesc};
use ngpu::api::{TextureFlags, TextureFormat, TextureKind};

const SIZE: u32 = 8;
const CHANNELS: usize = 4;
/// UNORM8 量子化で許容する 8bit 単位の誤差。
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

/// `level` の画素列から 2×2 平均で次段を作る。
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
    if !(texture.mip_levels() == 4) {
        return Err(ngpu::api::NgpuError::Validation(format!(
            "expected 4 levels, got {}",
            texture.mip_levels()
        )));
    };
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
        };
        if !(actual.len() == expected.len()) {
            return Err(ngpu::api::NgpuError::Validation(format!(
                "level {level}: size mismatch"
            )));
        };
        for (offset, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            if !((i32::from(got) - i32::from(want)).abs() <= TOLERANCE) {
                return Err(ngpu::api::NgpuError::Validation(format!(
                    "level {level} byte {offset}: got {got}, expected {want}"
                )));
            };
        }
        expected = reduce(&expected, size);
        size = (size / 2).max(1);
    }
    Ok(())
}

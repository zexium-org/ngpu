mod common;

use common::with_gpu;
use ngpu::api::device::{Maintain, SlotPolicy};
use ngpu::api::encoder::CommandEncoderDesc;
use ngpu::api::error::Result;
use ngpu::api::readback::ReadbackRing;
use ngpu::api::resource::TextureFlags;
use ngpu::api::resource::{
    DirectKind, Extent2D, MipLevels, StorageFormat, TextureDataLayout, TextureDesc,
};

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
    with_gpu(|gpu, adapter_name| -> Result<()> {
        // The Apple Paravirtual device (hosted macOS CI) does not land shader
        // texture accesses reliably: a raw-Metal control with no ngpu code
        // (direct binding, CPU-uploaded texel read back through a shader)
        // failed 32/32 while CPU upload + blit readback and buffer-writing
        // kernels passed 32/32. Mipmap generation is shader texture access,
        // so it cannot be judged on this device; real hardware still runs it.
        if adapter_name.to_lowercase().contains("paravirtual") {
            eprintln!("skipping mipmap test on paravirtual device: {adapter_name}");
            return Ok(());
        }
        let (device, queue) = (&gpu.device, &gpu.queue);
        let texture = device.create_texture(
            SlotPolicy::Wait,
            &TextureDesc {
                label: Some("mipmap_test"),
                extent: Extent2D::new(
                    ngpu::api::resource::nonzero_u32::<SIZE>(),
                    ngpu::api::resource::nonzero_u32::<SIZE>(),
                ),
                kind: DirectKind {
                    format: StorageFormat::Rgba8Unorm,
                },
                flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
                mip_levels: MipLevels::Full,
            },
        )?;
        if texture.mip_levels() != 4 {
            return Err(ngpu::api::error::NgpuError::Validation(format!(
                "expected 4 levels, got {}",
                texture.mip_levels()
            )));
        }
        queue.write_texture_sync(
            &texture.clone().erase_kind(),
            &base_pixels(),
            &TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: SIZE,
                height: SIZE,
            },
        )?;
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
            label: Some("generate_mipmaps"),
        });
        encoder.generate_mipmaps(&texture);
        queue.poll(Maintain::WaitForSubmission(
            queue.submit([encoder.finish()?])?,
        ))?;

        let mut expected = base_pixels();
        let mut size = SIZE as usize;
        for level in 0..texture.mip_levels() {
            let mut ring = ReadbackRing::for_mip(
                device,
                queue,
                &texture.clone().erase_kind(),
                level,
                std::num::NonZeroUsize::new(3).expect("non-zero"),
            )?;
            let mut copy = device.create_command_encoder(&CommandEncoderDesc {
                label: Some("readback"),
            });
            let ticket = ring.record_copy(&mut copy, &texture.clone().erase_kind())?;
            let index = queue.submit([copy.finish()?])?;
            let ticket = ring.commit(ticket, index)?;
            queue.poll(Maintain::WaitForSubmission(index))?;
            let mut actual = vec![0; ring.byte_len()?];
            if matches!(
                ring.try_read(ticket, &mut actual)?,
                ngpu::api::readback::ReadbackOutcome::Pending(_)
            ) {
                return Err(ngpu::api::error::NgpuError::Validation(
                    "readback not ready".to_string(),
                ));
            }
            if actual.len() != expected.len() {
                return Err(ngpu::api::error::NgpuError::Validation(format!(
                    "level {level}: size mismatch"
                )));
            }
            for (offset, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                if (i32::from(got) - i32::from(want)).abs() > TOLERANCE {
                    return Err(ngpu::api::error::NgpuError::Validation(format!(
                        "level {level} byte {offset}: got {got}, expected {want}"
                    )));
                }
            }
            expected = reduce(&expected, size);
            size = (size / 2).max(1);
        }
        Ok(())
    })
    .transpose()?;
    Ok(())
}

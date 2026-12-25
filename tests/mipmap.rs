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

/// Round-6 diagnosis: stage results vary between runs of identical code
/// (E/J/L landed in one run, zero in the next), so serialize the two
/// mipmap tests in-process. Stable results after this point at parallel
/// interference between the two devices; continued variance points at a
/// race inside a single device.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial_guard() -> std::sync::MutexGuard<'static, ()> {
    match SERIAL.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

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
    let _serial = serial_guard();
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

const SAMPLED_READ_SHADER: &str = r"
import ngpu_std;

[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(Interpolated<float4> SRC, Scattered<uint> OUT, ThreadId id) {
    if (id.x == 0 && id.y == 0) {
        float4 texel = SRC[uint2(0, 0)];
        OUT[0] = uint(texel.x * 255.0 + 0.5);
        OUT[1] = uint(texel.y * 255.0 + 0.5);
        OUT[2] = uint(texel.z * 255.0 + 0.5);
        OUT[3] = uint(texel.w * 255.0 + 0.5);
    }
}
";

const WRITE_READ_SHADER: &str = r"
import ngpu_std;

[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(DirectSpatial<float4> DST, Scattered<uint> OUT, ThreadId id) {
    uint width, height;
    DST.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    DST[id.xy] = float4(0.25, 0.5, 0.75, 1.0);
    if (id.x == 0 && id.y == 0) {
        float4 texel = DST[uint2(0, 0)];
        OUT[0] = uint(texel.x * 255.0 + 0.5);
        OUT[1] = uint(texel.y * 255.0 + 0.5);
        OUT[2] = uint(texel.z * 255.0 + 0.5);
        OUT[3] = uint(texel.w * 255.0 + 0.5);
    }
}
";

const STORAGE_READ_SHADER: &str = r"
import ngpu_std;

[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(DirectSpatial<float4> SRC, Scattered<uint> OUT, ThreadId id) {
    if (id.x == 0 && id.y == 0) {
        float4 texel = SRC[uint2(0, 0)];
        OUT[0] = uint(texel.x * 255.0 + 0.5);
        OUT[1] = uint(texel.y * 255.0 + 0.5);
        OUT[2] = uint(texel.z * 255.0 + 0.5);
        OUT[3] = uint(texel.w * 255.0 + 0.5);
    }
}
";

fn diag_texture(gpu: &Gpu, size: u32, mip_levels: u32) -> Result<ngpu::api::Texture> {
    diag_texture_format(
        gpu,
        size,
        mip_levels,
        TextureFormat::Rgba8Unorm,
        TextureKind::Direct,
    )
}

fn diag_texture_format(
    gpu: &Gpu,
    size: u32,
    mip_levels: u32,
    format: TextureFormat,
    kind: TextureKind,
) -> Result<ngpu::api::Texture> {
    gpu.device.create_texture(&TextureDesc {
        label: Some("mip_diag"),
        width: size,
        height: size,
        format,
        kind,
        flags: TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
        mip_levels,
    })
}

fn diag_out_buffer(gpu: &Gpu) -> Result<(ngpu::api::Buffer, ngpu::api::BindlessId)> {
    let out = gpu.device.create_buffer(&BufferDesc {
        label: Some("mip_diag_out"),
        size: 32,
        kind: BufferKind::Scattered,
        element_stride: Some(4),
        flags: BufferFlags::COPY_SRC,
    })?;
    let slot = out
        .bindless_id(ResourceAccess::ReadWrite)
        .ok_or_else(|| NgpuError::Validation("no storage slot for probe buffer".to_string()))?;
    Ok((out, slot))
}

fn diag_read_words(gpu: &Gpu, out: &ngpu::api::Buffer) -> Result<[u32; 8]> {
    let mut words = [0u32; 8];
    gpu.queue
        .read_buffer(out, 0, bytemuck::cast_slice_mut(&mut words))?;
    Ok(words)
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

fn diag_round2(gpu: &Gpu) -> Result<String> {
    let mut report = String::new();
    // Stage E: sampled (read-only argument-buffer array) read of an uploaded
    // texel. Separates "texture array access is broken" from "read-write
    // storage access is broken" (e.g. a device without read-write texture
    // tier 2 / write texture arrays, where dimensions still resolve).
    let sampled = diag_texture_format(
        gpu,
        SIZE,
        1,
        TextureFormat::Rgba8Unorm,
        TextureKind::DirectInterpolated,
    )?;
    gpu.queue.write_texture(
        &sampled,
        &base_pixels(),
        &TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: SIZE,
            height: SIZE,
        },
    )?;
    let (out_e, sampled_out_slot) = diag_out_buffer(gpu)?;
    diag_dispatch(
        gpu,
        SAMPLED_READ_SHADER,
        &[
            diag_slot(&sampled, ResourceAccess::Read, 0)?,
            sampled_out_slot,
        ],
    )?;
    let sampled_words = diag_read_words(gpu, &out_e)?;
    let _ = write!(
        report,
        "E sampled read words={:?} expect=[0, 0, 0, 255]; ",
        &sampled_words[..4]
    );

    // Stage F: Rgba32Float storage write. Same read-write tier requirement
    // as Rgba8Unorm, different format family; separates format conversion
    // from storage access itself.
    let float_tex =
        diag_texture_format(gpu, 4, 1, TextureFormat::Rgba32Float, TextureKind::Direct)?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&float_tex, ResourceAccess::Write, 0)?],
    )?;
    let f_bytes = diag_read_level(gpu, &float_tex, 0)?;
    let mut float_texel = [0f32; 4];
    for (dst, chunk) in float_texel.iter_mut().zip(f_bytes.as_chunks::<4>().0) {
        *dst = f32::from_le_bytes(*chunk);
    }
    let _ = write!(
        report,
        "F rgba32float write texel={float_texel:?} expect=[0.25, 0.5, 0.75, 1.0]; "
    );

    // Stage G: Rgba16Float storage write, reported as raw half bits
    // (0.25=0x3400, 0.5=0x3800, 0.75=0x3a00, 1.0=0x3c00).
    let half_tex = diag_texture_format(gpu, 4, 1, TextureFormat::Rgba16Float, TextureKind::Direct)?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&half_tex, ResourceAccess::Write, 0)?],
    )?;
    let g_bytes = diag_read_level(gpu, &half_tex, 0)?;
    let mut half_bits = [0u16; 4];
    for (dst, chunk) in half_bits.iter_mut().zip(g_bytes.as_chunks::<2>().0) {
        *dst = u16::from_le_bytes(*chunk);
    }
    let _ = write!(
        report,
        "G rgba16float write bits={half_bits:#06x?} expect=[0x3400, 0x3800, 0x3a00, 0x3c00]; "
    );

    // Stage H: write then read back inside one dispatch. Separates the
    // storage write landing from cross-submission visibility / readback.
    let same = diag_texture(gpu, 4, 1)?;
    let (out_h, same_out_slot) = diag_out_buffer(gpu)?;
    diag_dispatch(
        gpu,
        WRITE_READ_SHADER,
        &[
            diag_slot(&same, ResourceAccess::ReadWrite, 0)?,
            same_out_slot,
        ],
    )?;
    let same_words = diag_read_words(gpu, &out_h)?;
    let _ = write!(
        report,
        "H same-dispatch write-read words={:?} expect=[64, 128, 191, 255]; ",
        &same_words[..4]
    );
    Ok(report)
}

/// Round 3: cross-array and storage-read stages. The sampled-narrowing
/// experiment was refuted (writes still zero, stage E regressed), so the
/// storage array is back to the read-write baseline; these stages separate
/// the remaining suspects without changing the layout again:
/// I = storage write then sampled read of the same texture (write landing
/// vs readback path), J = storage read of an uploaded texel on a Direct
/// texture (read side of the storage array alone), K = same on a
/// `DirectInterpolated` texture (texture kind / usage flags).
fn diag_round3(gpu: &Gpu) -> Result<String> {
    let mut report = String::new();
    let cross = diag_texture_format(
        gpu,
        4,
        1,
        TextureFormat::Rgba8Unorm,
        TextureKind::DirectInterpolated,
    )?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&cross, ResourceAccess::Write, 0)?],
    )?;
    let (out_i, out_i_slot) = diag_out_buffer(gpu)?;
    diag_dispatch(
        gpu,
        SAMPLED_READ_SHADER,
        &[diag_slot(&cross, ResourceAccess::Read, 0)?, out_i_slot],
    )?;
    let i_words = diag_read_words(gpu, &out_i)?;
    let _ = write!(
        report,
        "I storage-write sampled-read words={:?} expect=[64, 128, 191, 255]; ",
        &i_words[..4]
    );

    for (label, kind) in [
        ("J", TextureKind::Direct),
        ("K", TextureKind::DirectInterpolated),
    ] {
        let uploaded = diag_texture_format(gpu, SIZE, 1, TextureFormat::Rgba8Unorm, kind)?;
        gpu.queue.write_texture(
            &uploaded,
            &base_pixels(),
            &TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: SIZE,
                height: SIZE,
            },
        )?;
        let (out, out_slot) = diag_out_buffer(gpu)?;
        diag_dispatch(
            gpu,
            STORAGE_READ_SHADER,
            &[
                diag_slot(&uploaded, ResourceAccess::ReadWrite, 0)?,
                out_slot,
            ],
        )?;
        let words = diag_read_words(gpu, &out)?;
        let _ = write!(
            report,
            "{label} storage-read {kind:?} words={:?} expect=[0, 0, 0, 255]; ",
            &words[..4]
        );
    }
    Ok(report)
}

/// Round 4: discriminate read-write texture tier from slot aliasing and
/// access kind. Round 3 left: storage read on Direct works (J), storage
/// read on `DirectInterpolated` is zero (K), every storage write is zero.
/// Slots are encoded at texture creation, so aliasing cannot be toggled
/// from the test; these stages vary what can be varied:
/// L = `DirectInterpolated` storage write then storage read,
/// N = `DirectInterpolated` storage write read back by copy,
/// P = Direct storage write bound `ReadWrite` instead of write-only
/// (access-kind mismatch), S = `Rgba16Float` storage write bound
/// `ReadWrite` (G was write-only and landed only under the `device*`
/// argument-buffer rewrite), T = Direct storage write into the level-0
/// view of a mipped texture (view vs texture itself; A is single-level,
/// B is the level-1 view). If P or S lands, the write-only access kind
/// is the cause; if all stay zero while the printed device traits show
/// no tier-2 read-write textures, the tier is; if tier 2 is present and
/// all stay zero, the encoding/residency path is.
fn diag_round4(gpu: &Gpu) -> Result<String> {
    let mut report = String::new();

    let l_tex = diag_texture_format(
        gpu,
        4,
        1,
        TextureFormat::Rgba8Unorm,
        TextureKind::DirectInterpolated,
    )?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&l_tex, ResourceAccess::Write, 0)?],
    )?;
    let (out_l, out_l_slot) = diag_out_buffer(gpu)?;
    diag_dispatch(
        gpu,
        STORAGE_READ_SHADER,
        &[diag_slot(&l_tex, ResourceAccess::ReadWrite, 0)?, out_l_slot],
    )?;
    let l_words = diag_read_words(gpu, &out_l)?;
    let _ = write!(
        report,
        "L DI storage-write storage-read words={:?} expect=[64, 128, 191, 255]; ",
        &l_words[..4]
    );

    let n_tex = diag_texture_format(
        gpu,
        4,
        1,
        TextureFormat::Rgba8Unorm,
        TextureKind::DirectInterpolated,
    )?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&n_tex, ResourceAccess::Write, 0)?],
    )?;
    let n = first_texel(&diag_read_level(gpu, &n_tex, 0)?);
    let _ = write!(
        report,
        "N DI write copy-readback texel={n:?} expect=[64, 128, 191, 255]; "
    );

    let p_tex = diag_texture(gpu, 4, 1)?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&p_tex, ResourceAccess::ReadWrite, 0)?],
    )?;
    let p = first_texel(&diag_read_level(gpu, &p_tex, 0)?);
    let _ = write!(
        report,
        "P Direct ReadWrite-bound write texel={p:?} expect=[64, 128, 191, 255]; "
    );

    let s_tex = diag_texture_format(gpu, 4, 1, TextureFormat::Rgba16Float, TextureKind::Direct)?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&s_tex, ResourceAccess::ReadWrite, 0)?],
    )?;
    let s_bytes = diag_read_level(gpu, &s_tex, 0)?;
    let mut s_bits = [0u16; 4];
    for (dst, chunk) in s_bits.iter_mut().zip(s_bytes.as_chunks::<2>().0) {
        *dst = u16::from_le_bytes(*chunk);
    }
    let _ = write!(
        report,
        "S rgba16float ReadWrite-bound write bits={s_bits:#06x?} expect=[0x3400, 0x3800, 0x3a00, 0x3c00]; "
    );

    let t_tex = diag_texture(gpu, SIZE, 0)?;
    diag_dispatch(
        gpu,
        WRITE_CONST_SHADER,
        &[diag_slot(&t_tex, ResourceAccess::Write, 0)?],
    )?;
    let t = first_texel(&diag_read_level(gpu, &t_tex, 0)?);
    let _ = write!(
        report,
        "T mipped level0-view write texel={t:?} expect=[64, 128, 191, 255]; "
    );
    Ok(report)
}

/// Round 5: race discrimination. #100 (sampled slot for Direct) was
/// refuted and reverted: E/J/L regressed to zero while G landed, and
/// L/G flipped between runs, so a single pass per stage cannot separate
/// a deterministic encode defect from timing (slot reuse, residency
/// snapshot, argument-buffer CPU writes racing in-flight work, or the
/// parallel sibling test on the same paravirtual GPU). Each probe below
/// repeats four times on fresh textures and reports its bindless slot:
/// variance within one run, or correlation with slot index, points at
/// timing/reuse; a uniform per-kind result points back at encoding.
/// U = Direct write (A), V = `DirectInterpolated` write+storage read (L),
/// W = sampled read (E), X = `Rgba16Float` Direct write (G).
fn diag_round5(gpu: &Gpu) -> Result<String> {
    let mut report = String::new();
    for round in 0..4 {
        let direct = diag_texture(gpu, 4, 1)?;
        let slot = diag_slot(&direct, ResourceAccess::Write, 0)?;
        diag_dispatch(gpu, WRITE_CONST_SHADER, &[slot])?;
        let u = first_texel(&diag_read_level(gpu, &direct, 0)?);
        let _ = write!(report, "U{round}[slot={}]={u:?} ", slot.get());

        let di = diag_texture_format(
            gpu,
            4,
            1,
            TextureFormat::Rgba8Unorm,
            TextureKind::DirectInterpolated,
        )?;
        let slot = diag_slot(&di, ResourceAccess::Write, 0)?;
        diag_dispatch(gpu, WRITE_CONST_SHADER, &[slot])?;
        let (out, out_slot) = diag_out_buffer(gpu)?;
        diag_dispatch(
            gpu,
            STORAGE_READ_SHADER,
            &[diag_slot(&di, ResourceAccess::ReadWrite, 0)?, out_slot],
        )?;
        let v = diag_read_words(gpu, &out)?;
        let _ = write!(report, "V{round}[slot={}]={:?} ", slot.get(), &v[..4]);

        let sampled = diag_texture_format(
            gpu,
            SIZE,
            1,
            TextureFormat::Rgba8Unorm,
            TextureKind::DirectInterpolated,
        )?;
        gpu.queue.write_texture(
            &sampled,
            &base_pixels(),
            &TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: SIZE,
                height: SIZE,
            },
        )?;
        let (out, out_slot) = diag_out_buffer(gpu)?;
        let slot = diag_slot(&sampled, ResourceAccess::Read, 0)?;
        diag_dispatch(gpu, SAMPLED_READ_SHADER, &[slot, out_slot])?;
        let w = diag_read_words(gpu, &out)?;
        let _ = write!(report, "W{round}[slot={}]={:?} ", slot.get(), &w[..4]);

        let half = diag_texture_format(gpu, 4, 1, TextureFormat::Rgba16Float, TextureKind::Direct)?;
        let slot = diag_slot(&half, ResourceAccess::Write, 0)?;
        diag_dispatch(gpu, WRITE_CONST_SHADER, &[slot])?;
        let x_bytes = diag_read_level(gpu, &half, 0)?;
        let mut x_bits = [0u16; 4];
        for (dst, chunk) in x_bits.iter_mut().zip(x_bytes.as_chunks::<2>().0) {
            *dst = u16::from_le_bytes(*chunk);
        }
        let _ = write!(report, "X{round}[slot={}]={x_bits:#06x?}; ", slot.get());
    }
    Ok(report)
}

/// Round 5 first in the report (execution order unchanged): CI logs
/// truncate the tail, and the repeat/variance stages are the ones
/// that discriminate the remaining hypotheses.
fn diag_report(gpu: &Gpu, head: &str) -> Result<String> {
    let round2 = diag_round2(gpu)?;
    let round3 = diag_round3(gpu)?;
    let round4 = diag_round4(gpu)?;
    let round5 = diag_round5(gpu)?;
    Ok(format!(
        "mip stages round5: {round5}{head}{round2}{round3}{round4}"
    ))
}

/// Stage-by-stage probe for the Metal mipmap failure (level 1 read back as
/// zero after the residency fix in #76; stage A then showed even a plain
/// single-level storage write lands as zero while dimensions resolve, so
/// residency of mip views is not the cause). Round 2 stages isolate the
/// remaining suspects: sampled-array read (E), other storage formats
/// (F/G), and same-dispatch write-then-read (H).
/// Fails with the full stage report only when the generated level is
/// wrong, so a passing backend stays green and a failing CI log names
/// the first broken stage.
#[test]
fn mip_stage_diagnostics() -> Result<()> {
    let _serial = serial_guard();
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let mut report = String::from("mip stages: ");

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

    report = diag_report(&gpu, &report)?;

    if d1[0].abs_diff(15) > 1 {
        return Err(NgpuError::Validation(format!(
            "mip stage diagnostics: {report}"
        )));
    }
    Ok(())
}

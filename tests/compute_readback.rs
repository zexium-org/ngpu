mod common;

use common::with_gpu;
use ngpu::api::device::{Device, Queue, SlotPolicy};
use ngpu::api::encoder::{BufferUse, CommandEncoderDesc, ComputePassDesc, ResourceBarrier};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{AnySignature, ComputePipeline, ComputePipelineDesc};
use ngpu::api::resource::ResourceAccess;
use ngpu::api::resource::{
    AnyAccess, AnyCategory, BindlessId, Buffer, BufferDesc, BufferInitDesc, BufferUsage,
    MemoryPlacement, ScatteredKind,
};
use ngpu::api::shader::{ComputeStage, ShaderDesc};

const GROUP_SIZE: u32 = 64;
const WORD_BYTES: u64 = 4;

const DOUBLE_SHADER: &str = r"
import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id) {
    data[id.x] = data[id.x] * 2;
}
";

fn storage_buffer<'d>(device: &Device<'d>, values: &[u32]) -> Result<Buffer<'d, ScatteredKind>> {
    device.create_buffer_init_sync(
        SlotPolicy::Wait,
        &BufferInitDesc {
            label: Some("data"),
            contents: bytemuck::cast_slice(values),
            kind: ScatteredKind {
                element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC,
        },
    )
}

fn read_words<'d>(
    queue: &Queue<'d>,
    buffer: &Buffer<'d, ScatteredKind>,
    first_word: u64,
    count: usize,
) -> Result<Vec<u32>> {
    let mut words = vec![0u32; count];
    queue.read_buffer(
        buffer,
        first_word * WORD_BYTES,
        bytemuck::cast_slice_mut(&mut words),
    )?;
    Ok(words)
}

fn read_write_binding<'d>(
    buffer: &Buffer<'d, ScatteredKind>,
) -> Result<BindlessId<'d, AnyCategory, AnyAccess>> {
    buffer
        .bindless_id(ResourceAccess::ReadWrite)
        .ok_or_else(|| NgpuError::Validation("storage buffer has no UAV binding".to_string()))
}

fn doubling_pipeline<'d>(device: &Device<'d>) -> Result<ComputePipeline<'d, AnySignature>> {
    let shader = device.create_shader_as::<ComputeStage>(&ShaderDesc {
        label: Some("double"),
        source: DOUBLE_SHADER,
        gpu_types: &[],
    })?;
    device.create_compute_pipeline(
        (),
        None,
        &ComputePipelineDesc {
            label: Some("double"),
            shader: &shader,
        },
    )
}

fn sequence(count: u32) -> Vec<u32> {
    (0..count).collect()
}

fn scaled(values: &[u32], factor: u32) -> Vec<u32> {
    values.iter().map(|value| value * factor).collect()
}

#[test]
fn dispatch_doubles_every_element() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let input = sequence(4 * GROUP_SIZE);
        let buffer = storage_buffer(&gpu.device, &input)?;
        let pipeline = doubling_pipeline(&gpu.device)?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("double"),
        });
        {
            let pass = encoder.begin_compute_pass(&ComputePassDesc {
                label: Some("double"),
            });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[read_write_binding(&buffer)?],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::new::<4>(),
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        let _ = gpu.queue.submit([encoder.finish()?])?;

        assert_eq!(
            read_words(&gpu.queue, &buffer, 0, input.len())?,
            scaled(&input, 2)
        );
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn read_buffer_honors_offset() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let input = sequence(2 * GROUP_SIZE);
        let buffer = storage_buffer(&gpu.device, &input)?;
        let pipeline = doubling_pipeline(&gpu.device)?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("double"),
        });
        {
            let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[read_write_binding(&buffer)?],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::new::<2>(),
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        let _ = gpu.queue.submit([encoder.finish()?])?;

        let window: Vec<u32> = (GROUP_SIZE..GROUP_SIZE + 16).collect();
        assert_eq!(
            read_words(&gpu.queue, &buffer, u64::from(GROUP_SIZE), window.len())?,
            scaled(&window, 2)
        );
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn barrier_orders_dependent_dispatches() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let input = sequence(GROUP_SIZE);
        let buffer = storage_buffer(&gpu.device, &input)?;
        let pipeline = doubling_pipeline(&gpu.device)?;
        let binding = read_write_binding(&buffer)?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("chain"),
        });
        for round in 0..2 {
            if round > 0 {
                encoder.barrier::<_, ngpu::api::resource::AnyTextureKind>(&[
                    ResourceBarrier::Buffer {
                        buffer: &buffer,
                        before: BufferUse::COMPUTE_STORAGE_WRITE,
                        after: BufferUse::COMPUTE_STORAGE_WRITE,
                    },
                ]);
            }
            let pass = encoder.begin_compute_pass(&ComputePassDesc {
                label: Some("double"),
            });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(&[binding], ngpu::api::encoder::PushWords::EMPTY);
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        let _ = gpu.queue.submit([encoder.finish()?])?;

        assert_eq!(
            read_words(&gpu.queue, &buffer, 0, input.len())?,
            scaled(&input, 4)
        );
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn indirect_dispatch_reads_group_counts_from_buffer() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let input = sequence(3 * GROUP_SIZE);
        let buffer = storage_buffer(&gpu.device, &input)?;
        let arguments = storage_buffer(&gpu.device, &[3, 1, 1])?;
        let pipeline = doubling_pipeline(&gpu.device)?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("indirect"),
        });
        {
            let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[read_write_binding(&buffer)?],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.dispatch_workgroups_indirect(
                &ngpu::api::resource::BufferSlice::whole(&arguments)
                    .try_aligned::<4>()
                    .unwrap(),
            );
        }
        let _ = gpu.queue.submit([encoder.finish()?])?;

        assert_eq!(
            read_words(&gpu.queue, &buffer, 0, input.len())?,
            scaled(&input, 2)
        );
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn write_buffer_then_read_buffer_round_trips() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let buffer = gpu.device.create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: Some("round_trip"),
                size: ngpu::api::resource::nonzero_u64::<{ 32 * WORD_BYTES }>(),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::COPY_SRC,
            },
        )?;
        let payload: Vec<u32> = (0..8).map(|word| 0xA5A5_0000 + word).collect();
        gpu.queue
            .write_buffer_sync(&buffer, 8 * WORD_BYTES, bytemuck::cast_slice(&payload))?;

        assert_eq!(read_words(&gpu.queue, &buffer, 8, payload.len())?, payload);
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn read_buffer_rejects_out_of_range() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let buffer = storage_buffer(&gpu.device, &sequence(4))?;
        let mut out = [0u8; 16];

        assert!(gpu.queue.read_buffer(&buffer, 8, &mut out).is_err());
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn clear_buffer_zeroes_range_then_dispatch_sees_it() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let buffer = storage_buffer(
            &gpu.device,
            &sequence(16).iter().map(|v| v + 1).collect::<Vec<_>>(),
        )?;
        let pipeline = doubling_pipeline(&gpu.device)?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("clear"),
        });
        encoder.clear_buffer(
            &ngpu::api::resource::BufferSlice::new(&buffer, 4 * WORD_BYTES, 8 * WORD_BYTES)
                .unwrap()
                .try_aligned::<4>()
                .unwrap(),
        );
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
            pass.declare_uses(&[ngpu::api::encoder::ResourceUse::buffer(
                &buffer,
                BufferUse::COMPUTE_STORAGE_WRITE,
            )]);
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[read_write_binding(&buffer)?],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        let _ = gpu.queue.submit([encoder.finish()?])?;

        let mut expected: Vec<u32> = (1..=16).map(|v| v * 2).collect();
        expected[4..12].fill(0);
        assert_eq!(read_words(&gpu.queue, &buffer, 0, 16)?, expected);
        Ok(())
    })
    .transpose()?;
    Ok(())
}

/// A fresh storage buffer rests in DX12 COMMON, where UAV writes are
/// invalid (WARP drops them, readback stays zero). The declared first
/// write must derive the initial-state transition. Regression: ephekta
/// readback staging and geometry scratch buffers were all-zero on WARP.
#[test]
fn declared_write_to_fresh_buffer_lands() -> Result<()> {
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        let buffer = gpu.device.create_buffer(SlotPolicy::Wait, &BufferDesc {
            label: Some("fresh"),
            size: ngpu::api::resource::nonzero_u64::<{ GROUP_SIZE as u64 * WORD_BYTES }>(),
            kind: ScatteredKind {
                element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC,
        })?;
        let shader = gpu.device.create_shader_as::<ComputeStage>(&ShaderDesc {
            label: Some("fill"),
            source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(64, 1, 1)]\nvoid cs_main(Scattered<uint> data, ThreadId id) { data[id.x] = id.x + 1; }\n",
            gpu_types: &[],
        })?;
        let pipeline = gpu.device.create_compute_pipeline::<ngpu::api::pipeline::AnySignature, _>((), None, &ComputePipelineDesc {
            label: Some("fill"),
            shader: &shader,
        })?;
        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc { label: Some("fill") });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
            pass.declare_uses(&[ngpu::api::encoder::ResourceUse::buffer(
                &buffer,
                BufferUse::COMPUTE_STORAGE_WRITE,
            )]);
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(&[read_write_binding(&buffer)?], ngpu::api::encoder::PushWords::EMPTY);
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        let _ = gpu.queue.submit([encoder.finish()?])?;
        let expected: Vec<u32> = (1..=GROUP_SIZE).collect();
        assert_eq!(
            read_words(&gpu.queue, &buffer, 0, GROUP_SIZE as usize)?,
            expected
        );
        Ok(())
    })
    .transpose()?;
    Ok(())
}

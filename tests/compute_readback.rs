mod common;

use common::Gpu;
use ngpu::api::BufferKind;
use ngpu::api::{
    Access, BindlessId, Buffer, BufferDesc, BufferInitDesc, ComputePipeline, ComputePipelineDesc,
    Device, Queue, ResourceBarrier, ShaderDesc, Stage, Usage,
};
use ngpu::api::{BufferFlags, ResourceAccess};
use ngpu::api::{NgpuError, Result};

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

fn storage_buffer(device: &Device, values: &[u32]) -> Result<Buffer> {
    device.create_buffer_init_sync(&BufferInitDesc {
        label: Some("data"),
        contents: bytemuck::cast_slice(values),
        kind: BufferKind::Scattered,
        element_stride: Some(ngpu::api::nonzero_u32::<4>()),
        flags: BufferFlags::COPY_SRC,
    })
}

fn read_words(queue: &Queue, buffer: &Buffer, first_word: u64, count: usize) -> Result<Vec<u32>> {
    let mut words = vec![0u32; count];
    queue.read_buffer(
        buffer,
        first_word * WORD_BYTES,
        bytemuck::cast_slice_mut(&mut words),
    )?;
    Ok(words)
}

fn read_write_binding(buffer: &Buffer) -> Result<BindlessId> {
    buffer
        .bindless_id(ResourceAccess::ReadWrite)
        .ok_or_else(|| NgpuError::Validation("storage buffer has no UAV binding".to_string()))
}

fn doubling_pipeline(device: &Device) -> Result<ComputePipeline> {
    let shader = device.create_shader(&ShaderDesc {
        label: Some("double"),
        source: DOUBLE_SHADER,
        gpu_types: &[],
    })?;
    device.create_compute_pipeline(&ComputePipelineDesc {
        label: Some("double"),
        shader: &shader,
    })
}

const fn compute_usage(access: Access) -> Usage {
    Usage {
        access,
        stage: Stage::Compute,
    }
}

fn sequence(count: u32) -> Vec<u32> {
    (0..count).collect()
}

fn scaled(values: &[u32], factor: u32) -> Vec<u32> {
    values.iter().map(|value| value * factor).collect()
}

#[test]
fn dispatch_doubles_every_element() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let input = sequence(4 * GROUP_SIZE);
    let buffer = storage_buffer(&gpu.device, &input)?;
    let pipeline = doubling_pipeline(&gpu.device)?;

    let mut encoder = gpu.device.create_command_encoder(Some("double"));
    {
        let mut pass = encoder.begin_compute_pass(Some("double"));
        pass.set_pipeline(&pipeline);
        pass.set_bindings(&[read_write_binding(&buffer)?], ngpu::api::PushWords::EMPTY);
        pass.dispatch_workgroups(
            ngpu::api::WorkgroupCount::new::<4>(),
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
        );
    }
    let _ = gpu.queue.submit([encoder.finish()?])?;

    assert_eq!(
        read_words(&gpu.queue, &buffer, 0, input.len())?,
        scaled(&input, 2)
    );
    Ok(())
}

#[test]
fn read_buffer_honors_offset() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let input = sequence(2 * GROUP_SIZE);
    let buffer = storage_buffer(&gpu.device, &input)?;
    let pipeline = doubling_pipeline(&gpu.device)?;

    let mut encoder = gpu.device.create_command_encoder(Some("double"));
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(&pipeline);
        pass.set_bindings(&[read_write_binding(&buffer)?], ngpu::api::PushWords::EMPTY);
        pass.dispatch_workgroups(
            ngpu::api::WorkgroupCount::new::<2>(),
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
        );
    }
    let _ = gpu.queue.submit([encoder.finish()?])?;

    let window: Vec<u32> = (GROUP_SIZE..GROUP_SIZE + 16).collect();
    assert_eq!(
        read_words(&gpu.queue, &buffer, u64::from(GROUP_SIZE), window.len())?,
        scaled(&window, 2)
    );
    Ok(())
}

#[test]
fn barrier_orders_dependent_dispatches() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let input = sequence(GROUP_SIZE);
    let buffer = storage_buffer(&gpu.device, &input)?;
    let pipeline = doubling_pipeline(&gpu.device)?;
    let binding = read_write_binding(&buffer)?;

    let mut encoder = gpu.device.create_command_encoder(Some("chain"));
    for round in 0..2 {
        if round > 0 {
            encoder.barrier(&[ResourceBarrier::Buffer {
                buffer: &buffer,
                before: compute_usage(Access::Write),
                after: compute_usage(Access::Write),
            }]);
        }
        let mut pass = encoder.begin_compute_pass(Some("double"));
        pass.set_pipeline(&pipeline);
        pass.set_bindings(&[binding], ngpu::api::PushWords::EMPTY);
        pass.dispatch_workgroups(
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
        );
    }
    let _ = gpu.queue.submit([encoder.finish()?])?;

    assert_eq!(
        read_words(&gpu.queue, &buffer, 0, input.len())?,
        scaled(&input, 4)
    );
    Ok(())
}

#[test]
fn indirect_dispatch_reads_group_counts_from_buffer() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let input = sequence(3 * GROUP_SIZE);
    let buffer = storage_buffer(&gpu.device, &input)?;
    let arguments = storage_buffer(&gpu.device, &[3, 1, 1])?;
    let pipeline = doubling_pipeline(&gpu.device)?;

    let mut encoder = gpu.device.create_command_encoder(Some("indirect"));
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(&pipeline);
        pass.set_bindings(&[read_write_binding(&buffer)?], ngpu::api::PushWords::EMPTY);
        pass.dispatch_workgroups_indirect(&arguments, 0);
    }
    let _ = gpu.queue.submit([encoder.finish()?])?;

    assert_eq!(
        read_words(&gpu.queue, &buffer, 0, input.len())?,
        scaled(&input, 2)
    );
    Ok(())
}

#[test]
fn write_buffer_then_read_buffer_round_trips() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let buffer = gpu.device.create_buffer(&BufferDesc {
        label: Some("round_trip"),
        size: ngpu::api::nonzero_u64::<{ 32 * WORD_BYTES }>(),
        kind: BufferKind::Scattered,
        element_stride: Some(ngpu::api::nonzero_u32::<4>()),
        flags: BufferFlags::COPY_SRC,
    })?;
    let payload: Vec<u32> = (0..8).map(|word| 0xA5A5_0000 + word).collect();
    gpu.queue
        .write_buffer_sync(&buffer, 8 * WORD_BYTES, bytemuck::cast_slice(&payload))?;

    assert_eq!(read_words(&gpu.queue, &buffer, 8, payload.len())?, payload);
    Ok(())
}

#[test]
fn read_buffer_rejects_out_of_range() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let buffer = storage_buffer(&gpu.device, &sequence(4))?;
    let mut out = [0u8; 16];

    assert!(gpu.queue.read_buffer(&buffer, 8, &mut out).is_err());
    Ok(())
}

#[test]
fn compute_pass_without_pipeline_fails_at_finish() {
    let Some(gpu) = Gpu::acquire() else {
        return;
    };
    let mut encoder = gpu.device.create_command_encoder(Some("invalid"));
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.dispatch_workgroups(
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
        );
    }

    assert!(encoder.finish().is_err());
}

#[test]
fn clear_buffer_zeroes_range_then_dispatch_sees_it() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let buffer = storage_buffer(
        &gpu.device,
        &sequence(16).iter().map(|v| v + 1).collect::<Vec<_>>(),
    )?;
    let pipeline = doubling_pipeline(&gpu.device)?;

    let mut encoder = gpu.device.create_command_encoder(Some("clear"));
    encoder.clear_buffer(&buffer, 4 * WORD_BYTES, Some(8 * WORD_BYTES));
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.declare_uses(&[ngpu::api::ResourceUse::buffer(
            &buffer,
            Access::READ | Access::WRITE,
        )]);
        pass.set_pipeline(&pipeline);
        pass.set_bindings(&[read_write_binding(&buffer)?], ngpu::api::PushWords::EMPTY);
        pass.dispatch_workgroups(
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
        );
    }
    let _ = gpu.queue.submit([encoder.finish()?])?;

    let mut expected: Vec<u32> = (1..=16).map(|v| v * 2).collect();
    expected[4..12].fill(0);
    assert_eq!(read_words(&gpu.queue, &buffer, 0, 16)?, expected);
    Ok(())
}

/// A fresh storage buffer rests in DX12 COMMON, where UAV writes are
/// invalid (WARP drops them, readback stays zero). The declared first
/// write must derive the initial-state transition. Regression: ephekta
/// readback staging and geometry scratch buffers were all-zero on WARP.
#[test]
fn declared_write_to_fresh_buffer_lands() -> Result<()> {
    let Some(gpu) = Gpu::acquire() else {
        return Ok(());
    };
    let buffer = gpu.device.create_buffer(&BufferDesc {
        label: Some("fresh"),
        size: ngpu::api::nonzero_u64::<{ GROUP_SIZE as u64 * WORD_BYTES }>(),
        kind: BufferKind::Scattered,
        element_stride: Some(ngpu::api::nonzero_u32::<4>()),
        flags: BufferFlags::COPY_SRC,
    })?;
    let shader = gpu.device.create_shader(&ShaderDesc {
        label: Some("fill"),
        source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(64, 1, 1)]\nvoid cs_main(Scattered<uint> data, ThreadId id) { data[id.x] = id.x + 1; }\n",
        gpu_types: &[],
    })?;
    let pipeline = gpu.device.create_compute_pipeline(&ComputePipelineDesc {
        label: Some("fill"),
        shader: &shader,
    })?;
    let mut encoder = gpu.device.create_command_encoder(Some("fill"));
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.declare_uses(&[ngpu::api::ResourceUse::buffer(&buffer, Access::WRITE)]);
        pass.set_pipeline(&pipeline);
        pass.set_bindings(&[read_write_binding(&buffer)?], ngpu::api::PushWords::EMPTY);
        pass.dispatch_workgroups(
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
            ngpu::api::WorkgroupCount::ONE,
        );
    }
    let _ = gpu.queue.submit([encoder.finish()?])?;
    let expected: Vec<u32> = (1..=GROUP_SIZE).collect();
    assert_eq!(
        read_words(&gpu.queue, &buffer, 0, GROUP_SIZE as usize)?,
        expected
    );
    Ok(())
}

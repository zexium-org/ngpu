//! Diagnostic for the ephekta DX12/WARP access violation
//! (`tsdf_invalid_parameters_are_rejected`, worked around on the ephekta
//! side by waiting before test end): submit fire-and-forget work and drop
//! everything without any wait, mirroring that shape — upload, compute
//! dispatch, buffer clear, then resources first and device/instance last.
//!
//! Teardown is expected to flush and wait internally on every backend, so
//! these tests must simply pass. If one crashes, the DX12 teardown stage
//! markers (`[ngpu dx12] teardown ...`, debug builds) in the log show
//! which stage never completed; bisect by drop order from there.

use ngpu::api::device::{AdapterRequestDesc, Device, Instance, Queue, RuntimeDesc, SlotPolicy};
use ngpu::api::encoder::{BufferUse, CommandEncoderDesc, ComputePassDesc};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{AnySignature, ComputePipeline, ComputePipelineDesc};
use ngpu::api::resource::{
    AnyAccess, AnyCategory, BindlessId, Buffer, BufferDesc, BufferInitDesc, BufferUsage,
    MemoryPlacement, ResourceAccess, ScatteredKind,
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

/// Owns the instance so the drop order is explicit in each test.
struct Rig<'d> {
    device: Device<'d>,
    queue: Queue<'d>,
    instance: Instance,
}

fn with_rig<R>(f: impl for<'d> FnOnce(Rig<'d>) -> R) -> Option<R> {
    let instance = Instance::new().ok()?;
    let adapter = instance
        .request_adapter(&AdapterRequestDesc::default())
        .ok()?;
    let runtime = adapter.request_runtime(&RuntimeDesc::default()).ok()?;
    Device::with(runtime, |device, queue| {
        f(Rig {
            device,
            queue,
            instance,
        })
    })
    .ok()
}

fn storage_buffer<'d>(device: &Device<'d>, words: u32) -> Result<Buffer<'d, ScatteredKind>> {
    let values: Vec<u32> = (0..words).collect();
    device.create_buffer_init_sync(
        SlotPolicy::Wait,
        &BufferInitDesc {
            label: Some("teardown"),
            contents: bytemuck::cast_slice(&values),
            kind: ScatteredKind {
                element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC,
        },
    )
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

fn read_write_binding<'d>(
    buffer: &Buffer<'d, ScatteredKind>,
) -> Result<BindlessId<'d, AnyCategory, AnyAccess>> {
    buffer
        .bindless_id(ResourceAccess::ReadWrite)
        .ok_or_else(|| NgpuError::Validation("storage buffer has no UAV binding".to_string()))
}

fn dispatch<'d>(
    rig: &Rig<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
    buffer: &Buffer<'d, ScatteredKind>,
) -> Result<()> {
    let mut encoder = rig.device.create_command_encoder(&CommandEncoderDesc {
        label: Some("teardown"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDesc {
            label: Some("double"),
        });
        pass.declare_uses(&[ngpu::api::encoder::ResourceUse::buffer(
            buffer,
            BufferUse::COMPUTE_STORAGE_WRITE,
        )]);
        let mut pass = pass.set_pipeline(pipeline);
        pass.set_bindings(
            &[read_write_binding(buffer)?],
            ngpu::api::encoder::PushWords::EMPTY,
        );
        pass.dispatch_workgroups(
            ngpu::api::encoder::WorkgroupCount::new::<4>(),
            ngpu::api::encoder::WorkgroupCount::ONE,
            ngpu::api::encoder::WorkgroupCount::ONE,
        );
    }
    let _ = rig.queue.submit([encoder.finish()?])?;
    Ok(())
}

/// The ephekta shape: upload, dispatch, clear — all fire-and-forget —
/// then drop resources first and never wait. Repeated so a teardown race
/// against the submission worker gets several chances to fire.
#[test]
fn drop_after_fire_and_forget_submits() -> Result<()> {
    for _ in 0..4 {
        let Some(result) = with_rig(|rig| -> Result<()> {
            let buffer = storage_buffer(&rig.device, 4 * GROUP_SIZE)?;
            let scratch =
                rig.device.create_buffer(
                    SlotPolicy::Wait,
                    &BufferDesc {
                        label: Some("teardown-scratch"),
                        size: ngpu::api::resource::nonzero_u64::<
                            { 4 * GROUP_SIZE as u64 * WORD_BYTES },
                        >(),
                        kind: ScatteredKind {
                            element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                            placement: MemoryPlacement::DeviceLocal,
                        },
                        usage: BufferUsage::COPY_SRC,
                    },
                )?;
            let pipeline = doubling_pipeline(&rig.device)?;

            // Upload (device-queue path on DX12), dispatch (context queue),
            // clear (device queue again): no fence wait anywhere.
            let payload: Vec<u32> = (0..4 * GROUP_SIZE).collect();
            rig.queue
                .write_buffer_sync(&scratch, 0, bytemuck::cast_slice(&payload))?;
            dispatch(&rig, &pipeline, &buffer)?;
            let mut encoder = rig.device.create_command_encoder(&CommandEncoderDesc {
                label: Some("teardown-clear"),
            });
            encoder.clear_buffer(
                &ngpu::api::resource::BufferSlice::whole(&scratch)
                    .try_aligned::<4>()
                    .unwrap(),
            );
            let _ = rig.queue.submit([encoder.finish()?])?;

            // Resources first, then queue/device/instance, still no wait.
            drop(pipeline);
            drop(scratch);
            drop(buffer);
            drop(rig.queue);
            drop(rig.device);
            drop(rig.instance);
            Ok(())
        }) else {
            return Ok(());
        };
        result?;
    }
    Ok(())
}

/// A deep backlog of queued dispatches, dropped with the worker still
/// holding unexecuted submissions.
#[test]
fn drop_with_deep_submission_backlog() -> Result<()> {
    with_rig(|rig| -> Result<()> {
        let buffer = storage_buffer(&rig.device, 4 * GROUP_SIZE)?;
        let pipeline = doubling_pipeline(&rig.device)?;
        for _ in 0..64 {
            dispatch(&rig, &pipeline, &buffer)?;
        }

        drop(pipeline);
        drop(buffer);
        drop(rig.queue);
        drop(rig.device);
        drop(rig.instance);
        Ok(())
    })
    .transpose()?;
    Ok(())
}

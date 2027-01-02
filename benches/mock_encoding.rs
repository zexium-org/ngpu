//! Headless mock-backend benchmarks (no GPU, std timing only).
//! Run: `cargo bench --no-default-features --features mock --bench mock_encoding`
//! (`NGPU_BENCH_QUICK=1` for a smoke run). See `benches/README.md`.

use ngpu::api::device::{Device, Maintain, Queue, SlotPolicy};
use ngpu::api::encoder::{
    BufferUse, CommandBuffer, CommandEncoderDesc, ComputePassDesc, ResourceUse,
};
use ngpu::api::pipeline::{AnySignature, ComputePipeline, ComputePipelineDesc};
use ngpu::api::resource::{Buffer, BufferDesc, BufferUsage, MemoryPlacement, ScatteredKind};
use ngpu::api::shader::{ComputeStage, ShaderDesc};
use std::hint::black_box;
use std::sync::Barrier;
use std::time::{Duration, Instant};

fn quick() -> bool {
    std::env::var_os("NGPU_BENCH_QUICK").is_some_and(|v| v != "0")
}

/// Counts stay far below `u32::MAX`; saturating keeps the conversion lossless here.
fn count_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

#[expect(
    clippy::expect_used,
    reason = "benchmark setup failure is fatal: there is no measurement to report"
)]
fn make_buffer<'d>(device: &Device<'d>) -> Buffer<'d, ScatteredKind> {
    device
        .create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: Some("bench"),
                size: ngpu::api::resource::nonzero_u64::<64>(),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            },
        )
        .expect("create bench buffer")
}

#[expect(
    clippy::expect_used,
    reason = "benchmark setup failure is fatal: there is no measurement to report"
)]
fn make_pipeline<'d>(device: &Device<'d>) -> ComputePipeline<'d, AnySignature> {
    let shader = device
        .create_shader_as::<ComputeStage>(&ShaderDesc {
            label: Some("bench"),
            source: ngpu::api::shaders::GENERATE_MIPMAP,
            gpu_types: &[],
        })
        .expect("create bench shader");
    device
        .create_compute_pipeline(
            (),
            None,
            &ComputePipelineDesc {
                label: Some("bench"),
                shader: &shader,
            },
        )
        .expect("create bench pipeline")
}

/// Command buffer is dropped, not submitted: pure recording cost.
#[expect(
    clippy::expect_used,
    reason = "benchmark recording failure is fatal: there is no measurement to report"
)]
fn record_passes<'d>(
    device: &Device<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
    buffer: &Buffer<'d, ScatteredKind>,
    passes: usize,
) {
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
        label: Some("bench"),
    });
    for i in 0..passes {
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        let mut pass = pass.set_pipeline(pipeline);
        pass.declare_uses(&[ResourceUse::buffer(
            buffer,
            BufferUse::COMPUTE_STORAGE_WRITE,
        )]);
        pass.set_push_constants(ngpu::api::encoder::PushWords::new([
            u32::try_from(i).unwrap_or(u32::MAX)
        ]));
        pass.dispatch_workgroups(
            ngpu::api::encoder::WorkgroupCount::ONE,
            ngpu::api::encoder::WorkgroupCount::ONE,
            ngpu::api::encoder::WorkgroupCount::ONE,
        );
    }
    let recorded = encoder.finish().expect("finish bench encoder");
    let _ = black_box(recorded);
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples.get(samples.len() / 2).copied().unwrap_or_default()
}

/// Workers spawn once and release through a barrier, excluding spawn cost.
fn bench_parallel_encoding<'d>(device: &Device<'d>, pipeline: &ComputePipeline<'d, AnySignature>) {
    let total_passes: usize = if quick() { 4_096 } else { 16_384 };
    let batches: usize = if quick() { 3 } else { 10 };
    let rounds = 5;
    println!(
        "parallel encoding: {total_passes} passes/batch x {batches} batches, median of {rounds}"
    );
    println!("threads  median_ms  passes/s     ns/pass  speedup");
    let mut baseline: Option<Duration> = None;
    for threads in [1_usize, 2, 4, 8] {
        let buffers: Vec<Buffer<'d, ScatteredKind>> =
            (0..threads).map(|_| make_buffer(device)).collect();
        let per_thread = total_passes / threads;
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let barrier = Barrier::new(threads + 1);
            let elapsed = std::thread::scope(|scope| {
                for buffer in &buffers {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        for _ in 0..batches {
                            record_passes(device, pipeline, buffer, per_thread);
                        }
                        barrier.wait();
                    });
                }
                barrier.wait();
                let start = Instant::now();
                barrier.wait();
                start.elapsed()
            });
            samples.push(elapsed);
        }
        let took = median(&mut samples);
        let passes = count_f64(per_thread * threads * batches);
        let secs = took.as_secs_f64();
        let base = *baseline.get_or_insert(took);
        println!(
            "{threads:>7}  {:>9.3}  {:>10.0}  {:>7.1}  {:>6.2}x",
            secs * 1e3,
            passes / secs,
            secs * 1e9 / passes,
            base.as_secs_f64() / secs,
        );
    }
}

#[expect(
    clippy::expect_used,
    reason = "benchmark recording failure is fatal: there is no measurement to report"
)]
fn record_declared<'d>(
    device: &Device<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
    buffers: &[Buffer<'d, ScatteredKind>],
    access: BufferUse,
) -> CommandBuffer<'d> {
    let uses: Vec<ResourceUse<'d, '_, ScatteredKind>> = buffers
        .iter()
        .map(|buffer| ResourceUse::buffer(buffer, access))
        .collect();
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
        label: Some("bench"),
    });
    {
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        let mut pass = pass.set_pipeline(pipeline);
        pass.declare_uses(&uses);
        pass.dispatch_workgroups(
            ngpu::api::encoder::WorkgroupCount::ONE,
            ngpu::api::encoder::WorkgroupCount::ONE,
            ngpu::api::encoder::WorkgroupCount::ONE,
        );
    }
    encoder.finish().expect("finish bench encoder")
}

/// Submissions pre-recorded outside the timed region, access alternating so every resource
/// transitions. Measures the whole `Queue::submit` path, not derivation alone.
#[expect(
    clippy::expect_used,
    reason = "benchmark submit failure is fatal: there is no measurement to report"
)]
fn bench_barrier_derivation<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
) {
    let max_resources = 1_024_usize;
    let buffers: Vec<Buffer<'d, ScatteredKind>> =
        (0..max_resources).map(|_| make_buffer(device)).collect();
    let rounds = 3;
    println!("\nbarrier derivation (submit path, alternating write/read):");
    println!("resources  submits  median_us/submit  ns/resource  incremental_ns/resource");
    let mut baseline_ns: Option<f64> = None;
    for resources in [0_usize, 16, 64, 256, 1_024] {
        let declared = buffers.get(..resources).unwrap_or_default();
        // Keep total declared uses per round roughly constant.
        let submits = (262_144 / resources.max(1)).clamp(50, 2_000);
        let submits = if quick() { submits / 4 } else { submits };
        // Prime the tracker so the first timed submission also transitions.
        for access in [
            BufferUse::COMPUTE_STORAGE_WRITE,
            BufferUse::COMPUTE_SHADER_READ,
        ] {
            let _ = queue
                .submit([record_declared(device, pipeline, declared, access)])
                .expect("warmup submit");
        }
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let recorded: Vec<CommandBuffer<'d>> = (0..submits)
                .map(|i| {
                    let access = if i % 2 == 0 {
                        BufferUse::COMPUTE_STORAGE_WRITE
                    } else {
                        BufferUse::COMPUTE_SHADER_READ
                    };
                    record_declared(device, pipeline, declared, access)
                })
                .collect();
            let start = Instant::now();
            for command_buffer in recorded {
                let _ = queue.submit([command_buffer]).expect("bench submit");
            }
            samples.push(start.elapsed());
            queue.poll(Maintain::Wait).expect("drain mock queue");
        }
        let took = median(&mut samples);
        let ns_per_submit = took.as_secs_f64() * 1e9 / count_f64(submits);
        let base = *baseline_ns.get_or_insert(ns_per_submit);
        let incremental = if resources == 0 {
            0.0
        } else {
            (ns_per_submit - base) / count_f64(resources)
        };
        println!(
            "{resources:>9}  {submits:>7}  {:>16.3}  {:>11.1}  {:>23.1}",
            ns_per_submit / 1e3,
            if resources == 0 {
                0.0
            } else {
                ns_per_submit / count_f64(resources)
            },
            incremental,
        );
    }
}

#[expect(
    clippy::expect_used,
    reason = "benchmark setup failure is fatal: there is no measurement to report"
)]
fn main() {
    // `cargo bench` passes harness-style arguments; this harness=false binary ignores them.
    ngpu::__private::mock_device_with(|device, queue| {
        let pipeline = make_pipeline(&device);
        let warmup = make_buffer(&device);
        record_passes(&device, &pipeline, &warmup, 1_024);
        bench_parallel_encoding(&device, &pipeline);
        bench_barrier_derivation(&device, &queue, &pipeline);
    })
    .expect("mock device");
}

//! Headless mock-backend benchmarks (no GPU, no criterion, std timing only).
//!
//! Run with:
//!
//! ```sh
//! cargo bench --no-default-features --features mock --bench mock_encoding
//! ```
//!
//! See `benches/README.md` for what is (and is not) measured.
//! Set `NGPU_BENCH_QUICK=1` for a shorter smoke run.

use ngpu::api::{
    Access, Buffer, BufferDesc, BufferFlags, BufferKind, CommandBuffer, ComputePipeline,
    ComputePipelineDesc, Device, Maintain, Queue, ResourceUse, ShaderDesc,
};
use std::hint::black_box;
use std::sync::Barrier;
use std::time::{Duration, Instant};

fn quick() -> bool {
    std::env::var_os("NGPU_BENCH_QUICK").is_some_and(|v| v != "0")
}

/// Exact `usize` count as `f64` for rate reporting. Bench counts stay far
/// below `u32::MAX`; saturating there keeps the conversion lossless for
/// every count this harness can produce.
fn count_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

#[expect(
    clippy::expect_used,
    reason = "benchmark setup failure is fatal: there is no measurement to report"
)]
fn make_buffer(device: &Device) -> Buffer {
    device
        .create_buffer(&BufferDesc {
            label: Some("bench"),
            size: 64,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::COPY_SRC | BufferFlags::COPY_DST,
        })
        .expect("create bench buffer")
}

#[expect(
    clippy::expect_used,
    reason = "benchmark setup failure is fatal: there is no measurement to report"
)]
fn make_pipeline(device: &Device) -> ComputePipeline {
    let shader = device
        .create_shader(&ShaderDesc {
            label: Some("bench"),
            source: ngpu::api::shaders::GENERATE_MIPMAP,
            gpu_types: &[],
        })
        .expect("create bench shader");
    device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: Some("bench"),
            shader: &shader,
        })
        .expect("create bench pipeline")
}

/// Record `passes` compute passes (pipeline + one declared use + push
/// constants + dispatch each) into one encoder and finish it. The command
/// buffer is dropped, not submitted: this is pure recording cost.
#[expect(
    clippy::expect_used,
    reason = "benchmark recording failure is fatal: there is no measurement to report"
)]
fn record_passes(device: &Device, pipeline: &ComputePipeline, buffer: &Buffer, passes: usize) {
    let mut encoder = device.create_command_encoder(Some("bench"));
    for i in 0..passes {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(pipeline);
        pass.declare_uses(&[ResourceUse::buffer(buffer, Access::Write)]);
        pass.set_push_constants(&[u32::try_from(i).unwrap_or(u32::MAX)]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let recorded = encoder.finish().expect("finish bench encoder");
    black_box(recorded);
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples.get(samples.len() / 2).copied().unwrap_or_default()
}

/// Fixed total work split across `threads` recording threads. Workers are
/// spawned once per configuration and released together through a barrier,
/// so thread-spawn cost is not part of the measurement.
fn bench_parallel_encoding(device: &Device, pipeline: &ComputePipeline) {
    let total_passes: usize = if quick() { 4_096 } else { 16_384 };
    let batches: usize = if quick() { 3 } else { 10 };
    let rounds = 5;
    println!(
        "parallel encoding: {total_passes} passes/batch x {batches} batches, median of {rounds}"
    );
    println!("threads  median_ms  passes/s     ns/pass  speedup");
    let mut baseline: Option<Duration> = None;
    for threads in [1_usize, 2, 4, 8] {
        let buffers: Vec<Buffer> = (0..threads).map(|_| make_buffer(device)).collect();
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

/// One pre-recorded submission declaring `buffers` with `access`.
#[expect(
    clippy::expect_used,
    reason = "benchmark recording failure is fatal: there is no measurement to report"
)]
fn record_declared(
    device: &Device,
    pipeline: &ComputePipeline,
    buffers: &[Buffer],
    access: Access,
) -> CommandBuffer {
    let uses: Vec<ResourceUse<'_>> = buffers
        .iter()
        .map(|buffer| ResourceUse::buffer(buffer, access))
        .collect();
    let mut encoder = device.create_command_encoder(Some("bench"));
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(pipeline);
        pass.declare_uses(&uses);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.finish().expect("finish bench encoder")
}

/// Barrier derivation on the submit path: command buffers are recorded
/// outside the timed region, then submitted back to back. Access alternates
/// write/read between submissions so every declared resource transitions and
/// derivation must emit a barrier for it. The measured cost is the whole
/// `Queue::submit` path (binding lowering, tracker clone + derivation,
/// mock-backend submission), not derivation alone.
#[expect(
    clippy::expect_used,
    reason = "benchmark submit failure is fatal: there is no measurement to report"
)]
fn bench_barrier_derivation(device: &Device, queue: &Queue, pipeline: &ComputePipeline) {
    let max_resources = 1_024_usize;
    let buffers: Vec<Buffer> = (0..max_resources).map(|_| make_buffer(device)).collect();
    let rounds = 3;
    println!("\nbarrier derivation (submit path, alternating write/read):");
    println!("resources  submits  median_us/submit  ns/resource  incremental_ns/resource");
    let mut baseline_ns: Option<f64> = None;
    for resources in [0_usize, 16, 64, 256, 1_024] {
        let declared = buffers.get(..resources).unwrap_or_default();
        // Keep the total declared uses per round roughly constant.
        let submits = (262_144 / resources.max(1)).clamp(50, 2_000);
        let submits = if quick() { submits / 4 } else { submits };
        // Prime the usage tracker so the first timed submission also
        // transitions instead of starting from an unknown state.
        for access in [Access::Write, Access::Read] {
            queue
                .submit([record_declared(device, pipeline, declared, access)])
                .expect("warmup submit");
        }
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let recorded: Vec<CommandBuffer> = (0..submits)
                .map(|i| {
                    let access = if i % 2 == 0 {
                        Access::Write
                    } else {
                        Access::Read
                    };
                    record_declared(device, pipeline, declared, access)
                })
                .collect();
            let start = Instant::now();
            for command_buffer in recorded {
                queue.submit([command_buffer]).expect("bench submit");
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
    // `cargo bench` passes harness-style arguments (e.g. `--bench`); this
    // harness=false binary ignores them.
    let (device, queue) = ngpu::__private::mock_device().expect("mock device");
    let pipeline = make_pipeline(&device);
    // Warm up shader/pipeline caches and allocator arenas before timing.
    let warmup = make_buffer(&device);
    record_passes(&device, &pipeline, &warmup, 1_024);
    bench_parallel_encoding(&device, &pipeline);
    bench_barrier_derivation(&device, &queue, &pipeline);
}

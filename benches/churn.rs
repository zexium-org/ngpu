//! Resource churn benchmark (Madoka plugin-list scenario): every frame
//! creates one buffer per item plus one sampler per badge, records a pass
//! declaring all buffers, submits, and drops the frame from
//! `FRAMES_IN_FLIGHT` ago so slot reclamation always has pending work.
//! Headless mock backend, std timing only.
//! Run: `cargo bench --no-default-features --features mock --bench churn`
//! (`NGPU_BENCH_QUICK=1` for a smoke run). See `benches/README.md`.

use ngpu::api::device::{Device, Maintain, Queue, RetainedBudget, SlotPolicy};
use ngpu::api::encoder::{BufferUse, CommandEncoderDesc, ComputePassDesc, ResourceUse};
use ngpu::api::pipeline::{AnySignature, ComputePipeline, ComputePipelineDesc};
use ngpu::api::pool::{BufferPool, EncoderPool, EncoderPoolBudget, PooledBuffer};
use ngpu::api::resource::{
    Buffer, BufferDesc, BufferUsage, MemoryPlacement, Sampler, SamplerDesc, ScatteredKind,
};
use ngpu::api::shader::{ComputeStage, ShaderDesc};
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::{Duration, Instant};

/// Items in the list (plugin catalog scale).
const ITEMS: usize = 500;
/// Tag badges per item; each badge churns one sampler.
const BADGES_PER_ITEM: usize = 4;
/// Frames kept alive before dropping, so destroyed resources retire late.
const FRAMES_IN_FLIGHT: usize = 3;

fn quick() -> bool {
    std::env::var_os("NGPU_BENCH_QUICK").is_some_and(|v| v != "0")
}

fn count_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

struct Frame<'d> {
    buffers: Vec<Buffer<'d, ScatteredKind>>,
    samplers: Vec<Sampler<'d>>,
}

#[expect(
    clippy::expect_used,
    reason = "benchmark setup failure is fatal: there is no measurement to report"
)]
fn make_pipeline<'d>(device: &Device<'d>) -> ComputePipeline<'d, AnySignature> {
    let shader = device
        .create_shader_as::<ComputeStage>(&ShaderDesc {
            label: Some("churn"),
            source: ngpu::api::shaders::GENERATE_MIPMAP,
            gpu_types: &[],
        })
        .expect("create churn shader");
    device
        .create_compute_pipeline(
            (),
            None,
            &ComputePipelineDesc {
                label: Some("churn"),
                shader: &shader,
            },
        )
        .expect("create churn pipeline")
}

#[expect(
    clippy::expect_used,
    reason = "benchmark frame failure is fatal: there is no measurement to report"
)]
fn run_frame<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
) -> Frame<'d> {
    let buffers: Vec<Buffer<'d, ScatteredKind>> = (0..ITEMS)
        .map(|_| {
            device
                .create_buffer(
                    SlotPolicy::Wait,
                    &BufferDesc {
                        label: Some("item"),
                        size: ngpu::api::resource::nonzero_u64::<64>(),
                        kind: ScatteredKind {
                            element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                            placement: MemoryPlacement::DeviceLocal,
                        },
                        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                    },
                )
                .expect("create item buffer")
        })
        .collect();
    let samplers: Vec<Sampler<'d>> = (0..ITEMS * BADGES_PER_ITEM)
        .map(|_| {
            device
                .create_sampler(SlotPolicy::Wait, &SamplerDesc::default())
                .expect("create badge sampler")
        })
        .collect();
    let uses: Vec<ResourceUse<'d, '_, ScatteredKind>> = buffers
        .iter()
        .map(|buffer| ResourceUse::buffer(buffer, BufferUse::COMPUTE_STORAGE_WRITE))
        .collect();
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
        label: Some("churn"),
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
    let _ = queue
        .submit([encoder.finish().expect("finish churn encoder")])
        .expect("submit churn frame");
    Frame { buffers, samplers }
}

struct PooledFrame<'d> {
    buffers: Vec<PooledBuffer<'d, ScatteredKind>>,
    samplers: Vec<Sampler<'d>>,
}

/// Same shape as [`run_frame`], but buffers come from a
/// [`BufferPool`], the encoder from an [`EncoderPool`], and badge
/// samplers intern to one shared sampler: the capacity
/// path, where a size-only change reuses instead of recreating.
#[expect(
    clippy::expect_used,
    reason = "benchmark frame failure is fatal: there is no measurement to report"
)]
fn run_pooled_frame<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
    buffers_pool: &BufferPool<'d>,
    encoders: &EncoderPool<'d>,
) -> PooledFrame<'d> {
    let buffers: Vec<PooledBuffer<'d, ScatteredKind>> = (0..ITEMS)
        .map(|_| {
            buffers_pool
                .acquire(
                    SlotPolicy::Wait,
                    &BufferDesc {
                        label: Some("item"),
                        size: ngpu::api::resource::nonzero_u64::<64>(),
                        kind: ScatteredKind {
                            element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                            placement: MemoryPlacement::DeviceLocal,
                        },
                        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                    },
                )
                .expect("acquire item buffer")
        })
        .collect();
    let samplers: Vec<Sampler<'d>> = (0..ITEMS * BADGES_PER_ITEM)
        .map(|_| {
            device
                .create_sampler(SlotPolicy::Wait, &SamplerDesc::default())
                .expect("create badge sampler")
        })
        .collect();
    let uses: Vec<ResourceUse<'d, '_, ScatteredKind>> = buffers
        .iter()
        .map(|buffer| ResourceUse::buffer(buffer.buffer(), BufferUse::COMPUTE_STORAGE_WRITE))
        .collect();
    let mut encoder = encoders.acquire(&CommandEncoderDesc {
        label: Some("churn"),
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
    let _ = queue
        .submit([encoder.finish().expect("finish churn encoder")])
        .expect("submit churn frame");
    PooledFrame { buffers, samplers }
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples.get(samples.len() / 2).copied().unwrap_or_default()
}

#[expect(
    clippy::expect_used,
    reason = "benchmark drain failure is fatal: there is no measurement to report"
)]
fn main() {
    // `cargo bench` passes harness-style arguments; this harness=false binary ignores them.
    ngpu::__private::mock_device_with(|device, queue| {
        let pipeline = make_pipeline(&device);
        let frames_per_round = if quick() { 10 } else { 60 };
        let rounds = 5;
        println!(
            "churn: {ITEMS} items x (1 buffer + {BADGES_PER_ITEM} samplers)/frame, \
             {FRAMES_IN_FLIGHT} frames in flight, {frames_per_round} frames/round, \
             median of {rounds}"
        );
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let mut in_flight = VecDeque::new();
            let start = Instant::now();
            for _ in 0..frames_per_round {
                in_flight.push_back(run_frame(&device, &queue, &pipeline));
                if in_flight.len() > FRAMES_IN_FLIGHT {
                    let retired = in_flight.pop_front();
                    black_box(retired.as_ref().map(|f| f.buffers.len() + f.samplers.len()));
                    drop(retired);
                }
            }
            samples.push(start.elapsed());
            drop(in_flight);
            queue.poll(Maintain::Wait).expect("drain mock queue");
        }
        let took = median(&mut samples);
        let ns_per_frame = took.as_secs_f64() * 1e9 / count_f64(frames_per_round);
        let resources_per_frame = ITEMS * (1 + BADGES_PER_ITEM);
        println!("median_ms/round  us/frame  ns/resource  fps_ceiling");
        println!(
            "{:>15.3}  {:>8.1}  {:>11.1}  {:>11.1}",
            took.as_secs_f64() * 1e3,
            ns_per_frame / 1e3,
            ns_per_frame / count_f64(resources_per_frame),
            1e9 / ns_per_frame,
        );

        // Capacity path: pooled buffers/encoders, interned
        // samplers. Pool budget is caller-specified; uncapped here so
        // the measurement is reuse cost, not eviction cost.
        let buffers_pool = BufferPool::new(
            &device,
            &queue,
            RetainedBudget {
                max_bytes: None,
                max_count: None,
            },
        );
        let encoders = EncoderPool::new(
            &device,
            EncoderPoolBudget {
                max_retained_encoders: FRAMES_IN_FLIGHT,
                max_reserved_entries: ITEMS,
            },
        );
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let mut in_flight = VecDeque::new();
            let start = Instant::now();
            for _ in 0..frames_per_round {
                in_flight.push_back(run_pooled_frame(
                    &device,
                    &queue,
                    &pipeline,
                    &buffers_pool,
                    &encoders,
                ));
                if in_flight.len() > FRAMES_IN_FLIGHT {
                    let retired = in_flight.pop_front();
                    black_box(retired.as_ref().map(|f| f.buffers.len() + f.samplers.len()));
                    drop(retired);
                }
            }
            samples.push(start.elapsed());
            drop(in_flight);
            queue.poll(Maintain::Wait).expect("drain mock queue");
        }
        let took = median(&mut samples);
        let ns_per_frame = took.as_secs_f64() * 1e9 / count_f64(frames_per_round);
        let stats = buffers_pool.stats();
        println!(
            "pooled: median_ms/round {:.3}  us/frame {:.1}  ns/resource {:.1}  fps_ceiling {:.1}",
            took.as_secs_f64() * 1e3,
            ns_per_frame / 1e3,
            ns_per_frame / count_f64(resources_per_frame),
            1e9 / ns_per_frame,
        );
        println!(
            "buffer pool: hits {} misses {} evictions {} retained {} bytes / {} buffers",
            stats.hits, stats.misses, stats.evictions, stats.retained_bytes, stats.retained_count,
        );
    })
    .expect("mock device");
}

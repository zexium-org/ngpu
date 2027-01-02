//! One triangle at z = 0; 8 parallel rays from `x = (i - 3.5) * 0.2`, `y = 0` toward +z.
//! Triangle half-width at y = 0 is 0.35, so hits are i = 2..=5.

mod common;

use common::{Gpu, with_gpu};
use ngpu::api::accel::{AccelInstance, AccelRecorded, Blas, BlasDesc, Tlas, TlasDesc};
use ngpu::api::device::{Device, Maintain, SlotPolicy};
use ngpu::api::encoder::{BlasGeometry, CommandEncoderDesc, ComputePassDesc, RayTracingPassDesc};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{ComputePipelineDesc, RayTracingPipelineDesc};
use ngpu::api::resource::ResourceAccess;
use ngpu::api::resource::{
    AnyAccess, AnyCategory, BindlessId, Buffer, BufferInitDesc, BufferUsage, MemoryPlacement,
    ScatteredKind,
};
use ngpu::api::shader::{ComputeStage, ShaderDesc, Unstaged};

const RAY_COUNT: u32 = 8;
const OPEN_MASK: u8 = 0xFF;
const EXPECTED_HITS: [u32; 8] = [0, 0, 1, 1, 1, 1, 0, 0];
const NO_HITS: [u32; 8] = [0; 8];

/// `RAY_MASK` is substituted by [`ray_query_source`].
const RAY_QUERY_TEMPLATE: &str = r"
import ngpu_std;

[ngpu_compute]
[numthreads(8, 1, 1)]
void cs_main(Accel scene, Scattered<uint> hits, ThreadId tid) {
    RayDesc ray;
    ray.Origin = float3((float(tid.x) - 3.5) * 0.2, 0.0, -2.0);
    ray.TMin = 0.001;
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMax = 100.0;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, RAY_MASK, ray);
    q.Proceed();
    hits[tid.x] = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1u : 0u;
}
";

const RAY_TRACING_PIPELINE_SOURCE: &str = r"
import ngpu_std;

struct HitPayload { uint hit; }

[ngpu_raygen]
void rgen_main(Accel scene, Scattered<uint> hits, DispatchRaysIndex idx) {
    RayDesc ray;
    ray.Origin = float3((float(idx.x) - 3.5) * 0.2, 0.0, -2.0);
    ray.TMin = 0.001;
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMax = 100.0;

    hits[idx.x] = 7;
    HitPayload payload;
    payload.hit = 2;
    TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xFF, 0, 0, 0, ray, payload);
    hits[idx.x] = payload.hit;
}

[ngpu_miss]
void rmiss_main(inout HitPayload payload) { payload.hit = 0; }

[ngpu_closesthit]
void rchit_main(inout HitPayload payload) { payload.hit = 1; }
";

fn ray_query_source(ray_mask: u32) -> String {
    RAY_QUERY_TEMPLATE.replace("RAY_MASK", &format!("{ray_mask:#04x}"))
}

struct Scene<'d> {
    _blas: Blas<'d, AccelRecorded>,
    tlas: Tlas<'d, AccelRecorded>,
}

impl<'d> Scene<'d> {
    fn tlas_binding(&self) -> Result<BindlessId<'d, AnyCategory, AnyAccess>> {
        self.tlas
            .bindless_id()
            .map(ngpu::api::resource::BindlessId::erase_kind)
            .ok_or_else(|| NgpuError::Validation("TLAS has no binding".to_string()))
    }
}

/// nextest captures stderr, so the last marker before an abort names the crashing step.
fn stage(name: &str) {
    eprintln!("[rt-test] stage: {name}");
}

/// Must run before the first DX12 device; overrides CI's `NGPU_DX12_NO_DEBUG=1`.
fn enable_rt_diagnostics() {
    // SAFETY: nextest runs each test in its own process; set before any
    // backend thread reads the environment.
    unsafe { std::env::set_var("NGPU_DX12_RT_TRACE", "1") };
}

fn build_scene<'d>(gpu: &Gpu<'d>, instance_mask: u8) -> Result<Scene<'d>> {
    let device = &gpu.device;
    stage("vertex buffer create");
    let positions: [[f32; 3]; 3] = [[0.0, 0.5, 0.0], [-0.7, -0.5, 0.0], [0.7, -0.5, 0.0]];
    let vertices = device.create_buffer_init_sync(
        SlotPolicy::Wait,
        &BufferInitDesc {
            label: Some("triangle_positions"),
            contents: bytemuck::cast_slice(&positions),
            kind: ScatteredKind {
                element_stride: Some(ngpu::api::resource::nonzero_u32::<12>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::ACCEL_INPUT,
        },
    )?;
    stage("BLAS create");
    let accel = device
        .capability_accel()
        .ok_or_else(|| ngpu::api::error::NgpuError::Validation("accel unsupported".to_owned()))?;
    let blas = device.create_blas(
        SlotPolicy::Wait,
        accel,
        &BlasDesc {
            label: Some("triangle_blas"),
            max_triangles: ngpu::api::resource::nonzero_u32::<1>(),
            max_vertices: ngpu::api::resource::nonzero_u32::<3>(),
            vertex_stride: 12,
        },
    )?;
    stage("TLAS create");
    let tlas = device.create_tlas(
        SlotPolicy::Wait,
        accel,
        &TlasDesc {
            label: Some("triangle_tlas"),
            max_instances: ngpu::api::resource::nonzero_u32::<1>(),
        },
    )?;

    stage("BLAS build record");
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
        label: Some("build_blas"),
    });
    let blas = encoder
        .build_blas(
            blas,
            &BlasGeometry {
                vertex_buffer: &vertices,
                vertex_offset: 0,
                vertex_count: 3,
                vertex_stride: 12,
                index_buffer: None::<&Buffer<'_, ScatteredKind>>,
                index_offset: 0,
                index_count: 0,
            },
        )
        .map_err(|_| NgpuError::Validation("BLAS build rejected".to_string()))?;
    stage("BLAS build submit");
    let built = gpu.queue.submit([encoder.finish()?])?;
    stage("BLAS build wait");
    gpu.queue.poll(Maintain::WaitForSubmission(built))?;

    stage("TLAS build record");
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
        label: Some("build_tlas"),
    });
    let tlas = encoder
        .build_tlas(
            tlas,
            &[AccelInstance {
                blas: &blas,
                transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                mask: instance_mask,
                custom_index: ngpu::api::accel::InstanceCustomIndex::ZERO,
            }],
        )
        .map_err(|_| NgpuError::Validation("TLAS build rejected".to_string()))?;
    stage("TLAS build submit");
    let built = gpu.queue.submit([encoder.finish()?])?;
    stage("TLAS build wait");
    gpu.queue.poll(Maintain::WaitForSubmission(built))?;
    stage("scene built");
    Ok(Scene { _blas: blas, tlas })
}

fn hit_buffer<'d>(device: &Device<'d>) -> Result<Buffer<'d, ScatteredKind>> {
    device.create_buffer_init_sync(
        SlotPolicy::Wait,
        &BufferInitDesc {
            label: Some("hits"),
            contents: bytemuck::cast_slice(&[u32::MAX; RAY_COUNT as usize]),
            kind: ScatteredKind {
                element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC,
        },
    )
}

fn hit_binding<'d>(
    hits: &Buffer<'d, ScatteredKind>,
) -> Result<BindlessId<'d, AnyCategory, AnyAccess>> {
    hits.bindless_id(ResourceAccess::ReadWrite)
        .ok_or_else(|| NgpuError::Validation("hit buffer has no UAV binding".to_string()))
}

fn read_hits<'d>(gpu: &Gpu<'d>, hits: &Buffer<'d, ScatteredKind>) -> Result<Vec<u32>> {
    let mut words = vec![u32::MAX; RAY_COUNT as usize];
    gpu.queue
        .read_buffer(hits, 0, bytemuck::cast_slice_mut(&mut words))?;
    Ok(words)
}

/// One ray-query run, returning per-ray hit flags; `None` if unsupported.
fn trace_with_ray_query(
    gpu: &Gpu<'_>,
    instance_mask: u8,
    ray_mask: u32,
) -> Result<Option<Vec<u32>>> {
    if !gpu
        .device
        .runtime()
        .capabilities()
        .features
        .contains(ngpu::api::device::RuntimeFeatures::RAY_QUERY)
    {
        return Ok(None);
    }
    let scene = build_scene(gpu, instance_mask)?;
    let shader = gpu.device.create_shader_as::<ComputeStage>(&ShaderDesc {
        label: Some("ray_query_hits"),
        source: &ray_query_source(ray_mask),
        gpu_types: &[],
    })?;
    let Some(cap) = gpu.device.capability_ray_query() else {
        return Ok(None);
    };
    let pipeline = gpu
        .device
        .create_compute_pipeline::<ngpu::api::pipeline::AnySignature, _>(
            cap,
            None,
            &ComputePipelineDesc {
                label: Some("ray_query_hits"),
                shader: &shader,
            },
        )?;
    let hits = hit_buffer(&gpu.device)?;

    let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
        label: Some("ray_query"),
    });
    {
        let pass = encoder.begin_compute_pass(&ComputePassDesc {
            label: Some("rays"),
        });
        let mut pass = pass.set_pipeline(&pipeline);
        pass.set_bindings(
            &[scene.tlas_binding()?, hit_binding(&hits)?],
            ngpu::api::encoder::PushWords::EMPTY,
        );
        pass.dispatch_workgroups(
            ngpu::api::encoder::WorkgroupCount::ONE,
            ngpu::api::encoder::WorkgroupCount::ONE,
            ngpu::api::encoder::WorkgroupCount::ONE,
        );
    }
    stage("ray query dispatch submit");
    let _ = gpu.queue.submit([encoder.finish()?])?;
    stage("ray query readback");
    read_hits(gpu, &hits).map(Some)
}

#[test]
fn ray_query_hits_triangle_only_inside_its_extent() -> Result<()> {
    enable_rt_diagnostics();
    stage("device acquire");
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        if let Some(hits) = trace_with_ray_query(&gpu, OPEN_MASK, 0xFF)? {
            assert_eq!(hits, EXPECTED_HITS);
        }
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn ray_query_honors_matching_instance_mask() -> Result<()> {
    enable_rt_diagnostics();
    stage("device acquire");
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        if let Some(hits) = trace_with_ray_query(&gpu, 0x02, 0x02)? {
            assert_eq!(hits, EXPECTED_HITS);
        }
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn ray_query_skips_instance_excluded_by_mask() -> Result<()> {
    enable_rt_diagnostics();
    stage("device acquire");
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        if let Some(hits) = trace_with_ray_query(&gpu, 0x02, 0x01)? {
            assert_eq!(hits, NO_HITS);
        }
        Ok(())
    })
    .transpose()?;
    Ok(())
}

#[test]
fn ray_tracing_pipeline_reports_hit_and_miss() -> Result<()> {
    enable_rt_diagnostics();
    stage("device acquire");
    with_gpu(|gpu, _adapter_name| -> Result<()> {
        if !gpu
            .device
            .runtime()
            .capabilities()
            .features
            .contains(ngpu::api::device::RuntimeFeatures::RAY_TRACING_PIPELINES)
        {
            return Ok(());
        }
        let scene = build_scene(&gpu, OPEN_MASK)?;
        let shader = gpu.device.create_shader_as::<Unstaged>(&ShaderDesc {
            label: Some("rt_hits"),
            source: RAY_TRACING_PIPELINE_SOURCE,
            gpu_types: &[],
        })?;
        let cap = gpu
            .device
            .capability_ray_tracing_pipelines()
            .ok_or_else(|| {
                ngpu::api::error::NgpuError::Validation("rt pipelines unsupported".to_owned())
            })?;
        let pipeline = gpu
            .device
            .create_ray_tracing_pipeline::<ngpu::api::pipeline::AnySignature>(
                cap,
                None,
                &RayTracingPipelineDesc {
                    label: Some("trace_rays"),
                    raygen: &shader.stage()?,
                    miss: &shader.stage()?,
                    closest_hit: &shader.stage()?,
                },
            )?;
        let hits = hit_buffer(&gpu.device)?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("trace_rays"),
        });
        {
            let pass = encoder.begin_ray_tracing_pass(&RayTracingPassDesc {
                label: Some("rays"),
            });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[scene.tlas_binding()?, hit_binding(&hits)?],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.trace_rays(RAY_COUNT, 1, 1);
        }
        stage("trace rays submit");
        let _ = gpu.queue.submit([encoder.finish()?])?;

        stage("trace rays readback");
        assert_eq!(read_hits(&gpu, &hits)?, EXPECTED_HITS);
        Ok(())
    })
    .transpose()?;
    Ok(())
}

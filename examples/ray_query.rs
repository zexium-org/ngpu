//! Compute ray query — a TLAS of one triangle, primary rays into the swapchain.
//!
//! Skips (exit 0) when `RuntimeCapabilities::ray_query` is false, or on WebGPU
//! (Slang WGSL has no `TraceRayInline`).
//!
//! Run with: cargo run --example `ray_query` --features examples

use anyhow::{Result, anyhow};
use ngpu::api::{
    AccelBuild, Access, BindlessId, Buffer, BufferDesc, BufferInitDesc, ComputePipeline, ComputePipelineDesc, Device,
    Maintain, Queue, ResourceBarrier, ShaderDesc, Stage, SubmissionIndex, Texture, TextureDesc, Usage,
};
use ngpu::types::{BufferFlags, ResourceAccess, TextureFlags, TextureKind};
use ngpu::{AccelInstance, AccelerationStructure, BufferKind, Instance, RequestAdapterOptions, RuntimeDescriptor};
use std::sync::Arc;
use std::time::Instant;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};
mod common;
use common::Output;

const RAY_SHADER: &str = r"
import ngpu_std;


[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(BufRO<Uniforms> uniforms_buf, Accel scene, DirectSpatial<float4> output, ThreadId tid) {
    Uniforms u = uniforms_buf[0];
    if (tid.x >= u.width || tid.y >= u.height)
        return;

    float2 uv = (float2(tid.xy) + 0.5) / float2(u.width, u.height);
    float2 ndc = uv * 2.0 - 1.0;
    ndc.y = -ndc.y;

    RayDesc ray;
    ray.Origin = float3(0.0, 0.0, -2.0);
    ray.TMin = 0.001;
    ray.Direction = normalize(float3(ndc.x, ndc.y, 1.0));
    ray.TMax = 100.0;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, 0xFF, ray);
    q.Proceed();

    float3 col = float3(0.05, 0.06, 0.12);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float2 bary = q.CommittedTriangleBarycentrics();
        col = float3(bary.x, bary.y, 1.0 - bary.x - bary.y);
        col += 0.15 * sin(u.time);
    }
    output[tid.xy] = float4(col, 1.0);
}
";

ngpu::gpu_struct! {
    struct Uniforms {
        width: u32,
        height: u32,
        time: f32,
    }
}

const INITIAL_WIDTH: u32 = 800;
const INITIAL_HEIGHT: u32 = 600;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    if common::capture_requested() {
        let mut app = App::default();
        app.init(None)?;
        let state = app.state.as_mut().expect("capture state");
        while !state.output.finished() {
            state.render_frame()?;
        }
        return Ok(());
    }

    println!("Ngpu — Compute Ray Query");
    println!("=========================");
    println!("Press Escape to exit\n");

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[derive(Default)]
struct App {
    state: Option<RenderState>,
}

struct RenderState {
    window: Option<Arc<Window>>,
    device: Device,
    queue: Queue,
    output: Output,
    pipeline: ComputePipeline,
    scratch: Texture,
    uniform_buffer: Buffer,
    _blas: AccelerationStructure,
    _tlas: AccelerationStructure,
    tlas_id: BindlessId,
    last_submission: Option<SubmissionIndex>,
    start_time: Instant,
    frame_count: u32,
}

fn binding(id: Option<BindlessId>, what: &str) -> Result<BindlessId> {
    id.ok_or_else(|| anyhow!("{what} has no binding"))
}

const fn usage(access: Access, stage: Stage) -> Usage {
    Usage { access, stage }
}

/// Storage texture the compute pass writes before it is copied to the output.
fn create_scratch(device: &Device, output: &Output) -> Result<Texture> {
    let (width, height) = output.size();
    Ok(device.create_texture(&TextureDesc {
        label: Some("ray_query_output"),
        width,
        height,
        format: output.format(),
        kind: TextureKind::Direct,
        flags: TextureFlags::COPY_SRC,
    })?)
}

impl App {
    fn init(&mut self, window: Option<Arc<Window>>) -> Result<()> {
        let runtime = Instance::new()?
            .request_adapter(&RequestAdapterOptions::default())?
            .request_runtime(&RuntimeDescriptor::default())?;
        if !runtime
            .capabilities()
            .features
            .contains(ngpu::RuntimeFeatures::RAY_QUERY)
        {
            println!("skip: RuntimeFeatures::RAY_QUERY is clear on this adapter");
            std::process::exit(0);
        }
        let (device, queue) = Device::new(runtime)?;
        let output = match window.as_deref() {
            Some(window) => Output::window(&device, &queue, window)?,
            None => Output::capture(&device, &queue)?,
        };

        let shader = device.create_shader(&ShaderDesc {
            label: Some("ray_query"),
            source: RAY_SHADER,
            gpu_types: &[Uniforms::GPU_TYPE],
        })?;
        let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: Some("ray_query"),
            shader: &shader,
        })?;

        let positions: [[f32; 3]; 3] = [[0.0, 0.5, 0.0], [-0.7, -0.5, 0.0], [0.7, -0.5, 0.0]];
        let verts = device.create_buffer_init(&BufferInitDesc {
            label: Some("triangle_positions"),
            contents: bytemuck::cast_slice(&positions),
            kind: BufferKind::Scattered,
            element_stride: Some(12),
            flags: BufferFlags::ACCEL_INPUT,
        })?;
        let blas = device.create_blas(1, 3, 12)?;
        let tlas = device.create_tlas(1)?;

        let mut encoder = device.create_command_encoder(Some("build_accel"));
        encoder.build_acceleration_structure(&AccelBuild::Blas {
            dest: &blas,
            vertex_buffer: &verts,
            vertex_offset: 0,
            vertex_count: 3,
            vertex_stride: 12,
            index_buffer: None,
            index_offset: 0,
            index_count: 0,
        });
        encoder.build_acceleration_structure(&AccelBuild::Tlas {
            dest: &tlas,
            instances: &[AccelInstance {
                blas: &blas,
                transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                mask: 0xFF,
                custom_index: 0,
            }],
        });
        let built = queue.submit([encoder.finish()?])?;
        queue.poll(Maintain::WaitForSubmission(built))?;

        let uniform_buffer = device.create_buffer(&BufferDesc {
            label: Some("uniforms"),
            size: size_of::<Uniforms>() as u64,
            kind: BufferKind::Scattered,
            element_stride: u32::try_from(size_of::<Uniforms>()).ok(),
            flags: BufferFlags::empty(),
        })?;
        let scratch = create_scratch(&device, &output)?;
        let tlas_id = binding(tlas.bindless_id(), "TLAS")?;

        self.state = Some(RenderState {
            window,
            device,
            queue,
            output,
            pipeline,
            scratch,
            uniform_buffer,
            _blas: blas,
            _tlas: tlas,
            tlas_id,
            last_submission: None,
            start_time: Instant::now(),
            frame_count: 0,
        });
        Ok(())
    }
}

impl RenderState {
    fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        self.output.resize(&self.device, width, height)?;
        self.scratch = create_scratch(&self.device, &self.output)?;
        if let Some(window) = &self.window {
            window.request_redraw();
        }
        Ok(())
    }

    fn render_frame(&mut self) -> Result<()> {
        self.frame_count += 1;
        let (width, height) = self.output.size();
        let uniforms = Uniforms {
            width,
            height,
            time: self
                .output
                .capture_time()
                .unwrap_or_else(|| self.start_time.elapsed().as_secs_f32()),
        };
        if let Some(previous) = self.last_submission {
            self.queue.poll(Maintain::WaitForSubmission(previous))?;
        }
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms))?;

        let mut encoder = self.device.create_command_encoder(Some("ray_query"));
        encoder.barrier(&[ResourceBarrier::Texture {
            texture: &self.scratch,
            before: usage(Access::Read, Stage::Transfer),
            after: usage(Access::Write, Stage::Compute),
        }]);
        {
            let mut pass = encoder.begin_compute_pass(Some("rays"));
            pass.set_pipeline(&self.pipeline);
            pass.set_bindings(
                &[
                    binding(self.uniform_buffer.bindless_id(ResourceAccess::Read), "uniform buffer")?,
                    self.tlas_id,
                    binding(self.scratch.bindless_id(ResourceAccess::Write), "output texture")?,
                ],
                &[],
            );
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.barrier(&[ResourceBarrier::Texture {
            texture: &self.scratch,
            before: usage(Access::Write, Stage::Compute),
            after: usage(Access::Read, Stage::Transfer),
        }]);
        self.last_submission = Some(self.output.present_texture(&self.queue, encoder, &self.scratch)?);
        Ok(())
    }
}

impl Drop for RenderState {
    fn drop(&mut self) {
        let elapsed = self.start_time.elapsed().as_secs_f64();
        let fps = if elapsed > 0.0 {
            f64::from(self.frame_count) / elapsed
        } else {
            0.0
        };
        println!(
            "NGPU_PERF: frames={} elapsed={elapsed:.2}s avg_fps={fps:.1}",
            self.frame_count
        );
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = common::hidden_window("Ngpu — Compute Ray Query", INITIAL_WIDTH, INITIAL_HEIGHT);
        let window = Arc::new(event_loop.create_window(attrs).unwrap());
        if let Err(e) = self.init(Some(window.clone())) {
            tracing::error!("Failed to initialize: {}", e);
            event_loop.exit();
            return;
        }
        if let Some(state) = &mut self.state
            && let Err(e) = state.render_frame()
        {
            tracing::error!("First frame error: {e}");
        }
        common::reveal_window(&window);
        window.request_redraw();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            common::exit_if_timed_out(event_loop, state.start_time);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                if matches!(event.logical_key.as_ref(), Key::Named(NamedKey::Escape)) {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(new_size) if new_size.width > 0 && new_size.height > 0 => {
                if let Err(e) = state.resize(new_size.width, new_size.height) {
                    tracing::error!("Failed to resize output: {e}");
                }
                if let Some(window) = &state.window {
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = state.render_frame() {
                    tracing::error!("Render error: {}", e);
                }
                if let Some(window) = &state.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

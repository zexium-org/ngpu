//! Compute dispatch, offscreen render, copy to output.
//! Run: `cargo run --example compute_particles --features examples`

use ngpu::api::device::{AdapterRequestDesc, Instance, RuntimeDesc};
use ngpu::api::device::{Device, Maintain, Queue, SlotPolicy, SubmissionIndex};
use ngpu::api::encoder::{
    BufferUse, ColorAttachment, CommandEncoderDesc, ComputePassDesc, RenderPassDesc,
    ResourceBarrier,
};
use ngpu::api::encoder::{Color, LoadOp, StoreOp};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{
    AnySignature, ComputePipeline, ComputePipelineDesc, RenderPipeline, RenderPipelineDesc,
};
use ngpu::api::pipeline::{ColorTargetState, PrimitiveTopology, VertexBufferLayout};
use ngpu::api::resource::ResourceAccess;
use ngpu::api::resource::{
    AnyAccess, AnyCategory, BindlessId, BroadcastKind, BroadcastPlacement, Buffer, BufferDesc,
    BufferInitDesc, BufferUsage, MemoryPlacement, ScatteredKind,
};
use ngpu::api::shader::{ComputeStage, ShaderDesc, Unstaged};
use ngpu_example_support::{
    Output, capture_requested, create_hidden_window, exit_if_timed_out, init_tracing, leak_window,
    report_average_fps, reveal_window,
};
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

const NUM_PARTICLES: u16 = 1024;

ngpu::gpu_struct! {
    struct Particle {
        position: [f32; 2],
        velocity: [f32; 2],
    }
}

ngpu::gpu_struct! {
    struct SimParams {
        delta_time: f32,
    }
}

fn binding<'d, K: ngpu::api::resource::BufferKindMarker>(
    buffer: &Buffer<'d, K>,
    access: ResourceAccess,
) -> Result<BindlessId<'d, AnyCategory, AnyAccess>> {
    buffer
        .bindless_id(access)
        .ok_or_else(|| NgpuError::Validation(format!("buffer has no {access:?} binding")))
}

fn initial_particles() -> Vec<Particle> {
    (0..NUM_PARTICLES)
        .map(|i| {
            let t = f32::from(i) / f32::from(NUM_PARTICLES);
            let angle = t * std::f32::consts::TAU * 5.0;
            let radius = t.mul_add(0.6, 0.1);

            let noise_x = f32::from((i * 17) % 100) / 100.0 - 0.5;
            let noise_y = f32::from((i * 31) % 100) / 100.0 - 0.5;

            Particle {
                position: [
                    noise_x.mul_add(0.1, radius * angle.cos()),
                    noise_y.mul_add(0.1, radius * angle.sin()),
                ],
                velocity: [
                    noise_x.mul_add(0.2, angle.sin() * 0.3),
                    noise_y.mul_add(0.2, -angle.cos() * 0.3),
                ],
            }
        })
        .collect()
}

fn main() -> Result<()> {
    init_tracing();

    let instance = Instance::new()?;
    let runtime = instance
        .request_adapter(&AdapterRequestDesc::default())?
        .request_runtime(&RuntimeDesc::default())?;
    Device::with(runtime, |device, queue| {
        if capture_requested() {
            let mut state = RenderState::new(&device, &queue, None)?;
            while !state.capture_done() {
                state.render()?;
            }
        } else {
            let event_loop = EventLoop::new().map_err(std::io::Error::other)?;
            event_loop.set_control_flow(winit::event_loop::ControlFlow::Poll);
            let mut app = App::new(instance, device, queue);
            event_loop
                .run_app(&mut app)
                .map_err(std::io::Error::other)?;
        }
        Ok(())
    })?
}

struct App<'d> {
    state: Option<RenderState<'d>>,
    device: Device<'d>,
    queue: Queue<'d>,
    _instance: Instance,
}

impl<'d> App<'d> {
    const fn new(instance: Instance, device: Device<'d>, queue: Queue<'d>) -> Self {
        Self {
            state: None,
            device,
            queue,
            _instance: instance,
        }
    }
}

struct RenderState<'d> {
    window: Option<Arc<Window>>,
    device: Device<'d>,
    queue: Queue<'d>,
    output: Output<'d, 'static>,
    compute_pipeline: ComputePipeline<'d, AnySignature>,
    render_pipeline: RenderPipeline<'d, 1, AnySignature>,
    particle_buffer: Buffer<'d, ScatteredKind>,
    params_buffer: Buffer<'d, BroadcastKind>,
    last_submission: Option<SubmissionIndex<'d>>,
    frame_count: u32,
    start_time: std::time::Instant,
    last_frame_time: std::time::Instant,
}

impl<'d> RenderState<'d> {
    fn capture_done(&self) -> bool {
        self.output.finished()
    }

    fn new(device: &Device<'d>, queue: &Queue<'d>, window: Option<Arc<Window>>) -> Result<Self> {
        let device = device.clone();
        let queue = queue.clone();

        let output = match &window {
            Some(window) => Output::window(&device, &queue, leak_window(window.clone()))?,
            None => Output::capture(&device, &queue)?,
        };

        let compute_shader = device.create_shader_as::<ComputeStage>(&ShaderDesc {
            label: Some("particle_update"),
            source: include_str!("../shaders/particle_update.slang"),
            gpu_types: &[Particle::GPU_TYPE, SimParams::GPU_TYPE],
        })?;
        let render_shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
            label: Some("particle_render"),
            source: include_str!("../shaders/particle_render.slang"),
            gpu_types: &[Particle::GPU_TYPE],
        })?;

        let particle_buffer = device.create_buffer_init_sync(
            SlotPolicy::Wait,
            &BufferInitDesc {
                label: Some("particles"),
                contents: bytemuck::cast_slice(&initial_particles()),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::stride_of::<Particle>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;
        let params_buffer = device.create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: Some("sim_params"),
                size: ngpu::api::resource::nonzero_u64::<{ size_of::<SimParams>() as u64 }>(),
                kind: BroadcastKind {
                    placement: BroadcastPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;

        let compute_pipeline = device.create_compute_pipeline(
            (),
            None,
            &ComputePipelineDesc {
                label: Some("particle_update"),
                shader: &compute_shader,
            },
        )?;
        let render_pipeline = device.create_render_pipeline(
            None,
            &RenderPipelineDesc {
                label: None,
                vertex: &render_shader.stage()?,
                fragment: &render_shader.stage()?,
                vertex_layout: VertexBufferLayout::empty(),
                topology: PrimitiveTopology::TriangleList,
                targets: [ColorTargetState {
                    format: output.format(),
                    ..Default::default()
                }],
                depth_stencil: None,
                sample_count: ngpu::api::pipeline::SampleCount::X1,
            },
        )?;

        println!("Created compute particles example with {NUM_PARTICLES} particles");

        Ok(Self {
            window,
            device,
            queue,
            output,
            compute_pipeline,
            render_pipeline,
            particle_buffer,
            params_buffer,
            last_submission: None,
            frame_count: 0,
            start_time: std::time::Instant::now(),
            last_frame_time: std::time::Instant::now(),
        })
    }

    /// Writes `dt` after the previous submission finished reading the parameters.
    fn upload_params(&self, dt: f32) -> Result<()> {
        if let Some(previous) = self.last_submission {
            self.queue.poll(Maintain::WaitForSubmission(previous))?;
        }
        self.queue.write_buffer_sync(
            &self.params_buffer,
            0,
            bytemuck::bytes_of(&SimParams { delta_time: dt }),
        )?;
        Ok(())
    }

    fn record(&self) -> Result<ngpu::api::encoder::CommandEncoder<'d>> {
        let particles = &self.particle_buffer;
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("particles"),
        });
        encoder.barrier::<_, ngpu::api::resource::AnyTextureKind>(&[ResourceBarrier::Buffer {
            buffer: particles,
            before: BufferUse::VERTEX_STORAGE_READ,
            after: BufferUse::COMPUTE_STORAGE_WRITE,
        }]);
        {
            let pass = encoder.begin_compute_pass(&ComputePassDesc {
                label: Some("update_particles"),
            });
            let mut pass = pass.set_pipeline(&self.compute_pipeline);
            pass.set_bindings(
                &[
                    binding(particles, ResourceAccess::ReadWrite)?,
                    binding(&self.params_buffer, ResourceAccess::Read)?,
                ],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::new::<{ (NUM_PARTICLES as u32).div_ceil(64) }>(
                ),
                ngpu::api::encoder::WorkgroupCount::ONE,
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        encoder.barrier::<_, ngpu::api::resource::AnyTextureKind>(&[ResourceBarrier::Buffer {
            buffer: particles,
            before: BufferUse::COMPUTE_STORAGE_WRITE,
            after: BufferUse::VERTEX_STORAGE_READ,
        }]);
        {
            let pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("particles"),
                colors: &[ColorAttachment {
                    target: self.output.target(),
                    index: 0,
                    load: LoadOp::Clear(Color {
                        r: 0.03,
                        g: 0.02,
                        b: 0.08,
                        a: 1.0,
                    }),
                    store: StoreOp::Store,
                }],
                depth_clear: None,
                proof: None,
            });
            let mut pass = pass.set_pipeline(&self.render_pipeline);
            pass.set_bindings(
                &[binding(particles, ResourceAccess::Read)?],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.draw(
                ngpu::api::encoder::DrawRange::count(6),
                ngpu::api::encoder::DrawRange::count(u32::from(NUM_PARTICLES)),
            );
        }
        Ok(encoder)
    }

    fn render(&mut self) -> Result<()> {
        self.frame_count += 1;

        let dt = self
            .output
            .capture_dt()
            .unwrap_or_else(|| self.last_frame_time.elapsed().as_secs_f32())
            .min(0.05);
        self.last_frame_time = std::time::Instant::now();

        self.upload_params(dt)?;
        let encoder = self.record()?;
        self.last_submission = Some(self.output.present(&self.device, &self.queue, encoder)?);

        if let Some(window) = &self.window {
            window.request_redraw();
        }
        Ok(())
    }
}

impl Drop for RenderState<'_> {
    fn drop(&mut self) {
        report_average_fps(self.frame_count, self.start_time);
    }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let Some(window) =
                create_hidden_window(event_loop, "Ngpu - Compute Particles", 800, 600)
            else {
                return;
            };

            match RenderState::new(&self.device, &self.queue, Some(window.clone())) {
                Ok(mut state) => {
                    if let Err(e) = state.render() {
                        tracing::error!("First frame error: {e}");
                    }
                    reveal_window(&window);
                    self.state = Some(state);
                    window.request_redraw();
                }
                Err(e) => {
                    tracing::error!("Failed to create render state: {e:?}");
                    event_loop.exit();
                }
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            exit_if_timed_out(event_loop, state.start_time);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                if matches!(event.logical_key, Key::Named(NamedKey::Escape)) {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(state) = &mut self.state
                    && size.width > 0
                    && size.height > 0
                    && !state.output.is_capture()
                    && let Err(e) = state.output.resize(&state.device, size.width, size.height)
                {
                    tracing::error!("Failed to resize output: {e}");
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(state) = &mut self.state
                    && let Err(e) = state.render()
                {
                    tracing::error!("Render error: {e}");
                }
            }
            _ => {}
        }
    }
}

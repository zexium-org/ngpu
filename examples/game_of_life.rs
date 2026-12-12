//! Conway's Game of Life — compute ping-pong into a fullscreen render pass.
//!
//! Two cell buffers alternate as read and write. Each step records one encoder:
//! compute (read → write), then a render pass that draws the written buffer.
//! Idle redraws skip the step and leave the last present on the surface.
//!
//! Run with: `cargo run --example game_of_life`

use anyhow::{Result, anyhow};
use ngpu::api::{
    Access, BindlessId, Buffer, BufferInitDesc, ComputePipeline, ComputePipelineDesc, Device, Queue, RenderPassDesc,
    RenderPipeline, RenderPipelineDesc, ResourceBarrier, ShaderDesc, Stage, Usage,
};
use ngpu::types::ResourceAccess;
use ngpu::{
    BufferFlags, BufferKind, Instance, PrimitiveTopology, RequestAdapterOptions, RuntimeDescriptor, TargetLoad,
    VertexBufferLayout,
};
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};
mod common;
use common::Output;

const GRID_WIDTH: u32 = 128;
const GRID_HEIGHT: u32 = 128;
const CELL_COUNT: u32 = GRID_WIDTH * GRID_HEIGHT;

fn binding(buffer: &Buffer, access: ResourceAccess) -> Result<BindlessId> {
    buffer
        .bindless_id(access)
        .ok_or_else(|| anyhow!("cell buffer has no {access:?} binding"))
}

const fn usage(access: Access, stage: Stage) -> Usage {
    Usage { access, stage }
}

fn write_to_read(buffer: &Buffer, stage: Stage) -> ResourceBarrier<'_> {
    ResourceBarrier::Buffer {
        buffer,
        before: usage(Access::Write, Stage::Compute),
        after: usage(Access::Read, stage),
    }
}

fn create_initial_state() -> Vec<u32> {
    let mut cells = vec![0u32; CELL_COUNT as usize];

    let gun = [
        (1, 5),
        (1, 6),
        (2, 5),
        (2, 6),
        (11, 5),
        (11, 6),
        (11, 7),
        (12, 4),
        (12, 8),
        (13, 3),
        (13, 9),
        (14, 3),
        (14, 9),
        (15, 6),
        (16, 4),
        (16, 8),
        (17, 5),
        (17, 6),
        (17, 7),
        (18, 6),
        (21, 3),
        (21, 4),
        (21, 5),
        (22, 3),
        (22, 4),
        (22, 5),
        (23, 2),
        (23, 6),
        (25, 1),
        (25, 2),
        (25, 6),
        (25, 7),
        (35, 3),
        (35, 4),
        (36, 3),
        (36, 4),
    ];

    let offset_x = 10;
    let offset_y = 10;
    for (x, y) in &gun {
        let px = (x + offset_x) as u32;
        let py = (y + offset_y) as u32;
        if px < GRID_WIDTH && py < GRID_HEIGHT {
            cells[(py * GRID_WIDTH + px) as usize] = 1;
        }
    }

    let mut rng = 42u64;
    for y in 60..100 {
        for x in 60..100 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            if (rng >> 32).is_multiple_of(4) {
                cells[(y * GRID_WIDTH + x) as usize] = 1;
            }
        }
    }

    cells
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    if common::capture_requested() {
        let mut state = RenderState::new(None)?;
        while !state.capture_done() {
            state.render()?;
        }
        return Ok(());
    }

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
    compute_pipeline: ComputePipeline,
    render_pipeline: RenderPipeline,
    cells: [Buffer; 2],
    read_index: usize,
    frame_count: u32,
    last_update: std::time::Instant,
    start_time: std::time::Instant,
}

impl RenderState {
    fn capture_done(&self) -> bool {
        self.output.finished()
    }

    fn new(window: Option<Arc<Window>>) -> Result<Self> {
        let instance = Instance::new()?;
        let runtime = instance
            .request_adapter(&RequestAdapterOptions::default())?
            .request_runtime(&RuntimeDescriptor::default())?;
        let (device, queue) = Device::new(runtime)?;

        let output = match window.as_deref() {
            Some(window) => Output::window(&device, &queue, window)?,
            None => Output::capture(&device, &queue)?,
        };

        let compute_shader = device.create_shader(&ShaderDesc {
            label: Some("game_of_life"),
            source: include_str!("../shaders/game_of_life.slang"),
            gpu_types: &[],
        })?;
        let render_shader = device.create_shader(&ShaderDesc {
            label: Some("game_of_life_render"),
            source: include_str!("../shaders/game_of_life_render.slang"),
            gpu_types: &[],
        })?;

        let initial_state = create_initial_state();
        let create_cells = || {
            device.create_buffer_init(&BufferInitDesc {
                label: Some("cells"),
                contents: bytemuck::cast_slice(&initial_state),
                kind: BufferKind::Scattered,
                element_stride: Some(4),
                flags: BufferFlags::empty(),
            })
        };
        let cells = [create_cells()?, create_cells()?];

        let compute_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: Some("game_of_life"),
            shader: &compute_shader,
        })?;
        let render_pipeline = device.create_render_pipeline(&RenderPipelineDesc {
            vertex: &render_shader,
            fragment: &render_shader,
            vertex_layout: VertexBufferLayout::default(),
            topology: PrimitiveTopology::TriangleList,
            target_format: output.format(),
            depth_stencil: None,
        })?;

        println!("Game of Life initialized: {GRID_WIDTH}x{GRID_HEIGHT} grid");
        println!("Features Gosper Glider Gun + random cells");
        println!("Press Escape or close window to exit");

        Ok(Self {
            window,
            device,
            queue,
            output,
            compute_pipeline,
            render_pipeline,
            cells,
            read_index: 0,
            frame_count: 0,
            last_update: std::time::Instant::now(),
            start_time: std::time::Instant::now(),
        })
    }

    fn step(&mut self) -> Result<()> {
        let (read, write) = (&self.cells[self.read_index], &self.cells[1 - self.read_index]);
        let mut encoder = self.device.create_command_encoder(Some("game_of_life"));
        encoder.barrier(&[
            write_to_read(read, Stage::Compute),
            ResourceBarrier::Buffer {
                buffer: write,
                before: usage(Access::Read, Stage::Render),
                after: usage(Access::Write, Stage::Compute),
            },
        ]);
        {
            let mut pass = encoder.begin_compute_pass(Some("game_of_life"));
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bindings(
                &[
                    binding(read, ResourceAccess::Read)?,
                    binding(write, ResourceAccess::Write)?,
                ],
                &[],
            );
            pass.dispatch_workgroups(GRID_WIDTH.div_ceil(8), GRID_HEIGHT.div_ceil(8), 1);
        }
        encoder.barrier(&[write_to_read(write, Stage::Render)]);
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("game_of_life_render"),
                target: self.output.target(),
                load: TargetLoad::Discard,
                depth_clear: None,
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_bindings(&[binding(write, ResourceAccess::Read)?], &[]);
            pass.draw(0..3, 0..1);
        }
        self.output.present(&self.queue, encoder)?;
        self.read_index = 1 - self.read_index;
        Ok(())
    }

    fn render(&mut self) -> Result<()> {
        let now = std::time::Instant::now();
        let should_step =
            self.output.is_capture() || self.frame_count == 0 || now.duration_since(self.last_update).as_millis() > 33;

        if should_step {
            self.last_update = now;
            self.step()?;
            self.frame_count += 1;
        }

        if let Some(window) = &self.window {
            window.request_redraw();
        }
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
        if self.state.is_none() {
            let window = Arc::new(
                event_loop
                    .create_window(common::hidden_window("Game of Life", 800, 800))
                    .expect("Failed to create window"),
            );

            match RenderState::new(Some(window.clone())) {
                Ok(mut state) => {
                    if let Err(e) = state.render() {
                        tracing::error!("First frame error: {e}");
                    }
                    common::reveal_window(&window);
                    self.state = Some(state);
                    window.request_redraw();
                }
                Err(e) => {
                    tracing::error!("Failed to create render state: {:#}", e);
                    event_loop.exit();
                }
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            common::exit_if_timed_out(event_loop, state.start_time);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                if matches!(event.logical_key, Key::Named(NamedKey::Escape)) {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(state) = &mut self.state {
                    if size.width > 0 && size.height > 0 && !state.output.is_capture() {
                        if let Err(e) = state.output.resize(&state.device, size.width, size.height) {
                            tracing::error!("Failed to resize output: {e}");
                            return;
                        }
                        state.last_update = std::time::Instant::now()
                            .checked_sub(std::time::Duration::from_millis(34))
                            .unwrap_or(state.last_update);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(state) = &mut self.state {
                    if let Err(e) = state.render() {
                        tracing::error!("Render error: {:#}", e);
                    }
                }
            }
            _ => {}
        }
    }
}

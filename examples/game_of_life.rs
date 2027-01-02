//! Compute ping-pong into a fullscreen render pass; idle redraws skip the step.
//! Run: `cargo run --example game_of_life --features examples`

use ngpu::api::device::{AdapterRequestDesc, Instance, RuntimeDesc};
use ngpu::api::device::{Device, Queue, SlotPolicy};
use ngpu::api::encoder::{
    BufferUse, ColorAttachment, CommandEncoderDesc, ComputePassDesc, RenderPassDesc,
    ResourceBarrier,
};
use ngpu::api::encoder::{LoadOp, StoreOp};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{
    AnySignature, ComputePipeline, ComputePipelineDesc, RenderPipeline, RenderPipelineDesc,
};
use ngpu::api::pipeline::{ColorTargetState, PrimitiveTopology, VertexBufferLayout};
use ngpu::api::resource::ResourceAccess;
use ngpu::api::resource::{
    AnyAccess, AnyCategory, BindlessId, Buffer, BufferInitDesc, BufferUsage, MemoryPlacement,
    ScatteredKind,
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

const GRID_WIDTH: u32 = 128;
const GRID_HEIGHT: u32 = 128;
const CELL_COUNT: u32 = GRID_WIDTH * GRID_HEIGHT;

fn binding<'d>(
    buffer: &Buffer<'d, ScatteredKind>,
    access: ResourceAccess,
) -> Result<BindlessId<'d, AnyCategory, AnyAccess>> {
    buffer
        .bindless_id(access)
        .ok_or_else(|| NgpuError::Validation(format!("cell buffer has no {access:?} binding")))
}

const fn write_to_read<'d, 'a>(
    buffer: &'a Buffer<'d, ScatteredKind>,
    after: BufferUse,
) -> ResourceBarrier<'d, 'a, ScatteredKind> {
    ResourceBarrier::Buffer {
        buffer,
        before: BufferUse::COMPUTE_STORAGE_WRITE,
        after,
    }
}

const GUN: [(u32, u32); 36] = [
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
const GUN_OFFSET: u32 = 10;

/// Cells outside the grid are ignored.
fn set_alive(cells: &mut [u32], x: u32, y: u32) {
    if x >= GRID_WIDTH || y >= GRID_HEIGHT {
        return;
    }
    if let Some(cell) = cells.get_mut((y * GRID_WIDTH + x) as usize) {
        *cell = 1;
    }
}

fn create_initial_state() -> Vec<u32> {
    let mut cells = vec![0u32; CELL_COUNT as usize];

    for (x, y) in GUN {
        set_alive(&mut cells, x + GUN_OFFSET, y + GUN_OFFSET);
    }

    let mut rng = 42u64;
    for y in 60..100 {
        for x in 60..100 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            if (rng >> 32).is_multiple_of(4) {
                set_alive(&mut cells, x, y);
            }
        }
    }

    cells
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
    read_cells: Buffer<'d, ScatteredKind>,
    write_cells: Buffer<'d, ScatteredKind>,
    frame_count: u32,
    last_update: std::time::Instant,
    start_time: std::time::Instant,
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
            label: Some("game_of_life"),
            source: include_str!("../shaders/game_of_life.slang"),
            gpu_types: &[],
        })?;
        let render_shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
            label: Some("game_of_life_render"),
            source: include_str!("../shaders/game_of_life_render.slang"),
            gpu_types: &[],
        })?;

        let initial_state = create_initial_state();
        let create_cells = || {
            device.create_buffer_init_sync(
                SlotPolicy::Wait,
                &BufferInitDesc {
                    label: Some("cells"),
                    contents: bytemuck::cast_slice(&initial_state),
                    kind: ScatteredKind {
                        element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                        placement: MemoryPlacement::DeviceLocal,
                    },
                    usage: BufferUsage::empty(),
                },
            )
        };
        let read_cells = create_cells()?;
        let write_cells = create_cells()?;

        let compute_pipeline = device.create_compute_pipeline(
            (),
            None,
            &ComputePipelineDesc {
                label: Some("game_of_life"),
                shader: &compute_shader,
            },
        )?;
        let render_pipeline = device.create_render_pipeline(
            None,
            &RenderPipelineDesc {
                label: None,
                vertex: &render_shader.stage()?,
                fragment: &render_shader.stage()?,
                vertex_layout: VertexBufferLayout::default(),
                topology: PrimitiveTopology::TriangleList,
                targets: [ColorTargetState {
                    format: output.format(),
                    ..Default::default()
                }],
                depth_stencil: None,
                sample_count: ngpu::api::pipeline::SampleCount::X1,
            },
        )?;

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
            read_cells,
            write_cells,
            frame_count: 0,
            last_update: std::time::Instant::now(),
            start_time: std::time::Instant::now(),
        })
    }

    fn step(&mut self) -> Result<()> {
        let (read, write) = (&self.read_cells, &self.write_cells);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("game_of_life"),
        });
        encoder.barrier::<_, ngpu::api::resource::AnyTextureKind>(&[
            write_to_read(read, BufferUse::COMPUTE_STORAGE_READ),
            ResourceBarrier::Buffer {
                buffer: write,
                before: BufferUse::FRAGMENT_STORAGE_READ,
                after: BufferUse::COMPUTE_STORAGE_WRITE,
            },
        ]);
        {
            let pass = encoder.begin_compute_pass(&ComputePassDesc {
                label: Some("game_of_life"),
            });
            let mut pass = pass.set_pipeline(&self.compute_pipeline);
            pass.set_bindings(
                &[
                    binding(read, ResourceAccess::Read)?,
                    binding(write, ResourceAccess::Write)?,
                ],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::new::<{ GRID_WIDTH.div_ceil(8) }>(),
                ngpu::api::encoder::WorkgroupCount::new::<{ GRID_HEIGHT.div_ceil(8) }>(),
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        encoder.barrier(&[write_to_read(write, BufferUse::FRAGMENT_STORAGE_READ)]);
        {
            let pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("game_of_life_render"),
                colors: &[ColorAttachment {
                    target: self.output.target(),
                    index: 0,
                    load: LoadOp::Discard,
                    store: StoreOp::Store,
                }],
                depth_clear: None,
                proof: None,
            });
            let mut pass = pass.set_pipeline(&self.render_pipeline);
            pass.set_bindings(
                &[binding(write, ResourceAccess::Read)?],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.draw(
                ngpu::api::encoder::DrawRange::count(3),
                ngpu::api::encoder::DrawRange::count(1),
            );
        }
        let _ = self.output.present(&self.device, &self.queue, encoder)?;
        std::mem::swap(&mut self.read_cells, &mut self.write_cells);
        Ok(())
    }

    fn render(&mut self) -> Result<()> {
        let now = std::time::Instant::now();
        let should_step = self.output.is_capture()
            || self.frame_count == 0
            || now.duration_since(self.last_update).as_millis() > 33;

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

impl Drop for RenderState<'_> {
    fn drop(&mut self) {
        report_average_fps(self.frame_count, self.start_time);
    }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let Some(window) = create_hidden_window(event_loop, "Game of Life", 800, 800) else {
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
                    tracing::error!("Failed to create render state: {:#}", e);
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
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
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
                {
                    if let Err(e) = state.output.resize(&state.device, size.width, size.height) {
                        tracing::error!("Failed to resize output: {e}");
                        return;
                    }
                    state.last_update = std::time::Instant::now()
                        .checked_sub(std::time::Duration::from_millis(34))
                        .unwrap_or(state.last_update);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(state) = &mut self.state
                    && let Err(e) = state.render()
                {
                    tracing::error!("Render error: {:#}", e);
                }
            }
            _ => {}
        }
    }
}

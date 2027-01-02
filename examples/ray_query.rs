//! TLAS of one triangle, primary rays into the output. Skips (exit 0) without
//! `RuntimeCapabilities::ray_query` or on WebGPU (no `TraceRayInline`).
//! Run: `cargo run --example ray_query --features examples`

use ngpu::api::accel::{AccelInstance, AccelRecorded, Blas, InstanceCustomIndex, Tlas};
use ngpu::api::device::{
    AdapterRequestDesc, Device, Instance, Maintain, Queue, RuntimeDesc, SlotPolicy, SubmissionIndex,
};
use ngpu::api::encoder::{CommandEncoderDesc, ComputePassDesc, ResourceBarrier, TextureUse};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{AnySignature, ComputePipeline, ComputePipelineDesc};
use ngpu::api::resource::{
    AnyAccess, AnyCategory, BindlessId, Buffer, BufferDesc, BufferInitDesc, BufferUsage,
    DirectKind, Extent2D, MemoryPlacement, MipLevels, ScatteredKind, StorageFormat, Texture,
    TextureDesc,
};
use ngpu::api::resource::{ResourceAccess, TextureFlags};
use ngpu::api::shader::{ComputeStage, ShaderDesc};
use ngpu_example_support::{
    Output, capture_requested, create_hidden_window, exit_if_timed_out, init_tracing, leak_window,
    report_average_fps, reveal_window,
};
use std::sync::Arc;
use std::time::Instant;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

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

const WINDOW_TITLE: &str = "Ngpu — Compute Ray Query";
const INITIAL_WIDTH: u32 = 800;
const INITIAL_HEIGHT: u32 = 600;

fn main() -> Result<()> {
    init_tracing();

    let instance = Instance::new()?;
    let runtime = instance
        .request_adapter(&AdapterRequestDesc::default())?
        .request_runtime(&RuntimeDesc::default())?;
    Device::with(runtime, |device, queue| {
        let mut app = App::new(instance, device, queue);
        if capture_requested() {
            let state = app.init(None)?;
            while !state.output.finished() {
                state.render_frame()?;
            }
        } else {
            println!("Ngpu — Compute Ray Query");
            println!("=========================");
            println!("Press Escape to exit\n");

            let event_loop = EventLoop::new().map_err(std::io::Error::other)?;
            event_loop.set_control_flow(ControlFlow::Poll);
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

fn build_triangle_accel<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    accel: ngpu::api::accel::AccelCap<'d>,
) -> Result<(Blas<'d, AccelRecorded>, Tlas<'d, AccelRecorded>)> {
    let positions: [[f32; 3]; 3] = [[0.0, 0.5, 0.0], [-0.7, -0.5, 0.0], [0.7, -0.5, 0.0]];
    let verts = device.create_buffer_init_sync(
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
    let blas = device.create_blas(
        SlotPolicy::Wait,
        accel,
        &ngpu::api::accel::BlasDesc {
            label: Some("triangle_blas"),
            max_triangles: ngpu::api::resource::nonzero_u32::<1>(),
            max_vertices: ngpu::api::resource::nonzero_u32::<3>(),
            vertex_stride: 12,
        },
    )?;
    let tlas = device.create_tlas(
        SlotPolicy::Wait,
        accel,
        &ngpu::api::accel::TlasDesc {
            label: Some("triangle_tlas"),
            max_instances: ngpu::api::resource::nonzero_u32::<1>(),
        },
    )?;

    let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
        label: Some("build_accel"),
    });
    let blas = encoder
        .build_blas(
            blas,
            &ngpu::api::encoder::BlasGeometry {
                vertex_buffer: &verts,
                vertex_offset: 0,
                vertex_count: 3,
                vertex_stride: 12,
                index_buffer: None::<&Buffer<'_, ScatteredKind>>,
                index_offset: 0,
                index_count: 0,
            },
        )
        .map_err(|_| ngpu::api::error::NgpuError::Validation("BLAS build rejected".to_string()))?;
    let tlas = encoder
        .build_tlas(
            tlas,
            &[AccelInstance {
                blas: &blas,
                transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                mask: 0xFF,
                custom_index: InstanceCustomIndex::ZERO,
            }],
        )
        .map_err(|_| ngpu::api::error::NgpuError::Validation("TLAS build rejected".to_string()))?;
    let built = queue.submit([encoder.finish()?])?;
    queue.poll(Maintain::WaitForSubmission(built))?;
    Ok((blas, tlas))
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
    pipeline: ComputePipeline<'d, AnySignature>,
    scratch: Texture<'d, DirectKind>,
    uniform_buffer: Buffer<'d, ScatteredKind>,
    _blas: Blas<'d, AccelRecorded>,
    _tlas: Tlas<'d, AccelRecorded>,
    tlas_id: BindlessId<'d, AnyCategory, AnyAccess>,
    last_submission: Option<SubmissionIndex<'d>>,
    start_time: Instant,
    frame_count: u32,
}

fn binding<'d>(
    id: Option<BindlessId<'d, AnyCategory, AnyAccess>>,
    what: &str,
) -> Result<BindlessId<'d, AnyCategory, AnyAccess>> {
    id.ok_or_else(|| NgpuError::Validation(format!("{what} has no binding")))
}

fn create_scratch<'d>(
    device: &Device<'d>,
    output: &Output<'d, '_>,
) -> Result<Texture<'d, DirectKind>> {
    let (width, height) = output.size();
    device.create_texture(
        SlotPolicy::Wait,
        &TextureDesc {
            label: Some("ray_query_output"),
            extent: Extent2D::new(
                std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
                std::num::NonZeroU32::new(height).unwrap_or(std::num::NonZeroU32::MIN),
            ),
            kind: DirectKind {
                format: StorageFormat::from_texture_format(output.format().get()).ok_or_else(
                    || {
                        ngpu::api::error::NgpuError::Validation(
                            "ray_query scratch requires a non-sRGB output format".to_string(),
                        )
                    },
                )?,
            },
            flags: TextureFlags::COPY_SRC,
            mip_levels: MipLevels::ONE,
        },
    )
}

impl<'d> App<'d> {
    fn init(&mut self, window: Option<Arc<Window>>) -> Result<&mut RenderState<'d>> {
        let device = self.device.clone();
        let queue = self.queue.clone();
        let Some(accel) = device.capability_ray_query() else {
            println!("skip: ray query is unsupported on this adapter");
            std::process::exit(0);
        };
        let ray_query_cap = accel;
        let accel: ngpu::api::accel::AccelCap<'d> = accel.into();
        let output = match &window {
            Some(window) => Output::window(&device, &queue, leak_window(window.clone()))?,
            None => Output::capture(&device, &queue)?,
        };

        let shader = device.create_shader_as::<ComputeStage>(&ShaderDesc {
            label: Some("ray_query"),
            source: RAY_SHADER,
            gpu_types: &[Uniforms::GPU_TYPE],
        })?;
        let pipeline = device.create_compute_pipeline(
            ray_query_cap,
            None,
            &ComputePipelineDesc {
                label: Some("ray_query"),
                shader: &shader,
            },
        )?;

        let (blas, tlas) = build_triangle_accel(&device, &queue, accel)?;

        let uniform_buffer = device.create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: Some("uniforms"),
                size: ngpu::api::resource::nonzero_u64::<{ size_of::<Uniforms>() as u64 }>(),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::stride_of::<Uniforms>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;
        let scratch = create_scratch(&device, &output)?;
        let tlas_id = binding(
            tlas.bindless_id()
                .map(ngpu::api::resource::BindlessId::erase_kind),
            "TLAS",
        )?;

        Ok(self.state.insert(RenderState {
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
        }))
    }
}

impl RenderState<'_> {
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
            .write_buffer_sync(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms))?;

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("ray_query"),
        });
        encoder.barrier::<ngpu::api::resource::AnyBufferKind, _>(&[ResourceBarrier::Texture {
            texture: &self.scratch,
            before: TextureUse::COPY_READ,
            after: TextureUse::COMPUTE_STORAGE_WRITE,
        }]);
        {
            let pass = encoder.begin_compute_pass(&ComputePassDesc {
                label: Some("rays"),
            });
            let mut pass = pass.set_pipeline(&self.pipeline);
            pass.set_bindings(
                &[
                    binding(
                        self.uniform_buffer.bindless_id(ResourceAccess::Read),
                        "uniform buffer",
                    )?,
                    self.tlas_id,
                    binding(
                        self.scratch.bindless_id(ResourceAccess::Write, 0),
                        "output texture",
                    )?,
                ],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.dispatch_workgroups(
                ngpu::api::encoder::WorkgroupCount::from_u32(width.div_ceil(8))
                    .ok_or_else(|| NgpuError::Validation("width too large".into()))?,
                ngpu::api::encoder::WorkgroupCount::from_u32(height.div_ceil(8))
                    .ok_or_else(|| NgpuError::Validation("height too large".into()))?,
                ngpu::api::encoder::WorkgroupCount::ONE,
            );
        }
        encoder.barrier::<ngpu::api::resource::AnyBufferKind, _>(&[ResourceBarrier::Texture {
            texture: &self.scratch,
            before: TextureUse::COMPUTE_STORAGE_WRITE,
            after: TextureUse::COPY_READ,
        }]);
        self.last_submission =
            Some(
                self.output
                    .present_texture(&self.device, &self.queue, encoder, &self.scratch)?,
            );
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
        if self.state.is_some() {
            return;
        }
        let Some(window) =
            create_hidden_window(event_loop, WINDOW_TITLE, INITIAL_WIDTH, INITIAL_HEIGHT)
        else {
            return;
        };
        let state = match self.init(Some(window.clone())) {
            Ok(state) => state,
            Err(e) => {
                tracing::error!("Failed to initialize: {e}");
                event_loop.exit();
                return;
            }
        };
        if let Err(e) = state.render_frame() {
            tracing::error!("First frame error: {e}");
        }
        reveal_window(&window);
        window.request_redraw();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            exit_if_timed_out(event_loop, state.start_time);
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
                    tracing::error!("Render error: {e}");
                }
                if let Some(window) = &state.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

use super::super::error::Result;
use super::super::surface::Surface;
use crate::api::encoder::{ComputePassDesc, TextureUse};
use crate::api::shader::ComputeStage;
use crate::backend::BarrierResource;
use crate::error::{NgpuError, SurfaceError};
use crate::types::{PresentMode, SurfaceDesc};
use crate::types::{ResourceAccess, ResourceCategory};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

struct MockWindow;

impl HasWindowHandle for MockWindow {
    fn window_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
    {
        Ok(unsafe {
            raw_window_handle::WindowHandle::borrow_raw(raw_window_handle::RawWindowHandle::Web(
                raw_window_handle::WebWindowHandle::new(0),
            ))
        })
    }
}

impl HasDisplayHandle for MockWindow {
    fn display_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
    {
        Ok(unsafe {
            raw_window_handle::DisplayHandle::borrow_raw(raw_window_handle::RawDisplayHandle::Web(
                raw_window_handle::WebDisplayHandle::new(),
            ))
        })
    }
}

/// Explicit initial extent: no backend invents a size, so a default
/// config starts occluded at (0, 0) until the first resize.
fn surface_config() -> SurfaceDesc<'static> {
    SurfaceDesc {
        initial_extent: Some((
            std::num::NonZeroU32::new(800).expect("non-zero"),
            std::num::NonZeroU32::new(600).expect("non-zero"),
        )),
        ..SurfaceDesc::default()
    }
}

#[test]
fn creates_resizes_and_presents_on_mock() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let window = MockWindow;
        let mut surface = Surface::new(&device, &queue, &window, &surface_config())?;
        assert_eq!(surface.size()?, (800, 600));
        surface.resize(640, 480)?;
        assert_eq!(surface.size()?, (640, 480));

        let frame = surface.begin_frame()?;
        assert_eq!(
            (frame.texture().width(), frame.texture().height()),
            (640, 480)
        );
        assert!(!frame.suboptimal());
        let _ = frame.present(None)?;
        Ok(())
    })
}

#[test]
fn zero_area_resize_reports_occluded_until_restored() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let window = MockWindow;
        let mut surface = Surface::new(&device, &queue, &window, &surface_config())?;

        surface.resize(0, 480)?;
        assert!(matches!(
            surface.begin_frame(),
            Err(NgpuError::Surface(SurfaceError::Occluded))
        ));
        assert_eq!(surface.size()?, (800, 600));

        surface.resize(640, 480)?;
        let _ = surface.begin_frame()?.present(None)?;
        Ok(())
    })
}

#[test]
fn unspecified_initial_extent_starts_occluded_until_resize() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let window = MockWindow;
        let mut surface = Surface::new(&device, &queue, &window, &SurfaceDesc::default())?;
        assert_eq!(surface.size()?, (0, 0));
        assert!(matches!(
            surface.begin_frame(),
            Err(NgpuError::Surface(SurfaceError::Occluded))
        ));
        surface.resize(640, 480)?;
        assert_eq!(surface.size()?, (640, 480));
        let _ = surface.begin_frame()?.present(None)?;
        Ok(())
    })
}

/// Frame-borrowed recording: surface work records only into an
/// encoder from `frame.encoder`, submits, then presents.
/// Recording into an ordinary encoder, or presenting before
/// submitting a frame recording, does not compile (the frame
/// borrow is live in the encoder/buffer/id types); there is no
/// lease or expiry check left to test at runtime.
#[test]
fn frame_encoder_records_submits_and_presents() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let window = MockWindow;
        let mut surface = Surface::new(&device, &queue, &window, &surface_config())?;
        let frame = surface.begin_frame()?;
        let id = frame
            .texture()
            .bindless_id(ResourceAccess::Write, 0)
            .expect("surface bindless id");
        assert_eq!(id.category(), ResourceCategory::StorageImage);

        let mut encoder = frame.encoder(&device);
        encoder.barrier_surface(
            frame.texture(),
            TextureUse::COMPUTE_STORAGE_WRITE,
            TextureUse::COMPUTE_SHADER_READ,
        );
        let recorded = encoder.finish()?;
        let index = queue.submit([recorded])?;
        let _ = frame.present(Some(index))?;

        // A forgotten frame is retired by the next resize; borrowed
        // ids/encoders of it cannot be used afterwards (forgetting
        // moves the frame against their live borrow).
        let frame = surface.begin_frame()?;
        std::mem::forget(frame);
        surface.resize(640, 480)?;
        let _ = surface.begin_frame()?.present(None)?;
        Ok(())
    })
}

/// Present/resize forget the frame handle from the queue tracker.
#[test]
fn present_and_resize_forget_frame_texture() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let window = MockWindow;
        let mut surface = Surface::new(&device, &queue, &window, &surface_config())?;
        let shader = device.create_shader_as::<ComputeStage>(&crate::api::shader::ShaderDesc {
            label: None,
            source: crate::shaders::GENERATE_MIPMAP,
            gpu_types: &[],
        })?;
        let pipeline = device.create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
            (),
            None,
            &crate::api::pipeline::ComputePipelineDesc {
                label: None,
                shader: &shader,
            },
        )?;
        let tracked = |raw: crate::handles::TextureHandle| {
            queue
                .context()
                .lock_usage_tracker()
                .synced_usage(&BarrierResource::Texture(raw))
        };

        let frame = surface.begin_frame()?;
        let raw = frame.texture().raw();
        {
            let mut encoder = frame.encoder(&device);
            let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.declare_surface_use(frame.texture(), TextureUse::COMPUTE_STORAGE_WRITE);
            pass.dispatch_workgroups(
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
            );
            drop(pass);
            let _ = queue.submit([encoder.finish()?])?;
        }
        assert!(tracked(raw).is_some());
        let _ = frame.present(None)?;
        assert_eq!(tracked(raw), None, "present must forget the image");

        let frame = surface.begin_frame()?;
        let raw = frame.texture().raw();
        {
            let mut encoder = frame.encoder(&device);
            let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.declare_surface_use(frame.texture(), TextureUse::COMPUTE_STORAGE_WRITE);
            pass.dispatch_workgroups(
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
            );
            drop(pass);
            let _ = queue.submit([encoder.finish()?])?;
        }
        assert!(tracked(raw).is_some());
        // Resize during a live frame does not compile; a forgotten frame
        // is retired (and its image forgotten) by the resize.
        std::mem::forget(frame);
        surface.resize(640, 480)?;
        assert_eq!(tracked(raw), None, "resize must forget the image");
        Ok(())
    })
}

#[test]
fn capabilities_list_the_surface_format() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let window = MockWindow;
        let surface = Surface::new(&device, &queue, &window, &surface_config())?;
        let capabilities = surface.capabilities()?;
        assert!(capabilities.formats.contains(&surface.format()?.get()));
        assert!(!capabilities.present_modes.contains(&PresentMode::Auto));
        Ok(())
    })
}

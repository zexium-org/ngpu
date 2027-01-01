use super::super::Result;
use super::super::queue::Queue;
use super::super::resource::Texture;
use super::Surface;
use crate::api::{Access, Device, ResourceBarrier, ResourceUse, Stage, TextureDataLayout, Usage};
use crate::backend::BarrierResource;
use crate::error::{NgpuError, SurfaceError};
use crate::types::{PresentMode, SurfaceConfig};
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
fn surface_config() -> SurfaceConfig {
    SurfaceConfig {
        initial_extent: Some((
            std::num::NonZeroU32::new(800).expect("non-zero"),
            std::num::NonZeroU32::new(600).expect("non-zero"),
        )),
        ..SurfaceConfig::default()
    }
}

#[test]
fn creates_resizes_and_presents_on_mock() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;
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
}

#[test]
fn zero_area_resize_reports_occluded_until_restored() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;

    surface.resize(0, 480)?;
    assert!(matches!(
        surface.begin_frame(),
        Err(NgpuError::Surface(SurfaceError::Occluded))
    ));
    assert_eq!(surface.size()?, (800, 600));

    surface.resize(640, 480)?;
    let _ = surface.begin_frame()?.present(None)?;
    Ok(())
}

#[test]
fn unspecified_initial_extent_starts_occluded_until_resize() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &SurfaceConfig::default())?;
    assert_eq!(surface.size()?, (0, 0));
    assert!(matches!(
        surface.begin_frame(),
        Err(NgpuError::Surface(SurfaceError::Occluded))
    ));
    surface.resize(640, 480)?;
    assert_eq!(surface.size()?, (640, 480));
    let _ = surface.begin_frame()?.present(None)?;
    Ok(())
}

fn assert_clone_expired(device: &Device, queue: &Queue, texture: &Texture) {
    assert_eq!(texture.bindless_id(ResourceAccess::Write, 0), None);
    let mut encoder = device.create_command_encoder(None);
    encoder.barrier(&[ResourceBarrier::Texture {
        texture,
        before: Usage {
            access: Access::Write,
            stage: Stage::Compute,
        },
        after: Usage {
            access: Access::Read,
            stage: Stage::Compute,
        },
    }]);
    assert!(encoder.finish().is_err());
    let region = TextureDataLayout {
        mip_level: 0,
        x: 0,
        y: 0,
        width: 1,
        height: 1,
    };
    let bytes = vec![0; texture.format().bytes_per_pixel() as usize];
    assert!(queue.write_texture_sync(texture, &bytes, &region).is_err());
}

#[test]
fn cloned_texture_expires_on_present_and_recorded_work_cannot_submit() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;
    let frame = surface.begin_frame()?;
    let clone = frame.texture().clone();
    assert!(clone.bindless_id(ResourceAccess::Write, 0).is_some());

    let mut encoder = device.create_command_encoder(None);
    encoder.barrier(&[ResourceBarrier::Texture {
        texture: &clone,
        before: Usage {
            access: Access::Write,
            stage: Stage::Compute,
        },
        after: Usage {
            access: Access::Read,
            stage: Stage::Compute,
        },
    }]);
    let recorded = encoder.finish()?;

    let _ = frame.present(None)?;
    assert!(queue.submit([recorded]).is_err());
    assert_clone_expired(&device, &queue, &clone);
    Ok(())
}

#[test]
fn cloned_texture_and_frame_expire_on_resize() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;
    let frame = surface.begin_frame()?;
    let clone = frame.texture().clone();
    assert!(surface.begin_frame().is_err());

    surface.resize(640, 480)?;
    assert_clone_expired(&device, &queue, &clone);
    assert!(frame.present(None).is_err());

    let _ = surface.begin_frame()?.present(None)?;
    Ok(())
}

#[test]
fn cloned_texture_and_frame_expire_on_surface_drop() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;
    let frame = surface.begin_frame()?;
    let clone = frame.texture().clone();

    drop(surface);
    assert_clone_expired(&device, &queue, &clone);
    assert!(frame.present(None).is_err());
    Ok(())
}

/// Present/resize forget the frame handle from the queue tracker.
#[test]
fn present_and_resize_forget_frame_texture() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;
    let shader = device.create_compute_shader(&crate::api::ShaderDesc {
        label: None,
        source: crate::shaders::GENERATE_MIPMAP,
        gpu_types: &[],
    })?;
    let pipeline = device.create_compute_pipeline(&crate::api::ComputePipelineDesc {
        label: None,
        shader: &shader,
    })?;
    let submit_write = |texture: &Texture| -> Result<()> {
        let mut encoder = device.create_command_encoder(None);
        {
            let pass = encoder.begin_compute_pass(None);
            let mut pass = pass.set_pipeline(&pipeline);
            pass.declare_uses(&[ResourceUse::texture(texture, Access::Write)]);
            pass.dispatch_workgroups(
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
            );
        }
        let _ = queue.submit([encoder.finish()?])?;
        Ok(())
    };
    let tracked = |raw: u64| {
        queue
            .context()
            .lock_usage_tracker()
            .synced_usage(&BarrierResource::Texture(raw))
    };

    let frame = surface.begin_frame()?;
    let raw = frame.texture().raw();
    submit_write(frame.texture())?;
    assert!(tracked(raw).is_some());
    let _ = frame.present(None)?;
    assert_eq!(tracked(raw), None, "present must forget the image");

    let frame = surface.begin_frame()?;
    let raw = frame.texture().raw();
    submit_write(frame.texture())?;
    assert!(tracked(raw).is_some());
    surface.resize(640, 480)?;
    assert_eq!(tracked(raw), None, "resize must forget the image");
    assert!(frame.present(None).is_err());
    Ok(())
}

#[test]
fn capabilities_list_the_surface_format() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;
    let capabilities = surface.capabilities()?;
    assert!(capabilities.formats.contains(&surface.format()?.get()));
    assert!(!capabilities.present_modes.contains(&PresentMode::Auto));
    Ok(())
}

/// Surface bindless ids carry the frame lease: usable while live,
/// unsubmittable after present, rejected at record time once stale.
#[test]
fn surface_bindless_id_expires_with_lease() -> Result<()> {
    let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let window = MockWindow;
    let surface = Surface::new(&device, &queue, &window, &surface_config())?;
    let shader = device.create_compute_shader(&crate::api::ShaderDesc {
        label: None,
        source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                 void cs_main(DirectSpatial<float4> out, ThreadId id) {}",
        gpu_types: &[],
    })?;
    let pipeline = device.create_compute_pipeline(&crate::api::ComputePipelineDesc {
        label: None,
        shader: &shader,
    })?;
    // Attach declared use only when live, to prove binding validation alone
    // rejects the expired id.
    let record = |id: crate::api::BindlessId,
                  texture: Option<&Texture>|
     -> Result<crate::api::CommandBuffer> {
        let mut encoder = device.create_command_encoder(None);
        {
            let pass = encoder.begin_compute_pass(None);
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
            if let Some(texture) = texture {
                pass.declare_uses(&[ResourceUse::texture(texture, Access::Write)]);
            }
            pass.dispatch_workgroups(
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
            );
        }
        encoder.finish()
    };

    let frame = surface.begin_frame()?;
    let id = frame
        .texture()
        .bindless_id(ResourceAccess::Write, 0)
        .expect("surface bindless id");
    assert_eq!(id.category(), ResourceCategory::StorageImage);
    let _ = queue.submit([record(id, Some(frame.texture()))?])?;

    // Recorded while live, still unsubmittable after present.
    let recorded = record(id, Some(frame.texture()))?;
    let _ = frame.present(None)?;
    assert!(queue.submit([recorded]).is_err());

    // Expired ids are rejected at record time.
    let error = record(id, None)
        .err()
        .expect("expired surface bindless id must be rejected");
    assert!(
        error.to_string().contains("no longer valid"),
        "unexpected error: {error}"
    );

    // Slot reuse does not revive the old id (generation mismatch).
    let frame = surface.begin_frame()?;
    let fresh = frame
        .texture()
        .bindless_id(ResourceAccess::Write, 0)
        .expect("fresh surface bindless id");
    assert_ne!(fresh, id);
    assert!(record(id, None).is_err());
    let _ = queue.submit([record(fresh, Some(frame.texture()))?])?;
    let _ = frame.present(None)?;
    Ok(())
}

use super::buffer::{Buffer, BufferDesc};
use super::texture::TextureDesc;
use crate::api::{Device, Result};
use crate::error::NgpuError;
use crate::types::{
    BufferFlags, BufferKind, ResourceAccess, TextureFlags, TextureFormat, TextureKind,
};

const THREADS: usize = 8;
const BUFFERS_PER_THREAD: usize = 100;

fn desc() -> BufferDesc<'static> {
    BufferDesc {
        label: None,
        size: crate::types::nonzero_u64::<256>(),
        kind: BufferKind::Scattered,
        element_stride: Some(crate::types::nonzero_u32::<4>()),
        flags: BufferFlags::empty(),
    }
}

fn texture_desc(format: TextureFormat, kind: TextureKind) -> TextureDesc<'static> {
    TextureDesc {
        label: None,
        width: crate::types::nonzero_u32::<4>(),
        height: crate::types::nonzero_u32::<4>(),
        format,
        kind,
        flags: TextureFlags::empty(),
        mip_levels: 1,
    }
}

/// sRGB + storage kind is rejected before the backend sees it (a typed
/// sRGB UAV removes the DX12 device); sampled sRGB and storage UNORM
/// stay legal.
#[test]
fn srgb_storage_texture_is_a_validation_error() -> Result<()> {
    let runtime = (*crate::test_support::mock_runtime()).clone();
    let (device, _queue) = Device::new(runtime.clone())?;
    let mut kept = Vec::new();
    for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
        for kind in [TextureKind::Direct, TextureKind::DirectInterpolated] {
            let Err(error) = device.create_texture(&texture_desc(format, kind)) else {
                return Err(NgpuError::Validation(format!(
                    "{format:?} + {kind:?} was not rejected"
                )));
            };
            assert!(
                matches!(&error, NgpuError::Validation(message) if message.contains("sRGB")),
                "{format:?} + {kind:?}: unexpected error {error:?}"
            );
        }
        kept.push(device.create_texture(&texture_desc(format, TextureKind::Interpolated))?);
    }
    for format in [TextureFormat::Rgba8Unorm, TextureFormat::Bgra8Unorm] {
        for kind in [TextureKind::Direct, TextureKind::DirectInterpolated] {
            kept.push(device.create_texture(&texture_desc(format, kind))?);
        }
    }
    // Only the six legal creations reached the backend.
    assert_eq!(kept.len(), 6);
    runtime.with_mock_backend(|mock| assert_eq!(mock.texture_count(), 6))?;
    Ok(())
}

/// Dropping inside `with_mock_backend` defers destroy until closure exit.
#[test]
fn drop_inside_with_mock_backend_defers_destroy_until_closure_returns() -> Result<()> {
    let runtime = (*crate::test_support::mock_runtime()).clone();
    let (device, _queue) = Device::new(runtime.clone())?;
    let buffer = device.create_buffer(&desc())?;
    let texture = device.create_texture(&TextureDesc {
        label: None,
        width: crate::types::nonzero_u32::<4>(),
        height: crate::types::nonzero_u32::<4>(),
        format: TextureFormat::Rgba8Unorm,
        kind: TextureKind::Direct,
        flags: TextureFlags::empty(),
        mip_levels: 1,
    })?;
    runtime.with_mock_backend(|mock| {
        assert_eq!(mock.buffer_count(), 1);
        assert_eq!(mock.texture_count(), 1);
        drop(buffer);
        drop(texture);
        assert_eq!(mock.buffer_count(), 1);
        assert_eq!(mock.texture_count(), 1);
    })?;
    runtime.with_mock_backend(|mock| {
        assert_eq!(mock.buffer_count(), 0);
        assert_eq!(mock.texture_count(), 0);
    })?;
    Ok(())
}

/// Drop while another thread holds the backend lock must not block.
#[test]
fn drop_while_backend_lock_held_on_another_thread_does_not_block() -> Result<()> {
    let runtime = (*crate::test_support::mock_runtime()).clone();
    let (device, _queue) = Device::new(runtime.clone())?;
    let buffer = device.create_buffer(&desc())?;
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = {
        let runtime = runtime.clone();
        std::thread::spawn(move || {
            runtime.with_mock_backend(|_mock| {
                entered_tx.send(()).expect("entered signal");
                release_rx.recv().expect("release signal");
            })
        })
    };
    entered_rx.recv().expect("lock holder entered");
    drop(buffer);
    release_tx.send(()).expect("release lock holder");
    holder.join().expect("lock holder panicked")?;
    runtime.with_mock_backend(|mock| assert_eq!(mock.buffer_count(), 0))?;
    Ok(())
}

/// Concurrent creation and cross-thread drop of buffers.
#[test]
fn concurrent_buffer_create_and_cross_thread_drop() -> Result<()> {
    let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let device = device.clone();
            std::thread::spawn(move || -> Result<Vec<Buffer>> {
                let mut kept = Vec::new();
                for index in 0..BUFFERS_PER_THREAD {
                    let buffer = device.create_buffer(&desc())?;
                    if index % 2 == 0 {
                        kept.push(buffer);
                    }
                }
                Ok(kept)
            })
        })
        .collect();
    let mut kept = Vec::new();
    for handle in handles {
        kept.extend(handle.join().expect("worker thread panicked")?);
    }
    assert_eq!(kept.len(), THREADS * BUFFERS_PER_THREAD / 2);
    let ids: Vec<_> = kept
        .iter()
        .filter_map(|buffer| buffer.bindless_id(ResourceAccess::ReadWrite))
        .collect();
    let unique: std::collections::HashSet<_> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "live buffers share a bindless id");
    drop(kept);
    device.create_buffer(&desc())?;
    Ok(())
}

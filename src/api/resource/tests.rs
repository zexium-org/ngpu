use super::buffer::BufferDesc;
use super::texture::TextureDesc;
use crate::api::device::SlotPolicy;
use crate::api::error::Result;
use crate::api::resource::{AnyTextureKind, ScatteredKind};
use crate::api::resource::{
    BufferUsage, DirectKind, Extent2D, MemoryPlacement, MipLevels, StorageFormat,
};
use crate::types::{ResourceAccess, SampledFormat, TextureFlags, TextureFormat};

const THREADS: usize = 8;
const BUFFERS_PER_THREAD: usize = 100;

fn desc() -> BufferDesc<'static, ScatteredKind> {
    BufferDesc {
        label: None,
        size: crate::types::nonzero_u64::<256>(),
        kind: ScatteredKind {
            element_stride: Some(crate::types::nonzero_u32::<4>()),
            placement: MemoryPlacement::DeviceLocal,
        },
        usage: BufferUsage::empty(),
    }
}

fn texture_desc(kind: crate::types::TextureKindDesc) -> TextureDesc<'static, AnyTextureKind> {
    let kind = AnyTextureKind(kind);
    TextureDesc {
        label: None,
        extent: Extent2D::new(
            crate::types::nonzero_u32::<4>(),
            crate::types::nonzero_u32::<4>(),
        ),
        kind,
        flags: TextureFlags::empty(),
        mip_levels: MipLevels::ONE,
    }
}

/// sRGB storage is unrepresentable: `StorageFormat` has no sRGB
/// variant (a typed sRGB UAV removes the DX12 device), while sampled
/// sRGB and storage UNORM stay legal.
#[test]
fn srgb_storage_texture_is_unrepresentable() -> Result<()> {
    for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
        assert_eq!(StorageFormat::from_texture_format(format), None);
        assert!(SampledFormat::from_texture_format(format).is_some());
    }
    let runtime = (*crate::test_support::mock_runtime()).clone();
    crate::test_support::with_device(runtime.clone(), |device, _queue| -> Result<()> {
        let mut kept: Vec<crate::api::resource::Texture<'_, AnyTextureKind>> = Vec::new();
        for format in [SampledFormat::Rgba8UnormSrgb, SampledFormat::Bgra8UnormSrgb] {
            kept.push(device.create_texture(
                SlotPolicy::Wait,
                &texture_desc(crate::types::TextureKindDesc::Interpolated { format }),
            )?);
        }
        for format in [StorageFormat::Rgba8Unorm, StorageFormat::Bgra8Unorm] {
            for kind in [
                crate::types::TextureKindDesc::Direct { format },
                crate::types::TextureKindDesc::DirectInterpolated { format },
            ] {
                kept.push(device.create_texture(SlotPolicy::Wait, &texture_desc(kind))?);
            }
        }
        assert_eq!(kept.len(), 6);
        runtime.with_mock_backend(|mock| assert_eq!(mock.texture_count(), 6))?;
        Ok(())
    })
}

/// Dropping inside `with_mock_backend` defers destroy until closure exit.
#[test]
fn drop_inside_with_mock_backend_defers_destroy_until_closure_returns() -> Result<()> {
    let runtime = (*crate::test_support::mock_runtime()).clone();
    crate::test_support::with_device(runtime.clone(), |device, _queue| -> Result<()> {
        let buffer = device.create_buffer(SlotPolicy::Wait, &desc())?;
        let texture = device.create_texture(
            SlotPolicy::Wait,
            &TextureDesc {
                label: None,
                extent: Extent2D::new(
                    crate::types::nonzero_u32::<4>(),
                    crate::types::nonzero_u32::<4>(),
                ),
                kind: DirectKind {
                    format: StorageFormat::Rgba8Unorm,
                },
                flags: TextureFlags::empty(),
                mip_levels: MipLevels::ONE,
            },
        )?;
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
    })
}

/// Drop while another thread holds the backend lock must not block.
#[test]
fn drop_while_backend_lock_held_on_another_thread_does_not_block() -> Result<()> {
    let runtime = (*crate::test_support::mock_runtime()).clone();
    crate::test_support::with_device(runtime.clone(), |device, _queue| -> Result<()> {
        let buffer = device.create_buffer(SlotPolicy::Wait, &desc())?;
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
    })
}

/// Concurrent creation and cross-thread drop of buffers.
#[test]
fn concurrent_buffer_create_and_cross_thread_drop() -> Result<()> {
    crate::test_support::with_mock_device(|device, _queue| -> Result<()> {
        let mut kept: Vec<crate::api::resource::Buffer<'_, ScatteredKind>> = Vec::new();
        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    let device = device.clone();
                    scope.spawn(move || -> Result<Vec<_>> {
                        let mut kept: Vec<crate::api::resource::Buffer<'_, ScatteredKind>> =
                            Vec::new();
                        for index in 0..BUFFERS_PER_THREAD {
                            let buffer = device.create_buffer(SlotPolicy::Wait, &desc())?;
                            if index % 2 == 0 {
                                kept.push(buffer);
                            }
                        }
                        Ok(kept)
                    })
                })
                .collect();
            for handle in handles {
                kept.extend(handle.join().expect("worker thread panicked")?);
            }
            Ok(())
        })?;
        assert_eq!(kept.len(), THREADS * BUFFERS_PER_THREAD / 2);
        let ids: Vec<_> = kept
            .iter()
            .filter_map(|buffer| buffer.bindless_id(ResourceAccess::ReadWrite))
            .collect();
        let unique: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len(), "live buffers share a bindless id");
        drop(kept);
        device.create_buffer(SlotPolicy::Wait, &desc())?;
        Ok(())
    })
}

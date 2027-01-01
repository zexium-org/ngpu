//! Metal backend tests.

use super::super::*;

use mtl::{MTLArgumentEncoder as _, MTLDevice as _, MTLResource as _};

#[test]
fn test_metal_backend_creation() {
    let backend = MetalBackend::new();
    assert!(
        backend.is_ok(),
        "Failed to create Metal backend: {:?}",
        backend.err()
    );
    let backend = backend.unwrap();
    assert_eq!(backend.backend_type(), BackendType::Metal);
}

#[test]
fn test_metal_adapters() {
    let backend = MetalBackend::new().unwrap();
    let adapters = backend.enumerate_adapters();
    assert!(!adapters.is_empty(), "No Metal adapters found");
    for adapter in &adapters {
        println!("Adapter: {} ({})", adapter.name, adapter.vendor);
    }
}

#[test]
fn test_metal_device_creation() {
    let mut backend = MetalBackend::new().unwrap();
    let device = backend.create_device(0, crate::backend::DeviceCreateParams::default());
    assert!(
        device.is_ok(),
        "Failed to create Metal device: {:?}",
        device.err()
    );
    let device = device.unwrap();
    assert!(backend.is_device_valid(device));
    backend.destroy_device(device);
    assert!(!backend.is_device_valid(device));
}

fn assert_host_buffer_placement(host_state: &types::BufferState, shared_heaps: bool) {
    if shared_heaps {
        assert_eq!(host_state.buffer.storageMode(), mtl::MTLStorageMode::Shared);
        assert!(!host_state.is_device_allocated);
        assert!(host_state.placement.host_mapped());
    } else {
        assert_eq!(
            host_state.buffer.storageMode(),
            mtl::MTLStorageMode::Private
        );
        assert!(!host_state.is_device_allocated);
        assert!(!host_state.placement.host_mapped());
    }
}

/// Issue #330: heap storage follows `supportsFamily(Apple1)`.
#[test]
fn heap_storage_follows_apple_family() {
    use crate::backend::metal_storage::{HeapStorage, TextureStorage};
    use crate::types::{BufferFlags, TextureFlags, TextureFormat, TextureKind};

    let mut backend = MetalBackend::new().unwrap();
    let handle = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .expect("create Metal device");
    let (unified, apple, mac2, plan, buffer_heap, texture_heap) = {
        let state = backend.shared.read();
        let ld = state.devices.logical.get(&handle).expect("logical device");
        let values = (
            ld.device.hasUnifiedMemory(),
            ld.device.supportsFamily(mtl::MTLGPUFamily::Apple1),
            ld.device.supportsFamily(mtl::MTLGPUFamily::Mac2),
            ld.memory,
            ld.heap_allocator.lock_unpoisoned().heap_storage_mode(),
            ld.texture_heap.lock_unpoisoned().heap_storage_mode(),
        );
        drop(state);
        values
    };
    let features = crate::backend::metal_storage::MetalMemoryFeatures {
        has_unified_memory: unified,
        apple_family: apple,
        mac2_family: mac2,
    };
    println!(
        "metal storage: device family={} plan={plan:?} buffer_heap={buffer_heap:?} texture_heap={texture_heap:?}",
        features.family_summary()
    );
    assert_eq!(plan, features.plan());
    let shared_heaps = !plan.discrete;
    let heap_mode = if shared_heaps {
        mtl::MTLStorageMode::Shared
    } else {
        mtl::MTLStorageMode::Private
    };
    assert_eq!(buffer_heap, heap_mode);
    assert_eq!(texture_heap, heap_mode);
    assert_eq!(
        plan.heap,
        if shared_heaps {
            HeapStorage::Shared
        } else {
            HeapStorage::Private
        }
    );

    let host = super::super::buffer::create(
        &mut backend.shared.write(),
        handle,
        256,
        crate::backend::BufferKind::Scattered,
        None,
        BufferFlags::empty(),
    )
    .expect("host-visible buffer");
    let gpu = super::super::buffer::create(
        &mut backend.shared.write(),
        handle,
        256,
        crate::backend::BufferKind::Scattered,
        None,
        BufferFlags::GPU_ONLY,
    )
    .expect("gpu-only buffer");
    let tex = super::super::texture::create(
        &mut backend.shared.write(),
        handle,
        crate::backend::TextureExtent::single_level(4, 4),
        TextureFormat::Rgba8Unorm,
        TextureKind::Interpolated,
        TextureFlags::empty(),
    )
    .expect("texture");

    let state = backend.shared.read();
    assert_host_buffer_placement(state.resources.buffers.get(&host).unwrap(), shared_heaps);

    let gpu_state = state.resources.buffers.get(&gpu).unwrap();
    assert_eq!(gpu_state.buffer.storageMode(), mtl::MTLStorageMode::Private);
    assert_eq!(gpu_state.is_device_allocated, shared_heaps);
    assert!(!gpu_state.placement.host_mapped());

    let tex_state = state.resources.textures.get(&tex).unwrap();
    assert_eq!(tex_state.texture.storageMode(), heap_mode);
    assert!(tex_state.is_heap_allocated);
    assert_eq!(
        plan.texture,
        if shared_heaps {
            TextureStorage::Shared
        } else {
            TextureStorage::Private
        }
    );
    drop(state);

    backend.destroy_device(handle);
}

/// No Metal 3 / Tier 2 device (paravirtual CI) must error, not abort in `newHeap:`.
#[test]
fn creating_device_does_not_abort_when_below_floor() {
    let mut backend = MetalBackend::new().unwrap();
    if !backend.enumerate_adapters().is_empty() {
        return;
    }
    let err = backend.create_device(0, crate::backend::DeviceCreateParams::default());
    assert!(
        err.is_err(),
        "a GPU below the Metal floor must return Err, not abort: {err:?}"
    );
}

/// Issue #162: sampler encoder stride must match the 8-byte slot assumption.
#[test]
fn test_sampler_encoder_stride() {
    use super::super::device::create_argument_encoders;
    use super::super::types::argument_buffer_size;

    let device = mtl::MTLCreateSystemDefaultDevice().expect("No Metal device available");
    let (buf_enc, tex_enc, si_enc, smp_enc, accel_enc) =
        create_argument_encoders(&device).expect("argument encoder strides");

    assert_eq!(
        mtl::u64_from_ns(smp_enc.encodedLength()),
        8,
        "sampler encoder stride is {}, expected 8",
        mtl::u64_from_ns(smp_enc.encodedLength())
    );
    assert_eq!(
        mtl::u64_from_ns(buf_enc.encodedLength()),
        mtl::u64_from_ns(smp_enc.encodedLength()),
        "buffer and sampler encoder strides differ"
    );
    assert_eq!(
        mtl::u64_from_ns(tex_enc.encodedLength()),
        mtl::u64_from_ns(smp_enc.encodedLength()),
        "texture and sampler encoder strides differ"
    );
    assert_eq!(
        mtl::u64_from_ns(si_enc.encodedLength()),
        mtl::u64_from_ns(smp_enc.encodedLength()),
        "storage-image and sampler encoder strides differ"
    );
    if device.supportsRaytracing() {
        let accel_enc = accel_enc.expect("ray-tracing device must have accel encoder");
        assert_eq!(
            mtl::u64_from_ns(accel_enc.encodedLength()),
            mtl::u64_from_ns(smp_enc.encodedLength()),
            "accel and sampler encoder strides differ"
        );
    }

    let size = argument_buffer_size(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    assert_eq!(
        size % mtl::u64_from_ns(smp_enc.encodedLength()),
        0,
        "argument buffer size={size} is not a multiple of \
             sampler stride={}",
        mtl::u64_from_ns(smp_enc.encodedLength())
    );
}

#[test]
fn test_frame_table_reserves_storage_slots_zero_and_one() {
    let mut backend = MetalBackend::new().unwrap();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let buffer = backend
        .create_buffer(
            device,
            64,
            BufferKind::Scattered,
            None,
            crate::types::BufferFlags::empty(),
        )
        .unwrap();
    assert_eq!(
        backend.buffer_bindless_index(buffer),
        Some(crate::frame_table::FRAME_TABLE_USER_SLOT_BASE),
        "first user scattered buffer must start at slot 2 (selector+table reserved)"
    );
    backend.destroy_buffer(buffer);
    backend.destroy_device(device);
}

#[test]
fn test_metal_buffer_operations() {
    let mut backend = MetalBackend::new().unwrap();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let buffer = backend
        .create_buffer(
            device,
            256,
            BufferKind::Scattered,
            None,
            crate::types::BufferFlags::empty(),
        )
        .unwrap();

    let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
    backend.write_buffer(buffer, 0, &data).unwrap();

    backend.destroy_buffer(buffer);
    backend.destroy_device(device);
}

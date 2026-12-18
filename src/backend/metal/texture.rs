//! Texture management logic.

use super::super::{DeviceHandle, GpuCommand, TextureHandle};
use super::mtl;
use mtl::{MTLArgumentEncoder as _, MTLCommandBuffer as _, MTLDevice as _, MTLTexture as _};
use super::types::{ARGUMENT_BUFFER_SIZE, MetalState, ResourceRegistry, TextureState};
use super::utils::format_to_mtl;
use crate::sync::MutexExt;
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};
use mtl::MTLTextureUsage;
use std::sync::Arc;
use std::time::Duration;

const UPLOAD_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

fn submit_texture_upload_sync(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    command: &GpuCommand,
) -> Result<()> {
    let ctx = super::context::create(state, device_handle)?;
    let result = (|| {
        let signal = super::compute::submit(state, ctx, std::slice::from_ref(command), None)?;
        if !super::context::wait_until_device_seq_at_least(
            state,
            device_handle,
            signal,
            UPLOAD_WAIT_TIMEOUT,
        ) {
            anyhow::bail!("Timed out waiting for texture upload to complete");
        }
        Ok(())
    })();
    super::context::destroy(state, ctx);
    result
}

/// Texture heap allocation with drain-and-retry self-regulation.
///
/// When the texture heap is saturated (overflow cap reached), performs a non-blocking
/// drain-and-retry first, then if still full, waits for the oldest in-flight command
/// buffer to complete, drains again, and retries. If heaps remain full, falls back to a
/// standalone `device.new_texture` allocation (mirrors the buffer heap pressure valve) so
/// resize churn cannot hard-fail the frame.
///
/// Returns `(texture, is_heap_allocated)`.
fn allocate_mtl_texture(
    state: &MetalState,
    device_handle: DeviceHandle,
    descriptor: &mtl::TextureDescriptorRef,
) -> Result<(mtl::Texture, bool)> {
    {
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let allocated = logical_device
            .texture_heap
            .lock_unpoisoned()
            .allocate(descriptor);
        if let Some(tex) = allocated {
            return Ok((tex, true));
        }
    }

    {
        let _tz = crate::tracy_zone!("mtl.texture_heap_allocator.drain_reclaim");
        let retired = super::context::device_retired(state, device_handle);
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let completed = super::context::snapshot_context_completed_values(state, device_handle);
        logical_device.process_deletion_queue_up_to(retired, Some(&completed));
        logical_device
            .texture_heap
            .lock_unpoisoned()
            .compact_overflow();
    }
    {
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let allocated = logical_device
            .texture_heap
            .lock_unpoisoned()
            .allocate(descriptor);
        if let Some(tex) = allocated {
            return Ok((tex, true));
        }
    }

    let oldest_cb = super::context::oldest_in_flight_cb(state, device_handle);

    if let Some(cb) = oldest_cb {
        let _tz = crate::tracy_zone!("mtl.texture_heap_allocator.wait_reclaim");
        tracing::debug!(
            "Metal texture heap saturated — waiting for oldest in-flight command buffer \
             to reclaim archive",
        );
        cb.waitUntilCompleted();
        let retired = super::context::device_retired(state, device_handle);
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let completed = super::context::snapshot_context_completed_values(state, device_handle);
        logical_device.process_deletion_queue_up_to(retired, Some(&completed));
        let mut th = logical_device.texture_heap.lock_unpoisoned();
        th.compact_overflow();
        if let Some(tex) = th.allocate(descriptor) {
            return Ok((tex, true));
        }
    }

    crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
        reason: crate::signal::OversubscribedReason::TextureHeap,
        size_hint: mtl::u64_from_ns(descriptor.width()) * mtl::u64_from_ns(descriptor.height()),
    });
    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let tex = logical_device.device.newTextureWithDescriptor(descriptor).map(mtl::Texture::from).ok_or_else(|| anyhow::anyhow!("newTextureWithDescriptor returned nil"))?;
    Ok((tex, false))
}

/// Encode `texture` into the argument-buffer region of `encoder` at global slot `global`.
/// Skipped (with the existing overflow tolerance) when the slot exceeds the argument buffer.
fn encode_texture_slot(
    argument_buffer: &mtl::BufferRef,
    encoder: &mtl::ArgumentEncoderRef,
    global: u32,
    texture: &mtl::TextureRef,
) {
    let encoded_length = mtl::u64_from_ns(encoder.encodedLength());
    let offset = u64::from(global) * encoded_length;
    if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe {
            encoder.setArgumentBuffer_offset(Some(argument_buffer), mtl::ns_uint(offset));
            encoder.setTexture_atIndex(Some(texture), 0);
        }
    }
}

/// Block until the producer's `MTLSharedEvent` reaches `fence.value`.
///
/// The event pointer is borrowed from the caller for this call; no reference count changes.
fn wait_shared_event(fence: &crate::types::ExternalFence) -> Result<()> {
    use crate::types::ExternalFenceHandle;
    use objc2::runtime::{AnyObject, Bool};
    const TIMEOUT_MS: u64 = 5_000;
    let ExternalFenceHandle::MetalSharedEvent(event) = &fence.handle else {
        anyhow::bail!("Metal imports MTLSharedEvent fences only");
    };
    let event = event.get() as *mut AnyObject;
    let signaled: Bool = unsafe {
        objc2::msg_send![event, waitUntilSignaledValue: fence.value, timeoutMS: TIMEOUT_MS]
    };
    anyhow::ensure!(
        signaled.as_bool(),
        "Timed out waiting for the external acquire fence"
    );
    Ok(())
}

/// Wrap each plane of an `IOSurface` as a sampled `MTLTexture` and register its slot.
///
/// Ownership: `newTextureWithDescriptor:iosurface:plane:` makes the texture retain the surface,
/// so the caller's `IOSurfaceRef` may be released after this returns. Plane textures are
/// independent objects; no shared owner or release barrier is needed (Metal tracks hazards).
pub(super) fn import_external(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: &crate::types::ExternalTextureDesc<'_>,
) -> Result<Vec<TextureHandle>> {
    use crate::types::ExternalHandle;
    use objc2::runtime::AnyObject;
    let ExternalHandle::IoSurface(surface) = desc.handle else {
        anyhow::bail!("Metal imports IOSurface handles only");
    };
    if let Some(fence) = desc.acquire {
        wait_shared_event(fence)?;
    }
    let surface = surface.get() as *mut AnyObject;
    let mut handles = Vec::with_capacity(desc.planes.len());
    for (plane_index, plane) in (0u64..).zip(desc.planes) {
        let descriptor = mtl::MTLTextureDescriptor::new();
        descriptor.setTextureType(mtl::MTLTextureType::Type2D);
        // SAFETY: the receiver is a descriptor created in this function and not yet shared with Metal;
        // the argument is a plain value or a live object reference.
        unsafe {
            descriptor.setWidth(mtl::ns_uint(plane.width));
            descriptor.setHeight(mtl::ns_uint(plane.height));
        }
        descriptor.setPixelFormat(format_to_mtl(plane.format));
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        let handle = state.next_texture_handle;
        let logical_device = state
            .devices
            .get_mut(&device_handle)
            .context("Invalid device handle")?;
        let raw: *mut AnyObject = unsafe {
            objc2::msg_send![
                logical_device.device,
                newTextureWithDescriptor: &*descriptor,
                iosurface: surface,
                plane: plane_index
            ]
        };
        anyhow::ensure!(
            !raw.is_null(),
            "newTextureWithDescriptor:iosurface:plane: returned nil for plane {plane_index}"
        );
        let texture = unsafe {
            objc2::rc::Retained::from_raw(
                raw.cast::<objc2::runtime::ProtocolObject<dyn mtl::MTLTexture>>(),
            )
        }
        .context("newTextureWithDescriptor:iosurface:plane: returned nil")?;
        let local = logical_device
            .descriptors
            .lock_unpoisoned()
            .resource_registry
            .register_texture(handle);
        encode_texture_slot(
            &logical_device.argument_buffer,
            &logical_device.texture_encoder,
            ResourceRegistry::texture_global_index(local),
            &texture,
        );
        state.next_texture_handle += 1;
        state.textures.insert(
            &handle,
            TextureState {
                device_handle,
                width: plane.width,
                height: plane.height,
                format: plane.format,
                texture,
                mip_levels: 1,
                storage_arg_indices: Vec::new(),
                storage_views: Vec::new(),
                sampled_arg_buffer_index: Some(local),
                is_storage_image: false,
                slot_owned_externally: false,
                is_heap_allocated: false,
            },
        );
        handles.push(handle);
    }
    Ok(handles)
}

fn texture_usage(access: TextureKind, flags: TextureFlags) -> MTLTextureUsage {
    let mut usage = match access {
        TextureKind::Interpolated => MTLTextureUsage::ShaderRead,
        TextureKind::Direct | TextureKind::DirectInterpolated => {
            MTLTextureUsage::ShaderWrite | MTLTextureUsage::ShaderRead
        }
    };
    if flags.contains(TextureFlags::RENDER_TARGET) {
        usage |= MTLTextureUsage::RenderTarget;
    }
    if flags.contains(TextureFlags::COPY_SRC) {
        usage |= MTLTextureUsage::ShaderRead;
    }
    usage
}

/// Bindless slots of a new texture: per-mip storage-image slots (with their views) and one
/// sampled slot over all mips.
struct TextureSlots {
    storage_arg_indices: Vec<u32>,
    storage_views: Vec<mtl::Texture>,
    sampled_arg_buffer_index: Option<u32>,
}

fn register_texture_slots(
    logical_device: &super::types::LogicalDevice,
    handle: TextureHandle,
    texture: &mtl::TextureRef,
    format: TextureFormat,
    mip_levels: u32,
    access: TextureKind,
) -> TextureSlots {
    let mut storage_arg_indices = Vec::new();
    let mut storage_views = Vec::new();
    if matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    ) {
        for mip_level in 0..mip_levels {
            let local = logical_device
                .descriptors
                .lock_unpoisoned()
                .resource_registry
                .register_storage_image(handle);
            let global = ResourceRegistry::storage_image_global_index(local);
            let encoder = &logical_device.storage_image_encoder;
            if mip_levels == 1 {
                encode_texture_slot(&logical_device.argument_buffer, encoder, global, texture);
            } else {
                // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
                let view = unsafe { texture.newTextureViewWithPixelFormat_textureType_levels_slices(format_to_mtl(format), mtl::MTLTextureType::Type2D, mtl::NSRange::new(mtl::ns_uint(mip_level), 1), mtl::NSRange::new(0, 1)) }.map(mtl::Texture::from);
                encode_texture_slot(&logical_device.argument_buffer, encoder, global, &view);
                storage_views.push(view);
            }
            storage_arg_indices.push(local);
        }
    }

    let has_sampled = matches!(
        access,
        TextureKind::Interpolated | TextureKind::DirectInterpolated
    );
    let sampled_arg_buffer_index = has_sampled.then(|| {
        let local = logical_device
            .descriptors
            .lock_unpoisoned()
            .resource_registry
            .register_texture(handle);
        encode_texture_slot(
            &logical_device.argument_buffer,
            &logical_device.texture_encoder,
            ResourceRegistry::texture_global_index(local),
            texture,
        );
        local
    });
    TextureSlots {
        storage_arg_indices,
        storage_views,
        sampled_arg_buffer_index,
    }
}

/// Create a texture with `extent.mip_levels` mip levels.
///
/// Slot layout: `storage_arg_indices[mip]` is the storage-image slot of level `mip` (a
/// single-level texture encodes the texture itself, a mipped one encodes a one-level view);
/// `sampled_arg_buffer_index` is a single sampled slot over all levels.
pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    extent: crate::backend::TextureExtent,
    format: TextureFormat,
    access: TextureKind,
    flags: TextureFlags,
) -> Result<TextureHandle> {
    extent.validate()?;
    let (width, height) = (extent.width, extent.height);
    let handle = state.next_texture_handle;
    state.next_texture_handle += 1;

    let descriptor = mtl::MTLTextureDescriptor::new();
    // SAFETY: the receiver is a descriptor created in this function and not yet shared with Metal; the
    // argument is a plain value or a live object reference.
    unsafe {
        descriptor.setWidth(mtl::ns_uint(width));
        descriptor.setHeight(mtl::ns_uint(height));
        descriptor.setMipmapLevelCount(mtl::ns_uint(extent.mip_levels));
    }
    descriptor.setPixelFormat(format_to_mtl(format));
    descriptor.setUsage(texture_usage(access, flags));
    let storage_mode = {
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        crate::backend::metal_storage::debug_refuse_shared_resource(
            logical_device.memory.discrete,
            matches!(
                logical_device.memory.texture,
                crate::backend::metal_storage::TextureStorage::Shared
            ) && logical_device.memory.discrete,
            "texture",
        );
        super::device::texture_mtl_storage(logical_device.memory.texture)
    };
    descriptor.setStorageMode(storage_mode);

    let (texture, is_heap_allocated) = allocate_mtl_texture(state, device_handle, &descriptor)?;

    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let TextureSlots {
        storage_arg_indices,
        storage_views,
        sampled_arg_buffer_index,
    } = register_texture_slots(
        logical_device,
        handle,
        &texture,
        format,
        extent.mip_levels,
        access,
    );
    let is_storage_image = matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    );
    tracing::debug!(
        "Allocated texture {} from {} at storage slots {:?} sampled slot {:?} mips={}",
        handle,
        if is_heap_allocated {
            "heap"
        } else {
            "device (overflow fallback)"
        },
        storage_arg_indices,
        sampled_arg_buffer_index,
        extent.mip_levels,
    );

    state.textures.insert(
        &handle,
        TextureState {
            device_handle,
            width,
            height,
            format,
            texture,
            mip_levels: extent.mip_levels,
            storage_arg_indices,
            storage_views,
            sampled_arg_buffer_index,
            is_storage_image,
            slot_owned_externally: false,
            is_heap_allocated,
        },
    );

    tracing::debug!(
        "Created texture {} ({}x{}, {:?})",
        handle,
        width,
        height,
        format
    );
    Ok(handle)
}

/// Write data to a subregion of a texture (synchronous: staging buffer + blit, then wait).
pub(super) fn write_region(
    state: &mut MetalState,
    texture_handle: TextureHandle,
    region: crate::backend::TextureRegion,
    data: &[u8],
) -> Result<()> {
    let crate::backend::TextureRegion {
        mip_level,
        x,
        y,
        width,
        height,
    } = region;
    let device_handle = state
        .textures
        .get(&texture_handle)
        .context("Invalid texture handle")?
        .device_handle;
    let texture = state
        .textures
        .get(&texture_handle)
        .context("Invalid texture handle")?;
    let bytes_per_pixel = texture.format.bytes_per_pixel();
    let expected = (width as usize) * (height as usize) * (bytes_per_pixel as usize);
    anyhow::ensure!(
        data.len() == expected,
        "WriteTextureRegion: expected {} bytes, got {}",
        expected,
        data.len()
    );
    let (level_width, level_height) = texture.level_extent(mip_level)?;
    anyhow::ensure!(
        x + width <= level_width && y + height <= level_height,
        "WriteTextureRegion: region out of bounds"
    );

    submit_texture_upload_sync(
        state,
        device_handle,
        &GpuCommand::WriteTextureRegion {
            texture: texture_handle,
            region,
            data: Arc::from(data),
        },
    )?;

    tracing::debug!(
        "Wrote {}x{} region at ({},{}) mip {} ({} bytes, sync blit upload)",
        width,
        height,
        x,
        y,
        mip_level,
        data.len()
    );
    Ok(())
}

/// Destroy a texture and return its bindless slot to the registry's free list.
///
/// If `slot_owned_externally` is set (e.g. a swapchain drawable whose slot is
/// owned by `SurfaceState`), the slot is NOT released here — the owner manages
/// it across frames.
///
/// Slot reclaim is gated on `slot_last_seen` epochs stamped at submit time.
pub(super) fn destroy(state: &mut MetalState, texture_handle: TextureHandle) {
    let gpu_idle = super::gpu_is_idle(state);
    if let Some(texture) = state.textures.remove(&texture_handle) {
        let device_handle = texture.device_handle;
        let ctx_h = super::context::context_handle_for_thread(state, device_handle);
        let base_barrier = super::context::reclamation_barrier(state, device_handle, gpu_idle);
        let barrier = if let Some(device) = state.devices.get(&device_handle) {
            let mut registry = device.descriptors.lock_unpoisoned();
            let keys = registry.resource_registry.texture_slot_keys(texture_handle);
            registry.unregister_texture(texture_handle);
            let mut barrier = base_barrier;
            if !texture.slot_owned_externally {
                for key in keys {
                    if let Some(map) = registry.slot_last_seen.get(&key) {
                        barrier = barrier.max(map.values().copied().max().unwrap_or(0));
                    }
                    registry.reclaim_texture_slot(key);
                }
            }
            barrier
        } else {
            base_barrier
        };
        let deletion = super::types::PendingDeletion::Texture {
            texture: texture.texture,
            views: texture.storage_views,
        };
        if let Some(h) = ctx_h
            && let Some(sc_arc) = state.contexts.get(&h)
        {
            sc_arc
                .lock_unpoisoned()
                .deletion_queue
                .queue(barrier, deletion);
            return;
        }
        if let Some(device) = state.devices.get(&device_handle) {
            device
                .deletion_queue
                .lock_unpoisoned()
                .queue(barrier, deletion);
        }
    }
}

/// Get the LOCAL bindless index for a texture: the storage-image slot of `mip_level`, or for a
/// sampled-only texture the sampled slot when `mip_level` is 0.
pub(super) fn bindless_index(
    state: &MetalState,
    texture_handle: TextureHandle,
    mip_level: u32,
) -> Option<u32> {
    let texture = state.textures.get(&texture_handle)?;
    let storage = usize::try_from(mip_level)
        .ok()
        .and_then(|level| texture.storage_arg_indices.get(level).copied());
    storage.or(if mip_level == 0 {
        texture.sampled_arg_buffer_index
    } else {
        None
    })
}

/// Return the LOCAL sampled-texture-pool index covering all mip levels, if the texture has one.
pub(super) fn bindless_sampled_index(
    state: &MetalState,
    texture_handle: TextureHandle,
) -> Option<u32> {
    state
        .textures
        .get(&texture_handle)
        .and_then(|t| t.sampled_arg_buffer_index)
}

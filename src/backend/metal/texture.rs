use super::super::{DeviceHandle, GpuCommand, TextureHandle};
use super::mtl;
use super::types::{ARGUMENT_BUFFER_SIZE, MetalState, ResourceRegistry, TextureState};
use super::utils::format_to_mtl;
use crate::sync::MutexExt;
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};
use mtl::MTLTextureUsage;
use mtl::{MTLDevice as _, MTLTexture as _};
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

/// Heap texture with drain-and-retry on saturation (wait for oldest in-flight,
/// retry), then standalone fallback so resize churn cannot hard-fail.
/// Returns `(texture, is_heap_allocated)`.
fn allocate_mtl_texture(
    state: &MetalState,
    device_handle: DeviceHandle,
    descriptor: &mtl::TextureDescriptorRef,
) -> Result<(mtl::Texture, bool)> {
    {
        let logical_device = state
            .devices
            .logical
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
            .logical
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
            .logical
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
        cb.wait_until_completed();
        let retired = super::context::device_retired(state, device_handle);
        let logical_device = state
            .devices
            .logical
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
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let tex = logical_device
        .device
        .newTextureWithDescriptor(descriptor)
        .map(mtl::Texture::from)
        .ok_or_else(|| anyhow::anyhow!("newTextureWithDescriptor returned nil"))?;
    Ok((tex, false))
}

/// Encode at global slot `global`; skipped if beyond the argument buffer.
fn encode_texture_slot(
    argument_buffer: &mtl::BufferRef,
    encoder: &mtl::SyncArgumentEncoder,
    global: u32,
    texture: &mtl::TextureRef,
) {
    let encoded_length = mtl::u64_from_ns(encoder.encoded_length());
    let offset = u64::from(global) * encoded_length;
    if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
        encoder.encode_texture(argument_buffer, offset, texture);
    }
}

/// Wait for the producer event; the pointer is borrowed, no refcount change.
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

/// Wrap each `IOSurface` plane as a sampled texture. The texture retains the
/// surface, so the caller's `IOSurfaceRef` may be released after return.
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
    let result = import_planes(state, device_handle, desc, surface, &mut handles);
    if result.is_err() {
        // Do not leak already-registered planes (textures + bindless slots).
        for handle in handles.iter().copied() {
            destroy(state, handle);
        }
    }
    result?;
    Ok(handles)
}

fn import_planes(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: &crate::types::ExternalTextureDesc<'_>,
    surface: *mut objc2::runtime::AnyObject,
    handles: &mut Vec<TextureHandle>,
) -> Result<()> {
    use objc2::runtime::AnyObject;
    for (plane_index, plane) in (0u64..).zip(desc.planes) {
        let descriptor = mtl::MTLTextureDescriptor::new();
        descriptor.setTextureType(mtl::MTLTextureType::Type2D);
        unsafe {
            descriptor.setWidth(mtl::ns_uint(plane.width));
            descriptor.setHeight(mtl::ns_uint(plane.height));
        }
        descriptor.setPixelFormat(format_to_mtl(plane.format));
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        let handle = state.resources.next_texture_handle;
        let logical_device = state
            .devices
            .logical
            .get_mut(&device_handle)
            .context("Invalid device handle")?;
        let raw: *mut AnyObject = unsafe {
            objc2::msg_send![
                &*logical_device.device,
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
        let texture = mtl::Texture::from(texture);
        let local = logical_device.resource_registry.register_texture(handle);
        encode_texture_slot(
            &logical_device.argument_buffer,
            &logical_device.texture_encoder,
            ResourceRegistry::texture_global_index(local),
            &texture,
        );
        state.resources.next_texture_handle += 1;
        state.resources.textures.insert(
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
    Ok(())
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
) -> Result<TextureSlots> {
    let mut storage_arg_indices = Vec::new();
    let mut storage_views = Vec::new();
    if matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    ) {
        for mip_level in 0..mip_levels {
            let local = logical_device
                .resource_registry
                .register_storage_image(handle);
            let global = ResourceRegistry::storage_image_global_index(local);
            let encoder = &logical_device.storage_image_encoder;
            if mip_levels == 1 {
                encode_texture_slot(&logical_device.argument_buffer, encoder, global, texture);
            } else {
                let view = unsafe {
                    texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                        format_to_mtl(format),
                        mtl::MTLTextureType::Type2D,
                        mtl::NSRange::new(mtl::ns_uint(mip_level), 1),
                        mtl::NSRange::new(0, 1),
                    )
                }
                .map(mtl::Texture::from)
                .context("newTextureViewWithPixelFormat returned nil")?;
                encode_texture_slot(&logical_device.argument_buffer, encoder, global, &view);
                storage_views.push(view);
            }
            storage_arg_indices.push(local);
        }
    }

    // Every kind also gets a sampled slot, including Direct (whose sampled
    // slot stays internal: `bindless_id(Read)` still returns `None`).
    // Round-4 stage diagnostics on the Apple Paravirtual device
    // (rw_texture_tier2, argument_buffers_tier2, apple6=false, mac2=true)
    // showed the only landing storage write was stage L, a
    // DirectInterpolated texture, while every Direct storage write read
    // back zero and Direct storage reads worked. The sole encode-path
    // difference between the kinds is this sampled-slot registration, so
    // Direct textures now take the same path. Hypothesis, judged by CI:
    // stages A/F/G/H/P/S/T and `generated_levels_match_box_filter` land.
    let sampled_arg_buffer_index = {
        let local = logical_device.resource_registry.register_texture(handle);
        encode_texture_slot(
            &logical_device.argument_buffer,
            &logical_device.texture_encoder,
            ResourceRegistry::texture_global_index(local),
            texture,
        );
        Some(local)
    };
    Ok(TextureSlots {
        storage_arg_indices,
        storage_views,
        sampled_arg_buffer_index,
    })
}

/// Slot layout: `storage_arg_indices[mip]` per level (view when mipped, the
/// texture itself when single-level); one sampled slot over all levels.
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
    let handle = state.resources.next_texture_handle;
    state.resources.next_texture_handle += 1;

    let descriptor = mtl::MTLTextureDescriptor::new();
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
            .logical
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
        .logical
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
    )?;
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

    state.resources.textures.insert(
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

/// Synchronous subregion upload: staging buffer, blit, wait.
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
        .resources
        .textures
        .get(&texture_handle)
        .context("Invalid texture handle")?
        .device_handle;
    let texture = state
        .resources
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

/// Externally owned slots (`slot_owned_externally`, e.g. drawable) are not
/// released here; reclaim is gated on `slot_last_seen` epochs.
pub(super) fn destroy(state: &mut MetalState, texture_handle: TextureHandle) {
    let gpu_idle = super::gpu_is_idle(state);
    if let Some(texture) = state.resources.textures.remove(&texture_handle) {
        let device_handle = texture.device_handle;
        let ctx_h = super::context::context_handle_for_thread(state, device_handle);
        let base_barrier = super::context::reclamation_barrier(state, device_handle, gpu_idle);
        let barrier = if let Some(device) = state.devices.logical.get(&device_handle) {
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
            && let Some(sc_arc) = state.contexts.map.get(&h)
        {
            sc_arc
                .lock_unpoisoned()
                .deletion_queue
                .queue(barrier, deletion);
            return;
        }
        if let Some(device) = state.devices.logical.get(&device_handle) {
            device
                .deletion_queue
                .lock_unpoisoned()
                .queue(barrier, deletion);
        }
    }
}

/// LOCAL index: storage slot of `mip_level`, else sampled slot at level 0.
pub(super) fn bindless_index(
    state: &MetalState,
    texture_handle: TextureHandle,
    mip_level: u32,
) -> Option<u32> {
    let texture = state.resources.textures.get(&texture_handle)?;
    let storage = usize::try_from(mip_level)
        .ok()
        .and_then(|level| texture.storage_arg_indices.get(level).copied());
    storage.or(if mip_level == 0 {
        texture.sampled_arg_buffer_index
    } else {
        None
    })
}

pub(super) fn bindless_sampled_index(
    state: &MetalState,
    texture_handle: TextureHandle,
) -> Option<u32> {
    state
        .resources
        .textures
        .get(&texture_handle)
        .and_then(|t| t.sampled_arg_buffer_index)
}

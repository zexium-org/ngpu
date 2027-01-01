use super::super::super::{DeviceHandle, GpuCommand};
use super::super::mtl;
use super::super::types::{ARGUMENT_BUFFER_SIZE, MetalState};
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use mtl::MTLDevice as _;
use std::time::Duration;

const UPLOAD_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

pub(super) fn submit_texture_upload_sync(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    command: &GpuCommand,
) -> Result<()> {
    let ctx = super::super::context::create(state, device_handle)?;
    let result = (|| {
        let signal =
            super::super::compute::submit(state, ctx, std::slice::from_ref(command), None)?;
        if !super::super::context::wait_until_device_seq_at_least(
            state,
            device_handle,
            signal,
            UPLOAD_WAIT_TIMEOUT,
        ) {
            anyhow::bail!("Timed out waiting for texture upload to complete");
        }
        // An errored upload command buffer also retires the sequence;
        // that is not a successful upload.
        if let Some(ld) = state.devices.logical.get(&device_handle)
            && let Some(error) = ld.take_cb_error()
        {
            return Err(error);
        }
        Ok(())
    })();
    super::super::context::destroy(state, ctx);
    result
}

/// Heap texture with drain-and-retry on saturation (wait for oldest in-flight,
/// retry), then standalone fallback so resize churn cannot hard-fail.
/// Returns `(texture, is_heap_allocated)`.
pub(super) fn allocate_mtl_texture(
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
        let retired = super::super::context::device_retired(state, device_handle);
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;
        let completed =
            super::super::context::snapshot_context_completed_values(state, device_handle);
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

    let oldest_cb = super::super::context::oldest_in_flight_cb(state, device_handle);

    if let Some(cb) = oldest_cb {
        let _tz = crate::tracy_zone!("mtl.texture_heap_allocator.wait_reclaim");
        tracing::debug!(
            "Metal texture heap saturated — waiting for oldest in-flight command buffer \
             to reclaim archive",
        );
        cb.wait_until_completed();
        let retired = super::super::context::device_retired(state, device_handle);
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;
        let completed =
            super::super::context::snapshot_context_completed_values(state, device_handle);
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

/// Encode at global slot `global`; beyond the argument buffer is an error,
/// never a silently unencoded (stale) binding.
pub(super) fn encode_texture_slot(
    argument_buffer: &mtl::BufferRef,
    encoder: &mtl::SyncArgumentEncoder,
    global: u32,
    texture: &mtl::TextureRef,
) -> Result<()> {
    let encoded_length = mtl::u64_from_ns(encoder.encoded_length());
    let offset = u64::from(global) * encoded_length;
    anyhow::ensure!(
        offset + encoded_length <= ARGUMENT_BUFFER_SIZE,
        "texture argument buffer overflow: offset {offset} + encoded_length          {encoded_length} exceeds ARGUMENT_BUFFER_SIZE {ARGUMENT_BUFFER_SIZE}"
    );
    encoder.encode_texture(argument_buffer, offset, texture);
    Ok(())
}

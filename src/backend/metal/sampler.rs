//! Sampler management logic.

use super::super::{DeviceHandle, SamplerHandle};
use super::mtl;
use mtl::{MTLArgumentEncoder as _, MTLDevice as _};
use super::types::{ARGUMENT_BUFFER_SIZE, MetalState, ResourceRegistry};
use super::utils::{address_mode_to_mtl, compare_to_mtl, filter_to_mtl, mipmap_mode_to_mtl};
use crate::checked::sat_u64_from_f64;
use crate::sync::MutexExt;
use anyhow::{Context, Result};

/// Create a sampler.
pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: &crate::types::SamplerDesc,
) -> Result<SamplerHandle> {
    let logical_device = state
        .devices
        .get_mut(&device_handle)
        .context("Invalid device handle")?;

    let handle = state.next_sampler_handle;
    state.next_sampler_handle += 1;

    let descriptor = mtl::MTLSamplerDescriptor::new();
    descriptor.setMinFilter(filter_to_mtl(desc.min_filter));
    descriptor.setMagFilter(filter_to_mtl(desc.mag_filter));
    descriptor.setMipFilter(mipmap_mode_to_mtl(desc.mipmap_filter));
    descriptor.setSAddressMode(address_mode_to_mtl(desc.address_mode_u));
    descriptor.setTAddressMode(address_mode_to_mtl(desc.address_mode_v));
    descriptor.setRAddressMode(address_mode_to_mtl(desc.address_mode_w));
    descriptor.setMaxAnisotropy(mtl::ns_uint(sat_u64_from_f64(f64::from(desc.max_anisotropy))));
    descriptor.setLodMinClamp(desc.lod_min_clamp);
    descriptor.setLodMaxClamp(desc.lod_max_clamp);
    descriptor.setSupportArgumentBuffers(true);

    if let Some(compare) = desc.compare {
        descriptor.setCompareFunction(compare_to_mtl(compare));
    }

    let sampler = logical_device.device.newSamplerStateWithDescriptor(&descriptor).ok_or_else(|| anyhow::anyhow!("newSamplerStateWithDescriptor returned nil"))?;

    let index = logical_device
        .descriptors
        .lock_unpoisoned()
        .resource_registry
        .register_sampler(handle);
    let encoding_index = ResourceRegistry::sampler_global_index(index);
    tracing::debug!(
        "Registered sampler {} at bindless local={} global={}",
        handle,
        index,
        encoding_index
    );

    let encoded_length = mtl::u64_from_ns(logical_device.sampler_encoder.lock_unpoisoned().encodedLength());
    let offset = u64::from(encoding_index) * encoded_length;
    if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { logical_device
            .sampler_encoder
            .lock_unpoisoned().setArgumentBuffer_offset(Some(logical_device.argument_buffer.as_ref()), mtl::ns_uint(offset)) };
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { logical_device
            .sampler_encoder
            .lock_unpoisoned().setSamplerState_atIndex(Some(sampler.as_ref()), 0) };
        tracing::trace!(
            "Encoded sampler {} at arg buffer offset {} (stride={})",
            handle,
            offset,
            encoded_length,
        );
    } else {
        tracing::error!(
            "Sampler {handle}: argument buffer overflow — \
             offset {offset} + encoded_length {encoded_length} \
             exceeds ARGUMENT_BUFFER_SIZE {ARGUMENT_BUFFER_SIZE}; \
             sampler will not be encoded and shaders may see a stale binding"
        );
    }

    state.samplers.insert(
        handle,
        super::types::SamplerState_ {
            device_handle,
            sampler,
            arg_buffer_index: index,
        },
    );

    tracing::debug!("Created sampler (handle={})", handle);
    Ok(handle)
}

/// Destroy a sampler.
pub(super) fn destroy(state: &mut MetalState, sampler_handle: SamplerHandle) {
    if let Some(sampler) = state.samplers.remove(&sampler_handle) {
        let device_handle = sampler.device_handle;
        let gpu_idle = super::gpu_is_idle(state);
        let barrier = super::context::reclamation_barrier(state, device_handle, gpu_idle);
        if let Some(device) = state.devices.get(&device_handle) {
            device
                .descriptors
                .lock_unpoisoned()
                .resource_registry
                .unregister_sampler(sampler_handle);
        }
        let deletion = super::types::PendingDeletion::Sampler {
            sampler: sampler.sampler,
        };
        let ctx_h = super::context::context_handle_for_thread(state, device_handle);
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

/// Get the bindless index for a sampler.
pub(super) fn bindless_index(state: &MetalState, sampler_handle: SamplerHandle) -> Option<u32> {
    state
        .samplers
        .get(&sampler_handle)
        .map(|s| s.arg_buffer_index)
}

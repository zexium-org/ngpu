use super::super::{DeviceHandle, SamplerHandle};
use super::mtl;
use super::types::MetalState;
use super::utils::{address_mode_to_mtl, compare_to_mtl, filter_to_mtl, mipmap_mode_to_mtl};
use crate::checked::sat_u64_from_f64;
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use mtl::MTLDevice as _;

pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: &crate::types::SamplerDesc,
) -> Result<SamplerHandle> {
    validate_sampler_desc(desc)?;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let handle = state.resources.next_sampler_handle;
    state.resources.next_sampler_handle += 1;

    // Slot first: exhaustion errors before any native object exists, and a
    // native failure below returns the slot (never encoded, never bound).
    let index = logical_device.resource_registry.register_sampler(handle)?;

    let descriptor = mtl::MTLSamplerDescriptor::new();
    descriptor.setMinFilter(filter_to_mtl(desc.min_filter));
    descriptor.setMagFilter(filter_to_mtl(desc.mag_filter));
    descriptor.setMipFilter(mipmap_mode_to_mtl(desc.mipmap_filter));
    descriptor.setSAddressMode(address_mode_to_mtl(desc.address_mode_u));
    descriptor.setTAddressMode(address_mode_to_mtl(desc.address_mode_v));
    descriptor.setRAddressMode(address_mode_to_mtl(desc.address_mode_w));
    // 16 is the Metal specification maximum for
    // `MTLSamplerDescriptor.maxAnisotropy` ("Sampler state" in the
    // Metal Feature Set Tables: maximum anisotropy 16).
    descriptor.setMaxAnisotropy(mtl::ns_uint(sat_u64_from_f64(f64::from(
        desc.max_anisotropy.clamp(1.0, 16.0),
    ))));
    descriptor.setLodMinClamp(desc.lod_min_clamp);
    descriptor.setLodMaxClamp(desc.lod_max_clamp);
    descriptor.setSupportArgumentBuffers(true);

    if let Some(compare) = desc.compare {
        descriptor.setCompareFunction(compare_to_mtl(compare));
    }

    let Some(sampler) = logical_device
        .device
        .newSamplerStateWithDescriptor(&descriptor)
    else {
        for key in logical_device
            .resource_registry
            .extract_sampler_slots(handle)
        {
            logical_device.resource_registry.free_slot(key);
        }
        anyhow::bail!("newSamplerStateWithDescriptor returned nil");
    };

    let encoding_index = logical_device.resource_registry.sampler_global_index(index);
    tracing::debug!(
        "Registered sampler {} at bindless local={} global={}",
        handle,
        index,
        encoding_index
    );

    let encoded_length = mtl::u64_from_ns(logical_device.sampler_encoder.encoded_length());
    let offset = u64::from(encoding_index) * encoded_length;
    if offset + encoded_length <= logical_device.argument_buffer_size {
        logical_device.sampler_encoder.encode_sampler(
            logical_device.argument_buffer.as_ref(),
            offset,
            sampler.as_ref(),
        );
        logical_device.mark_argument_dirty(offset, encoded_length);
        tracing::trace!(
            "Encoded sampler {} at arg buffer offset {} (stride={})",
            handle,
            offset,
            encoded_length,
        );
    } else {
        for key in logical_device
            .resource_registry
            .extract_sampler_slots(handle)
        {
            logical_device.resource_registry.free_slot(key);
        }
        anyhow::bail!(
            "sampler argument buffer overflow: offset {offset} + encoded_length \
             {encoded_length} exceeds argument buffer size {}",
            logical_device.argument_buffer_size
        );
    }

    state.resources.samplers.insert(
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

pub(super) fn destroy(state: &mut MetalState, sampler_handle: SamplerHandle) {
    if let Some(sampler) = state.resources.samplers.remove(&sampler_handle) {
        let device_handle = sampler.device_handle;
        let gpu_idle = super::gpu_is_idle(state);
        let base_barrier = super::context::reclamation_barrier(state, device_handle, gpu_idle);
        // Sampler binds record usage only when category metadata is present;
        // gate slot reuse on every context's last submission as fallback.
        let fallback = super::context::snapshot_context_submitted_values(state, device_handle);
        let barrier = if gpu_idle {
            base_barrier
        } else {
            fallback
                .iter()
                .map(|(_, seq)| *seq)
                .max()
                .unwrap_or(0)
                .max(base_barrier)
        };
        if let Some(device) = state.devices.logical.get(&device_handle) {
            device
                .descriptors
                .lock_unpoisoned()
                .reclaim_sampler_slots(sampler_handle, &fallback);
        }
        let deletion = super::types::PendingDeletion::Sampler {
            sampler: sampler.sampler,
        };
        let ctx_h = super::context::context_handle_for_thread(state, device_handle);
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

pub(super) fn bindless_index(state: &MetalState, sampler_handle: SamplerHandle) -> Option<u32> {
    state
        .resources
        .samplers
        .get(&sampler_handle)
        .map(|s| s.arg_buffer_index)
}

/// Metal requires finite LOD clamps with `0 <= min <= max`; NaN or inverted
/// clamps are validation errors with undefined sampling. Anisotropy outside
/// `1..=16` clamps like DX12 instead of reaching the descriptor.
fn validate_sampler_desc(desc: &crate::types::SamplerDesc) -> Result<()> {
    anyhow::ensure!(
        desc.max_anisotropy.is_finite(),
        "sampler max_anisotropy must be finite, got {}",
        desc.max_anisotropy
    );
    anyhow::ensure!(
        desc.lod_min_clamp.is_finite() && desc.lod_min_clamp >= 0.0,
        "sampler lod_min_clamp must be finite and >= 0, got {}",
        desc.lod_min_clamp
    );
    anyhow::ensure!(
        desc.lod_max_clamp.is_finite() && desc.lod_max_clamp >= desc.lod_min_clamp,
        "sampler lod_max_clamp must be finite and >= lod_min_clamp ({}), got {}",
        desc.lod_min_clamp,
        desc.lod_max_clamp
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_sampler_desc;
    use crate::types::SamplerDesc;

    #[test]
    fn sampler_desc_validation() {
        assert!(validate_sampler_desc(&SamplerDesc::default()).is_ok());
        for desc in [
            SamplerDesc {
                max_anisotropy: f32::NAN,
                ..SamplerDesc::default()
            },
            SamplerDesc {
                lod_min_clamp: -1.0,
                ..SamplerDesc::default()
            },
            SamplerDesc {
                lod_min_clamp: 4.0,
                lod_max_clamp: 2.0,
                ..SamplerDesc::default()
            },
            SamplerDesc {
                lod_max_clamp: f32::INFINITY,
                ..SamplerDesc::default()
            },
        ] {
            assert!(validate_sampler_desc(&desc).is_err());
        }
    }
}

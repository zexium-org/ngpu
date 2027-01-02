use super::super::mtl;
use super::super::types::MetalAdapterInfo;
use crate::backend::{AdapterInfo, BackendType};
use crate::types::DeviceType;
use mtl::MTLDevice as _;

/// Adapters meeting the floor; GPUs without Metal 3 / Tier 2 are omitted.
pub(in crate::backend::metal) fn enumerate(adapters: &[MetalAdapterInfo]) -> Vec<AdapterInfo> {
    adapters
        .iter()
        .filter(|entry| {
            let facts = device_facts(&entry.device);
            facts.floor_rejection().is_none_or(|reason| {
                eprintln!(
                    "ngpu: skipping Metal adapter '{}' ({reason}; {facts:?})",
                    entry.device.name(),
                );
                false
            })
        })
        .map(|entry| {
            let device = &entry.device;
            let name = device.name().to_string();
            let device_type = if device.isLowPower() {
                DeviceType::IntegratedGpu
            } else {
                DeviceType::DiscreteGpu
            };

            AdapterInfo {
                id: entry.adapter_id,
                name,
                vendor: "Apple".to_string(),
                backend: BackendType::Metal,
                device_type,
            }
        })
        .collect()
}

pub(in crate::backend::metal) fn adapter_capabilities(
    adapters: &[MetalAdapterInfo],
    adapter_id: u32,
) -> crate::runtime::RuntimeCapabilities {
    let mut caps = crate::runtime::RuntimeCapabilities {
        features: crate::runtime::RuntimeFeatures::ZERO_COPY_STORAGE_READBACK
            | crate::runtime::RuntimeFeatures::BUFFER_DECOMMIT
            | crate::runtime::RuntimeFeatures::HOST_SIDECAR_ON_SUBMIT_WORKER
            | crate::runtime::RuntimeFeatures::FUSE_UPLOAD_WITH_COMPUTE_PARTITIONS
            | crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE,
        buffer_resize_cost: crate::types::BufferResizeCost::Constant,
        // Host page size on unified and discrete alike: the page
        // granularity resize/decommit hints align to.
        buffer_page_size: host_page_size(),
        compute_partition_split: crate::runtime::ComputePartitionSplit::None,
        ..crate::runtime::RuntimeCapabilities::default()
    };
    if let Some(entry) = adapters.iter().find(|a| a.adapter_id == adapter_id) {
        let device = &entry.device;
        let facts = device_facts(device);
        let plan = facts.memory_features().plan();
        if plan.discrete {
            caps.buffer_resize_cost = crate::types::BufferResizeCost::Copy;
            caps.features
                .remove(crate::runtime::RuntimeFeatures::BUFFER_DECOMMIT);
        }
        caps.sample_support = crate::types::SampleSupport::probe(|format| {
            use crate::types::{SampleCount, SampleCounts, TextureFormat};
            if format == TextureFormat::Rgba32Float {
                return SampleCounts::X1;
            }
            [SampleCount::X2, SampleCount::X4, SampleCount::X8]
                .into_iter()
                .filter(|samples| device.supportsTextureSampleCount(mtl::ns_uint(samples.get())))
                .fold(SampleCounts::empty(), |set, samples| set | samples.flag())
        });
        let rt = device.supportsRaytracing();
        caps.features
            .set(crate::runtime::RuntimeFeatures::RAY_QUERY, rt);
        caps.features.set(
            crate::runtime::RuntimeFeatures::MESH_SHADERS
                | crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS,
            facts.mesh_shaders(),
        );
        if facts.memory.apple_family
            && (device.supportsFamily(mtl::MTLGPUFamily::Apple6) || facts.memory.mac2_family)
        {
            caps.subgroup_width = Some(crate::types::nonzero_u32::<32>());
        }
    }
    caps
}

/// Queried host page size; `None` when the query fails or is
/// unavailable, never a guessed fallback.
fn host_page_size() -> Option<std::num::NonZeroU64> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if let Ok(page) = u64::try_from(page) {
            return std::num::NonZeroU64::new(page);
        }
    }
    None
}

pub(super) fn device_facts(
    device: &mtl::Device,
) -> crate::backend::metal_storage::MetalDeviceFacts {
    use crate::backend::metal_storage::{MetalDeviceFacts, MetalDeviceTraits, MetalMemoryFeatures};
    let mut traits = MetalDeviceTraits::empty();
    traits.set(
        MetalDeviceTraits::APPLE7,
        device.supportsFamily(mtl::MTLGPUFamily::Apple7),
    );
    traits.set(
        MetalDeviceTraits::METAL3,
        device.supportsFamily(mtl::MTLGPUFamily::Metal3),
    );
    traits.set(
        MetalDeviceTraits::ARGUMENT_BUFFERS_TIER2,
        device.argumentBuffersSupport() == mtl::MTLArgumentBuffersTier::Tier2,
    );
    traits.set(
        MetalDeviceTraits::READ_WRITE_TEXTURE_TIER2,
        device.readWriteTextureSupport() == mtl::MTLReadWriteTextureTier::Tier2,
    );
    traits.set(
        MetalDeviceTraits::PARAVIRTUAL,
        device
            .name()
            .to_string()
            .to_lowercase()
            .contains("paravirtual"),
    );
    MetalDeviceFacts {
        memory: MetalMemoryFeatures {
            has_unified_memory: device.hasUnifiedMemory(),
            apple_family: device.supportsFamily(mtl::MTLGPUFamily::Apple1),
            mac2_family: device.supportsFamily(mtl::MTLGPUFamily::Mac2),
        },
        traits,
        os_major: host_os_major(),
    }
}

fn host_os_major() -> u32 {
    static MAJOR: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MAJOR.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            if let Ok(text) =
                std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
                && let Some(version) = plist_string(&text, "ProductVersion")
                && let Some(major) = version.split('.').next().and_then(|part| part.parse().ok())
            {
                return major;
            }
        }
        0
    })
}

fn plist_string<'a>(plist: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("<key>{key}</key>");
    let rest = plist.get(plist.find(&needle)? + needle.len()..)?;
    let start = rest.find("<string>")? + "<string>".len();
    let rest = rest.get(start..)?;
    let (value, _) = rest.split_once("</string>")?;
    Some(value.trim())
}

//! dma-buf import validation: declared layout first (pure, unit-tested),
//! then driver queries (modifier properties, image format limits, and
//! per-memory-plane subresource layouts) before any memory is bound.

use crate::backend::vulkan::sys;
use crate::types::{DmaBufPlane, ExternalPlane};
use anyhow::{Context, Result};
use std::os::fd::{AsRawFd, OwnedFd};

pub(super) const fn memory_plane_aspect(index: usize) -> sys::ImageAspect {
    match index {
        0 => sys::ImageAspect::MEMORY_PLANE_0_EXT,
        1 => sys::ImageAspect::MEMORY_PLANE_1_EXT,
        2 => sys::ImageAspect::MEMORY_PLANE_2_EXT,
        _ => sys::ImageAspect::MEMORY_PLANE_3_EXT,
    }
}

/// Result of the pure layout checks.
pub(super) struct ValidatedPlanes {
    /// Mixed `fd_index` values: every memory plane binds separately.
    pub disjoint: bool,
    /// Declared byte end per memory plane; `None` for aux planes past
    /// the format planes, whose extent only the driver knows.
    pub ends: Vec<Option<u64>>,
}

/// `fstat` size of every fd a memory plane references (0 elsewhere).
pub(super) fn fd_sizes(fds: &[OwnedFd], memory_planes: &[DmaBufPlane]) -> Result<Vec<u64>> {
    let mut sizes = vec![0; fds.len()];
    let mut measured = vec![false; fds.len()];
    for plane in memory_planes {
        let Some(fd) = fds.get(plane.fd_index) else {
            continue; // `validate_planes` rejects the index.
        };
        if measured.get(plane.fd_index) == Some(&true) {
            continue;
        }
        // SAFETY: `stat` is fully overwritten by `fstat` on success.
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd.as_raw_fd(), &raw mut stat) } != 0 {
            return Err(std::io::Error::last_os_error()).context("Failed to fstat dma-buf fd");
        }
        if let Some(size) = sizes.get_mut(plane.fd_index) {
            *size = u64::try_from(stat.st_size).context("dma-buf fd size is negative")?;
        }
        if let Some(done) = measured.get_mut(plane.fd_index) {
            *done = true;
        }
    }
    Ok(sizes)
}

/// Declared fd size for `plane`; 0 when the index is missing, which
/// every size check then rejects.
pub(super) fn fd_size(fd_sizes: &[u64], plane: &DmaBufPlane) -> u64 {
    fd_sizes.get(plane.fd_index).copied().unwrap_or(0)
}

/// Pure checks over the declared planes. `fd_sizes` is indexed by
/// `fd_index`. Multiplanar formats are 420-subsampled: later planes are
/// exactly `ceil(w/2) x ceil(h/2)`, so odd extents are accepted.
pub(super) fn validate_planes(
    planes: &[ExternalPlane],
    memory_planes: &[DmaBufPlane],
    fd_sizes: &[u64],
) -> Result<ValidatedPlanes> {
    anyhow::ensure!(
        (1..=3).contains(&planes.len()),
        "external image needs 1..=3 format planes, got {}",
        planes.len()
    );
    anyhow::ensure!(
        (planes.len()..=4).contains(&memory_planes.len()),
        "dma-buf needs 1..=4 memory planes covering every format plane"
    );
    if let Some(first) = planes.first() {
        let chroma = (
            std::num::NonZeroU32::new(first.width.get().div_ceil(2))
                .unwrap_or(std::num::NonZeroU32::MIN),
            std::num::NonZeroU32::new(first.height.get().div_ceil(2))
                .unwrap_or(std::num::NonZeroU32::MIN),
        );
        for plane in planes.iter().skip(1) {
            anyhow::ensure!(
                (plane.width, plane.height) == chroma,
                "420 chroma plane must be {}x{}, got {}x{}",
                chroma.0.get(),
                chroma.1.get(),
                plane.width.get(),
                plane.height.get()
            );
        }
    }

    let mut ends = Vec::with_capacity(memory_planes.len());
    let mut ranges: Vec<(usize, u64, u64)> = Vec::new();
    for (index, memory) in memory_planes.iter().enumerate() {
        anyhow::ensure!(
            memory.fd_index < fd_sizes.len(),
            "dma-buf plane refers to a missing fd"
        );
        anyhow::ensure!(
            memory.row_pitch > 0,
            "dma-buf plane row_pitch must be non-zero for an explicit DRM modifier layout"
        );
        let Some(plane) = planes.get(index) else {
            ends.push(None); // Aux plane: driver layout check covers it.
            continue;
        };
        let row_bytes = u64::from(plane.width.get()) * u64::from(plane.format.bytes_per_pixel());
        anyhow::ensure!(
            memory.row_pitch >= row_bytes,
            "dma-buf plane {index} row_pitch {} is below the {row_bytes}-byte row",
            memory.row_pitch
        );
        let end = memory
            .row_pitch
            .checked_mul(u64::from(plane.height.get() - 1))
            .and_then(|rows| memory.offset.checked_add(rows))
            .and_then(|start| start.checked_add(row_bytes))
            .context("dma-buf plane layout overflows")?;
        let backing = fd_size(fd_sizes, memory);
        anyhow::ensure!(
            end <= backing,
            "dma-buf plane {index} ends at {end}, past its {backing}-byte fd"
        );
        for &(fd_index, start, other_end) in &ranges {
            anyhow::ensure!(
                fd_index != memory.fd_index || end <= start || other_end <= memory.offset,
                "dma-buf planes overlap within one fd"
            );
        }
        ranges.push((memory.fd_index, memory.offset, end));
        ends.push(Some(end));
    }

    let first_fd = memory_planes.first().map(|plane| plane.fd_index);
    let disjoint = memory_planes
        .iter()
        .any(|plane| Some(plane.fd_index) != first_fd);
    Ok(ValidatedPlanes { disjoint, ends })
}

/// Driver-side queries mirroring the image about to be created.
pub(super) struct DriverQuery<'a> {
    pub format: sys::VkFormat,
    pub width: u32,
    pub height: u32,
    pub flags: sys::ImageCreate,
    pub modifier: u64,
    pub memory_planes: usize,
    pub families: Option<&'a [u32; 2]>,
}

/// The modifier must exist for `format` with exactly the declared
/// memory-plane count and sampled (plus disjoint, when binding
/// disjoint) tiling features, and the extent must fit the image
/// format limits for this modifier and sharing mode. Returns the image
/// usage to create with: sampled, plus transfer src/dst when the
/// modifier tiling features allow them (plane copies need them; without
/// support the import still succeeds sampled-only).
pub(super) fn validate_driver_support(
    instance: &sys::Instance,
    physical_device: sys::PhysicalDevice,
    query: &DriverQuery<'_>,
) -> Result<sys::ImageUsage> {
    let properties = modifier_properties(instance, physical_device, query.format)?;
    let entry = properties
        .iter()
        .find(|entry| entry.drmFormatModifier == query.modifier)
        .with_context(|| {
            format!(
                "DRM modifier {:#x} is not supported for this format",
                query.modifier
            )
        })?;
    anyhow::ensure!(
        usize::try_from(entry.drmFormatModifierPlaneCount) == Ok(query.memory_planes),
        "DRM modifier {:#x} has {} memory planes, {} declared",
        query.modifier,
        entry.drmFormatModifierPlaneCount,
        query.memory_planes
    );
    let features = sys::FormatFeature::from_raw(entry.drmFormatModifierTilingFeatures);
    anyhow::ensure!(
        features.contains(sys::FormatFeature::SAMPLED_IMAGE),
        "DRM modifier {:#x} does not support sampled images",
        query.modifier
    );
    if query.flags.contains(sys::ImageCreate::DISJOINT) {
        anyhow::ensure!(
            features.contains(sys::FormatFeature::DISJOINT),
            "DRM modifier {:#x} does not support disjoint binding",
            query.modifier
        );
    }

    let mut usage = sys::ImageUsage::SAMPLED;
    if features.contains(sys::FormatFeature::TRANSFER_SRC) {
        usage |= sys::ImageUsage::TRANSFER_SRC;
    }
    if features.contains(sys::FormatFeature::TRANSFER_DST) {
        usage |= sys::ImageUsage::TRANSFER_DST;
    }
    // The format-properties query mirrors the creation usage; if the
    // wider usage is refused despite the tiling features, fall back to
    // sampled-only instead of failing the import.
    match query_image_format(instance, physical_device, query, usage) {
        Ok(()) => Ok(usage),
        Err(_) if usage != sys::ImageUsage::SAMPLED => {
            query_image_format(instance, physical_device, query, sys::ImageUsage::SAMPLED)?;
            Ok(sys::ImageUsage::SAMPLED)
        }
        Err(error) => Err(error),
    }
}

fn query_image_format(
    instance: &sys::Instance,
    physical_device: sys::PhysicalDevice,
    query: &DriverQuery<'_>,
    usage: sys::ImageUsage,
) -> Result<()> {
    let mut external_info = sys::vk_struct!(sys::VkPhysicalDeviceExternalImageFormatInfo {
        handleType: sys::ExternalMemoryHandleType::DMA_BUF_EXT.bits()
    });
    let (sharing_mode, family_count, family_ptr) = query.families.map_or(
        (
            sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
            0,
            std::ptr::null(),
        ),
        |families| {
            (
                sys::VkSharingMode::SHARING_MODE_CONCURRENT,
                sys::slice_len(families),
                sys::slice_ptr(families),
            )
        },
    );
    let mut modifier_info = sys::vk_struct!(sys::VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
        drmFormatModifier: query.modifier,
        sharingMode: sharing_mode,
        queueFamilyIndexCount: family_count,
        pQueueFamilyIndices: family_ptr
    });
    let info = sys::chain!(
        sys::vk_struct!(sys::VkPhysicalDeviceImageFormatInfo2 {
            format: query.format,
            r#type: sys::VkImageType::IMAGE_TYPE_2D,
            tiling: sys::VkImageTiling::IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage: usage.bits(),
            flags: query.flags.bits()
        });
        &mut external_info, &mut modifier_info
    );
    let mut out = sys::vk_struct!(sys::VkImageFormatProperties2 {});
    unsafe {
        instance.get_physical_device_image_format_properties2(physical_device, &info, &mut out)
    }
    .context("external image format is not supported with this DRM modifier")?;
    let max = out.imageFormatProperties.maxExtent;
    anyhow::ensure!(
        query.width <= max.width && query.height <= max.height,
        "external extent {}x{} exceeds the {}x{} limit for this DRM modifier",
        query.width,
        query.height,
        max.width,
        max.height
    );
    Ok(())
}

fn modifier_properties(
    instance: &sys::Instance,
    physical_device: sys::PhysicalDevice,
    format: sys::VkFormat,
) -> Result<Vec<sys::VkDrmFormatModifierPropertiesEXT>> {
    let mut properties: Vec<sys::VkDrmFormatModifierPropertiesEXT> = Vec::new();
    for _ in 0..4 {
        let mut list = sys::vk_struct!(sys::VkDrmFormatModifierPropertiesListEXT {
            drmFormatModifierCount: sys::slice_len(&properties),
            pDrmFormatModifierProperties: if properties.is_empty() {
                std::ptr::null_mut()
            } else {
                properties.as_mut_ptr()
            }
        });
        let mut props = sys::chain!(sys::vk_struct!(sys::VkFormatProperties2 {}); &mut list);
        unsafe {
            instance.get_physical_device_format_properties2(physical_device, format, &mut props);
        }
        let count = usize::try_from(list.drmFormatModifierCount)
            .context("DRM modifier count does not fit usize")?;
        if count <= properties.len() {
            properties.truncate(count);
            return Ok(properties);
        }
        properties.resize(count, sys::VkDrmFormatModifierPropertiesEXT::default());
    }
    anyhow::bail!("DRM modifier list kept growing while querying")
}

/// After image creation, before binding: the driver's per-memory-plane
/// layout must match the declared offset and row pitch, cover the
/// declared plane extent, and stay inside the backing fd.
pub(super) fn validate_driver_layouts(
    device: &sys::Device,
    image: sys::Image,
    memory_planes: &[DmaBufPlane],
    fd_sizes: &[u64],
    ends: &[Option<u64>],
) -> Result<()> {
    for (index, memory) in memory_planes.iter().enumerate() {
        let subresource = sys::vk_plain!(sys::VkImageSubresource {
            aspectMask: memory_plane_aspect(index).bits(),
            mipLevel: 0,
            arrayLayer: 0
        });
        let layout = unsafe { device.get_image_subresource_layout(image, &subresource) };
        anyhow::ensure!(
            layout.offset == memory.offset,
            "dma-buf memory plane {index}: driver offset {} differs from declared {}",
            layout.offset,
            memory.offset
        );
        anyhow::ensure!(
            layout.rowPitch == memory.row_pitch,
            "dma-buf memory plane {index}: driver row pitch {} differs from declared {}",
            layout.rowPitch,
            memory.row_pitch
        );
        let driver_end = layout
            .offset
            .checked_add(layout.size)
            .context("driver plane layout overflows")?;
        let backing = fd_size(fd_sizes, memory);
        anyhow::ensure!(
            layout.size > 0 && driver_end <= backing,
            "dma-buf memory plane {index} driver extent ends at {driver_end}, \
             past its {backing}-byte fd"
        );
        if let Some(Some(declared_end)) = ends.get(index) {
            anyhow::ensure!(
                driver_end >= *declared_end,
                "dma-buf memory plane {index} driver extent ends at {driver_end}, \
                 before the declared {declared_end}"
            );
        }
    }
    Ok(())
}

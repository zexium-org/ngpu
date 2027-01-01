use super::super::types::{ExternalImageOwner, SharedTextureTable, TextureState, TextureViews};
use super::super::{DeviceHandle, TextureHandle, types};
use super::ownership::acquire_from_external;
use super::validate::{self, memory_plane_aspect};
use super::{image_format, plane_aspect};
use crate::backend::vulkan::sys;
use crate::external_import::ExternalImportDesc;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{DmaBufPlane, ExternalFence, ExternalFenceHandle};
use anyhow::{Context, Result};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

/// One memory when all memory planes share an fd; if any fd differs,
/// every memory plane binds separately (disjoint), even planes that
/// share an fd with each other.
pub(super) fn import(
    instance: &sys::Instance,
    (device_handle, ld): (DeviceHandle, &types::SharedLogicalDevice),
    textures: &SharedTextureTable,
    desc: &ExternalImportDesc<'_>,
    (fds, modifier, memory_planes): (&[OwnedFd], u64, &[DmaBufPlane]),
) -> Result<Vec<TextureHandle>> {
    let fd_sizes = validate::fd_sizes(fds, memory_planes)?;
    let validated = validate::validate_planes(desc.planes, memory_planes, &fd_sizes)?;
    let disjoint = validated.disjoint;
    let first = desc.planes.first().context("external planes are empty")?;
    let format = image_format(desc.planes)?;
    let plane_formats = desc
        .planes
        .iter()
        .map(|plane| super::super::utils::format_to_vk(plane.format))
        .collect::<Vec<_>>();
    let plane_layouts = memory_planes
        .iter()
        .map(|plane| {
            sys::vk_plain!(sys::VkSubresourceLayout {
                offset: plane.offset,
                size: 0,
                rowPitch: plane.row_pitch,
                arrayPitch: 0,
                depthPitch: 0
            })
        })
        .collect::<Vec<_>>();

    let mut external_info = sys::vk_struct!(sys::VkExternalMemoryImageCreateInfo {
        handleTypes: sys::ExternalMemoryHandleType::DMA_BUF_EXT.bits()
    });
    let mut modifier_info = sys::vk_struct!(sys::VkImageDrmFormatModifierExplicitCreateInfoEXT {
        drmFormatModifier: modifier,
        drmFormatModifierPlaneCount: sys::slice_len(&plane_layouts),
        pPlaneLayouts: sys::slice_ptr(&plane_layouts)
    });
    let mut format_list = sys::vk_struct!(sys::VkImageFormatListCreateInfo {
        viewFormatCount: sys::slice_len(&plane_formats),
        pViewFormats: sys::slice_ptr(&plane_formats)
    });
    let mut flags = sys::ImageCreate::empty();
    if desc.planes.len() > 1 {
        flags |= sys::ImageCreate::MUTABLE_FORMAT;
    }
    if disjoint {
        flags |= sys::ImageCreate::DISJOINT;
    }
    // Compute-family use needs CONCURRENT sharing when the families
    // differ; ownership barriers stay on the graphics family.
    let families = ld.concurrent_queue_families();
    let usage = validate::validate_driver_support(
        instance,
        ld.physical_device,
        &validate::DriverQuery {
            format,
            width: first.width.get(),
            height: first.height.get(),
            flags,
            modifier,
            memory_planes: memory_planes.len(),
            families: families.as_ref(),
        },
    )?;
    let image_info = sys::chain!(super::super::utils::with_image_sharing(sys::vk_struct!(sys::VkImageCreateInfo { flags: flags.bits(), imageType: sys::VkImageType::IMAGE_TYPE_2D, format: format, extent: sys::vk_plain!(sys::VkExtent3D { width: first.width.get(), height: first.height.get(), depth: 1 }), mipLevels: 1, arrayLayers: 1, samples: sys::SampleCount::TYPE_1.bits(), tiling: sys::VkImageTiling::IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, usage: usage.bits(), initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED }), families.as_ref()); &mut external_info, &mut modifier_info, &mut format_list);
    let device = &ld.device;
    let image =
        unsafe { device.create_image(&image_info) }.context("Failed to create external image")?;
    let aspects = (0..desc.planes.len()).fold(sys::ImageAspect::empty(), |mask, index| {
        mask | plane_aspect(index, desc.planes.len())
    });
    let mut owner = unsafe { ExternalImageOwner::new(device.clone(), image, aspects) };

    bind_memory(
        instance,
        ld,
        &mut owner,
        (fds, memory_planes),
        disjoint,
        (&fd_sizes, &validated.ends),
    )?;
    let owner = std::sync::Arc::new(owner);

    if let Some(fence) = desc.acquire {
        wait_acquire_fence(ld, fence)?;
    }
    // Acquire before registering: a barrier failure after registration
    // would leak the plane textures and their bindless slots.
    acquire_from_external(ld, image, aspects)?;
    let handles = register_planes(ld, device_handle, textures, desc, image, &owner)?;
    tracing::debug!(
        "Imported dma-buf {}x{} planes={} disjoint={disjoint} modifier={modifier:#x}",
        first.width,
        first.height,
        desc.planes.len()
    );
    Ok(handles)
}

fn plane_fd<'a>(fds: &'a [OwnedFd], plane: &DmaBufPlane) -> Result<&'a OwnedFd> {
    fds.get(plane.fd_index)
        .context("dma-buf plane refers to a missing fd")
}

fn bind_memory(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    owner: &mut ExternalImageOwner,
    (fds, memory_planes): (&[OwnedFd], &[DmaBufPlane]),
    disjoint: bool,
    (fd_sizes, ends): (&[u64], &[Option<u64>]),
) -> Result<()> {
    let device = &ld.device;
    let image = owner.image();
    validate::validate_driver_layouts(device, image, memory_planes, fd_sizes, ends)?;
    if !disjoint {
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let first = memory_planes
            .first()
            .context("dma-buf has no memory planes")?;
        anyhow::ensure!(
            requirements.size <= validate::fd_size(fd_sizes, first),
            "dma-buf image needs {} bytes, fd has {}",
            requirements.size,
            validate::fd_size(fd_sizes, first)
        );
        let memory = import_memory(
            instance,
            ld,
            plane_fd(fds, first)?,
            requirements,
            Some(image),
        )?;
        owner.push_memory(memory);
        return unsafe { device.bind_image_memory(image, memory, 0) }
            .context("Failed to bind external image memory");
    }
    for (index, plane) in memory_planes.iter().enumerate() {
        let aspect = memory_plane_aspect(index);
        let mut plane_info = sys::vk_struct!(sys::VkImagePlaneMemoryRequirementsInfo {
            planeAspect: aspect.bits()
        });
        let info = sys::chain!(sys::vk_struct!(sys::VkImageMemoryRequirementsInfo2 { image: image.raw() }); &mut plane_info);
        let mut requirements = sys::vk_struct!(sys::VkMemoryRequirements2 {});
        unsafe { device.get_image_memory_requirements2(&info, &mut requirements) };
        anyhow::ensure!(
            requirements.memoryRequirements.size <= validate::fd_size(fd_sizes, plane),
            "dma-buf memory plane {index} needs {} bytes, fd has {}",
            requirements.memoryRequirements.size,
            validate::fd_size(fd_sizes, plane)
        );
        let memory = import_memory(
            instance,
            ld,
            plane_fd(fds, plane)?,
            requirements.memoryRequirements,
            None,
        )?;
        owner.push_memory(memory);
    }
    let mut plane_infos = (0..memory_planes.len())
        .map(|index| {
            sys::vk_struct!(sys::VkBindImagePlaneMemoryInfo {
                planeAspect: memory_plane_aspect(index).bits()
            })
        })
        .collect::<Vec<_>>();
    let binds = plane_infos
        .iter_mut()
        .zip(owner.memories())
        .map(|(plane_info, &memory)| {
            *sys::chain!(sys::vk_struct!(sys::VkBindImageMemoryInfo { image: image.raw(), memory: memory.raw() }); plane_info)
        })
        .collect::<Vec<_>>();
    unsafe { device.bind_image_memory2(&binds) }
        .context("Failed to bind disjoint external image memory")
}

/// Imports a duplicate of `fd`: Vulkan owns it on success, this closes it on
/// failure; the original stays with the caller.
fn import_memory(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    fd: &OwnedFd,
    requirements: sys::VkMemoryRequirements,
    dedicated: Option<sys::Image>,
) -> Result<sys::DeviceMemory> {
    let duplicate = fd.try_clone().context("Failed to duplicate dma-buf fd")?;
    let fd_loader = sys::ext::ExternalMemoryFd::new(&ld.device)
        .context("Failed to load VK_KHR_external_memory_fd")?;
    let mut fd_props = sys::vk_struct!(sys::VkMemoryFdPropertiesKHR {});
    unsafe {
        fd_loader.get_memory_fd_properties(
            sys::ExternalMemoryHandleType::DMA_BUF_EXT,
            duplicate.as_raw_fd(),
            &mut fd_props,
        )
    }
    .context("Failed to query dma-buf memory properties")?;
    let type_bits = requirements.memoryTypeBits & fd_props.memoryTypeBits;
    let memory_type = [
        sys::MemoryProperty::DEVICE_LOCAL,
        sys::MemoryProperty::empty(),
    ]
    .into_iter()
    .find_map(|flags| {
        super::super::utils::find_memory_type(instance, ld.physical_device, type_bits, flags)
    })
    .context("No memory type fits the dma-buf")?;

    let raw_fd = duplicate.into_raw_fd();
    let mut import_info = sys::vk_struct!(sys::VkImportMemoryFdInfoKHR {
        handleType: sys::ExternalMemoryHandleType::DMA_BUF_EXT.bits(),
        fd: raw_fd
    });
    let mut dedicated_info = sys::vk_struct!(sys::VkMemoryDedicatedAllocateInfo {
        image: (dedicated.unwrap_or_default()).raw()
    });
    let mut alloc_info = sys::chain!(sys::vk_struct!(sys::VkMemoryAllocateInfo { allocationSize: requirements.size, memoryTypeIndex: memory_type }); &mut import_info);
    if dedicated.is_some() {
        alloc_info = alloc_info.push(&mut dedicated_info);
    }
    unsafe { ld.device.allocate_memory(&alloc_info) }.map_err(|error| {
        drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
        anyhow::Error::new(error).context("Failed to import dma-buf memory")
    })
}

/// Imports a duplicate fd; Vulkan closes it with the semaphore, this closes it on failure.
fn wait_acquire_fence(ld: &types::LogicalDevice, fence: &ExternalFence) -> Result<()> {
    let ExternalFenceHandle::OpaqueFd(fd) = &fence.handle else {
        anyhow::bail!("Vulkan imports opaque-fd timeline semaphores only");
    };
    let mut type_info = sys::vk_struct!(sys::VkSemaphoreTypeCreateInfo {
        semaphoreType: sys::VkSemaphoreType::SEMAPHORE_TYPE_TIMELINE,
        initialValue: 0
    });
    let create_info = sys::chain!(sys::vk_struct!(sys::VkSemaphoreCreateInfo {  }); &mut type_info);
    let semaphore = unsafe { ld.device.create_semaphore(&create_info) }
        .context("Failed to create import semaphore")?;
    let result = (|| -> Result<()> {
        let duplicate = fd.try_clone().context("Failed to duplicate semaphore fd")?;
        let loader = sys::ext::ExternalSemaphoreFd::new(&ld.device)
            .context("Failed to load VK_KHR_external_semaphore_fd")?;
        let raw_fd = duplicate.into_raw_fd();
        let import = sys::vk_struct!(sys::VkImportSemaphoreFdInfoKHR {
            semaphore: semaphore.raw(),
            handleType: sys::ExternalSemaphoreHandleType::OPAQUE_FD.bits(),
            fd: raw_fd
        });
        unsafe { loader.import_semaphore_fd(&import) }.map_err(|error| {
            drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
            anyhow::Error::new(error).context("Failed to import semaphore fd")
        })?;
        let semaphores = [semaphore];
        let values = [fence.value];
        let wait = sys::vk_struct!(sys::VkSemaphoreWaitInfo {
            semaphoreCount: sys::slice_len(&semaphores),
            pSemaphores: sys::slice_ptr(&semaphores).cast(),
            pValues: sys::slice_ptr(&values)
        });
        // Unbounded, like the DX12 fence wait: the producer owns the
        // signal, and a cap would only turn a slow producer into a
        // spurious import failure. If the producer never signals,
        // this waits; that is the documented import contract.
        unsafe { ld.device.wait_semaphores(&wait, u64::MAX) }
            .context("Failed waiting for the external acquire fence")
    })();
    unsafe { ld.device.destroy_semaphore(semaphore) };
    result
}

/// On failure, already-registered planes are discarded.
fn register_planes(
    ld: &types::SharedLogicalDevice,
    device_handle: DeviceHandle,
    textures: &SharedTextureTable,
    desc: &ExternalImportDesc<'_>,
    image: sys::Image,
    owner: &std::sync::Arc<ExternalImageOwner>,
) -> Result<Vec<TextureHandle>> {
    let plane_count = desc.planes.len();
    let mut created: Vec<(TextureHandle, TextureViews, types::TextureSlots)> = Vec::new();
    for (index, plane) in desc.planes.iter().enumerate() {
        let view = super::super::utils::create_view_2d_mips(
            &ld.device,
            image,
            super::super::utils::format_to_vk(plane.format),
            plane_aspect(index, plane_count),
            (0, 1),
            "external_plane",
        );
        let sampled = match view {
            Ok(view) => view,
            Err(error) => {
                discard(ld, created);
                return Err(error);
            }
        };
        let views = TextureViews {
            sampled,
            storage: Vec::new(),
        };
        let handle = textures.write_unpoisoned().alloc_handle();
        let slots =
            match super::super::texture::register_bindless(ld, handle, &views, (false, false)) {
                Ok(slots) => slots,
                Err(error) => {
                    unsafe { views.destroy_all(&ld.device) };
                    discard(ld, created);
                    return Err(error);
                }
            };
        created.push((handle, views, slots));
    }
    let mut table = textures.write_unpoisoned();
    let handles = created
        .into_iter()
        .zip(desc.planes)
        .enumerate()
        .map(|(index, ((handle, views, slots), plane))| {
            table.entries.insert(
                handle,
                TextureState {
                    device_handle,
                    width: plane.width.get(),
                    height: plane.height.get(),
                    format: plane.format,
                    image,
                    memory: sys::DeviceMemory::NULL,
                    views,
                    mip_levels: 1,
                    staging_buffer: None,
                    staging_memory: None,
                    storage_indices: slots.storage,
                    sampled_bindless_index: slots.sampled,
                    current_layout: owner.plane_layout(plane_aspect(index, plane_count)),
                    aspect_mask: plane_aspect(index, plane_count),
                    is_storage_image: false,
                    heap_slot: None,
                    external_owner: Some(std::sync::Arc::clone(owner)),
                    debug_name: std::sync::Mutex::new(desc.label.map(str::to_owned)),
                    // External image usage is not plumbed here; empty
                    // rejects copy-source use conservatively.
                    flags: crate::types::TextureFlags::empty(),
                },
            );
            handle
        })
        .collect();
    Ok(handles)
}

/// Discards a partially registered plane (not yet GPU-used).
fn discard(
    ld: &types::SharedLogicalDevice,
    created: Vec<(TextureHandle, TextureViews, types::TextureSlots)>,
) {
    for (handle, views, _slots) in created {
        ld.descriptors
            .lock_unpoisoned()
            .reclaim_texture_slots(handle, &[]);
        unsafe { views.destroy_all(&ld.device) };
    }
}

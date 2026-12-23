//! dma-buf import only (`VK_KHR_external_memory_fd` + dma-buf/DRM-modifier
//! extensions); one sampled view and texture state per plane.

use super::types::{self, SharedTextureTable};
#[cfg(unix)]
use super::types::{ExternalImageOwner, TextureState, TextureViews};
use super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
#[cfg(unix)]
use crate::sync::{MutexExt, RwLockExt};
use crate::types::ExternalTextureDesc;
#[cfg(unix)]
use crate::types::{ExternalHandle, ExternalPlane};
use anyhow::{Context, Result};

use std::collections::HashMap;

#[cfg(unix)]
pub(super) fn import(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    desc: &ExternalTextureDesc<'_>,
) -> Result<Vec<TextureHandle>> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    anyhow::ensure!(
        logical_device.external_texture,
        "external texture extensions are not enabled on this device"
    );
    match desc.handle {
        #[cfg(unix)]
        ExternalHandle::DmaBuf {
            fds,
            modifier,
            planes,
        } => dma_buf::import(
            instance,
            (device_handle, logical_device),
            textures,
            desc,
            (fds, *modifier, planes),
        ),
        _ => anyhow::bail!("Vulkan imports dma-buf handles only"),
    }
}

#[cfg(not(unix))]
pub(super) fn import(
    _instance: &sys::Instance,
    _devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    _textures: &SharedTextureTable,
    _device_handle: DeviceHandle,
    _desc: &ExternalTextureDesc<'_>,
) -> Result<Vec<TextureHandle>> {
    anyhow::bail!("Vulkan imports dma-buf handles only")
}

#[cfg(unix)]
fn image_format(planes: &[ExternalPlane]) -> Result<sys::VkFormat> {
    use crate::types::TextureFormat::{R8Unorm, R16Unorm, Rg8Unorm, Rg16Unorm};
    let formats = planes.iter().map(|plane| plane.format).collect::<Vec<_>>();
    match formats.as_slice() {
        [single] => Ok(super::utils::format_to_vk(*single)),
        [R8Unorm, Rg8Unorm] => Ok(sys::VkFormat::FORMAT_G8_B8R8_2PLANE_420_UNORM),
        [R16Unorm, Rg16Unorm] => Ok(sys::VkFormat::FORMAT_G16_B16R16_2PLANE_420_UNORM),
        [R8Unorm, R8Unorm, R8Unorm] => Ok(sys::VkFormat::FORMAT_G8_B8_R8_3PLANE_420_UNORM),
        other => anyhow::bail!("unsupported external plane formats: {other:?}"),
    }
}

#[cfg(unix)]
const fn plane_aspect(index: usize, plane_count: usize) -> sys::ImageAspect {
    match (plane_count, index) {
        (1, _) => sys::ImageAspect::COLOR,
        (_, 0) => sys::ImageAspect::PLANE_0,
        (_, 1) => sys::ImageAspect::PLANE_1,
        _ => sys::ImageAspect::PLANE_2,
    }
}

fn submit_ownership_barrier(
    ld: &types::LogicalDevice,
    barrier: &sys::VkImageMemoryBarrier2,
) -> Result<()> {
    let cmd = ld.acquire_device_cmd_buffer()?;
    let dependency = sys::vk_struct!(sys::VkDependencyInfo {
        imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(barrier)),
        pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(barrier))
    });
    let begin = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });
    unsafe {
        ld.device.begin_command_buffer(cmd, &begin)?;
        ld.device.cmd_pipeline_barrier2(cmd, &dependency)?;
        ld.device.end_command_buffer(cmd)?;
        let buffers = [cmd];
        let submit = sys::vk_struct!(sys::VkSubmitInfo {
            commandBufferCount: sys::slice_len(&buffers),
            pCommandBuffers: sys::slice_ptr(&buffers).cast()
        });
        ld.synchronized_queue_submit(&[submit], sys::Fence::NULL)
            .context("Failed to submit external ownership barrier")?;
        ld.synchronized_queue_wait_idle()
            .context("Failed to wait for external ownership barrier")?;
    }
    ld.recycle_device_cmd_buffer(cmd);
    Ok(())
}

const fn full_range(aspect_mask: sys::ImageAspect) -> sys::VkImageSubresourceRange {
    sys::VkImageSubresourceRange {
        aspectMask: aspect_mask.bits(),
        baseMipLevel: 0,
        levelCount: 1,
        baseArrayLayer: 0,
        layerCount: 1,
    }
}

/// Acquires ownership from the external queue family into `SHADER_READ_ONLY_OPTIMAL`.
#[cfg(unix)]
fn acquire_from_external(
    ld: &types::LogicalDevice,
    image: sys::Image,
    aspect_mask: sys::ImageAspect,
) -> Result<()> {
    let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::TOP_OF_PIPE.bits(),
        dstStageMask: (sys::PipelineStageFlags2::COMPUTE_SHADER
            | sys::PipelineStageFlags2::FRAGMENT_SHADER)
            .bits(),
        dstAccessMask: sys::AccessFlags2::SHADER_SAMPLED_READ.bits(),
        oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
        newLayout: sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        srcQueueFamilyIndex: sys::VK_QUEUE_FAMILY_EXTERNAL,
        dstQueueFamilyIndex: ld.queue_family,
        image: image.raw(),
        subresourceRange: full_range(aspect_mask)
    });
    submit_ownership_barrier(ld, &barrier)
}

/// Returns ownership to the external queue family; failures only warn (destroy path).
pub(super) fn release_to_external(
    ld: &types::LogicalDevice,
    image: sys::Image,
    aspect_mask: sys::ImageAspect,
) {
    let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
        srcAccessMask: sys::AccessFlags2::SHADER_SAMPLED_READ.bits(),
        dstStageMask: sys::PipelineStageFlags2::BOTTOM_OF_PIPE.bits(),
        oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        newLayout: sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
        srcQueueFamilyIndex: ld.queue_family,
        dstQueueFamilyIndex: sys::VK_QUEUE_FAMILY_EXTERNAL,
        image: image.raw(),
        subresourceRange: full_range(aspect_mask)
    });
    if let Err(error) = submit_ownership_barrier(ld, &barrier) {
        tracing::warn!("external release barrier failed: {error:#}");
    }
}

#[cfg(unix)]
mod dma_buf {
    use super::{
        Context, DeviceHandle, ExternalImageOwner, ExternalTextureDesc, MutexExt, Result,
        RwLockExt, SharedTextureTable, TextureHandle, TextureState, TextureViews,
        acquire_from_external, image_format, plane_aspect, types,
    };
    use crate::backend::vulkan::sys;
    use crate::types::{DmaBufPlane, ExternalFence, ExternalFenceHandle};
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

    const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;

    const fn memory_plane_aspect(index: usize) -> sys::ImageAspect {
        match index {
            0 => sys::ImageAspect::MEMORY_PLANE_0_EXT,
            1 => sys::ImageAspect::MEMORY_PLANE_1_EXT,
            2 => sys::ImageAspect::MEMORY_PLANE_2_EXT,
            _ => sys::ImageAspect::MEMORY_PLANE_3_EXT,
        }
    }

    /// One memory when all planes share an fd; disjoint per-plane memories otherwise.
    pub(super) fn import(
        instance: &sys::Instance,
        (device_handle, ld): (DeviceHandle, &types::SharedLogicalDevice),
        textures: &SharedTextureTable,
        desc: &ExternalTextureDesc<'_>,
        (fds, modifier, memory_planes): (&[OwnedFd], u64, &[DmaBufPlane]),
    ) -> Result<Vec<TextureHandle>> {
        anyhow::ensure!(
            (desc.planes.len()..=4).contains(&memory_planes.len()),
            "dma-buf needs 1..=4 memory planes covering every format plane"
        );
        anyhow::ensure!(
            memory_planes.iter().all(|plane| plane.fd_index < fds.len()),
            "dma-buf plane refers to a missing fd"
        );
        anyhow::ensure!(
            memory_planes.iter().all(|plane| plane.row_pitch > 0),
            "dma-buf plane row_pitch must be non-zero for an explicit DRM modifier layout"
        );
        let first = desc.planes.first().context("external planes are empty")?;
        let first_fd_index = memory_planes.first().map(|plane| plane.fd_index);
        let disjoint = memory_planes
            .iter()
            .any(|plane| Some(plane.fd_index) != first_fd_index);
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
        let mut modifier_info =
            sys::vk_struct!(sys::VkImageDrmFormatModifierExplicitCreateInfoEXT {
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
        let image_info = sys::chain!(sys::vk_struct!(sys::VkImageCreateInfo { flags: flags.bits(), imageType: sys::VkImageType::IMAGE_TYPE_2D, format: format, extent: sys::vk_plain!(sys::VkExtent3D { width: first.width, height: first.height, depth: 1 }), mipLevels: 1, arrayLayers: 1, samples: sys::SampleCount::TYPE_1.bits(), tiling: sys::VkImageTiling::IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, usage: sys::ImageUsage::SAMPLED.bits(), sharingMode: sys::VkSharingMode::SHARING_MODE_EXCLUSIVE, initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED }); &mut external_info, &mut modifier_info, &mut format_list);
        let device = &ld.device;
        let image = unsafe { device.create_image(&image_info) }
            .context("Failed to create external image")?;
        let aspects = (0..desc.planes.len()).fold(sys::ImageAspect::empty(), |mask, index| {
            mask | plane_aspect(index, desc.planes.len())
        });
        let mut owner = unsafe { ExternalImageOwner::new(device.clone(), image, aspects) };

        bind_memory(instance, ld, &mut owner, (fds, memory_planes), disjoint)?;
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
    ) -> Result<()> {
        let device = &ld.device;
        let image = owner.image();
        if !disjoint {
            let requirements = unsafe { device.get_image_memory_requirements(image) };
            let first = memory_planes
                .first()
                .context("dma-buf has no memory planes")?;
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
        let create_info =
            sys::chain!(sys::vk_struct!(sys::VkSemaphoreCreateInfo {  }); &mut type_info);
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
            unsafe { ld.device.wait_semaphores(&wait, FENCE_TIMEOUT_NS) }
                .context("Timed out waiting for the external acquire fence")
        })();
        unsafe { ld.device.destroy_semaphore(semaphore) };
        result
    }

    /// On failure, already-registered planes are discarded.
    fn register_planes(
        ld: &types::SharedLogicalDevice,
        device_handle: DeviceHandle,
        textures: &SharedTextureTable,
        desc: &ExternalTextureDesc<'_>,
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
                super::super::texture::register_bindless(ld, handle, &views, (false, false));
            created.push((handle, views, slots));
        }
        let mut table = textures.write_unpoisoned();
        let handles = created
            .into_iter()
            .zip(desc.planes)
            .map(|((handle, views, slots), plane)| {
                table.entries.insert(
                    handle,
                    TextureState {
                        device_handle,
                        width: plane.width,
                        height: plane.height,
                        format: plane.format,
                        image,
                        memory: sys::DeviceMemory::NULL,
                        views,
                        mip_levels: 1,
                        staging_buffer: None,
                        staging_memory: None,
                        storage_indices: slots.storage,
                        sampled_bindless_index: slots.sampled,
                        current_layout: std::sync::atomic::AtomicI32::new(
                            sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.to_raw(),
                        ),
                        is_storage_image: false,
                        heap_slot: None,
                        external_owner: Some(std::sync::Arc::clone(owner)),
                        debug_name: std::sync::Mutex::new(desc.label.map(str::to_owned)),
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
                .reclaim_texture_slots(handle);
            unsafe { views.destroy_all(&ld.device) };
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::image_format;
    use crate::types::{ExternalPlane, TextureFormat};

    fn planes(formats: &[TextureFormat]) -> Vec<ExternalPlane> {
        formats
            .iter()
            .map(|&format| ExternalPlane {
                width: 4,
                height: 2,
                format,
            })
            .collect()
    }

    #[test]
    fn multiplanar_formats_map_to_vulkan() {
        use crate::backend::vulkan::sys::VkFormat;
        assert_eq!(
            image_format(&planes(&[TextureFormat::R8Unorm, TextureFormat::Rg8Unorm]))
                .expect("nv12"),
            VkFormat::FORMAT_G8_B8R8_2PLANE_420_UNORM
        );
        assert_eq!(
            image_format(&planes(&[
                TextureFormat::R16Unorm,
                TextureFormat::Rg16Unorm
            ]))
            .expect("p010"),
            VkFormat::FORMAT_G16_B16R16_2PLANE_420_UNORM
        );
        assert!(
            image_format(&planes(&[
                TextureFormat::Rg8Unorm,
                TextureFormat::Rgba8Unorm
            ]))
            .is_err()
        );
    }
}

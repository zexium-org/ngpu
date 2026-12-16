//! 外部画像の取り込み。
//!
//! dma-buf（`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` +
//! `VK_EXT_image_drm_format_modifier`）だけを扱う。1 枚の `VkImage` から plane ごとの
//! sampled view を作り、プレーンごとに 1 つのテクスチャ状態として bindless 登録する。

use super::types::{self, ExternalImageOwner, SharedTextureTable, TextureState, TextureViews};
use super::{DeviceHandle, TextureHandle};
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{ExternalHandle, ExternalPlane, ExternalTextureDesc};
use anyhow::{Context, Result};
use ash::vk;
use std::collections::HashMap;

/// 取り込み記述子の画像を取り込み、プレーンごとのテクスチャを返す。
pub(super) fn import(
    instance: &ash::Instance,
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

/// 形式プレーン一覧から、画像全体の `VkFormat` を決める。
fn image_format(planes: &[ExternalPlane]) -> Result<vk::Format> {
    use crate::types::TextureFormat::{R8Unorm, Rg8Unorm};
    let formats = planes.iter().map(|plane| plane.format).collect::<Vec<_>>();
    match formats.as_slice() {
        [single] => Ok(super::utils::format_to_vk(*single)),
        [R8Unorm, Rg8Unorm] => Ok(vk::Format::G8_B8R8_2PLANE_420_UNORM),
        [R8Unorm, R8Unorm, R8Unorm] => Ok(vk::Format::G8_B8_R8_3PLANE_420_UNORM),
        other => anyhow::bail!("unsupported external plane formats: {other:?}"),
    }
}

/// plane `index` の aspect。単一プレーン画像は COLOR。
const fn plane_aspect(index: usize, plane_count: usize) -> vk::ImageAspectFlags {
    match (plane_count, index) {
        (1, _) => vk::ImageAspectFlags::COLOR,
        (_, 0) => vk::ImageAspectFlags::PLANE_0,
        (_, 1) => vk::ImageAspectFlags::PLANE_1,
        _ => vk::ImageAspectFlags::PLANE_2,
    }
}

/// 所有権移譲 barrier を 1 回だけ submit し、完了を待つ。
fn submit_ownership_barrier(
    ld: &types::LogicalDevice,
    barrier: &vk::ImageMemoryBarrier2<'_>,
) -> Result<()> {
    let cmd = ld.acquire_device_cmd_buffer()?;
    let dependency =
        vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(barrier));
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        ld.device.begin_command_buffer(cmd, &begin)?;
        ld.device.cmd_pipeline_barrier2(cmd, &dependency);
        ld.device.end_command_buffer(cmd)?;
        let buffers = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&buffers);
        ld.synchronized_queue_submit(&[submit], vk::Fence::null())
            .context("Failed to submit external ownership barrier")?;
        ld.synchronized_queue_wait_idle()
            .context("Failed to wait for external ownership barrier")?;
    }
    ld.recycle_device_cmd_buffer(cmd);
    Ok(())
}

const fn full_range(aspect_mask: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// 外部キューファミリから graphics キューへ所有権を取得し、`SHADER_READ_ONLY_OPTIMAL` にする。
fn acquire_from_external(
    ld: &types::LogicalDevice,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
) -> Result<()> {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
        .dst_stage_mask(
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
        )
        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
        .dst_queue_family_index(ld.queue_family)
        .image(image)
        .subresource_range(full_range(aspect_mask));
    submit_ownership_barrier(ld, &barrier)
}

/// graphics キューから外部キューファミリへ所有権を返す。
///
/// 同一キューの先行作業の後に実行される。失敗は警告に留める（破棄経路で呼ばれるため）。
pub(super) fn release_to_external(
    ld: &types::LogicalDevice,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
        .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(ld.queue_family)
        .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
        .image(image)
        .subresource_range(full_range(aspect_mask));
    if let Err(error) = submit_ownership_barrier(ld, &barrier) {
        tracing::warn!("external release barrier failed: {error:#}");
    }
}

#[cfg(unix)]
mod dma_buf {
    use super::{
        Context, DeviceHandle, ExternalImageOwner, ExternalTextureDesc, MutexExt, Result,
        RwLockExt, SharedTextureTable, TextureHandle, TextureState, TextureViews,
        acquire_from_external, image_format, plane_aspect, types, vk,
    };
    use crate::types::{DmaBufPlane, ExternalFence, ExternalFenceHandle};
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

    const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;

    /// plane `index` の memory plane aspect（DRM format modifier 画像用）。
    const fn memory_plane_aspect(index: usize) -> vk::ImageAspectFlags {
        match index {
            0 => vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
            1 => vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
            2 => vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
            _ => vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
        }
    }

    /// dma-buf を `VkImage` へ取り込み、plane ごとの状態を登録する。
    ///
    /// 全メモリプレーンが同一 fd なら 1 メモリ、異なる fd を含むなら disjoint 画像として
    /// メモリプレーンごとに確保する。
    pub(super) fn import(
        instance: &ash::Instance,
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
            .map(|plane| vk::SubresourceLayout {
                offset: plane.offset,
                size: 0,
                row_pitch: plane.row_pitch,
                array_pitch: 0,
                depth_pitch: 0,
            })
            .collect::<Vec<_>>();

        let mut external_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut modifier_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(modifier)
            .plane_layouts(&plane_layouts);
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&plane_formats);
        let mut flags = vk::ImageCreateFlags::empty();
        if desc.planes.len() > 1 {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        if disjoint {
            flags |= vk::ImageCreateFlags::DISJOINT;
        }
        let image_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: first.width,
                height: first.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_info)
            .push_next(&mut modifier_info)
            .push_next(&mut format_list);
        let device = &ld.device;
        let image = unsafe { device.create_image(&image_info, None) }
            .context("Failed to create external image")?;
        let aspects = (0..desc.planes.len()).fold(vk::ImageAspectFlags::empty(), |mask, index| {
            mask | plane_aspect(index, desc.planes.len())
        });
        let mut owner = unsafe { ExternalImageOwner::new(device.clone(), image, aspects) };

        bind_memory(instance, ld, &mut owner, (fds, memory_planes), disjoint)?;
        let owner = std::sync::Arc::new(owner);

        if let Some(fence) = desc.acquire {
            wait_acquire_fence(instance, ld, fence)?;
        }
        let handles = register_planes(ld, device_handle, textures, desc, image, &owner)?;
        acquire_from_external(ld, image, aspects)?;
        tracing::debug!(
            "Imported dma-buf {}x{} planes={} disjoint={disjoint} modifier={modifier:#x}",
            first.width,
            first.height,
            desc.planes.len()
        );
        Ok(handles)
    }

    /// `plane` が参照する fd を返す。範囲外なら [`Err`]。
    fn plane_fd<'a>(fds: &'a [OwnedFd], plane: &DmaBufPlane) -> Result<&'a OwnedFd> {
        fds.get(plane.fd_index)
            .context("dma-buf plane refers to a missing fd")
    }

    /// 画像へメモリを束縛する。非 disjoint は専用 1 メモリ、disjoint はメモリプレーンごと。
    fn bind_memory(
        instance: &ash::Instance,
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
            let mut plane_info =
                vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect(aspect);
            let info = vk::ImageMemoryRequirementsInfo2::default()
                .image(image)
                .push_next(&mut plane_info);
            let mut requirements = vk::MemoryRequirements2::default();
            unsafe { device.get_image_memory_requirements2(&info, &mut requirements) };
            let memory = import_memory(
                instance,
                ld,
                plane_fd(fds, plane)?,
                requirements.memory_requirements,
                None,
            )?;
            owner.push_memory(memory);
        }
        let mut plane_infos = (0..memory_planes.len())
            .map(|index| {
                vk::BindImagePlaneMemoryInfo::default().plane_aspect(memory_plane_aspect(index))
            })
            .collect::<Vec<_>>();
        let binds = plane_infos
            .iter_mut()
            .zip(owner.memories())
            .map(|(plane_info, &memory)| {
                vk::BindImageMemoryInfo::default()
                    .image(image)
                    .memory(memory)
                    .push_next(plane_info)
            })
            .collect::<Vec<_>>();
        unsafe { device.bind_image_memory2(&binds) }
            .context("Failed to bind disjoint external image memory")
    }

    /// `fd` を複製してメモリとして取り込む。`dedicated` があれば専用確保にする。
    ///
    /// 所有権: 複製した fd は `vkAllocateMemory` の成功時に Vulkan が所有し、失敗時は本関数が
    /// 閉じる。元の `fd` は呼び出し側に残る。
    fn import_memory(
        instance: &ash::Instance,
        ld: &types::LogicalDevice,
        fd: &OwnedFd,
        requirements: vk::MemoryRequirements,
        dedicated: Option<vk::Image>,
    ) -> Result<vk::DeviceMemory> {
        let duplicate = fd.try_clone().context("Failed to duplicate dma-buf fd")?;
        let fd_loader = ash::khr::external_memory_fd::Device::new(instance, &ld.device);
        let mut fd_props = vk::MemoryFdPropertiesKHR::default();
        unsafe {
            fd_loader.get_memory_fd_properties(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                duplicate.as_raw_fd(),
                &mut fd_props,
            )
        }
        .context("Failed to query dma-buf memory properties")?;
        let type_bits = requirements.memory_type_bits & fd_props.memory_type_bits;
        let memory_type = [
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        ]
        .into_iter()
        .find_map(|flags| {
            super::super::utils::find_memory_type(instance, ld.physical_device, type_bits, flags)
        })
        .context("No memory type fits the dma-buf")?;

        let raw_fd = duplicate.into_raw_fd();
        let mut import_info = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(raw_fd);
        let mut dedicated_info =
            vk::MemoryDedicatedAllocateInfo::default().image(dedicated.unwrap_or_default());
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut import_info);
        if dedicated.is_some() {
            alloc_info = alloc_info.push_next(&mut dedicated_info);
        }
        unsafe { ld.device.allocate_memory(&alloc_info, None) }.map_err(|error| {
            drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
            anyhow::Error::new(error).context("Failed to import dma-buf memory")
        })
    }

    /// opaque fd の timeline semaphore を取り込み、`fence.value` への到達をホストで待つ。
    ///
    /// 所有権: fd は複製して取り込み、Vulkan が semaphore 破棄時に閉じる。失敗時は本関数が閉じる。
    fn wait_acquire_fence(
        instance: &ash::Instance,
        ld: &types::LogicalDevice,
        fence: &ExternalFence,
    ) -> Result<()> {
        let ExternalFenceHandle::OpaqueFd(fd) = &fence.handle else {
            anyhow::bail!("Vulkan imports opaque-fd timeline semaphores only");
        };
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let semaphore = unsafe { ld.device.create_semaphore(&create_info, None) }
            .context("Failed to create import semaphore")?;
        let result = (|| -> Result<()> {
            let duplicate = fd.try_clone().context("Failed to duplicate semaphore fd")?;
            let loader = ash::khr::external_semaphore_fd::Device::new(instance, &ld.device);
            let raw_fd = duplicate.into_raw_fd();
            let import = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
                .fd(raw_fd);
            unsafe { loader.import_semaphore_fd(&import) }.map_err(|error| {
                drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
                anyhow::Error::new(error).context("Failed to import semaphore fd")
            })?;
            let semaphores = [semaphore];
            let values = [fence.value];
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            unsafe { ld.device.wait_semaphores(&wait, FENCE_TIMEOUT_NS) }
                .context("Timed out waiting for the external acquire fence")
        })();
        unsafe { ld.device.destroy_semaphore(semaphore, None) };
        result
    }

    /// plane view を作り、bindless 登録してテクスチャ状態を挿入する。失敗時は作成済みを破棄する。
    fn register_planes(
        ld: &types::SharedLogicalDevice,
        device_handle: DeviceHandle,
        textures: &SharedTextureTable,
        desc: &ExternalTextureDesc<'_>,
        image: vk::Image,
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
                        memory: vk::DeviceMemory::null(),
                        views,
                        mip_levels: 1,
                        staging_buffer: None,
                        staging_memory: None,
                        storage_indices: slots.storage,
                        sampled_bindless_index: slots.sampled,
                        current_layout: std::sync::atomic::AtomicI32::new(
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw(),
                        ),
                        is_storage_image: false,
                        transient_heap_suballoc: false,
                        external_owner: Some(std::sync::Arc::clone(owner)),
                        debug_name: std::sync::Mutex::new(desc.label.map(str::to_owned)),
                    },
                );
                handle
            })
            .collect();
        Ok(handles)
    }

    /// 登録途中で失敗した plane の view とスロットを破棄する（GPU 未使用）。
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

//! Texture management logic.

use super::image_heap::{ClassKey, Slot};
use super::types::{self, SharedTextureTable, TextureState};
use super::utils::{
    create_view_2d_mips, find_memory_type, format_to_vk, with_buffer_sharing, with_image_sharing,
};
use super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::backend::{TextureExtent, TextureRegion};
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::Mutex;

/// `TextureKind` と `TextureFlags` から Vulkan 画像使用フラグを導出する。
fn image_usage(access: TextureKind, flags: TextureFlags) -> sys::ImageUsage {
    let mut usage = sys::ImageUsage::TRANSFER_DST
        | match access {
            TextureKind::Interpolated => sys::ImageUsage::SAMPLED,
            TextureKind::Direct => sys::ImageUsage::STORAGE,
            TextureKind::DirectInterpolated => sys::ImageUsage::STORAGE | sys::ImageUsage::SAMPLED,
        };
    if flags.contains(TextureFlags::RENDER_TARGET) {
        usage |= sys::ImageUsage::COLOR_ATTACHMENT;
    }
    if flags.contains(TextureFlags::COPY_SRC) {
        usage |= sys::ImageUsage::TRANSFER_SRC;
    }
    usage
}

/// 画像のメモリ置き場。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Placement {
    /// 画像ごとに専用の `VkDeviceMemory` を確保する。
    Dedicated,
    /// 要件が等しい画像で共有するヒープのスロットへ配置する（[`super::image_heap`]）。
    Heap,
}

/// `DEVICE_LOCAL` メモリを確保する。失敗時は `Oversubscribed` を発行する。
fn allocate_texture_memory(
    ld: &types::LogicalDevice,
    size: u64,
    memory_type: u32,
) -> Result<sys::DeviceMemory> {
    allocate_texture_memory_quiet(ld, size, memory_type).inspect_err(|_e| {
        crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
            reason: crate::signal::OversubscribedReason::TextureHeap,
            size_hint: size,
        });
    })
}

/// シグナルを発行しない確保。ヒープ経路は失敗時に小さいブロックで再試行するため、
/// `Oversubscribed` は最終的に失敗したときに呼び出し側が一度だけ発行する。
fn allocate_texture_memory_quiet(
    ld: &types::LogicalDevice,
    size: u64,
    memory_type: u32,
) -> Result<sys::DeviceMemory> {
    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: size,
        memoryTypeIndex: memory_type
    });
    unsafe { ld.device.allocate_memory(&alloc_info) }.context("Failed to allocate texture memory")
}

/// `image` を `placement` に従ってメモリへ束縛する。戻り値の `Slot` は `Heap` のときだけ `Some`。
fn bind_image_memory(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    image: sys::Image,
    placement: Placement,
) -> Result<(sys::DeviceMemory, Option<Slot>)> {
    let mem_reqs = unsafe { ld.device.get_image_memory_requirements(image) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_reqs.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .context("Failed to find memory type for texture")?;
    match placement {
        Placement::Dedicated => {
            let memory = allocate_texture_memory(ld, mem_reqs.size, memory_type)?;
            if let Err(error) = unsafe { ld.device.bind_image_memory(image, memory, 0) } {
                ld.image_heaps.release_memory(&ld.device, memory, None);
                return Err(anyhow::Error::from(error).context("Failed to bind texture memory"));
            }
            Ok((memory, None))
        }
        Placement::Heap => {
            let key = ClassKey::new(memory_type, mem_reqs.size, mem_reqs.alignment);
            let placed = ld
                .image_heaps
                .acquire(key, |bytes| {
                    allocate_texture_memory_quiet(ld, bytes, memory_type)
                })
                .inspect_err(|_e| {
                    crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                        reason: crate::signal::OversubscribedReason::TextureHeap,
                        size_hint: mem_reqs.size,
                    });
                })?;
            if let Err(error) = unsafe {
                ld.device
                    .bind_image_memory(image, placed.memory, placed.offset)
            } {
                ld.image_heaps
                    .release_memory(&ld.device, placed.memory, Some(placed.slot));
                return Err(anyhow::Error::from(error).context("Failed to bind texture memory"));
            }
            Ok((placed.memory, Some(placed.slot)))
        }
    }
}

/// 2D 画像を生成し `DEVICE_LOCAL` メモリへ束縛する。束縛に失敗した場合は画像を破棄する。
fn create_image_with_memory(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    (extent, format, usage): (TextureExtent, TextureFormat, sys::ImageUsage),
    placement: Placement,
) -> Result<(sys::Image, sys::DeviceMemory, Option<Slot>)> {
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        sys::vk_struct!(sys::VkImageCreateInfo {
            imageType: sys::VkImageType::IMAGE_TYPE_2D,
            format: format_to_vk(format),
            extent: sys::vk_plain!(sys::VkExtent3D {
                width: extent.width,
                height: extent.height,
                depth: 1
            }),
            mipLevels: extent.mip_levels,
            arrayLayers: 1,
            samples: sys::SampleCount::TYPE_1.bits(),
            tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
            usage: usage.bits(),
            initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        }),
        qf.as_ref(),
    );
    let image =
        unsafe { ld.device.create_image(&image_info) }.context("Failed to create texture image")?;
    match bind_image_memory(instance, ld, image, placement) {
        Ok((memory, slot)) => Ok((image, memory, slot)),
        Err(error) => {
            unsafe { ld.device.destroy_image(image) };
            Err(error)
        }
    }
}

/// bindless テーブルの `index` スロットへ画像ビューを書き込む。
fn write_bindless_image(
    ld: &types::LogicalDevice,
    descriptor_set: sys::DescriptorSet,
    view: sys::ImageView,
    index: u32,
    (binding, descriptor_type, image_layout): (u32, sys::VkDescriptorType, sys::VkImageLayout),
) {
    let image_info = sys::vk_plain!(sys::VkDescriptorImageInfo {
        imageView: view.raw(),
        imageLayout: image_layout
    });
    let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
        dstSet: descriptor_set.raw(),
        dstBinding: binding,
        dstArrayElement: index,
        descriptorType: descriptor_type,
        descriptorCount: sys::slice_len(std::slice::from_ref(&image_info)),
        pImageInfo: sys::slice_ptr(std::slice::from_ref(&image_info))
    });
    unsafe {
        ld.device
            .update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// 画像ビュー一式を生成する。`sampled` は全ミップ、`storage[mip]` は 1 ミップを覆う。
///
/// `storage` ビューは `with_storage` のときだけ生成する。途中で失敗した場合は生成済みを破棄する。
pub(super) fn create_texture_views(
    device: &sys::Device,
    image: sys::Image,
    format: sys::VkFormat,
    (mip_levels, with_storage): (u32, bool),
    label: &str,
) -> Result<types::TextureViews> {
    let sampled = create_view_2d_mips(
        device,
        image,
        format,
        sys::ImageAspect::COLOR,
        (0, sys::VK_REMAINING_MIP_LEVELS),
        label,
    )?;
    let mut views = types::TextureViews {
        sampled,
        storage: Vec::new(),
    };
    if !with_storage {
        return Ok(views);
    }
    for mip_level in 0..mip_levels {
        match create_view_2d_mips(
            device,
            image,
            format,
            sys::ImageAspect::COLOR,
            (mip_level, 1),
            label,
        ) {
            Ok(view) => views.storage.push(view),
            Err(error) => {
                unsafe { views.destroy_all(device) };
                return Err(error);
            }
        }
    }
    Ok(views)
}

/// bindless レジストリへテクスチャを登録し、ディスクリプタを書き込む。
///
/// storage 画像は ミップごとに UAV スロット（GENERAL）を持つ。sampled スロットは
/// sampled 専用画像（`SHADER_READ_ONLY_OPTIMAL`）とデュアルアクセス画像（GENERAL）が持つ。
pub(super) fn register_bindless(
    ld: &types::LogicalDevice,
    handle: TextureHandle,
    views: &types::TextureViews,
    (is_storage, is_dual_access): (bool, bool),
) -> types::TextureSlots {
    let write = |view: sys::ImageView,
                 index: u32,
                 binding: (u32, sys::VkDescriptorType, sys::VkImageLayout)| {
        if let Some(descriptor_set) = ld.bindless_descriptor_set {
            write_bindless_image(ld, descriptor_set, view, index, binding);
        }
    };
    let mut slots = types::TextureSlots::default();
    if is_storage {
        for &view in &views.storage {
            let index = ld.resource_registry.register_storage_texture(handle);
            write(
                view,
                index,
                (
                    types::bindless_bindings::STORAGE_IMAGES,
                    sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
                ),
            );
            slots.storage.push(index);
        }
    }
    if !is_storage || is_dual_access {
        let layout = if is_storage {
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        } else {
            sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        let index = ld.resource_registry.register_sampled_texture(handle);
        write(
            views.sampled,
            index,
            (
                types::bindless_bindings::SAMPLED_IMAGES,
                sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                layout,
            ),
        );
        slots.sampled = Some(index);
    }
    tracing::trace!(
        "Registered texture {} at bindless slots (sampled={:?}, storage={:?})",
        handle,
        slots.sampled,
        slots.storage
    );
    slots
}

/// Create a texture with the given extent (including mip levels), format, access pattern, and
/// `(flags, memory placement)`.
#[expect(clippy::too_many_arguments)]
pub(super) fn create(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    extent: TextureExtent,
    format: TextureFormat,
    access: TextureKind,
    (flags, placement): (TextureFlags, Placement),
) -> Result<TextureHandle> {
    extent.validate()?;
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let (image, memory, heap_slot) = create_image_with_memory(
        instance,
        logical_device,
        (extent, format, image_usage(access, flags)),
        placement,
    )?;

    let is_storage_image = matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    );
    let is_dual_access = matches!(access, TextureKind::DirectInterpolated);

    let views = match create_texture_views(
        &logical_device.device,
        image,
        format_to_vk(format),
        (extent.mip_levels, is_storage_image),
        "texture",
    ) {
        Ok(views) => views,
        Err(error) => {
            unsafe { logical_device.device.destroy_image(image) };
            logical_device
                .image_heaps
                .release_memory(&logical_device.device, memory, heap_slot);
            return Err(error);
        }
    };

    let handle = textures.write_unpoisoned().alloc_handle();

    let slots = register_bindless(
        logical_device,
        handle,
        &views,
        (is_storage_image, is_dual_access),
    );

    let initial_layout = if is_storage_image {
        if let Err(error) = transition_image_layout(
            logical_device,
            image,
            sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
        ) {
            // テクスチャはまだテーブル未挿入でハンドル未公開。bindless スロットを
            // 回収してから view → image → メモリ（ヒープスロット含む）の順に破棄し、
            // views 生成失敗時と同じく何も残さない。
            logical_device
                .descriptors
                .lock_unpoisoned()
                .reclaim_texture_slots(handle);
            unsafe {
                views.destroy_all(&logical_device.device);
                logical_device.device.destroy_image(image);
            }
            logical_device
                .image_heaps
                .release_memory(&logical_device.device, memory, heap_slot);
            return Err(error);
        }
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
    } else {
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
    };
    textures.write_unpoisoned().entries.insert(
        handle,
        TextureState {
            device_handle,
            width: extent.width,
            height: extent.height,
            format,
            image,
            memory,
            views,
            mip_levels: extent.mip_levels,
            staging_buffer: None,
            staging_memory: None,
            storage_indices: slots.storage,
            sampled_bindless_index: slots.sampled,
            current_layout: std::sync::atomic::AtomicI32::new(initial_layout.to_raw()),
            is_storage_image,
            heap_slot,
            external_owner: None,
            debug_name: Mutex::new(None),
        },
    );

    tracing::debug!(
        "Created texture {}x{} mips={} (handle={})",
        extent.width,
        extent.height,
        extent.mip_levels,
        handle
    );
    Ok(handle)
}

/// `data` を保持するホスト可視ステージングバッファを生成する。
/// 戻り値の buffer / memory は呼び出し側が破棄責任を持つ。
fn create_staging_with_data(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    data: &[u8],
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let size = data.len() as u64;
    let qf = ld.concurrent_queue_families();
    let info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: sys::BufferUsage::TRANSFER_SRC.bits()
        }),
        qf.as_ref(),
    );
    let buffer =
        unsafe { ld.device.create_buffer(&info) }.context("Failed to create staging buffer")?;
    let reqs = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        reqs.memoryTypeBits,
        sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
    )
    .context("Failed to find memory type for staging buffer")?;
    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: reqs.size,
        memoryTypeIndex: memory_type
    });
    let memory = unsafe { ld.device.allocate_memory(&alloc_info) }
        .context("Failed to allocate staging memory")?;
    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
        .context("Failed to bind staging memory")?;
    unsafe {
        let ptr = ld
            .map_memory2(memory, 0, size)
            .context("Failed to map staging memory")?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
        ld.unmap_memory2(memory)
            .context("Failed to unmap staging memory")?;
    }
    Ok((buffer, memory))
}

/// `old_layout` から `new_layout` への単一ミップ・単一レイヤの画像バリアを記録する。
fn record_image_barrier(
    ld: &types::LogicalDevice,
    cmd: sys::CommandBuffer,
    image: sys::Image,
    (old_layout, new_layout): (sys::VkImageLayout, sys::VkImageLayout),
    (src_stage, src_access): (sys::PipelineStageFlags2, sys::AccessFlags2),
    (dst_stage, dst_access): (sys::PipelineStageFlags2, sys::AccessFlags2),
) {
    let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
        srcStageMask: src_stage.bits(),
        srcAccessMask: src_access.bits(),
        dstStageMask: dst_stage.bits(),
        dstAccessMask: dst_access.bits(),
        oldLayout: old_layout,
        newLayout: new_layout,
        image: image.raw(),
        subresourceRange: TextureState::full_range()
    });
    let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
        imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
        pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
    });
    unsafe {
        crate::backend::vulkan::utils::log_failed(
            ld.device.cmd_pipeline_barrier2(cmd, &dep_info),
            "cmd_pipeline_barrier2",
        );
    };
}

/// 直前レイアウトに対応する書き込み前ステージ/アクセスを返す。
fn pre_transfer_sync(
    old_layout: sys::VkImageLayout,
) -> (sys::PipelineStageFlags2, sys::AccessFlags2) {
    match old_layout {
        sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => (
            sys::PipelineStageFlags2::FRAGMENT_SHADER | sys::PipelineStageFlags2::COMPUTE_SHADER,
            sys::AccessFlags2::SHADER_READ,
        ),
        sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (
            sys::PipelineStageFlags2::TRANSFER,
            sys::AccessFlags2::TRANSFER_WRITE,
        ),
        _ => (
            sys::PipelineStageFlags2::TOP_OF_PIPE,
            sys::AccessFlags2::empty(),
        ),
    }
}

/// Copy of `region` from a tightly packed staging buffer (offset 0) into a colour image.
fn buffer_image_copy(region: &TextureRegion) -> sys::VkBufferImageCopy {
    sys::vk_plain!(sys::VkBufferImageCopy {
        bufferOffset: 0,
        bufferRowLength: 0,
        bufferImageHeight: 0,
        imageSubresource: sys::VkImageSubresourceLayers {
            aspectMask: sys::ImageAspect::COLOR.bits(),
            mipLevel: region.mip_level,
            baseArrayLayer: 0,
            layerCount: 1
        },
        imageOffset: sys::VkOffset3D {
            x: region.x.cast_signed(),
            y: region.y.cast_signed(),
            z: 0
        },
        imageExtent: sys::vk_plain!(sys::VkExtent3D {
            width: region.width,
            height: region.height,
            depth: 1
        })
    })
}

/// ステージングから画像領域へのコピーと前後バリアを記録済みコマンドバッファへ追加する。
fn record_region_upload(
    ld: &types::LogicalDevice,
    cmd: sys::CommandBuffer,
    staging: sys::Buffer,
    image: sys::Image,
    (old_layout, settled_layout): (sys::VkImageLayout, sys::VkImageLayout),
    region: &TextureRegion,
) {
    let shader_stages =
        sys::PipelineStageFlags2::FRAGMENT_SHADER | sys::PipelineStageFlags2::COMPUTE_SHADER;
    record_image_barrier(
        ld,
        cmd,
        image,
        (
            old_layout,
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        ),
        pre_transfer_sync(old_layout),
        (
            sys::PipelineStageFlags2::TRANSFER,
            sys::AccessFlags2::TRANSFER_WRITE,
        ),
    );
    let copy = buffer_image_copy(region);
    unsafe {
        ld.device.cmd_copy_buffer_to_image(
            cmd,
            staging,
            image,
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &[copy],
        );
    }
    record_image_barrier(
        ld,
        cmd,
        image,
        (
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            settled_layout,
        ),
        (
            sys::PipelineStageFlags2::TRANSFER,
            sys::AccessFlags2::TRANSFER_WRITE,
        ),
        (shader_stages, sys::AccessFlags2::SHADER_READ),
    );
}

/// Write data to a subregion of one mip level of a texture.
pub(super) fn write_region(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
    region: TextureRegion,
    data: &[u8],
) -> Result<()> {
    let (device_handle, image, old_layout, settled_layout) = {
        let guard = textures.read_unpoisoned();
        let texture = guard
            .entries
            .get(&texture_handle)
            .context("Invalid texture handle")?;
        let (mip_width, mip_height) = texture
            .mip_extent(region.mip_level)
            .context("write_region: mip_level out of range")?;
        if region.x + region.width > mip_width || region.y + region.height > mip_height {
            anyhow::bail!(
                "Region out of bounds: {}x{} at ({},{}) exceeds {mip_width}x{mip_height} mip {}",
                region.width,
                region.height,
                region.x,
                region.y,
                region.mip_level
            );
        }
        let expected_size =
            (region.width * region.height * texture.format.bytes_per_pixel()) as usize;
        if data.len() != expected_size {
            anyhow::bail!(
                "Data size mismatch: expected {} bytes, got {}",
                expected_size,
                data.len()
            );
        }
        let target = (
            texture.device_handle,
            texture.image,
            texture.image_layout(),
            texture.settled_shader_read_layout(),
        );
        drop(guard);
        target
    };

    let ld = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let (staging_buffer, staging_memory) = create_staging_with_data(instance, ld, data)?;
    let cmd_buffer = ld.acquire_device_cmd_buffer()?;
    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });

    unsafe {
        ld.device
            .begin_command_buffer(cmd_buffer, &begin_info)
            .context("Failed to begin command buffer")?;
    }
    record_region_upload(
        ld,
        cmd_buffer,
        staging_buffer,
        image,
        (old_layout, settled_layout),
        &region,
    );
    unsafe {
        ld.device
            .end_command_buffer(cmd_buffer)
            .context("Failed to end command buffer")?;
        let cmd_buffers = [cmd_buffer];
        let submit_info = sys::vk_struct!(sys::VkSubmitInfo {
            commandBufferCount: sys::slice_len(&cmd_buffers),
            pCommandBuffers: sys::slice_ptr(&cmd_buffers).cast()
        });
        ld.synchronized_queue_submit(&[submit_info], sys::Fence::NULL)
            .context("Failed to submit command buffer")?;
        ld.synchronized_queue_wait_idle()
            .context("Failed to wait for queue")?;
        ld.recycle_device_cmd_buffer(cmd_buffer);
        ld.device.destroy_buffer(staging_buffer);
        ld.device.free_memory(staging_memory);
    }

    if let Some(tex) = textures.read_unpoisoned().entries.get(&texture_handle) {
        tex.set_image_layout(settled_layout);
    }

    tracing::debug!(
        "Wrote {}x{} region at ({},{}) mip {} to texture ({} bytes)",
        region.width,
        region.height,
        region.x,
        region.y,
        region.mip_level,
        data.len()
    );
    Ok(())
}

/// Record copy from a texture into a withdraw-staging staging buffer.
pub(super) fn record_copy_texture_to_readback(
    cmd: sys::CommandBuffer,
    logical_device: &types::SharedLogicalDevice,
    textures: &SharedTextureTable,
    staging_buffer: sys::Buffer,
    src: TextureHandle,
    layout: crate::backend::TextureCopyFootprint,
) -> Result<()> {
    let (image, old_layout) = {
        let guard = textures.read_unpoisoned();
        let texture = guard
            .entries
            .get(&src)
            .context("CopyTextureToReadback: src texture not found")?;
        texture
            .mip_extent(layout.mip_level)
            .context("CopyTextureToReadback: mip_level out of range")?;
        let found = (texture.image, texture.image_layout());
        drop(guard);
        found
    };
    unsafe {
        let (src_stage, src_access) = match old_layout {
            sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => (
                sys::PipelineStageFlags2::FRAGMENT_SHADER
                    | sys::PipelineStageFlags2::COMPUTE_SHADER,
                sys::AccessFlags2::SHADER_READ,
            ),
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (
                sys::PipelineStageFlags2::TRANSFER,
                sys::AccessFlags2::TRANSFER_WRITE,
            ),
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL => (
                sys::PipelineStageFlags2::COMPUTE_SHADER,
                sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::SHADER_READ,
            ),
            _ => (
                sys::PipelineStageFlags2::TOP_OF_PIPE,
                sys::AccessFlags2::empty(),
            ),
        };
        let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: src_stage.bits(),
            srcAccessMask: src_access.bits(),
            dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
            dstAccessMask: sys::AccessFlags2::TRANSFER_READ.bits(),
            oldLayout: old_layout,
            newLayout: sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            image: image.raw(),
            subresourceRange: TextureState::full_range()
        });
        let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
        });
        logical_device
            .device
            .cmd_pipeline_barrier2(cmd, &dep_info)?;

        let region = sys::vk_plain!(sys::VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: sys::VkImageSubresourceLayers {
                aspectMask: sys::ImageAspect::COLOR.bits(),
                mipLevel: layout.mip_level,
                baseArrayLayer: 0,
                layerCount: 1
            },
            imageOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: sys::vk_plain!(sys::VkExtent3D {
                width: layout.width,
                height: layout.height,
                depth: 1
            })
        });
        logical_device.device.cmd_copy_image_to_buffer(
            cmd,
            image,
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            staging_buffer,
            std::slice::from_ref(&region),
        );

        let restore_barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
            srcAccessMask: sys::AccessFlags2::TRANSFER_READ.bits(),
            dstStageMask: sys::PipelineStageFlags2::COMPUTE_SHADER.bits(),
            dstAccessMask: (sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::SHADER_READ)
                .bits(),
            oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            newLayout: old_layout,
            image: image.raw(),
            subresourceRange: TextureState::full_range()
        });
        let restore_dep = sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&restore_barrier)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&restore_barrier))
        });
        logical_device
            .device
            .cmd_pipeline_barrier2(cmd, &restore_dep)?;
    }

    if let Some(tex) = textures.read_unpoisoned().entries.get(&src) {
        tex.set_image_layout(old_layout);
    }
    Ok(())
}

/// Destroy a texture, unregistering it from bindless and cleaning up GPU resources.
pub(super) fn destroy(
    state: &super::types::VulkanState,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
) {
    let texture = {
        let mut textures = textures.write_unpoisoned();
        textures.entries.remove(&texture_handle)
    };
    if let Some(mut texture) = texture
        && let Some(logical_device) = devices.get(&texture.device_handle)
    {
        let ctx_h = super::context::destroy_attribution_context(state, texture.device_handle);
        let base = super::context::reclamation_requirements(state, texture.device_handle, ctx_h);
        let requirements = {
            let registry = logical_device.descriptors.lock_unpoisoned();
            registry.bindless_retirement_requirements_for_texture(texture_handle, base)
        };
        let deletion = match texture.external_owner.take() {
            Some(owner) => {
                if std::sync::Arc::strong_count(&owner) == 1 {
                    super::external::release_to_external(
                        logical_device,
                        texture.image,
                        owner.aspects(),
                    );
                }
                types::PendingDeletion::ExternalTexture {
                    texture_handle,
                    views: texture.views,
                    owner,
                }
            }
            None => types::PendingDeletion::Texture {
                texture_handle,
                image: texture.image,
                views: texture.views,
                memory: texture.memory,
                heap_slot: texture.heap_slot,
                staging_buffer: texture.staging_buffer,
                staging_memory: texture.staging_memory,
            },
        };
        logical_device
            .deletion_queue
            .lock_unpoisoned()
            .queue(requirements, deletion);
    }
}

/// Transition an image between layouts using a one-shot command buffer.
pub(super) fn transition_image_layout(
    logical_device: &types::LogicalDevice,
    image: sys::Image,
    old_layout: sys::VkImageLayout,
    new_layout: sys::VkImageLayout,
) -> Result<()> {
    let cmd = logical_device.acquire_device_cmd_buffer()?;

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });

    unsafe {
        logical_device
            .device
            .begin_command_buffer(cmd, &begin_info)
            .context("Failed to begin command buffer")?;

        let (src_stage, src_access) = match old_layout {
            sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED => (
                sys::PipelineStageFlags2::TOP_OF_PIPE,
                sys::AccessFlags2::empty(),
            ),
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL => (
                sys::PipelineStageFlags2::COMPUTE_SHADER,
                sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::SHADER_READ,
            ),
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (
                sys::PipelineStageFlags2::TRANSFER,
                sys::AccessFlags2::TRANSFER_READ,
            ),
            _ => (
                sys::PipelineStageFlags2::ALL_COMMANDS,
                sys::AccessFlags2::MEMORY_WRITE | sys::AccessFlags2::MEMORY_READ,
            ),
        };

        let (dst_stage, dst_access) = match new_layout {
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL => (
                sys::PipelineStageFlags2::COMPUTE_SHADER,
                sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::SHADER_READ,
            ),
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (
                sys::PipelineStageFlags2::TRANSFER,
                sys::AccessFlags2::TRANSFER_READ,
            ),
            _ => (
                sys::PipelineStageFlags2::ALL_COMMANDS,
                sys::AccessFlags2::MEMORY_WRITE | sys::AccessFlags2::MEMORY_READ,
            ),
        };

        let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: src_stage.bits(),
            srcAccessMask: src_access.bits(),
            dstStageMask: dst_stage.bits(),
            dstAccessMask: dst_access.bits(),
            oldLayout: old_layout,
            newLayout: new_layout,
            image: image.raw(),
            subresourceRange: TextureState::full_range()
        });

        let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
        });
        logical_device
            .device
            .cmd_pipeline_barrier2(cmd, &dep_info)?;

        logical_device
            .device
            .end_command_buffer(cmd)
            .context("Failed to end command buffer")?;

        let cmd_buffers_arr = [cmd];
        let submit_info = sys::vk_struct!(sys::VkSubmitInfo {
            commandBufferCount: sys::slice_len(&cmd_buffers_arr),
            pCommandBuffers: sys::slice_ptr(&cmd_buffers_arr).cast()
        });
        let sub = logical_device.synchronized_queue_submit(&[submit_info], sys::Fence::NULL);
        sub.context("Failed to submit layout transition")?;
        let wait = logical_device.synchronized_queue_wait_idle();
        wait.context("Failed to wait for layout transition")?;

        logical_device.recycle_device_cmd_buffer(cmd);
    }

    Ok(())
}

/// Host-visible staging for a batched texture upload (see compute submit path).
///
/// The `entry` is a pooled, permanently-mapped staging buffer. When the GPU
/// copy completes, it is returned to the [`super::staging::TextureStagingPool`]
/// for reuse rather than freed.
pub(super) struct ComputeTextureScratch {
    pub entry: super::staging::TextureStagingEntry,
    pub texture_handle: TextureHandle,
    pub region: TextureRegion,
}

/// Acquire a staging entry from `pool` and CPU-fill it for
/// [`GpuCommand::WriteTexture`](crate::backend::GpuCommand::WriteTexture)
/// / [`GpuCommand::WriteTextureRegion`](crate::backend::GpuCommand::WriteTextureRegion).
///
/// The acquired entry is permanently mapped; data is copied in directly.
/// After the GPU copy, the entry should be returned to the pool via
/// [`TextureStagingPool::release`](super::staging::TextureStagingPool::release).
pub(super) fn allocate_compute_texture_staging(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    pool: &mut super::staging::TextureStagingPool,
    texture_handle: TextureHandle,
    data: &[u8],
    region: TextureRegion,
) -> Result<ComputeTextureScratch> {
    let TextureRegion {
        mip_level,
        x,
        y,
        width,
        height,
    } = region;
    let ((mip_width, mip_height), bytes_per_pixel, device_handle) = {
        let guard = textures.read_unpoisoned();
        let texture = guard
            .entries
            .get(&texture_handle)
            .context("allocate_compute_texture_staging: invalid texture")?;
        let extent = texture
            .mip_extent(mip_level)
            .context("allocate_compute_texture_staging: mip_level out of range")?;
        let found = (
            extent,
            texture.format.bytes_per_pixel(),
            texture.device_handle,
        );
        drop(guard);
        found
    };

    if x + width > mip_width || y + height > mip_height {
        anyhow::bail!(
            "Region out of bounds: {width}x{height} at ({x},{y}) exceeds {mip_width}x{mip_height} mip {mip_level}"
        );
    }
    let expected_size = (width * height * bytes_per_pixel) as usize;
    if data.len() != expected_size {
        anyhow::bail!(
            "Data size mismatch: expected {} bytes, got {}",
            expected_size,
            data.len()
        );
    }

    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let buffer_size = data.len() as u64;
    let entry = pool
        .acquire(instance, logical_device, buffer_size)
        .context("compute texture staging: pool acquire")?;

    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), entry.mapped_ptr(), data.len());
    }

    Ok(ComputeTextureScratch {
        entry,
        texture_handle,
        region,
    })
}

/// Copy flat texel bytes from a CPU-writable source buffer for [`GpuCommand::CopyBufferToTexture`].
///
/// Does not touch the context staging pool — safe to call before locking `SubmissionContext`.
pub(super) fn copy_buffer_to_texture_flat_bytes(
    textures: &SharedTextureTable,
    buffers: &super::types::SharedBufferTable,
    src: crate::backend::BufferHandle,
    src_offset: u64,
    texture_handle: TextureHandle,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let bpp = textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .map(|texture| texture.format.bytes_per_pixel())
        .context("copy_buffer_to_texture_flat_bytes: invalid texture")?;
    let flat_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|h| h.checked_mul(bpp as usize))
        .context("CopyBufferToTexture: flat byte size overflow")?;
    let data = super::buffer::cpu_writable_flat_slice(buffers, src, src_offset, flat_len)?;
    Ok(data.to_vec())
}

/// Pipeline stage and access that last touched an image in `old_layout`.
fn upload_source_sync(
    old_layout: sys::VkImageLayout,
) -> (sys::PipelineStageFlags2, sys::AccessFlags2) {
    match old_layout {
        sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => (
            sys::PipelineStageFlags2::COMPUTE_SHADER,
            sys::AccessFlags2::SHADER_READ,
        ),
        sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (
            sys::PipelineStageFlags2::TRANSFER,
            sys::AccessFlags2::TRANSFER_WRITE,
        ),
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL => (
            sys::PipelineStageFlags2::COMPUTE_SHADER,
            sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::SHADER_READ,
        ),
        _ => (
            sys::PipelineStageFlags2::TOP_OF_PIPE,
            sys::AccessFlags2::empty(),
        ),
    }
}

/// Record buffer→image copy + layout transitions into an open command buffer.
pub(super) fn record_compute_texture_upload(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    cmd: sys::CommandBuffer,
    scratch: &ComputeTextureScratch,
) -> Result<()> {
    let region = &scratch.region;
    let ((width, height), device_handle, image, old_layout, settled_layout) = {
        let guard = textures.read_unpoisoned();
        let texture = guard
            .entries
            .get(&scratch.texture_handle)
            .context("record_compute_texture_upload: invalid texture")?;
        let found = (
            texture
                .mip_extent(region.mip_level)
                .context("record_compute_texture_upload: mip_level out of range")?,
            texture.device_handle,
            texture.image,
            texture.image_layout(),
            texture.settled_shader_read_layout(),
        );
        drop(guard);
        found
    };

    if region.x + region.width > width || region.y + region.height > height {
        anyhow::bail!("record_compute_texture_upload: scratch region out of bounds");
    }

    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let (src_stage, src_access) = upload_source_sync(old_layout);

    let barrier_to_dst = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
        srcStageMask: src_stage.bits(),
        srcAccessMask: src_access.bits(),
        dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
        dstAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits(),
        oldLayout: old_layout,
        newLayout: sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        image: image.raw(),
        subresourceRange: TextureState::full_range()
    });

    let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
        imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier_to_dst)),
        pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier_to_dst))
    });
    unsafe {
        logical_device
            .device
            .cmd_pipeline_barrier2(cmd, &dep_info)?;
    }

    let copy = buffer_image_copy(region);

    unsafe {
        logical_device.device.cmd_copy_buffer_to_image(
            cmd,
            scratch.entry.buffer,
            image,
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&copy),
        );
    }

    let barrier_to_shader = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
        srcAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits(),
        dstStageMask: sys::PipelineStageFlags2::COMPUTE_SHADER.bits(),
        dstAccessMask: sys::AccessFlags2::SHADER_READ.bits(),
        oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        newLayout: settled_layout,
        image: image.raw(),
        subresourceRange: TextureState::full_range()
    });

    let dep_info2 = sys::vk_struct!(sys::VkDependencyInfo {
        imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier_to_shader)),
        pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier_to_shader))
    });
    unsafe {
        logical_device
            .device
            .cmd_pipeline_barrier2(cmd, &dep_info2)?;
    }

    if let Some(tex) = textures
        .read_unpoisoned()
        .entries
        .get(&scratch.texture_handle)
    {
        tex.set_image_layout(settled_layout);
    }

    Ok(())
}

/// Get the bindless descriptor index for a texture, if any.
pub(super) fn bindless_index(
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
    mip_level: u32,
) -> Option<u32> {
    textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .and_then(|t| t.bindless_slot(mip_level))
}

/// Return the sampled-texture (SRV) slot covering all mip levels, if the texture has one.
pub(super) fn bindless_sampled_index(
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
) -> Option<u32> {
    textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .and_then(|t| t.sampled_bindless_index)
}

/// Set a human-readable debug name on the underlying `VkImage` via
/// `vkSetDebugUtilsObjectNameEXT`.  Only called when validation layers are
/// active; the caller must guard with `state.enable_validation`.
pub(super) fn set_debug_name(
    instance: &sys::Instance,
    devices: &HashMap<super::DeviceHandle, super::types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    handle: TextureHandle,
    name: &str,
) {
    let Some((device_handle, image)) = textures.read_unpoisoned().entries.get(&handle).map(|ts| {
        *ts.debug_name.lock_unpoisoned() = Some(name.to_owned());
        (ts.device_handle, ts.image)
    }) else {
        return;
    };
    let Some(ld) = devices.get(&device_handle) else {
        return;
    };
    let Ok(debug_utils) = sys::ext::DebugUtils::new(instance, Some(&ld.device)) else {
        return;
    };
    let Ok(name_cstr) = std::ffi::CString::new(name) else {
        return;
    };
    let name_info = sys::vk_struct!(sys::VkDebugUtilsObjectNameInfoEXT {
        objectType: sys::VkObjectType::OBJECT_TYPE_IMAGE,
        objectHandle: image.raw(),
        pObjectName: name_cstr.as_ptr()
    });
    unsafe {
        let _ = debug_utils.set_debug_utils_object_name(&name_info);
    }
}

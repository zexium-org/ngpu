//! Texture management logic.

use super::types::{self, SharedTextureTable, TextureState};
use super::utils::{create_view_2d, find_memory_type, format_to_vk, with_buffer_sharing, with_image_sharing};
use super::{DeviceHandle, TextureHandle};
use crate::handle_map::HandleMapExt;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};
use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// `TextureKind` と `TextureFlags` から Vulkan 画像使用フラグを導出する。
fn image_usage(access: TextureKind, flags: TextureFlags) -> vk::ImageUsageFlags {
    let mut usage = vk::ImageUsageFlags::TRANSFER_DST
        | match access {
            TextureKind::Interpolated => vk::ImageUsageFlags::SAMPLED,
            TextureKind::Direct => vk::ImageUsageFlags::STORAGE,
            TextureKind::DirectInterpolated => vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        };
    if flags.contains(TextureFlags::RENDER_TARGET) {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if flags.contains(TextureFlags::COPY_SRC) {
        usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    usage
}

/// 2D 画像を生成し DEVICE_LOCAL メモリへ束縛する。確保失敗時は `Oversubscribed` を発行する。
fn create_image_with_memory(
    instance: &ash::Instance,
    ld: &types::LogicalDevice,
    extent: (u32, u32),
    format: TextureFormat,
    usage: vk::ImageUsageFlags,
) -> Result<(vk::Image, vk::DeviceMemory)> {
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format_to_vk(format))
            .extent(vk::Extent3D {
                width: extent.0,
                height: extent.1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED),
        qf.as_ref(),
    );
    let image = unsafe { ld.device.create_image(&image_info, None) }.context("Failed to create texture image")?;
    let mem_reqs = unsafe { ld.device.get_image_memory_requirements(image) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .context("Failed to find memory type for texture")?;
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(mem_reqs.size)
        .memory_type_index(memory_type);
    let memory = unsafe { ld.device.allocate_memory(&alloc_info, None) }
        .inspect_err(|_e| {
            crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                reason: crate::signal::OversubscribedReason::TextureHeap,
                size_hint: mem_reqs.size,
            });
        })
        .context("Failed to allocate texture memory")?;
    unsafe { ld.device.bind_image_memory(image, memory, 0) }.context("Failed to bind texture memory")?;
    Ok((image, memory))
}

/// bindless テーブルの `index` スロットへ画像ビューを書き込む。
fn write_bindless_image(
    ld: &types::LogicalDevice,
    descriptor_set: vk::DescriptorSet,
    view: vk::ImageView,
    index: u32,
    (binding, descriptor_type, image_layout): (u32, vk::DescriptorType, vk::ImageLayout),
) {
    let image_info = vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(image_layout);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(descriptor_set)
        .dst_binding(binding)
        .dst_array_element(index)
        .descriptor_type(descriptor_type)
        .image_info(std::slice::from_ref(&image_info));
    unsafe {
        ld.device.update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// bindless レジストリへテクスチャを登録し、ディスクリプタを書き込む。
///
/// 戻り値は (主インデックス, デュアルアクセス時のみの sampled インデックス)。
/// storage 画像は GENERAL、sampled 画像は SHADER_READ_ONLY_OPTIMAL で主スロットに書く。
fn register_bindless(
    ld: &types::LogicalDevice,
    handle: TextureHandle,
    view: vk::ImageView,
    (is_storage, is_dual_access): (bool, bool),
) -> (u32, Option<u32>) {
    let register = |as_storage: bool, layout: vk::ImageLayout| -> u32 {
        let index = ld
            .descriptors
            .lock_unpoisoned()
            .resource_registry
            .register_texture(handle, as_storage);
        if let Some(descriptor_set) = ld.bindless_descriptor_set {
            let (binding, descriptor_type) = if as_storage {
                (types::bindless_bindings::STORAGE_IMAGES, vk::DescriptorType::STORAGE_IMAGE)
            } else {
                (types::bindless_bindings::SAMPLED_IMAGES, vk::DescriptorType::SAMPLED_IMAGE)
            };
            write_bindless_image(ld, descriptor_set, view, index, (binding, descriptor_type, layout));
        }
        index
    };
    let primary_layout = if is_storage {
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    };
    let primary = register(is_storage, primary_layout);
    tracing::trace!(
        "Registered texture {} at bindless index {} ({})",
        handle,
        primary,
        if is_storage { "storage_image" } else { "sampled_image" }
    );
    let sampled = is_dual_access.then(|| register(false, vk::ImageLayout::GENERAL));
    (primary, sampled)
}

/// Create a texture with the given dimensions, format, access pattern, and flags.
#[expect(clippy::too_many_arguments)]
pub(super) fn create(
    instance: &ash::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    width: u32,
    height: u32,
    format: TextureFormat,
    access: TextureKind,
    flags: TextureFlags,
) -> Result<TextureHandle> {
    let logical_device = devices.get(&device_handle).context("Invalid device handle")?;
    let (image, memory) = create_image_with_memory(
        instance,
        logical_device,
        (width, height),
        format,
        image_usage(access, flags),
    )?;

    let view = create_view_2d(
        &logical_device.device,
        image,
        format_to_vk(format),
        vk::ImageAspectFlags::COLOR,
        "texture",
    )?;

    let handle = textures.write_unpoisoned().alloc_handle();

    let is_storage_image = matches!(access, TextureKind::Direct | TextureKind::DirectInterpolated);
    let is_dual_access = matches!(access, TextureKind::DirectInterpolated);

    let (bindless_index, sampled_bindless_index) = register_bindless(
        logical_device,
        handle,
        view,
        (is_storage_image, is_dual_access),
    );

    let initial_layout = if is_storage_image {
        transition_image_layout(
            logical_device,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
        )?;
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::UNDEFINED
    };
    textures.write_unpoisoned().entries.insert(
        handle,
        TextureState {
            device_handle,
            width,
            height,
            format,
            image,
            memory,
            view,
            staging_buffer: None,
            staging_memory: None,
            bindless_index: Some(bindless_index),
            sampled_bindless_index,
            current_layout: std::sync::atomic::AtomicI32::new(initial_layout.as_raw()),
            is_storage_image,
            transient_heap_suballoc: false,
            debug_name: Mutex::new(None),
        },
    );

    tracing::debug!("Created texture {}x{} (handle={})", width, height, handle);
    Ok(handle)
}

/// 書き込み先矩形（テクセル単位）。
struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

/// `data` を保持するホスト可視ステージングバッファを生成する。
/// 戻り値の buffer / memory は呼び出し側が破棄責任を持つ。
fn create_staging_with_data(
    instance: &ash::Instance,
    ld: &types::LogicalDevice,
    data: &[u8],
) -> Result<(vk::Buffer, vk::DeviceMemory)> {
    let size = data.len() as u64;
    let qf = ld.concurrent_queue_families();
    let info = with_buffer_sharing(
        vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC),
        qf.as_ref(),
    );
    let buffer = unsafe { ld.device.create_buffer(&info, None) }.context("Failed to create staging buffer")?;
    let reqs = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .context("Failed to find memory type for staging buffer")?;
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(memory_type);
    let memory = unsafe { ld.device.allocate_memory(&alloc_info, None) }.context("Failed to allocate staging memory")?;
    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }.context("Failed to bind staging memory")?;
    // SAFETY: `memory` は HOST_VISIBLE かつ直前に確保した `size` バイト以上の領域で、
    // 未マップ。`ptr` は unmap までの間のみ有効で、`data` と非重複な新規確保領域のため
    // `copy_nonoverlapping` の前提（有効・非重複・`data.len()` 以上）を満たす。
    unsafe {
        let ptr = ld
            .map_memory2(memory, 0, size)
            .context("Failed to map staging memory")?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
        ld.unmap_memory2(memory).context("Failed to unmap staging memory")?;
    }
    Ok((buffer, memory))
}

/// `old_layout` から `new_layout` への単一ミップ・単一レイヤの画像バリアを記録する。
fn record_image_barrier(
    ld: &types::LogicalDevice,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    (old_layout, new_layout): (vk::ImageLayout, vk::ImageLayout),
    (src_stage, src_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    (dst_stage, dst_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(COLOR_RANGE);
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe { ld.device.cmd_pipeline_barrier2(cmd, &dep_info) };
}

/// 直前レイアウトに対応する書き込み前ステージ/アクセスを返す。
fn pre_transfer_sync(old_layout: vk::ImageLayout) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match old_layout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
        _ => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty()),
    }
}

/// ステージングから画像領域へのコピーと前後バリアを記録済みコマンドバッファへ追加する。
fn record_region_upload(
    ld: &types::LogicalDevice,
    cmd: vk::CommandBuffer,
    staging: vk::Buffer,
    image: vk::Image,
    (old_layout, settled_layout): (vk::ImageLayout, vk::ImageLayout),
    region: &Region,
) {
    let shader_stages = vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
    record_image_barrier(
        ld,
        cmd,
        image,
        (old_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        pre_transfer_sync(old_layout),
        (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
    );
    let copy = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: region.x.cast_signed(),
            y: region.y.cast_signed(),
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: region.width,
            height: region.height,
            depth: 1,
        });
    unsafe {
        ld.device
            .cmd_copy_buffer_to_image(cmd, staging, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
    }
    record_image_barrier(
        ld,
        cmd,
        image,
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, settled_layout),
        (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
        (shader_stages, vk::AccessFlags2::SHADER_READ),
    );
}

/// Write data to a subregion of a texture.
#[expect(clippy::too_many_arguments)]
pub(super) fn write_region(
    instance: &ash::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    data: &[u8],
) -> Result<()> {
    let (device_handle, image, old_layout, settled_layout) = {
        let guard = textures.read_unpoisoned();
        let texture = guard.entries.get(&texture_handle).context("Invalid texture handle")?;
        if x + width > texture.width || y + height > texture.height {
            anyhow::bail!(
                "Region out of bounds: {width}x{height} at ({x},{y}) exceeds {}x{} texture",
                texture.width,
                texture.height
            );
        }
        let expected_size = (width * height * texture.format.bytes_per_pixel()) as usize;
        if data.len() != expected_size {
            anyhow::bail!(
                "Data size mismatch: expected {} bytes, got {}",
                expected_size,
                data.len()
            );
        }
        (
            texture.device_handle,
            texture.image,
            texture.image_layout(),
            texture.settled_shader_read_layout(),
        )
    };

    let ld = devices.get(&device_handle).context("Invalid device handle")?;
    let (staging_buffer, staging_memory) = create_staging_with_data(instance, ld, data)?;
    let cmd_buffer = ld.acquire_device_cmd_buffer()?;
    let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    let region = Region { x, y, width, height };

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
        let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_buffers);
        ld.synchronized_queue_submit(&[submit_info], vk::Fence::null())
            .context("Failed to submit command buffer")?;
        ld.synchronized_queue_wait_idle()
            .context("Failed to wait for queue")?;
        ld.recycle_device_cmd_buffer(cmd_buffer);
        ld.device.destroy_buffer(staging_buffer, None);
        ld.device.free_memory(staging_memory, None);
    }

    if let Some(tex) = textures.read_unpoisoned().entries.get(&texture_handle) {
        tex.set_image_layout(settled_layout);
    }

    tracing::debug!(
        "Wrote {}x{} region at ({},{}) to texture ({} bytes)",
        width,
        height,
        x,
        y,
        data.len()
    );
    Ok(())
}

/// Record copy from a texture into a withdraw-staging staging buffer.
pub(super) fn record_copy_texture_to_readback(
    cmd: vk::CommandBuffer,
    logical_device: &types::SharedLogicalDevice,
    textures: &SharedTextureTable,
    staging_buffer: vk::Buffer,
    src: TextureHandle,
    layout: crate::backend::TextureCopyFootprint,
) -> Result<()> {
    let (image, old_layout) = textures
        .read_unpoisoned()
        .entries
        .get(&src)
        .map(|texture| (texture.image, texture.image_layout()))
        .context("CopyTextureToReadback: src texture not found")?;
    unsafe {
        let (src_stage, src_access) = match old_layout {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            ),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => {
                (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE)
            }
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ,
            ),
            _ => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty()),
        };
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let dep_info = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
        logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);

        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: layout.width,
                height: layout.height,
                depth: 1,
            });
        logical_device.device.cmd_copy_image_to_buffer(
            cmd,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            staging_buffer,
            std::slice::from_ref(&region),
        );

        let restore_barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(old_layout)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let restore_dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&restore_barrier));
        logical_device.device.cmd_pipeline_barrier2(cmd, &restore_dep);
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
    if let Some(texture) = texture
        && let Some(logical_device) = devices.get(&texture.device_handle)
    {
        if texture.transient_heap_suballoc {
            logical_device
                .descriptors
                .lock_unpoisoned()
                .reclaim_texture_slots(texture_handle);
            unsafe {
                logical_device.device.destroy_image_view(texture.view, None);
                logical_device.device.destroy_image(texture.image, None);
            }
            return;
        }

        let ctx_h = super::context::destroy_attribution_context(state, texture.device_handle);
        let base = super::context::reclamation_requirements(state, texture.device_handle, ctx_h);
        let requirements = {
            let registry = logical_device.descriptors.lock_unpoisoned();
            registry.bindless_retirement_requirements_for_texture(texture_handle, base)
        };
        logical_device.deletion_queue.lock_unpoisoned().queue(
            requirements,
            types::PendingDeletion::Texture {
                texture_handle,
                image: texture.image,
                view: texture.view,
                memory: texture.memory,
                staging_buffer: texture.staging_buffer,
                staging_memory: texture.staging_memory,
            },
        );
    }
}

/// Transition an image between layouts using a one-shot command buffer.
pub(super) fn transition_image_layout(
    logical_device: &types::LogicalDevice,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> Result<()> {
    let cmd = logical_device.acquire_device_cmd_buffer()?;

    let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

    unsafe {
        logical_device
            .device
            .begin_command_buffer(cmd, &begin_info)
            .context("Failed to begin command buffer")?;

        let (src_stage, src_access) = match old_layout {
            vk::ImageLayout::UNDEFINED => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty()),
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ)
            }
            _ => (
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ,
            ),
        };

        let (dst_stage, dst_access) = match new_layout {
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ)
            }
            _ => (
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ,
            ),
        };

        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        let dep_info = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
        logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);

        logical_device
            .device
            .end_command_buffer(cmd)
            .context("Failed to end command buffer")?;

        let cmd_buffers_arr = [cmd];
        let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_buffers_arr);
        let sub = logical_device.synchronized_queue_submit(&[submit_info], vk::Fence::null());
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
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Acquire a staging entry from `pool` and CPU-fill it for
/// [`GpuCommand::WriteTexture`](crate::backend::GpuCommand::WriteTexture)
/// / [`GpuCommand::WriteTextureRegion`](crate::backend::GpuCommand::WriteTextureRegion).
///
/// The acquired entry is permanently mapped; data is copied in directly.
/// After the GPU copy, the entry should be returned to the pool via
/// [`TextureStagingPool::release`](super::staging::TextureStagingPool::release).
#[expect(clippy::too_many_arguments)]
pub(super) fn allocate_compute_texture_staging(
    instance: &ash::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    pool: &mut super::staging::TextureStagingPool,
    texture_handle: TextureHandle,
    data: &[u8],
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Result<ComputeTextureScratch> {
    let (tex_width, tex_height, bytes_per_pixel, device_handle) = textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .map(|texture| {
            (
                texture.width,
                texture.height,
                texture.format.bytes_per_pixel(),
                texture.device_handle,
            )
        })
        .context("allocate_compute_texture_staging: invalid texture")?;

    if x + width > tex_width || y + height > tex_height {
        anyhow::bail!("Region out of bounds: {width}x{height} at ({x},{y}) exceeds {tex_width}x{tex_height} texture");
    }
    let expected_size = (width * height * bytes_per_pixel) as usize;
    if data.len() != expected_size {
        anyhow::bail!(
            "Data size mismatch: expected {} bytes, got {}",
            expected_size,
            data.len()
        );
    }

    let logical_device = devices.get(&device_handle).context("Invalid device handle")?;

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
        x,
        y,
        width,
        height,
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

/// Record buffer→image copy + layout transitions into an open command buffer.
pub(super) fn record_compute_texture_upload(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    cmd: vk::CommandBuffer,
    scratch: &ComputeTextureScratch,
) -> Result<()> {
    let (device_handle, width, height, format, image, old_layout, settled_layout) = textures
        .read_unpoisoned()
        .entries
        .get(&scratch.texture_handle)
        .map(|texture| {
            (
                texture.device_handle,
                texture.width,
                texture.height,
                texture.format,
                texture.image,
                texture.image_layout(),
                texture.settled_shader_read_layout(),
            )
        })
        .context("record_compute_texture_upload: invalid texture")?;

    if scratch.x + scratch.width > width || scratch.y + scratch.height > height {
        anyhow::bail!("record_compute_texture_upload: scratch region out of bounds");
    }

    let logical_device = devices.get(&device_handle).context("Invalid device handle")?;

    let (src_stage, src_access) = match old_layout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
            (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_READ)
        }
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ,
        ),
        _ => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty()),
    };

    let barrier_to_dst = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(old_layout)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });

    let dep_info = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier_to_dst));
    unsafe { logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info) };

    let region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: scratch.x.cast_signed(),
            y: scratch.y.cast_signed(),
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: scratch.width,
            height: scratch.height,
            depth: 1,
        });

    unsafe {
        logical_device.device.cmd_copy_buffer_to_image(
            cmd,
            scratch.entry.buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&region),
        );
    }

    let barrier_to_shader = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ)
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(settled_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });

    let dep_info2 = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier_to_shader));
    unsafe { logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info2) };

    if let Some(tex) = textures.read_unpoisoned().entries.get(&scratch.texture_handle) {
        tex.set_image_layout(settled_layout);
    }

    let _ = format;
    Ok(())
}

/// Get the bindless descriptor index for a texture, if any.
pub(super) fn bindless_index(textures: &SharedTextureTable, texture_handle: TextureHandle) -> Option<u32> {
    textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .and_then(|t| t.bindless_index)
}

/// For `TextureKind::DirectInterpolated` textures, return the sampled-texture (SRV) slot.
pub(super) fn bindless_sampled_index(textures: &SharedTextureTable, texture_handle: TextureHandle) -> Option<u32> {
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
    instance: &ash::Instance,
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
    let debug_utils = ash::ext::debug_utils::Device::new(instance, &ld.device);
    let Ok(name_cstr) = std::ffi::CString::new(name) else {
        return;
    };
    let name_info = vk::DebugUtilsObjectNameInfoEXT::default()
        .object_handle(image)
        .object_name(&name_cstr);
    unsafe {
        let _ = debug_utils.set_debug_utils_object_name(&name_info);
    }
}

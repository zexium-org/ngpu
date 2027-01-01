use super::super::types::{self, SharedTextureTable, TextureState};
use super::super::{DeviceHandle, TextureHandle};
use super::upload::buffer_image_copy;
use crate::backend::TextureRegion;
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

use std::collections::HashMap;

/// Pooled entry; returned to the pool after the GPU copy, not freed.
pub(in crate::backend::vulkan) struct ComputeTextureScratch {
    pub entry: super::super::staging::TextureStagingEntry,
    pub texture_handle: TextureHandle,
    pub region: TextureRegion,
}

/// After the GPU copy, return the entry via the pool's `release`.
pub(in crate::backend::vulkan) fn allocate_compute_texture_staging(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    pool: &mut super::super::staging::TextureStagingPool,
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

pub(in crate::backend::vulkan) fn record_compute_texture_upload(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    cmd: sys::CommandBuffer,
    scratch: &ComputeTextureScratch,
) -> Result<()> {
    record_copy_buffer_to_texture(
        devices,
        textures,
        cmd,
        scratch.entry.buffer,
        0,
        0,
        scratch.texture_handle,
        scratch.region,
    )
}

/// Record a buffer-to-image copy from `src_buffer` at `src_offset`, rows
/// `buffer_row_length` texels apart (`0` = tightly packed to the region
/// width), transitioning the image to transfer-dst and back to its settled
/// shader-read layout. The caller orders the copy after prior writes to
/// the source buffer.
#[expect(clippy::too_many_arguments)]
pub(in crate::backend::vulkan) fn record_copy_buffer_to_texture(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    cmd: sys::CommandBuffer,
    src_buffer: sys::Buffer,
    src_offset: u64,
    buffer_row_length: u32,
    texture_handle: TextureHandle,
    region: TextureRegion,
) -> Result<()> {
    let region = &region;
    let ((width, height), device_handle, image, old_layout, settled_layout) = {
        let guard = textures.read_unpoisoned();
        let texture = guard
            .entries
            .get(&texture_handle)
            .context("record_copy_buffer_to_texture: invalid texture")?;
        let found = (
            texture
                .mip_extent(region.mip_level)
                .context("record_copy_buffer_to_texture: mip_level out of range")?,
            texture.device_handle,
            texture.image,
            texture.image_layout(),
            texture.settled_shader_read_layout(),
        );
        drop(guard);
        found
    };

    if region.x + region.width > width || region.y + region.height > height {
        anyhow::bail!("record_copy_buffer_to_texture: region out of bounds");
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
        logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);
    }

    let mut copy = buffer_image_copy(region);
    copy.bufferOffset = src_offset;
    copy.bufferRowLength = buffer_row_length;

    unsafe {
        logical_device.device.cmd_copy_buffer_to_image(
            cmd,
            src_buffer,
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
        logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info2);
    }

    if let Some(tex) = textures.read_unpoisoned().entries.get(&texture_handle) {
        tex.set_image_layout(settled_layout);
    }

    Ok(())
}

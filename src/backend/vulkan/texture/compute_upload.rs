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

/// Does not touch the staging pool; safe before locking the context.
pub(in crate::backend::vulkan) fn copy_buffer_to_texture_flat_bytes(
    textures: &SharedTextureTable,
    buffers: &super::super::types::SharedBufferTable,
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
    let data = super::super::buffer::cpu_writable_flat_slice(buffers, src, src_offset, flat_len)?;
    Ok(data.to_vec())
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

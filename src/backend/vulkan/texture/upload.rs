use super::super::types::{self, SharedTextureTable, TextureState};
use super::super::utils::{find_memory_type, with_buffer_sharing};
use super::super::{DeviceHandle, TextureHandle};
use crate::backend::TextureRegion;
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

use std::collections::HashMap;

/// Caller owns destroying the returned buffer/memory.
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
    let filled = (|| -> Result<sys::DeviceMemory> {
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
        let mut mapped = false;
        let written = (|| -> Result<()> {
            unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
                .context("Failed to bind staging memory")?;
            unsafe {
                let ptr = ld
                    .map_memory2(memory, 0, size)
                    .context("Failed to map staging memory")?;
                mapped = true;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
                ld.unmap_memory2(memory)
                    .context("Failed to unmap staging memory")?;
                mapped = false;
            }
            Ok(())
        })();
        match written {
            Ok(()) => Ok(memory),
            Err(error) => {
                unsafe {
                    if mapped {
                        let _ = ld.unmap_memory2(memory);
                    }
                    ld.device.free_memory(memory);
                }
                Err(error)
            }
        }
    })();
    match filled {
        Ok(memory) => Ok((buffer, memory)),
        Err(error) => {
            unsafe { ld.device.destroy_buffer(buffer) };
            Err(error)
        }
    }
}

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
        ld.device.cmd_pipeline_barrier2(cmd, &dep_info);
    };
}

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

/// Tightly packed staging at offset 0.
pub(super) fn buffer_image_copy(region: &TextureRegion) -> sys::VkBufferImageCopy {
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

/// Validates region bounds and data size; returns
/// `(device, image, old_layout, settled_layout)`.
fn write_region_target(
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
    region: &TextureRegion,
    data_len: usize,
) -> Result<(
    DeviceHandle,
    sys::Image,
    sys::VkImageLayout,
    sys::VkImageLayout,
)> {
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
    let expected_size = (region.width * region.height * texture.format.bytes_per_pixel()) as usize;
    if data_len != expected_size {
        anyhow::bail!("Data size mismatch: expected {expected_size} bytes, got {data_len}");
    }
    let target = (
        texture.device_handle,
        texture.image,
        texture.image_layout(),
        texture.settled_shader_read_layout(),
    );
    drop(guard);
    Ok(target)
}

pub(in crate::backend::vulkan) fn write_region(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    texture_handle: TextureHandle,
    region: TextureRegion,
    data: &[u8],
) -> Result<()> {
    let (device_handle, image, old_layout, settled_layout) =
        write_region_target(textures, texture_handle, &region, data.len())?;

    let ld = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let (staging_buffer, staging_memory) = create_staging_with_data(instance, ld, data)?;
    let cmd_buffer = match ld.acquire_device_cmd_buffer() {
        Ok(cmd_buffer) => cmd_buffer,
        Err(error) => {
            unsafe {
                ld.device.destroy_buffer(staging_buffer);
                ld.device.free_memory(staging_memory);
            }
            return Err(error);
        }
    };
    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });

    let mut submit_attempted = false;
    let mut submit_succeeded = false;
    let result = (|| -> Result<()> {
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
            submit_attempted = true;
            ld.synchronized_queue_submit(&[submit_info], sys::Fence::NULL)
                .context("Failed to submit command buffer")?;
            submit_succeeded = true;
            ld.synchronized_queue_wait_idle()
                .context("Failed to wait for queue")?;
        }
        Ok(())
    })();
    // Recycle/destroy only when unsubmitted, or when a failed submit is
    // followed by a confirmed idle queue; a failed wait leaves both possibly
    // pending, so they are deliberately leaked rather than reused or freed.
    let release = match &result {
        Ok(()) => true,
        Err(_) if !submit_attempted => true,
        Err(_) if !submit_succeeded => ld.synchronized_queue_wait_idle().is_ok(),
        Err(_) => false,
    };
    if release {
        ld.recycle_device_cmd_buffer(cmd_buffer);
        unsafe {
            ld.device.destroy_buffer(staging_buffer);
            ld.device.free_memory(staging_memory);
        }
    }
    result?;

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

pub(in crate::backend::vulkan) fn record_copy_texture_to_readback(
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
        logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);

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
            .cmd_pipeline_barrier2(cmd, &restore_dep);
    }

    if let Some(tex) = textures.read_unpoisoned().entries.get(&src) {
        tex.set_image_layout(old_layout);
    }
    Ok(())
}

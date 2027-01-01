use super::super::super::TextureHandle;
use super::super::{
    Arc, BufferHandle, Context, ResourceBarrier, Result, RwLockExt, record_resource_barriers,
    record_transfer_write_visible_barrier, sys, tracy_zone,
};
use super::{COLOR_LAYERS, GpuCommandRecorder, copy_dst_layout, copy_src_layout};
use crate::backend::{TextureCopyFootprint, TextureRegion};

impl GpuCommandRecorder<'_, '_, '_> {
    pub(super) fn resource_barrier(&self, barriers: &[ResourceBarrier]) {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.resource_barrier");
        record_resource_barriers(
            &logical_device.device,
            cmd,
            view,
            barriers,
            self.on_graphics_queue,
        );
    }

    pub(super) fn clear_buffer(
        &self,
        (buffer, offset, size): (&BufferHandle, &u64, &u64),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let buffers = &view.buffers;
        let _tz = tracy_zone!("vk.clear_buffer");
        let (vk_buf, buf_size) = buffers
            .read_unpoisoned()
            .entries
            .get(buffer)
            .map(|bs| (bs.buffer, bs.size))
            .context("ClearBuffer: invalid buffer handle")?;
        let clear_size = if *size == 0 {
            buf_size.saturating_sub(*offset)
        } else {
            *size
        };
        if clear_size > 0 {
            unsafe {
                logical_device
                    .device
                    .cmd_fill_buffer(cmd, vk_buf, *offset, clear_size, 0);
            }
            // Broad post-barrier: the cleared buffer may next be read by shaders or as
            // indirect/vertex/index input, not only by compute.
            record_transfer_write_visible_barrier(
                &logical_device.device,
                cmd,
                self.on_graphics_queue,
                false,
            );
        }
        Ok(())
    }

    /// Order a following transfer after earlier shader/transfer writes in
    /// this submission (and make them visible to it).
    fn barrier_before_transfer(&self) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        unsafe {
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                dstAccessMask: (sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);
        }
    }

    /// GPU copy from the belt slice staged for this write, in graph order;
    /// see `stage_write_buffer` for why there is no CPU fast path.
    pub(super) fn write_buffer(
        &mut self,
        (buf_handle, offset, data): (&BufferHandle, &u64, &Arc<[u8]>),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let belt_slices = self.belt_slices;
        let buffers = &view.buffers;
        let _tz = tracy_zone!("vk.write_buffer");
        let (vk_buf, buf_size) = buffers
            .read_unpoisoned()
            .entries
            .get(buf_handle)
            .map(|bs| (bs.buffer, bs.size))
            .context("WriteBuffer: invalid buffer handle")?;
        anyhow::ensure!(
            offset
                .checked_add(data.len() as u64)
                .is_some_and(|end| end <= buf_size),
            "WriteBuffer: write exceeds buffer bounds"
        );
        if data.is_empty() {
            return Ok(());
        }
        let (stg, stg_off) = belt_slices
            .get(self.belt_idx)
            .context("WriteBuffer: belt slice missing (internal error)")?;
        self.belt_idx += 1;
        self.barrier_before_transfer();
        let region = sys::vk_plain!(sys::VkBufferCopy {
            srcOffset: *stg_off,
            dstOffset: *offset,
            size: data.len() as u64
        });
        unsafe {
            logical_device
                .device
                .cmd_copy_buffer(cmd, *stg, vk_buf, std::slice::from_ref(&region));
        }
        record_transfer_write_visible_barrier(
            &logical_device.device,
            cmd,
            self.on_graphics_queue,
            false,
        );
        Ok(())
    }

    /// GPU copy directly from `src`, ordered after earlier work in this
    /// submission (a dispatch writing `src` is visible); no CPU readback
    /// and no `CPU_WRITABLE` requirement on the source.
    pub(super) fn copy_buffer_to_texture(
        &mut self,
        (src, src_offset, src_row_pitch, dst, region): (
            &BufferHandle,
            &u64,
            &u32,
            &TextureHandle,
            &TextureRegion,
        ),
    ) -> Result<()> {
        let view = &self.scope.view;
        let _tz = tracy_zone!("vk.copy_buffer_to_texture");
        let (src_buf, src_size) = view
            .buffers
            .read_unpoisoned()
            .entries
            .get(src)
            .map(|bs| (bs.buffer, bs.size))
            .context("CopyBufferToTexture: invalid src buffer handle")?;
        let (bpp, mip_extent) = {
            let textures_read = view.textures.read_unpoisoned();
            let tex = textures_read
                .entries
                .get(dst)
                .context("CopyBufferToTexture: invalid texture handle")?;
            let found = (
                tex.format.bytes_per_pixel(),
                tex.mip_extent(region.mip_level)
                    .context("CopyBufferToTexture: mip_level out of range")?,
            );
            drop(textures_read);
            found
        };
        anyhow::ensure!(
            u64::from(region.x) + u64::from(region.width) <= u64::from(mip_extent.0)
                && u64::from(region.y) + u64::from(region.height) <= u64::from(mip_extent.1),
            "CopyBufferToTexture: region out of bounds"
        );
        let tight_row = u64::from(region.width)
            .checked_mul(u64::from(bpp))
            .context("CopyBufferToTexture: flat byte size overflow")?;
        // `src_row_pitch == 0` is tightly packed; `> 0` is footprint-aligned
        // and the copy reads rows at that pitch directly.
        let row_pitch = if *src_row_pitch == 0 {
            tight_row
        } else {
            u64::from(*src_row_pitch)
        };
        anyhow::ensure!(
            row_pitch >= tight_row,
            "CopyBufferToTexture: src_row_pitch {src_row_pitch} below tight row {tight_row}"
        );
        anyhow::ensure!(
            row_pitch % u64::from(bpp.max(1)) == 0,
            "CopyBufferToTexture: src_row_pitch {src_row_pitch} not a multiple of bytes-per-pixel {bpp}"
        );
        anyhow::ensure!(
            src_offset % 4 == 0,
            "CopyBufferToTexture: src_offset {src_offset} not 4-byte aligned"
        );
        let span = if region.height == 0 {
            0
        } else {
            row_pitch
                .checked_mul(u64::from(region.height - 1))
                .and_then(|rows| rows.checked_add(tight_row))
                .context("CopyBufferToTexture: flat byte size overflow")?
        };
        anyhow::ensure!(
            src_offset
                .checked_add(span)
                .is_some_and(|end| end <= src_size),
            "CopyBufferToTexture: source range exceeds buffer bounds"
        );
        if region.width == 0 || region.height == 0 {
            return Ok(());
        }
        self.barrier_before_transfer();
        super::super::super::texture::record_copy_buffer_to_texture(
            view.devices,
            view.textures,
            self.cmd,
            src_buf,
            *src_offset,
            u32::try_from(row_pitch / u64::from(bpp.max(1)))
                .context("CopyBufferToTexture: row pitch overflow")?,
            *dst,
            *region,
        )
    }

    pub(super) fn write_texture(&mut self) -> Result<()> {
        let view = &self.scope.view;
        let cmd = self.cmd;
        let texture_upload_scratch = self.texture_upload_scratch;
        let _tz = tracy_zone!("vk.write_texture");
        let scratch = texture_upload_scratch
            .get(self.texture_upload_idx)
            .context("WriteTexture: scratch missing (internal)")?;
        self.texture_upload_idx += 1;
        super::super::super::texture::record_compute_texture_upload(
            view.devices,
            view.textures,
            cmd,
            scratch,
        )?;
        Ok(())
    }

    pub(super) fn copy_texture(&self, (src, dst): (&TextureHandle, &TextureHandle)) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_texture");
        let (src_image, width, height, dst_image, src_layout, dst_layout) = {
            let textures_read = view.textures.read_unpoisoned();
            let ts = textures_read
                .entries
                .get(src)
                .context("CopyTexture: src texture not found")?;
            let dst_state = textures_read
                .entries
                .get(dst)
                .context("CopyTexture: dst texture not found")?;
            let src_layout = self.enter_layout(ts, copy_src_layout(ts.image_layout()));
            let dst_layout =
                self.enter_layout(dst_state, copy_dst_layout(dst_state.image_layout()));
            let copied = (
                ts.image,
                ts.width,
                ts.height,
                dst_state.image,
                src_layout,
                dst_layout,
            );
            drop(textures_read);
            copied
        };

        unsafe {
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                dstAccessMask: (sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);

            let region = sys::VkImageCopy {
                srcSubresource: sys::VkImageSubresourceLayers {
                    aspectMask: sys::ImageAspect::COLOR.bits(),
                    mipLevel: 0,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
                srcOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
                dstSubresource: sys::VkImageSubresourceLayers {
                    aspectMask: sys::ImageAspect::COLOR.bits(),
                    mipLevel: 0,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
                dstOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
                extent: sys::vk_plain!(sys::VkExtent3D {
                    width: width,
                    height: height,
                    depth: 1
                }),
            };
            logical_device.device.cmd_copy_image(
                cmd,
                src_image,
                src_layout,
                dst_image,
                dst_layout,
                std::slice::from_ref(&region),
            );
        }
        record_transfer_write_visible_barrier(
            &logical_device.device,
            cmd,
            self.on_graphics_queue,
            true,
        );
        Ok(())
    }

    pub(super) fn copy_texture_region(
        &self,
        (src, src_region, dst, dst_region): (
            &TextureHandle,
            &TextureRegion,
            &TextureHandle,
            &TextureRegion,
        ),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_texture_region");
        anyhow::ensure!(
            src_region.width == dst_region.width && src_region.height == dst_region.height,
            "CopyTextureRegion: src and dst extents differ"
        );
        let (src_image, dst_image, src_layout, dst_layout) = {
            let textures_read = view.textures.read_unpoisoned();
            let ts = textures_read
                .entries
                .get(src)
                .context("CopyTextureRegion: src texture not found")?;
            ts.mip_extent(src_region.mip_level)
                .context("CopyTextureRegion: src mip_level out of range")?;
            let dst_state = textures_read
                .entries
                .get(dst)
                .context("CopyTextureRegion: dst texture not found")?;
            dst_state
                .mip_extent(dst_region.mip_level)
                .context("CopyTextureRegion: dst mip_level out of range")?;
            let copied = (
                ts.image,
                dst_state.image,
                self.enter_layout(ts, copy_src_layout(ts.image_layout())),
                self.enter_layout(dst_state, copy_dst_layout(dst_state.image_layout())),
            );
            drop(textures_read);
            copied
        };

        unsafe {
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                dstAccessMask: (sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);

            let region = sys::VkImageCopy {
                srcSubresource: sys::VkImageSubresourceLayers {
                    mipLevel: src_region.mip_level,
                    ..COLOR_LAYERS
                },
                srcOffset: sys::VkOffset3D {
                    x: src_region.x.cast_signed(),
                    y: src_region.y.cast_signed(),
                    z: 0,
                },
                dstSubresource: sys::VkImageSubresourceLayers {
                    mipLevel: dst_region.mip_level,
                    ..COLOR_LAYERS
                },
                dstOffset: sys::VkOffset3D {
                    x: dst_region.x.cast_signed(),
                    y: dst_region.y.cast_signed(),
                    z: 0,
                },
                extent: sys::vk_plain!(sys::VkExtent3D {
                    width: src_region.width,
                    height: src_region.height,
                    depth: 1
                }),
            };
            logical_device.device.cmd_copy_image(
                cmd,
                src_image,
                src_layout,
                dst_image,
                dst_layout,
                std::slice::from_ref(&region),
            );
        }
        record_transfer_write_visible_barrier(
            &logical_device.device,
            cmd,
            self.on_graphics_queue,
            true,
        );
        Ok(())
    }

    pub(super) fn copy_buffer(
        &self,
        (src, src_offset, dst, dst_offset, size): (&BufferHandle, &u64, &BufferHandle, &u64, &u64),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_buffer");
        let (src_buf, dst_buf) = {
            let buffers_read = view.buffers.read_unpoisoned();
            let src_state = buffers_read
                .entries
                .get(src)
                .context("CopyBuffer: invalid src")?;
            let dst_state = buffers_read
                .entries
                .get(dst)
                .context("CopyBuffer: invalid dst")?;
            if src_offset.saturating_add(*size) > src_state.size
                || dst_offset.saturating_add(*size) > dst_state.size
            {
                anyhow::bail!("CopyBuffer: size exceeds buffer bounds");
            }
            let copied = (src_state.buffer, dst_state.buffer);
            drop(buffers_read);
            copied
        };
        unsafe {
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                dstAccessMask: (sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            logical_device.device.cmd_pipeline_barrier2(cmd, &dep_info);
            let region = sys::vk_plain!(sys::VkBufferCopy {
                srcOffset: *src_offset,
                dstOffset: *dst_offset,
                size: *size
            });
            logical_device.device.cmd_copy_buffer(
                cmd,
                src_buf,
                dst_buf,
                std::slice::from_ref(&region),
            );
        }
        // Post-barrier: makes copy-destination writes visible to subsequent shader,
        // indirect, and vertex/index reads in this submission.
        record_transfer_write_visible_barrier(
            &logical_device.device,
            cmd,
            self.on_graphics_queue,
            false,
        );
        Ok(())
    }

    pub(super) fn copy_texture_to_readback(
        &self,
        (src, dst, layout): (&TextureHandle, &BufferHandle, &TextureCopyFootprint),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let _tz = tracy_zone!("vk.copy_texture_to_readback");
        let staging_buffer = {
            let buffers_read = view.buffers.read_unpoisoned();
            buffers_read
                .entries
                .get(dst)
                .context("CopyTextureToReadback: invalid dst")?
                .buffer
        };
        super::super::super::texture::record_copy_texture_to_readback(
            cmd,
            logical_device,
            view.textures,
            staging_buffer,
            *src,
            *layout,
        )?;
        Ok(())
    }
}

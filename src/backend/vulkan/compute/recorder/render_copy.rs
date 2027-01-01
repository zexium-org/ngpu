use super::super::super::types::{TextureState, layout_stage_access};
use super::super::super::{BufferHandle, RenderTargetHandle, TextureHandle};
use super::super::{
    Context, Result, RwLockExt, record_transfer_write_visible_barrier, sys, tracy_zone,
};
use super::{COLOR_LAYERS, GpuCommandRecorder, copy_dst_layout};

struct RenderTargetCopy {
    src_image: sys::Image,
    /// Tracked layout before the copy.
    src_layout: sys::VkImageLayout,
    /// Layout restored after the copy: `src_layout`, or the settled
    /// shader-read layout when the source was never initialized
    /// (restoring to `UNDEFINED` would discard it and is not a legal
    /// barrier `newLayout`).
    restore_layout: sys::VkImageLayout,
    src_range: sys::VkImageSubresourceRange,
    dst_image: sys::Image,
    dst_layout: sys::VkImageLayout,
    extent: sys::VkExtent3D,
}

impl RenderTargetCopy {
    fn src_barrier(
        &self,
        old: sys::VkImageLayout,
        new: sys::VkImageLayout,
        on_graphics_queue: bool,
    ) -> sys::VkImageMemoryBarrier2 {
        let (src_stage, src_access) = layout_stage_access(old, on_graphics_queue);
        let (dst_stage, dst_access) = layout_stage_access(new, on_graphics_queue);
        sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: src_stage.bits(),
            srcAccessMask: src_access.bits(),
            dstStageMask: dst_stage.bits(),
            dstAccessMask: dst_access.bits(),
            oldLayout: old,
            newLayout: new,
            image: self.src_image.raw(),
            subresourceRange: self.src_range
        })
    }

    const fn region(&self) -> sys::VkImageCopy {
        sys::VkImageCopy {
            srcSubresource: COLOR_LAYERS,
            srcOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: COLOR_LAYERS,
            dstOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            extent: self.extent,
        }
    }
}

impl GpuCommandRecorder<'_, '_, '_> {
    pub(super) fn copy_render_target(
        &mut self,
        (src, dst): (&RenderTargetHandle, &TextureHandle),
    ) -> Result<()> {
        let _tz = tracy_zone!("vk.copy_render_target");
        let copy = self.resolve_render_target_copy(*src, *dst)?;
        self.record_render_target_copy(&copy);
        Ok(())
    }

    fn resolve_render_target_copy(
        &mut self,
        src: RenderTargetHandle,
        dst: TextureHandle,
    ) -> Result<RenderTargetCopy> {
        let scope = self.scope;
        let view = &scope.view;

        let render_targets = view.render_targets.read_unpoisoned();
        let rt = render_targets
            .entries
            .get(&src)
            .context("CopyRenderTarget: src render target not found")?;
        let src_texture = *rt
            .colors
            .first()
            .context("CopyRenderTarget: render target has no color attachment")?;
        let extent = sys::vk_plain!(sys::VkExtent3D {
            width: rt.width,
            height: rt.height,
            depth: 1
        });
        drop(render_targets);

        let textures = view.textures.read_unpoisoned();
        let src_state = textures
            .entries
            .get(&src_texture)
            .context("CopyRenderTarget: src color texture not found")?;
        let dst_state = textures
            .entries
            .get(&dst)
            .context("CopyRenderTarget: dst texture not found")?;
        let src_layout = src_state.image_layout();
        let restore_layout = if src_layout == sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED {
            src_state.settled_shader_read_layout()
        } else {
            src_layout
        };
        if restore_layout != src_layout {
            self.layout_journal
                .record(src_state, src_layout, restore_layout);
            src_state.set_image_layout(restore_layout);
        }
        let copy = RenderTargetCopy {
            src_image: src_state.image,
            src_layout,
            restore_layout,
            src_range: src_state.range(),
            dst_image: dst_state.image,
            dst_layout: self.enter_layout(dst_state, copy_dst_layout(dst_state.image_layout())),
            extent,
        };
        drop(textures);
        Ok(copy)
    }

    fn record_render_target_copy(&self, copy: &RenderTargetCopy) {
        let to_src = copy.src_barrier(
            copy.src_layout,
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            self.on_graphics_queue,
        );
        let from_src = copy.src_barrier(
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            copy.restore_layout,
            self.on_graphics_queue,
        );
        let read_before_write = sys::vk_struct!(sys::VkMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
            srcAccessMask: sys::AccessFlags2::TRANSFER_READ.bits(),
            dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
            dstAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits()
        });
        let region = copy.region();

        self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&to_src)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&to_src))
        }));
        self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
            memoryBarrierCount: sys::slice_len(std::slice::from_ref(&read_before_write)),
            pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&read_before_write))
        }));
        unsafe {
            self.logical_device.device.cmd_copy_image(
                self.cmd,
                copy.src_image,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                copy.dst_image,
                copy.dst_layout,
                std::slice::from_ref(&region),
            );
        }
        record_transfer_write_visible_barrier(
            &self.logical_device.device,
            self.cmd,
            self.on_graphics_queue,
            true,
        );
        self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&from_src)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&from_src))
        }));
    }

    pub(super) fn copy_render_target_depth(
        &self,
        (src, dst): (&RenderTargetHandle, &BufferHandle),
    ) -> Result<()> {
        let _tz = tracy_zone!("vk.copy_render_target_depth");
        let view = &self.scope.view;
        let (image, width, height) = {
            let render_targets = view.render_targets.read_unpoisoned();
            let target = render_targets
                .entries
                .get(src)
                .context("CopyRenderTargetDepth: src render target not found")?;
            if !target
                .depth_initialized
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                anyhow::bail!("CopyRenderTargetDepth: depth has not been rendered");
            }
            let image = target
                .depth_image
                .context("CopyRenderTargetDepth: render target has no depth")?;
            let found = (image, target.width, target.height);
            drop(render_targets);
            found
        };
        let buffer = view
            .buffers
            .read_unpoisoned()
            .entries
            .get(dst)
            .context("CopyRenderTargetDepth: dst buffer not found")?
            .buffer;
        // 描画パスの後の深度は `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` にあり、戻して終える。
        let barrier = |old, new| {
            sys::vk_struct!(sys::VkImageMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: sys::AccessFlags2::MEMORY_WRITE.bits(),
                dstStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                dstAccessMask: (sys::AccessFlags2::MEMORY_READ | sys::AccessFlags2::MEMORY_WRITE)
                    .bits(),
                oldLayout: old,
                newLayout: new,
                image: image.raw(),
                subresourceRange: sys::VkImageSubresourceRange {
                    aspectMask: sys::ImageAspect::DEPTH.bits(),
                    ..TextureState::full_range()
                }
            })
        };
        let submit = |barrier: sys::VkImageMemoryBarrier2| {
            self.submit_dependency(&sys::vk_struct!(sys::VkDependencyInfo {
                imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
                pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
            }));
        };
        let attachment = sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        let source = sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        let region = sys::vk_plain!(sys::VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: crate::types::depth_row_bytes(width) / 4,
            bufferImageHeight: 0,
            imageSubresource: sys::VkImageSubresourceLayers {
                aspectMask: sys::ImageAspect::DEPTH.bits(),
                ..COLOR_LAYERS
            },
            imageOffset: sys::VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: sys::vk_plain!(sys::VkExtent3D {
                width: width,
                height: height,
                depth: 1
            })
        });
        submit(barrier(attachment, source));
        // SAFETY: `image` は上のバリアで転送元になり、`buffer` の大きさは API で検査済み。
        unsafe {
            self.logical_device.device.cmd_copy_image_to_buffer(
                self.cmd,
                image,
                source,
                buffer,
                std::slice::from_ref(&region),
            );
        }
        record_transfer_write_visible_barrier(
            &self.logical_device.device,
            self.cmd,
            self.on_graphics_queue,
            true,
        );
        submit(barrier(source, attachment));
        Ok(())
    }
}

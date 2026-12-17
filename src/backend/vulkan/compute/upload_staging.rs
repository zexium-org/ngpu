//! Host-side upload staging shared by the compute-only and graph submit paths.

use super::{
    Context, GpuCommand, MutexExt, Result, RwLockExt, VulkanSubmitScope, reap_signaled_fences,
};
use crate::backend::TextureRegion;
use crate::backend::vulkan::sys;

/// Staging results consumed while recording: belt slices for `DEVICE_LOCAL` buffer writes and
/// scratch images for texture uploads. Indices are consumed in command order.
#[derive(Default)]
pub(super) struct StagedUploads {
    pub(super) belt_slices: Vec<(sys::Buffer, u64)>,
    pub(super) texture_scratch: Vec<super::super::texture::ComputeTextureScratch>,
}

impl StagedUploads {
    /// Applies a host-visible `WriteBuffer` immediately, or stages a `DEVICE_LOCAL` one on the belt.
    /// Other commands are ignored.
    pub(super) fn stage_write_buffer(
        &mut self,
        scope: &VulkanSubmitScope<'_>,
        command: &GpuCommand,
    ) -> Result<()> {
        let view = &scope.view;
        let GpuCommand::WriteBuffer {
            buffer: buf_handle,
            offset,
            data,
        } = command
        else {
            return Ok(());
        };
        let (host_mapped, is_storage, buf_device, buf_memory) = view
            .buffers
            .read_unpoisoned()
            .entries
            .get(buf_handle)
            .map(|buf| {
                (
                    buf.host_mapped,
                    buf.state
                        .contains(super::super::types::BufferStateFlags::STORAGE),
                    buf.device_handle,
                    buf.memory,
                )
            })
            .context("WriteBuffer: invalid buffer handle")?;
        if let Some(base) = host_mapped {
            let p = base as *mut u8;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    p.add(usize::try_from(*offset)?),
                    data.len(),
                );
            }
        } else if !is_storage {
            let dev = view
                .devices
                .get(&buf_device)
                .context("WriteBuffer: device invalid")?;
            unsafe {
                let ptr = dev
                    .map_memory2(buf_memory, *offset, data.len() as u64)
                    .context("WriteBuffer: map failed")?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
                dev.unmap_memory2(buf_memory)
                    .context("WriteBuffer: unmap failed")?;
            }
        } else {
            let dev = view
                .devices
                .get(&buf_device)
                .context("WriteBuffer: device invalid")?;
            let mut sc = scope.sc.lock_unpoisoned();
            let (stg_buf, stg_off) = sc.staging_belt.write(view.instance, dev, data)?;
            drop(sc);
            self.belt_slices.push((stg_buf, stg_off));
        }
        Ok(())
    }

    /// Allocates staging images for texture uploads. Other commands are ignored.
    pub(super) fn stage_texture_upload(
        &mut self,
        scope: &VulkanSubmitScope<'_>,
        command: &GpuCommand,
    ) -> Result<()> {
        let view = &scope.view;
        match command {
            GpuCommand::WriteTexture {
                texture,
                data,
                width,
                height,
            } => {
                let scratch = super::super::texture::allocate_compute_texture_staging(
                    view.instance,
                    view.devices,
                    view.textures,
                    &mut scope.sc.lock_unpoisoned().texture_staging_pool,
                    *texture,
                    data,
                    TextureRegion::base_level(0, 0, *width, *height),
                )?;
                self.texture_scratch.push(scratch);
            }
            GpuCommand::WriteTextureRegion {
                texture,
                region,
                data,
            } => {
                let scratch = super::super::texture::allocate_compute_texture_staging(
                    view.instance,
                    view.devices,
                    view.textures,
                    &mut scope.sc.lock_unpoisoned().texture_staging_pool,
                    *texture,
                    data,
                    *region,
                )?;
                self.texture_scratch.push(scratch);
            }
            GpuCommand::CopyBufferToTexture {
                src,
                src_offset,
                dst,
                region,
                ..
            } => {
                let flat = super::super::texture::copy_buffer_to_texture_flat_bytes(
                    view.textures,
                    view.buffers,
                    *src,
                    *src_offset,
                    *dst,
                    region.width,
                    region.height,
                )?;
                let mut sc_guard = scope.sc.lock_unpoisoned();
                self.texture_scratch
                    .push(super::super::texture::allocate_compute_texture_staging(
                        view.instance,
                        view.devices,
                        view.textures,
                        &mut sc_guard.texture_staging_pool,
                        *dst,
                        &flat,
                        *region,
                    )?);
            }
            _ => {}
        }
        Ok(())
    }
}

/// Reclaims retired staging memory before new uploads are staged.
pub(super) fn reclaim_upload_staging(
    scope: &VulkanSubmitScope<'_>,
    reclaim_belt: bool,
    reclaim_textures: bool,
) -> Result<()> {
    let view = &scope.view;
    let completed_timeline = scope.completed_timeline_value();
    if reclaim_belt {
        scope.sc.lock_unpoisoned().staging_belt.reclaim(
            view.compute_fence_pool,
            view.devices,
            completed_timeline,
        )?;
        reap_signaled_fences(view);
    }
    if reclaim_textures {
        scope
            .sc
            .lock_unpoisoned()
            .texture_staging_pool
            .reclaim(completed_timeline);
    }
    Ok(())
}

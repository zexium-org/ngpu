use super::profile::reap_signaled_fences;
use super::{Context, GpuCommand, MutexExt, Result, RwLockExt, VulkanSubmitScope};
use crate::backend::TextureRegion;

/// Staged uploads consumed in command order. `belt_session` owns the chunks
/// behind `belt_slices` until enqueue tags them with the submission token;
/// on abort the caller returns them via [`StagedUploads::release_belt_session`].
#[derive(Default)]
pub(super) struct StagedUploads {
    pub(super) belt_slices: Vec<(crate::backend::vulkan::sys::Buffer, u64)>,
    pub(super) texture_scratch: Vec<super::super::texture::ComputeTextureScratch>,
    pub(super) belt_session: super::super::staging::BeltSession,
}

impl StagedUploads {
    /// Return the belt session's chunks to the free list. Only valid before
    /// enqueue: no submitted GPU work may read them.
    pub(super) fn release_belt_session(&mut self, scope: &VulkanSubmitScope<'_>) {
        let session = std::mem::take(&mut self.belt_session);
        let mut sc = scope.sc.lock_unpoisoned();
        match scope.view.devices.get(&scope.device_handle) {
            Some(logical_device) => sc.staging_belt.release_session(session, logical_device),
            None => sc.staging_belt.release_session_without_device(session),
        }
    }

    /// Non-`WriteBuffer` commands are ignored.
    ///
    /// Every non-empty write stages through the belt and copies on the GPU
    /// in graph order. A CPU write into host-mapped memory here would race
    /// in-flight work and earlier commands in this submission (a dispatch
    /// or render pass recorded before the write must observe the old
    /// contents), so there is no host-mapped fast path.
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
        let (buf_device, buf_size) = view
            .buffers
            .read_unpoisoned()
            .entries
            .get(buf_handle)
            .map(|buf| (buf.device_handle, buf.size))
            .context("WriteBuffer: invalid buffer handle")?;
        anyhow::ensure!(
            offset
                .checked_add(data.len() as u64)
                .is_some_and(|end| end <= buf_size),
            "WriteBuffer: write exceeds buffer bounds (offset={offset}, len={}, size={buf_size})",
            data.len()
        );
        if data.is_empty() {
            return Ok(());
        }
        let dev = view
            .devices
            .get(&buf_device)
            .context("WriteBuffer: device invalid")?;
        let (stg_buf, stg_off) = scope.sc.lock_unpoisoned().staging_belt.write_session(
            &mut self.belt_session,
            view.instance,
            dev,
            data,
        )?;
        self.belt_slices.push((stg_buf, stg_off));
        Ok(())
    }

    /// Non-texture-upload commands are ignored. `CopyBufferToTexture` is a
    /// GPU copy at record time; staging its source through the CPU would
    /// read pre-submission contents instead of this submission's results.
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
            _ => {}
        }
        Ok(())
    }
}

pub(super) fn reclaim_upload_staging(
    scope: &VulkanSubmitScope<'_>,
    reclaim_belt: bool,
    reclaim_textures: bool,
) -> Result<()> {
    let view = &scope.view;
    let completed_timeline = scope.completed_timeline_value();
    let logical_device = view
        .devices
        .get(&scope.device_handle)
        .context("Invalid device handle")?;
    if reclaim_belt {
        scope.sc.lock_unpoisoned().staging_belt.reclaim(
            view.compute_fence_pool,
            view.devices,
            completed_timeline,
            logical_device,
        )?;
        reap_signaled_fences(view);
    }
    if reclaim_textures {
        scope
            .sc
            .lock_unpoisoned()
            .texture_staging_pool
            .reclaim(completed_timeline, logical_device);
    }
    Ok(())
}

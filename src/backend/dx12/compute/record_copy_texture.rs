use super::{
    CmdCtx, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BOX,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, DeviceHandle, Dx12SubmitScope, GpuCommand, Result,
    barriers, texture_barrier_state_for_layout, texture_post_copy_layout, tracy_zone,
};
use crate::sync::RwLockExt as _;
use anyhow::Context as _;

/// `CopyResource` requires identical dimension/extent/format/mip count and
/// sample count; an MSAA source must resolve first, and a mipmapped
/// destination does not match a single-level source.
pub(in crate::backend::dx12) fn validate_copy_resource_compatible(
    src: &super::ID3D12Resource,
    dst: &super::ID3D12Resource,
    what: &str,
) -> Result<()> {
    let src_desc = unsafe { src.GetDesc() };
    let dst_desc = unsafe { dst.GetDesc() };
    anyhow::ensure!(
        src_desc.Dimension == dst_desc.Dimension
            && src_desc.Width == dst_desc.Width
            && src_desc.Height == dst_desc.Height
            && src_desc.DepthOrArraySize == dst_desc.DepthOrArraySize
            && src_desc.MipLevels == dst_desc.MipLevels
            && src_desc.Format == dst_desc.Format
            && src_desc.SampleDesc.Count == dst_desc.SampleDesc.Count
            && src_desc.SampleDesc.Quality == dst_desc.SampleDesc.Quality,
        "{what}: CopyResource requires equal dimension, extent, format, \
         mip levels and sample count (src {}x{} mips={} samples={}, \
         dst {}x{} mips={} samples={})",
        src_desc.Width,
        src_desc.Height,
        src_desc.MipLevels,
        src_desc.SampleDesc.Count,
        dst_desc.Width,
        dst_desc.Height,
        dst_desc.MipLevels,
        dst_desc.SampleDesc.Count,
    );
    Ok(())
}

#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn record_copy_texture_command(
    scope: &Dx12SubmitScope<'_>,
    _device_handle: DeviceHandle,
    _ctx_handle: super::super::ContextHandle,
    ctx: &CmdCtx<'_>,
    cmd: &GpuCommand,
) -> Result<()> {
    let cl = ctx.command_list;
    let cl7 = ctx.command_list7;
    match cmd {
        GpuCommand::CopyTexture { src, dst } => {
            let _tz = tracy_zone!("dx12.copy_texture");
            anyhow::ensure!(src != dst, "CopyTexture: src and dst are the same texture");
            let (src_res, src_layout, src_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(src)
                    .context("CopyTexture: src texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout.get(), ts.is_storage);
                drop(textures_read);
                owned
            };
            let (dst_res, dst_layout, dst_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(dst)
                    .context("CopyTexture: dst texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout.get(), ts.is_storage);
                drop(textures_read);
                owned
            };
            validate_copy_resource_compatible(&src_res, &dst_res, "CopyTexture")?;

            let (src_sync_before, src_access_before, src_layout_before) =
                texture_barrier_state_for_layout(src_layout, ctx.on_direct_queue);
            let (dst_sync_before, dst_access_before, dst_layout_before) =
                texture_barrier_state_for_layout(dst_layout, ctx.on_direct_queue);

            let mut pre_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    src_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    src_access_before,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    dst_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    dst_access_before,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &pre_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut pre_barriers) };

            unsafe { cl.CopyResource(&dst_res, &src_res) };

            let src_post_state = if src_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let dst_post_state = if dst_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let mut post_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    src_post_state.1,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                    dst_post_state.1,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &post_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut post_barriers) };

            {
                let mut textures_write = scope.textures().write_unpoisoned();
                if let Some(ts) = textures_write.entries.get_mut(src) {
                    ts.last_layout.set(src_post_state.1);
                }
                if let Some(ts) = textures_write.entries.get_mut(dst) {
                    ts.last_layout.set(dst_post_state.1);
                }
            }
        }
        GpuCommand::CopyTextureRegion {
            src,
            src_region,
            dst,
            dst_region,
        } => {
            let _tz = tracy_zone!("dx12.copy_texture_region");
            anyhow::ensure!(
                src != dst,
                "CopyTextureRegion: src and dst are the same texture"
            );
            let (src_res, src_layout, src_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(src)
                    .context("CopyTextureRegion: src texture not found")?;
                anyhow::ensure!(
                    src_region.mip_level < ts.mip_levels,
                    "CopyTextureRegion: src mip_level {} out of range",
                    src_region.mip_level
                );
                let owned = (ts.resource.clone(), ts.last_layout.get(), ts.is_storage);
                drop(textures_read);
                owned
            };
            let (dst_res, dst_layout, dst_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(dst)
                    .context("CopyTextureRegion: dst texture not found")?;
                anyhow::ensure!(
                    dst_region.mip_level < ts.mip_levels,
                    "CopyTextureRegion: dst mip_level {} out of range",
                    dst_region.mip_level
                );
                let owned = (ts.resource.clone(), ts.last_layout.get(), ts.is_storage);
                drop(textures_read);
                owned
            };

            let (src_sync_before, src_access_before, src_layout_before) =
                texture_barrier_state_for_layout(src_layout, ctx.on_direct_queue);
            let (dst_sync_before, dst_access_before, dst_layout_before) =
                texture_barrier_state_for_layout(dst_layout, ctx.on_direct_queue);

            let mut pre_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    src_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    src_access_before,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    dst_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    dst_access_before,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &pre_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut pre_barriers) };

            let src_location = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&src_res) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: src_region.mip_level,
                },
            };
            let dst_location = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&dst_res) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: dst_region.mip_level,
                },
            };
            let src_box = D3D12_BOX {
                left: src_region.x,
                top: src_region.y,
                front: 0,
                right: src_region.x.saturating_add(src_region.width),
                bottom: src_region.y.saturating_add(src_region.height),
                back: 1,
            };
            unsafe {
                cl.CopyTextureRegion(
                    &raw const dst_location,
                    dst_region.x,
                    dst_region.y,
                    0,
                    &raw const src_location,
                    Some(&raw const src_box),
                );
            }

            let src_post_state = if src_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let dst_post_state = if dst_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let mut post_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    src_post_state.1,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_post_state.0,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                    dst_post_state.1,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &post_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut post_barriers) };

            {
                let mut textures_write = scope.textures().write_unpoisoned();
                if let Some(ts) = textures_write.entries.get_mut(src) {
                    ts.last_layout.set(src_post_state.1);
                }
                if let Some(ts) = textures_write.entries.get_mut(dst) {
                    ts.last_layout.set(dst_post_state.1);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

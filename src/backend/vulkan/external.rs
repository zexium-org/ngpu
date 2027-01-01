//! dma-buf import only (`VK_KHR_external_memory_fd` + dma-buf/DRM-modifier
//! extensions); one sampled view and texture state per plane.

#[cfg(unix)]
mod dma_buf;
mod ownership;
#[cfg(all(test, unix))]
mod tests;
#[cfg(unix)]
mod validate;

pub(super) use ownership::release_to_external;

use super::types::{self, SharedTextureTable};
use super::{DeviceHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::external_import::ExternalImportDesc;
#[cfg(unix)]
use crate::types::{ExternalHandle, ExternalPlane};
#[cfg(unix)]
use anyhow::Context;
use anyhow::Result;

use std::collections::HashMap;

#[cfg(unix)]
pub(super) fn import(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    desc: &ExternalImportDesc<'_>,
) -> Result<Vec<TextureHandle>> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    anyhow::ensure!(
        logical_device.external_texture,
        "external texture extensions are not enabled on this device"
    );
    match desc.handle {
        #[cfg(unix)]
        ExternalHandle::DmaBuf {
            fds,
            modifier,
            planes,
        } => dma_buf::import(
            instance,
            (device_handle, logical_device),
            textures,
            desc,
            (fds, *modifier, planes),
        ),
        _ => anyhow::bail!("Vulkan imports dma-buf handles only"),
    }
}

#[cfg(not(unix))]
pub(super) fn import(
    _instance: &sys::Instance,
    _devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    _textures: &SharedTextureTable,
    _device_handle: DeviceHandle,
    _desc: &ExternalImportDesc<'_>,
) -> Result<Vec<TextureHandle>> {
    anyhow::bail!("Vulkan imports dma-buf handles only")
}

#[cfg(unix)]
fn image_format(planes: &[ExternalPlane]) -> Result<sys::VkFormat> {
    use crate::types::TextureFormat::{R8Unorm, R16Unorm, Rg8Unorm, Rg16Unorm};
    let formats = planes.iter().map(|plane| plane.format).collect::<Vec<_>>();
    match formats.as_slice() {
        [single] => Ok(super::utils::format_to_vk(*single)),
        [R8Unorm, Rg8Unorm] => Ok(sys::VkFormat::FORMAT_G8_B8R8_2PLANE_420_UNORM),
        [R16Unorm, Rg16Unorm] => Ok(sys::VkFormat::FORMAT_G16_B16R16_2PLANE_420_UNORM),
        [R8Unorm, R8Unorm, R8Unorm] => Ok(sys::VkFormat::FORMAT_G8_B8_R8_3PLANE_420_UNORM),
        other => anyhow::bail!("unsupported external plane formats: {other:?}"),
    }
}

#[cfg(unix)]
const fn plane_aspect(index: usize, plane_count: usize) -> sys::ImageAspect {
    match (plane_count, index) {
        (1, _) => sys::ImageAspect::COLOR,
        (_, 0) => sys::ImageAspect::PLANE_0,
        (_, 1) => sys::ImageAspect::PLANE_1,
        _ => sys::ImageAspect::PLANE_2,
    }
}

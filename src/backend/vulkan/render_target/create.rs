use super::super::types::{
    LogicalDevice, MsaaAttachment, RenderTargetState, SharedRenderTargetTable, VulkanState,
};
use super::super::utils::{
    create_view_2d, depth_aspect_mask, depth_format_to_vk, find_memory_type, format_to_vk,
    samples_to_vk, with_image_sharing,
};
use super::super::{DeviceHandle, RenderTargetHandle, TextureHandle};
use super::destroy::{destroy_image, destroy_msaa};
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;
use crate::types::{RenderTargetSpec, TextureFlags, TextureKind};
use anyhow::{Context, Result};

struct AttachmentSpec {
    label: &'static str,
    format: sys::VkFormat,
    usage: sys::ImageUsage,
    aspect: sys::ImageAspect,
    samples: sys::SampleCount,
}

fn create_attachment(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    (width, height): (u32, u32),
    spec: &AttachmentSpec,
) -> Result<(sys::Image, sys::DeviceMemory, sys::ImageView)> {
    let label = spec.label;
    let format_limits = super::super::types::ImageFormatLimits::from(
        unsafe {
            instance.get_physical_device_image_format_properties(
                ld.physical_device,
                spec.format,
                sys::VkImageType::IMAGE_TYPE_2D,
                sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
                spec.usage,
                sys::ImageCreate::empty(),
            )
        }
        .with_context(|| {
            format!(
                "{label} format {:?} is not supported as an attachment on this device",
                spec.format
            )
        })?,
    );
    ld.limits
        .validate_image(width, height, 1, spec.samples.bits(), &format_limits)?;
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        sys::vk_struct!(sys::VkImageCreateInfo {
            imageType: sys::VkImageType::IMAGE_TYPE_2D,
            format: spec.format,
            extent: sys::vk_plain!(sys::VkExtent3D {
                width: width,
                height: height,
                depth: 1
            }),
            mipLevels: 1,
            arrayLayers: 1,
            samples: spec.samples.bits(),
            tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
            usage: spec.usage.bits(),
            initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        }),
        qf.as_ref(),
    );
    let image = unsafe { ld.device.create_image(&image_info) }
        .context(format!("Failed to create {label} image"))?;
    let bound = (|| -> Result<sys::DeviceMemory> {
        let reqs = unsafe { ld.device.get_image_memory_requirements(image) };
        anyhow::ensure!(
            reqs.size <= format_limits.max_resource_size,
            "{label} memory size {} exceeds format maxResourceSize {}",
            reqs.size,
            format_limits.max_resource_size
        );
        ld.limits.validate_memory_allocation(reqs.size)?;
        let memory_type = find_memory_type(
            instance,
            ld.physical_device,
            reqs.memoryTypeBits,
            sys::MemoryProperty::DEVICE_LOCAL,
        )
        .context(format!("Failed to find memory type for {label}"))?;
        let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
            allocationSize: reqs.size,
            memoryTypeIndex: memory_type
        });
        let memory = unsafe { ld.device.allocate_memory(&alloc_info) }
            .context(format!("Failed to allocate {label} memory"))?;
        if let Err(error) = unsafe { ld.device.bind_image_memory(image, memory, 0) } {
            unsafe { ld.device.free_memory(memory) };
            return Err(
                anyhow::Error::from(error).context(format!("Failed to bind {label} memory"))
            );
        }
        Ok(memory)
    })();
    let memory = match bound {
        Ok(memory) => memory,
        Err(error) => {
            unsafe { ld.device.destroy_image(image) };
            return Err(error);
        }
    };
    let view = match create_view_2d(&ld.device, image, spec.format, spec.aspect, label) {
        Ok(view) => view,
        Err(error) => {
            unsafe {
                ld.device.destroy_image(image);
                ld.device.free_memory(memory);
            }
            return Err(error);
        }
    };
    Ok((image, memory, view))
}

fn destroy_color_textures(state: &VulkanState, colors: Vec<TextureHandle>) {
    for handle in colors {
        super::super::texture::destroy(
            state,
            &state.devices.logical,
            &state.resources.textures,
            handle,
        );
    }
}

/// On error nothing stays allocated.
fn create_color_textures(
    state: &VulkanState,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<Vec<TextureHandle>> {
    let mut colors = Vec::with_capacity(spec.color_formats.len());
    for &format in spec.color_formats {
        let created = super::super::texture::create(
            &state.instance,
            &state.devices.logical,
            &state.resources.textures,
            device_handle,
            crate::backend::TextureExtent::single_level(spec.width, spec.height),
            format,
            TextureKind::Interpolated,
            (
                TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
                super::super::texture::Placement::Dedicated,
            ),
        );
        match created {
            Ok(handle) => colors.push(handle),
            Err(error) => {
                destroy_color_textures(state, colors);
                return Err(error.context("Failed to create render target color attachment"));
            }
        }
    }
    Ok(colors)
}

/// On error nothing stays allocated.
fn create_msaa(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    spec: &RenderTargetSpec<'_>,
) -> Result<Vec<MsaaAttachment>> {
    if spec.samples == crate::types::SampleCount::X1 {
        return Ok(Vec::new());
    }
    let mut msaa = Vec::with_capacity(spec.color_formats.len());
    for &format in spec.color_formats {
        let attachment = AttachmentSpec {
            label: "multisampled color",
            format: format_to_vk(format),
            usage: sys::ImageUsage::COLOR_ATTACHMENT,
            aspect: sys::ImageAspect::COLOR,
            samples: samples_to_vk(spec.samples),
        };
        match create_attachment(instance, ld, (spec.width, spec.height), &attachment) {
            Ok((image, memory, view)) => msaa.push(MsaaAttachment {
                image,
                memory,
                view,
                initialized: std::sync::atomic::AtomicBool::new(false),
            }),
            Err(error) => {
                destroy_msaa(ld, &msaa);
                return Err(error);
            }
        }
    }
    Ok(msaa)
}

pub(in crate::backend::vulkan) fn create_with_depth(
    state: &VulkanState,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<RenderTargetHandle> {
    let (instance, devices, render_targets) = (
        &state.instance,
        &state.devices.logical,
        &state.resources.render_targets,
    );
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    logical_device.limits.validate_render_target(
        spec.width,
        spec.height,
        spec.color_formats.len(),
    )?;
    let (width, height) = (spec.width, spec.height);
    let extent = (width, height);

    let colors = create_color_textures(state, device_handle, spec)?;

    let depth = spec
        .depth
        .map(|df| {
            create_attachment(
                instance,
                logical_device,
                extent,
                &AttachmentSpec {
                    label: "depth buffer",
                    format: depth_format_to_vk(df),
                    usage: sys::ImageUsage::DEPTH_STENCIL_ATTACHMENT
                        | sys::ImageUsage::TRANSFER_SRC,
                    aspect: depth_aspect_mask(df),
                    samples: samples_to_vk(spec.samples),
                },
            )
        })
        .transpose();
    let depth = match depth {
        Ok(depth) => depth,
        Err(error) => {
            destroy_color_textures(state, colors);
            return Err(error);
        }
    };

    let msaa = match create_msaa(instance, logical_device, spec) {
        Ok(msaa) => msaa,
        Err(error) => {
            if let Some((image, memory, view)) = depth {
                destroy_image(logical_device, image, memory, view);
            }
            destroy_color_textures(state, colors);
            return Err(error);
        }
    };

    let command_buffer = match logical_device.acquire_device_cmd_buffer() {
        Ok(command_buffer) => command_buffer,
        Err(error) => {
            destroy_msaa(logical_device, &msaa);
            if let Some((image, memory, view)) = depth {
                destroy_image(logical_device, image, memory, view);
            }
            destroy_color_textures(state, colors);
            return Err(error);
        }
    };
    let (depth_image, depth_memory, depth_view) =
        depth.map_or((None, None, None), |(i, m, v)| (Some(i), Some(m), Some(v)));
    let handle = render_targets.write_unpoisoned().alloc_handle();
    let color_count = colors.len();

    render_targets.write_unpoisoned().entries.insert(
        handle,
        RenderTargetState {
            device_handle,
            width,
            height,
            colors,
            msaa,
            depth_format: spec.depth,
            depth_image,
            depth_memory,
            depth_view,
            depth_initialized: std::sync::atomic::AtomicBool::new(false),
            command_buffer,
        },
    );

    tracing::debug!(
        "Created render target {}x{} colors={} depth={:?} (handle={})",
        width,
        height,
        color_count,
        spec.depth,
        handle
    );
    Ok(handle)
}

pub(in crate::backend::vulkan) fn color_texture(
    render_targets: &SharedRenderTargetTable,
    target: RenderTargetHandle,
    index: u32,
) -> Option<TextureHandle> {
    let index = usize::try_from(index).ok()?;
    render_targets
        .read_unpoisoned()
        .entries
        .get(&target)?
        .colors
        .get(index)
        .copied()
}

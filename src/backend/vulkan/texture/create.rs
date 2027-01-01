use super::super::image_heap::{ClassKey, Slot};
use super::super::types::{self, SharedTextureTable, TextureState};
use super::super::utils::{
    create_view_2d_mips, find_memory_type, format_to_vk, with_image_sharing,
};
use super::super::{DeviceHandle, TextureHandle};
use super::lifecycle::transition_image_layout;
use crate::backend::TextureExtent;
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::Mutex;

fn image_usage(access: TextureKind, flags: TextureFlags) -> sys::ImageUsage {
    let mut usage = sys::ImageUsage::TRANSFER_DST
        | match access {
            TextureKind::Interpolated => sys::ImageUsage::SAMPLED,
            TextureKind::Direct => sys::ImageUsage::STORAGE,
            TextureKind::DirectInterpolated => sys::ImageUsage::STORAGE | sys::ImageUsage::SAMPLED,
        };
    if flags.contains(TextureFlags::RENDER_TARGET) {
        usage |= sys::ImageUsage::COLOR_ATTACHMENT;
    }
    if flags.contains(TextureFlags::COPY_SRC) {
        usage |= sys::ImageUsage::TRANSFER_SRC;
    }
    usage
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::backend::vulkan) enum Placement {
    Dedicated,
    /// Placed in a heap shared by equal-requirement images.
    Heap,
}

/// Signals `Oversubscribed` on failure.
fn allocate_texture_memory(
    ld: &types::LogicalDevice,
    size: u64,
    memory_type: u32,
) -> Result<sys::DeviceMemory> {
    allocate_texture_memory_quiet(ld, size, memory_type).inspect_err(|_e| {
        crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
            reason: crate::signal::OversubscribedReason::TextureHeap,
            size_hint: size,
        });
    })
}

/// No signal: the heap path retries smaller, so the caller signals once on
/// final failure.
fn allocate_texture_memory_quiet(
    ld: &types::LogicalDevice,
    size: u64,
    memory_type: u32,
) -> Result<sys::DeviceMemory> {
    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: size,
        memoryTypeIndex: memory_type
    });
    unsafe { ld.device.allocate_memory(&alloc_info) }.context("Failed to allocate texture memory")
}

/// Returned slot is `Some` only for heap placement.
fn bind_image_memory(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    image: sys::Image,
    placement: Placement,
    max_resource_size: u64,
) -> Result<(sys::DeviceMemory, Option<Slot>)> {
    let mem_reqs = unsafe { ld.device.get_image_memory_requirements(image) };
    anyhow::ensure!(
        mem_reqs.size <= max_resource_size,
        "image memory size {} exceeds format maxResourceSize {max_resource_size}",
        mem_reqs.size
    );
    ld.limits.validate_memory_allocation(mem_reqs.size)?;
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_reqs.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .context("Failed to find memory type for texture")?;
    match placement {
        Placement::Dedicated => {
            let memory = allocate_texture_memory(ld, mem_reqs.size, memory_type)?;
            if let Err(error) = unsafe { ld.device.bind_image_memory(image, memory, 0) } {
                ld.image_heaps.release_memory(&ld.device, memory, None);
                return Err(anyhow::Error::from(error).context("Failed to bind texture memory"));
            }
            Ok((memory, None))
        }
        Placement::Heap => {
            let key = ClassKey::new(memory_type, mem_reqs.size, mem_reqs.alignment);
            let placed = ld
                .image_heaps
                .acquire(key, |bytes| {
                    allocate_texture_memory_quiet(ld, bytes, memory_type)
                })
                .inspect_err(|_e| {
                    crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                        reason: crate::signal::OversubscribedReason::TextureHeap,
                        size_hint: mem_reqs.size,
                    });
                })?;
            if let Err(error) = unsafe {
                ld.device
                    .bind_image_memory(image, placed.memory, placed.offset)
            } {
                ld.image_heaps
                    .release_memory(&ld.device, placed.memory, Some(placed.slot));
                return Err(anyhow::Error::from(error).context("Failed to bind texture memory"));
            }
            Ok((placed.memory, Some(placed.slot)))
        }
    }
}

/// Destroys the image if binding fails.
fn create_image_with_memory(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    (extent, format, usage): (TextureExtent, TextureFormat, sys::ImageUsage),
    placement: Placement,
    max_resource_size: u64,
) -> Result<(sys::Image, sys::DeviceMemory, Option<Slot>)> {
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        sys::vk_struct!(sys::VkImageCreateInfo {
            imageType: sys::VkImageType::IMAGE_TYPE_2D,
            format: format_to_vk(format),
            extent: sys::vk_plain!(sys::VkExtent3D {
                width: extent.width,
                height: extent.height,
                depth: 1
            }),
            mipLevels: extent.mip_levels,
            arrayLayers: 1,
            samples: sys::SampleCount::TYPE_1.bits(),
            tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
            usage: usage.bits(),
            initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        }),
        qf.as_ref(),
    );
    let image =
        unsafe { ld.device.create_image(&image_info) }.context("Failed to create texture image")?;
    match bind_image_memory(instance, ld, image, placement, max_resource_size) {
        Ok((memory, slot)) => Ok((image, memory, slot)),
        Err(error) => {
            unsafe { ld.device.destroy_image(image) };
            Err(error)
        }
    }
}

fn write_bindless_image(
    ld: &types::LogicalDevice,
    descriptor_set: sys::DescriptorSet,
    view: sys::ImageView,
    index: u32,
    (binding, descriptor_type, image_layout): (u32, sys::VkDescriptorType, sys::VkImageLayout),
) {
    let image_info = sys::vk_plain!(sys::VkDescriptorImageInfo {
        imageView: view.raw(),
        imageLayout: image_layout
    });
    let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
        dstSet: descriptor_set.raw(),
        dstBinding: binding,
        dstArrayElement: index,
        descriptorType: descriptor_type,
        descriptorCount: sys::slice_len(std::slice::from_ref(&image_info)),
        pImageInfo: sys::slice_ptr(std::slice::from_ref(&image_info))
    });
    unsafe {
        ld.device
            .update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// `sampled` covers all mips; `storage[mip]` one mip, only with `with_storage`.
/// On failure, created views are destroyed.
pub(in crate::backend::vulkan) fn create_texture_views(
    device: &sys::Device,
    image: sys::Image,
    format: sys::VkFormat,
    (mip_levels, with_storage): (u32, bool),
    label: &str,
) -> Result<types::TextureViews> {
    let sampled = create_view_2d_mips(
        device,
        image,
        format,
        sys::ImageAspect::COLOR,
        (0, sys::VK_REMAINING_MIP_LEVELS),
        label,
    )?;
    let mut views = types::TextureViews {
        sampled,
        storage: Vec::new(),
    };
    if !with_storage {
        return Ok(views);
    }
    for mip_level in 0..mip_levels {
        match create_view_2d_mips(
            device,
            image,
            format,
            sys::ImageAspect::COLOR,
            (mip_level, 1),
            label,
        ) {
            Ok(view) => views.storage.push(view),
            Err(error) => {
                unsafe { views.destroy_all(device) };
                return Err(error);
            }
        }
    }
    Ok(views)
}

/// Storage images get a UAV slot per mip (`GENERAL`); sampled slots use
/// `SHADER_READ_ONLY_OPTIMAL`, or `GENERAL` for dual-access images.
/// On failure, slots registered so far go through gated reclamation:
/// descriptors were already written, so reuse waits for recorded uses.
pub(in crate::backend::vulkan) fn register_bindless(
    ld: &types::LogicalDevice,
    handle: TextureHandle,
    views: &types::TextureViews,
    (is_storage, is_dual_access): (bool, bool),
) -> Result<types::TextureSlots> {
    let write = |view: sys::ImageView,
                 index: u32,
                 binding: (u32, sys::VkDescriptorType, sys::VkImageLayout)| {
        if let Some(descriptor_set) = ld.bindless_descriptor_set {
            write_bindless_image(ld, descriptor_set, view, index, binding);
        }
    };
    let mut slots = types::TextureSlots::default();
    let register = |slots: &mut types::TextureSlots| -> Result<()> {
        if is_storage {
            for &view in &views.storage {
                let index = ld.resource_registry.register_storage_texture(handle)?;
                write(
                    view,
                    index,
                    (
                        types::bindless_bindings::STORAGE_IMAGES,
                        sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
                    ),
                );
                slots.storage.push(index);
            }
        }
        if !is_storage || is_dual_access {
            let layout = if is_storage {
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
            } else {
                sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            let index = ld.resource_registry.register_sampled_texture(handle)?;
            write(
                views.sampled,
                index,
                (
                    types::bindless_bindings::SAMPLED_IMAGES,
                    sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    layout,
                ),
            );
            slots.sampled = Some(index);
        }
        Ok(())
    };
    if let Err(error) = register(&mut slots) {
        ld.descriptors
            .lock_unpoisoned()
            .reclaim_texture_slots(handle, &[]);
        return Err(error);
    }
    tracing::trace!(
        "Registered texture {} at bindless slots (sampled={:?}, storage={:?})",
        handle,
        slots.sampled,
        slots.storage
    );
    Ok(slots)
}

/// Destroys views (if created), image, and memory of an unpublished texture.
fn destroy_unpublished_texture(
    ld: &types::LogicalDevice,
    views: Option<&types::TextureViews>,
    (image, memory, heap_slot): (sys::Image, sys::DeviceMemory, Option<Slot>),
) {
    unsafe {
        if let Some(views) = views {
            views.destroy_all(&ld.device);
        }
        ld.device.destroy_image(image);
    }
    ld.image_heaps.release_memory(&ld.device, memory, heap_slot);
}

/// Format-specific image ceilings for this extent/usage, checked
/// against the device limits before any image is created.
fn validated_format_limits(
    instance: &sys::Instance,
    logical_device: &types::LogicalDevice,
    extent: TextureExtent,
    format: TextureFormat,
    usage: sys::ImageUsage,
) -> Result<types::ImageFormatLimits> {
    let format_limits = types::ImageFormatLimits::from(
        unsafe {
            instance.get_physical_device_image_format_properties(
                logical_device.physical_device,
                format_to_vk(format),
                sys::VkImageType::IMAGE_TYPE_2D,
                sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
                usage,
                sys::ImageCreate::empty(),
            )
        }
        .with_context(|| {
            format!(
                "texture format {format:?} with usage {usage:?} is not supported \
                 as a 2D optimal-tiling image on this device"
            )
        })?,
    );
    logical_device.limits.validate_image(
        extent.width,
        extent.height,
        extent.mip_levels,
        sys::SampleCount::TYPE_1.bits(),
        &format_limits,
    )?;
    Ok(format_limits)
}

#[expect(clippy::too_many_arguments)]
pub(in crate::backend::vulkan) fn create(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    extent: TextureExtent,
    format: TextureFormat,
    access: TextureKind,
    (flags, placement): (TextureFlags, Placement),
) -> Result<TextureHandle> {
    extent.validate()?;
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let usage = image_usage(access, flags);
    let format_limits = validated_format_limits(instance, logical_device, extent, format, usage)?;
    let (image, memory, heap_slot) = create_image_with_memory(
        instance,
        logical_device,
        (extent, format, usage),
        placement,
        format_limits.max_resource_size,
    )?;

    let is_storage_image = matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    );
    let is_dual_access = matches!(access, TextureKind::DirectInterpolated);

    let views = match create_texture_views(
        &logical_device.device,
        image,
        format_to_vk(format),
        (extent.mip_levels, is_storage_image),
        "texture",
    ) {
        Ok(views) => views,
        Err(error) => {
            destroy_unpublished_texture(logical_device, None, (image, memory, heap_slot));
            return Err(error);
        }
    };

    let handle = textures.write_unpoisoned().alloc_handle();

    let slots = match register_bindless(
        logical_device,
        handle,
        &views,
        (is_storage_image, is_dual_access),
    ) {
        Ok(slots) => slots,
        Err(error) => {
            destroy_unpublished_texture(logical_device, Some(&views), (image, memory, heap_slot));
            return Err(error);
        }
    };

    let initial_layout = if is_storage_image {
        if let Err(error) = transition_image_layout(
            logical_device,
            image,
            sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
        ) {
            // Not yet published: reclaim the slot, then destroy views, image, and memory,
            // leaving nothing behind.
            logical_device
                .descriptors
                .lock_unpoisoned()
                .reclaim_texture_slots(handle, &[]);
            destroy_unpublished_texture(logical_device, Some(&views), (image, memory, heap_slot));
            return Err(error);
        }
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
    } else {
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
    };
    textures.write_unpoisoned().entries.insert(
        handle,
        TextureState {
            device_handle,
            width: extent.width,
            height: extent.height,
            format,
            image,
            memory,
            views,
            mip_levels: extent.mip_levels,
            staging_buffer: None,
            staging_memory: None,
            storage_indices: slots.storage,
            sampled_bindless_index: slots.sampled,
            current_layout: std::sync::Arc::new(std::sync::atomic::AtomicI32::new(
                initial_layout.to_raw(),
            )),
            aspect_mask: sys::ImageAspect::COLOR,
            is_storage_image,
            heap_slot,
            external_owner: None,
            debug_name: Mutex::new(None),
            flags,
        },
    );

    tracing::debug!(
        "Created texture {}x{} mips={} (handle={})",
        extent.width,
        extent.height,
        extent.mip_levels,
        handle
    );
    Ok(handle)
}

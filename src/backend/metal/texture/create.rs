use super::super::super::{DeviceHandle, TextureHandle};
use super::super::mtl;
use super::super::types::{MAX_TEXTURE_DIMENSION_2D, MetalState, TextureState};
use super::super::utils::format_to_mtl;
use super::allocate::{allocate_mtl_texture, encode_texture_slot};
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};
use mtl::MTLTexture as _;
use mtl::MTLTextureUsage;

fn texture_usage(access: TextureKind, flags: TextureFlags) -> MTLTextureUsage {
    let mut usage = match access {
        TextureKind::Interpolated => MTLTextureUsage::ShaderRead,
        TextureKind::Direct | TextureKind::DirectInterpolated => {
            MTLTextureUsage::ShaderWrite | MTLTextureUsage::ShaderRead
        }
    };
    if flags.contains(TextureFlags::RENDER_TARGET) {
        usage |= MTLTextureUsage::RenderTarget;
    }
    if flags.contains(TextureFlags::COPY_SRC) {
        usage |= MTLTextureUsage::ShaderRead;
    }
    usage
}

struct TextureSlots {
    storage_arg_indices: Vec<u32>,
    storage_views: Vec<mtl::Texture>,
    sampled_arg_buffer_index: Option<u32>,
}

/// On any failure (slot exhaustion, nil mip view) every slot registered so
/// far is returned immediately: the handle was never exposed, so no
/// submission can reference them, and the stale argument-buffer encodes are
/// overwritten when a slot is reused.
fn register_texture_slots(
    logical_device: &super::super::types::LogicalDevice,
    handle: TextureHandle,
    texture: &mtl::TextureRef,
    format: TextureFormat,
    mip_levels: u32,
    access: TextureKind,
) -> Result<TextureSlots> {
    let result =
        register_texture_slots_inner(logical_device, handle, texture, format, mip_levels, access);
    if result.is_err() {
        for key in logical_device
            .resource_registry
            .extract_texture_slots(handle)
        {
            logical_device.resource_registry.free_slot(key);
        }
    }
    result
}

fn register_texture_slots_inner(
    logical_device: &super::super::types::LogicalDevice,
    handle: TextureHandle,
    texture: &mtl::TextureRef,
    format: TextureFormat,
    mip_levels: u32,
    access: TextureKind,
) -> Result<TextureSlots> {
    let mut storage_arg_indices = Vec::new();
    let mut storage_views = Vec::new();
    if matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    ) {
        for mip_level in 0..mip_levels {
            let local = logical_device
                .resource_registry
                .register_storage_image(handle)?;
            let global = logical_device
                .resource_registry
                .storage_image_global_index(local);
            let encoder = &logical_device.storage_image_encoder;
            if mip_levels == 1 {
                encode_texture_slot(logical_device, encoder, global, texture)?;
            } else {
                let view = unsafe {
                    texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                        format_to_mtl(format),
                        mtl::MTLTextureType::Type2D,
                        mtl::NSRange::new(mtl::ns_uint(mip_level), 1),
                        mtl::NSRange::new(0, 1),
                    )
                }
                .map(mtl::Texture::from)
                .context("newTextureViewWithPixelFormat returned nil")?;
                encode_texture_slot(logical_device, encoder, global, &view)?;
                storage_views.push(view);
            }
            storage_arg_indices.push(local);
        }
    }

    let has_sampled = matches!(
        access,
        TextureKind::Interpolated | TextureKind::DirectInterpolated
    );
    let sampled_arg_buffer_index = if has_sampled {
        let local = logical_device.resource_registry.register_texture(handle)?;
        encode_texture_slot(
            logical_device,
            &logical_device.texture_encoder,
            logical_device.resource_registry.texture_global_index(local),
            texture,
        )?;
        Some(local)
    } else {
        None
    };
    Ok(TextureSlots {
        storage_arg_indices,
        storage_views,
        sampled_arg_buffer_index,
    })
}

/// Slot layout: `storage_arg_indices[mip]` per level (view when mipped, the
/// texture itself when single-level); one sampled slot over all levels.
pub(in crate::backend::metal) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    extent: crate::backend::TextureExtent,
    format: TextureFormat,
    access: TextureKind,
    flags: TextureFlags,
) -> Result<TextureHandle> {
    extent.validate()?;
    anyhow::ensure!(
        extent.width <= MAX_TEXTURE_DIMENSION_2D && extent.height <= MAX_TEXTURE_DIMENSION_2D,
        "texture extent {}x{} exceeds Metal 2D limit {MAX_TEXTURE_DIMENSION_2D}",
        extent.width,
        extent.height
    );
    let (width, height) = (extent.width, extent.height);
    let handle = state.resources.next_texture_handle;
    state.resources.next_texture_handle += 1;

    let descriptor = mtl::MTLTextureDescriptor::new();
    unsafe {
        descriptor.setWidth(mtl::ns_uint(width));
        descriptor.setHeight(mtl::ns_uint(height));
        descriptor.setMipmapLevelCount(mtl::ns_uint(extent.mip_levels));
    }
    descriptor.setPixelFormat(format_to_mtl(format));
    descriptor.setUsage(texture_usage(access, flags));
    let storage_mode = {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;
        crate::backend::metal_storage::debug_refuse_shared_resource(
            logical_device.memory.discrete,
            matches!(
                logical_device.memory.texture,
                crate::backend::metal_storage::TextureStorage::Shared
            ) && logical_device.memory.discrete,
            "texture",
        );
        super::super::device::texture_mtl_storage(logical_device.memory.texture)
    };
    descriptor.setStorageMode(storage_mode);

    let (texture, is_heap_allocated) = allocate_mtl_texture(state, device_handle, &descriptor)?;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let TextureSlots {
        storage_arg_indices,
        storage_views,
        sampled_arg_buffer_index,
    } = register_texture_slots(
        logical_device,
        handle,
        &texture,
        format,
        extent.mip_levels,
        access,
    )?;
    let is_storage_image = matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    );
    tracing::debug!(
        "Allocated texture {} from {} at storage slots {:?} sampled slot {:?} mips={}",
        handle,
        if is_heap_allocated {
            "heap"
        } else {
            "device (overflow fallback)"
        },
        storage_arg_indices,
        sampled_arg_buffer_index,
        extent.mip_levels,
    );

    state.resources.textures.insert(
        &handle,
        TextureState {
            device_handle,
            width,
            height,
            format,
            texture,
            mip_levels: extent.mip_levels,
            storage_arg_indices,
            storage_views,
            sampled_arg_buffer_index,
            is_storage_image,
            slot_owned_externally: false,
            is_heap_allocated,
        },
    );

    tracing::debug!(
        "Created texture {} ({}x{}, {:?})",
        handle,
        width,
        height,
        format
    );
    Ok(handle)
}

use super::super::super::{DeviceHandle, TextureHandle};
use super::super::mtl;
use super::super::types::{MetalState, ResourceRegistry, TextureState};
use super::super::utils::format_to_mtl;
use super::allocate::encode_texture_slot;
use anyhow::{Context, Result};
use mtl::MTLTextureUsage;

/// Wait for the producer event; the pointer is borrowed, no refcount change.
fn wait_shared_event(fence: &crate::types::ExternalFence) -> Result<()> {
    use crate::types::ExternalFenceHandle;
    use objc2::runtime::{AnyObject, Bool};
    let ExternalFenceHandle::MetalSharedEvent(event) = &fence.handle else {
        anyhow::bail!("Metal imports MTLSharedEvent fences only");
    };
    let event = event.get() as *mut AnyObject;
    // Unbounded, like the DX12 fence wait: the producer owns the
    // signal, and a cap would only turn a slow producer into a
    // spurious import failure. If the producer never signals, this
    // waits; that is the documented import contract.
    let signaled: Bool = unsafe {
        objc2::msg_send![event, waitUntilSignaledValue: fence.value, timeoutMS: u64::MAX]
    };
    anyhow::ensure!(
        signaled.as_bool(),
        "waitUntilSignaledValue returned without the external acquire fence signaling"
    );
    Ok(())
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceGetPlaneCount(surface: *mut std::ffi::c_void) -> usize;
    fn IOSurfaceGetWidthOfPlane(surface: *mut std::ffi::c_void, plane: usize) -> usize;
    fn IOSurfaceGetHeightOfPlane(surface: *mut std::ffi::c_void, plane: usize) -> usize;
}

/// Descriptor planes against the surface itself, before any fence wait:
/// plane count and per-plane dimensions must match the `IOSurface`, or the
/// texture descriptor describes memory the surface does not have.
/// (Pixel format is not checked: `OSType` mapping per plane format is not
/// one-to-one, and `newTextureWithDescriptor:iosurface:plane:` rejects
/// incompatible formats with nil.)
fn validate_external_planes(
    desc: &crate::types::ExternalTextureDesc<'_>,
    surface: *mut std::ffi::c_void,
) -> Result<()> {
    anyhow::ensure!(!desc.planes.is_empty(), "external planes are empty");
    // Non-planar surfaces report 0 planes; plane 0 is the surface itself.
    let plane_count = unsafe { IOSurfaceGetPlaneCount(surface) }.max(1);
    anyhow::ensure!(
        desc.planes.len() <= plane_count,
        "descriptor has {} planes, IOSurface has {plane_count}",
        desc.planes.len()
    );
    for (index, plane) in desc.planes.iter().enumerate() {
        anyhow::ensure!(
            plane.width > 0 && plane.height > 0,
            "external plane {index} extent must be non-zero"
        );
        let width = unsafe { IOSurfaceGetWidthOfPlane(surface, index) };
        let height = unsafe { IOSurfaceGetHeightOfPlane(surface, index) };
        anyhow::ensure!(
            width == plane.width as usize && height == plane.height as usize,
            "external plane {index} is {width}x{height}, descriptor says {}x{}",
            plane.width,
            plane.height
        );
    }
    Ok(())
}

/// Wrap each `IOSurface` plane as a sampled texture. The texture retains the
/// surface, so the caller's `IOSurfaceRef` may be released after return.
pub(in crate::backend::metal) fn import_external(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: &crate::types::ExternalTextureDesc<'_>,
) -> Result<Vec<TextureHandle>> {
    use crate::types::ExternalHandle;
    use objc2::runtime::AnyObject;
    let ExternalHandle::IoSurface(surface) = desc.handle else {
        anyhow::bail!("Metal imports IOSurface handles only");
    };
    validate_external_planes(desc, surface.get() as *mut std::ffi::c_void)?;
    if let Some(fence) = desc.acquire {
        wait_shared_event(fence)?;
    }
    let surface = surface.get() as *mut AnyObject;
    let mut handles = Vec::with_capacity(desc.planes.len());
    let result = import_planes(state, device_handle, desc, surface, &mut handles);
    if result.is_err() {
        // Do not leak already-registered planes (textures + bindless slots).
        for handle in handles.iter().copied() {
            super::ops::destroy(state, handle);
        }
    }
    result?;
    Ok(handles)
}

fn import_planes(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    desc: &crate::types::ExternalTextureDesc<'_>,
    surface: *mut objc2::runtime::AnyObject,
    handles: &mut Vec<TextureHandle>,
) -> Result<()> {
    use objc2::runtime::AnyObject;
    for (plane_index, plane) in (0u64..).zip(desc.planes) {
        let descriptor = mtl::MTLTextureDescriptor::new();
        descriptor.setTextureType(mtl::MTLTextureType::Type2D);
        unsafe {
            descriptor.setWidth(mtl::ns_uint(plane.width));
            descriptor.setHeight(mtl::ns_uint(plane.height));
        }
        descriptor.setPixelFormat(format_to_mtl(plane.format));
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        let handle = state.resources.next_texture_handle;
        let logical_device = state
            .devices
            .logical
            .get_mut(&device_handle)
            .context("Invalid device handle")?;
        let raw: *mut AnyObject = unsafe {
            objc2::msg_send![
                &*logical_device.device,
                newTextureWithDescriptor: &*descriptor,
                iosurface: surface,
                plane: plane_index
            ]
        };
        anyhow::ensure!(
            !raw.is_null(),
            "newTextureWithDescriptor:iosurface:plane: returned nil for plane {plane_index}"
        );
        let texture = unsafe {
            objc2::rc::Retained::from_raw(
                raw.cast::<objc2::runtime::ProtocolObject<dyn mtl::MTLTexture>>(),
            )
        }
        .context("newTextureWithDescriptor:iosurface:plane: returned nil")?;
        let texture = mtl::Texture::from(texture);
        // On exhaustion this plane's texture drops; earlier planes are
        // destroyed by the caller.
        let local = logical_device.resource_registry.register_texture(handle)?;
        if let Err(error) = encode_texture_slot(
            &logical_device.argument_buffer,
            &logical_device.texture_encoder,
            ResourceRegistry::texture_global_index(local),
            &texture,
        ) {
            for key in logical_device
                .resource_registry
                .extract_texture_slots(handle)
            {
                logical_device.resource_registry.free_slot(key);
            }
            return Err(error);
        }
        state.resources.next_texture_handle += 1;
        state.resources.textures.insert(
            &handle,
            TextureState {
                device_handle,
                width: plane.width,
                height: plane.height,
                format: plane.format,
                texture,
                mip_levels: 1,
                storage_arg_indices: Vec::new(),
                storage_views: Vec::new(),
                sampled_arg_buffer_index: Some(local),
                is_storage_image: false,
                slot_owned_externally: false,
                is_heap_allocated: false,
            },
        );
        handles.push(handle);
    }
    Ok(())
}

//! Surface presentation. `acquire` retains one drawable and one texture ref from
//! `nextDrawable` (autorelease pool) and registers the texture in a rotating
//! bindless slot; `render` uses that drawable, `present` unregisters it.
//!
//! Slots rotate over `MAX_FRAMES_IN_FLIGHT` because `acquire` re-encodes the
//! argument buffer before waiting on the previous frame, which would overwrite a
//! slot the GPU still reads (page fault). Each slot also records its last present
//! timeline; `acquire` waits for it, since the CPU can run 3+ frames ahead.
#![allow(deprecated)]

use super::super::{DeviceHandle, FrameToken, SurfaceHandle, SwapchainImageHandle, TextureHandle};
use super::compute;
use super::mtl;
use super::objc_id::{NO, YES, id, nil};
use super::types::{
    ARGUMENT_BUFFER_SIZE, MAX_FRAMES_IN_FLIGHT, MetalState, ResourceRegistry, SurfaceState,
    TextureState,
};
use super::utils::depth_format_to_mtl;
use crate::checked::{CheckedAt, sat_u32_from_f64};
use crate::sync::MutexExt;
use crate::types::{PresentMode, TextureFormat};
use anyhow::{Context, Result};
use mtl::{MTLCommandQueue as _, MTLDevice as _, MTLSharedEvent as _};
use mtl::{MTLPixelFormat, MTLStorageMode, MTLTextureUsage};
use objc2::rc::autoreleasepool;
use objc2::runtime::AnyObject;
use objc2::{class, msg_send};
use objc2_foundation::{NSRect, NSSize};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawWindowHandle};
use std::sync::Arc;

use super::types::{SharedLogicalDevice, SharedMetalSubmissionContext, TimelineWaiter};
use crate::backend::{PresentFinishState, PresentGpuWork};
use crate::timeline::TimelineValue;

struct InstalledLayer {
    layer: id,
    /// The view already hosted a non-Metal layer, so the new layer was added as a sublayer.
    #[cfg(target_os = "ios")]
    hosted_as_sublayer: bool,
}

fn native_view(window: &dyn HasWindowHandle) -> Result<id> {
    let window_handle = window
        .window_handle()
        .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e:?}"))?;
    match window_handle.as_raw() {
        #[cfg(target_os = "macos")]
        RawWindowHandle::AppKit(handle) => Ok(handle.ns_view.as_ptr() as id),
        #[cfg(target_os = "ios")]
        RawWindowHandle::UiKit(handle) => Ok(handle.ui_view.as_ptr() as id),
        other => anyhow::bail!("expected AppKit/UiKit window handle, got {other:?}"),
    }
}

/// Point `layer` at the device; apply presentation settings.
///
/// # Safety
/// `layer` must be a live `CAMetalLayer`.
unsafe fn configure_layer(
    layer: id,
    logical_device: &super::types::LogicalDevice,
    alpha_mode: crate::types::SurfaceAlphaMode,
) {
    let pixel_format = if logical_device.memory.discrete {
        MTLPixelFormat::BGRA8Unorm
    } else {
        MTLPixelFormat::RGBA8Unorm
    };
    let opaque = if alpha_mode == crate::types::SurfaceAlphaMode::PreMultiplied {
        NO
    } else {
        YES
    };
    unsafe {
        let () = msg_send![layer, setDevice: objc2::rc::Retained::as_ptr(&logical_device.device)];
        let () = msg_send![layer, setPixelFormat: pixel_format];
        let () = msg_send![layer, setFramebufferOnly: NO];
        let () = msg_send![layer, setOpaque: opaque];
    }
}

/// Attach a new `CAMetalLayer` to `view`.
///
/// # Safety
/// `view` must be a live `NSView`/`UIView` outliving this call.
unsafe fn install_layer(
    view: id,
    logical_device: &super::types::LogicalDevice,
    alpha_mode: crate::types::SurfaceAlphaMode,
) -> InstalledLayer {
    unsafe {
        let layer: id = msg_send![class!(CAMetalLayer), layer];
        #[cfg(target_os = "macos")]
        {
            configure_layer(layer, logical_device, alpha_mode);
            let () = msg_send![view, setWantsLayer: YES];
            let () = msg_send![view, setLayer: layer];
            InstalledLayer { layer }
        }
        #[cfg(target_os = "ios")]
        {
            let scale: f64 = msg_send![view, contentScaleFactor];
            let existing: id = msg_send![view, layer];
            let is_metal: objc2::runtime::Bool =
                msg_send![existing, isKindOfClass: class!(CAMetalLayer)];
            let hosted_as_sublayer = is_metal == NO;
            let layer = if hosted_as_sublayer {
                let bounds: NSRect = msg_send![view, bounds];
                let () = msg_send![layer, setFrame: bounds];
                let mask: usize = 18;
                let () = msg_send![layer, setAutoresizingMask: mask];
                let () = msg_send![existing, addSublayer: layer];
                layer
            } else {
                existing
            };
            configure_layer(layer, logical_device, alpha_mode);
            let () = msg_send![layer, setContentsScale: scale];
            InstalledLayer {
                layer,
                hosted_as_sublayer,
            }
        }
    }
}

/// Drawable size of `view` in pixels.
///
/// # Safety
/// `view` must be a live `NSView`/`UIView`.
unsafe fn view_pixel_size(view: id) -> (f64, f64) {
    unsafe {
        #[cfg(target_os = "macos")]
        {
            let r: NSRect = msg_send![view, frame];
            (r.size.width, r.size.height)
        }
        #[cfg(target_os = "ios")]
        {
            let r: NSRect = msg_send![view, bounds];
            let scale: f64 = msg_send![view, contentScaleFactor];
            (r.size.width * scale, r.size.height * scale)
        }
    }
}

fn new_depth_texture(
    device: &mtl::DeviceRef,
    format: crate::types::DepthFormat,
    width: u32,
    height: u32,
) -> Result<mtl::Texture> {
    let depth_desc = mtl::MTLTextureDescriptor::new();
    unsafe {
        depth_desc.setWidth(mtl::ns_uint(width));
        depth_desc.setHeight(mtl::ns_uint(height));
    }
    depth_desc.setPixelFormat(depth_format_to_mtl(format));
    depth_desc.setUsage(MTLTextureUsage::RenderTarget);
    depth_desc.setStorageMode(MTLStorageMode::Private);
    device
        .newTextureWithDescriptor(&depth_desc)
        .map(mtl::Texture::from)
        .context("newTextureWithDescriptor returned nil for depth texture")
}

/// Pixel format follows the device; `PreMultiplied` makes the layer non-opaque.
/// Depth buffer created when `config.depth_format` is `Some`.
pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    window: &dyn HasWindowHandle,
    _display: &dyn HasDisplayHandle,
    config: &crate::types::SurfaceConfig,
) -> Result<SurfaceHandle> {
    let depth_format = config.depth_format;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let view = native_view(window)?;

    let (installed, width, height) = unsafe {
        let installed = install_layer(view, logical_device, config.alpha_mode);
        let (fw, fh) = view_pixel_size(view);
        let () = msg_send![installed.layer, setDrawableSize: NSSize::new(fw, fh)];
        (
            installed,
            sat_u32_from_f64(fw).max(1),
            sat_u32_from_f64(fh).max(1),
        )
    };
    let layer = installed.layer;
    let depth_texture = depth_format
        .map(|df| new_depth_texture(&logical_device.device, df, width, height))
        .transpose()?;

    let bindless_storage_slots: [u32; MAX_FRAMES_IN_FLIGHT] = std::array::from_fn(|_| {
        logical_device
            .resource_registry
            .reserve_storage_image_slot()
    });

    let handle = state.resources.next_surface_handle;
    state.resources.next_surface_handle += 1;

    state.resources.surfaces.insert(
        handle,
        SurfaceState {
            device_handle,
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            depth_format,
            depth_texture,
            current_frame: 0,
            layer: layer.cast::<std::ffi::c_void>(),
            #[cfg(target_os = "ios")]
            ios_hosted_as_sublayer: installed.hosted_as_sublayer,
            drawable_slots: std::array::from_fn(|_| None),
            drawable_texture_handles: std::array::from_fn(|_| None),
            current_texture_handle: None,
            bindless_storage_slots,
            bindless_slot_last_use: [0; MAX_FRAMES_IN_FLIGHT],
            present_mode: PresentMode::Auto,
            frame_pending_gpu_commands: Vec::new(),
            pending_acquire_count: 0,
            last_acquired_image_index: None,
        },
    );
    tracing::info!(
        "Created Metal surface {} (bindless storage slots={:?})",
        handle,
        bindless_storage_slots
    );
    Ok(handle)
}

pub(super) fn destroy(state: &mut MetalState, surface: SurfaceHandle) {
    let (device_handle, slots, drawable_texture_handles, drawable_slots, current_texture_handle) =
        state.resources.surfaces.get(&surface).map_or(
            (
                None,
                None,
                [None; MAX_FRAMES_IN_FLIGHT],
                [None; MAX_FRAMES_IN_FLIGHT],
                None,
            ),
            |s| {
                (
                    Some(s.device_handle),
                    Some(s.bindless_storage_slots),
                    s.drawable_texture_handles,
                    s.drawable_slots,
                    s.current_texture_handle,
                )
            },
        );

    for (tex_handle, drawable) in drawable_texture_handles.into_iter().zip(drawable_slots) {
        if let Some(tex_handle) = tex_handle {
            unregister_surface_texture(state, tex_handle);
        }
        if let Some(d) = drawable {
            unsafe {
                let (): () = msg_send![d as id, release];
            }
        }
    }
    if let Some(tex_handle) = current_texture_handle {
        unregister_surface_texture(state, tex_handle);
    }

    if let (Some(dev), Some(slot_arr)) = (device_handle, slots)
        && let Some(logical_device) = state.devices.logical.get(&dev)
    {
        let mut registry = logical_device.descriptors.lock_unpoisoned();
        for &local in &slot_arr {
            registry.release_storage_image_slot(local);
        }
    }

    state.resources.surfaces.remove(&surface);
}

struct AcquireSlot {
    device_handle: DeviceHandle,
    width: u32,
    height: u32,
    format: TextureFormat,
    frame_slot: usize,
    bindless_slot: u32,
}

fn begin_acquire(state: &mut MetalState, surface: SurfaceHandle) -> Result<AcquireSlot> {
    let ss = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;
    let layer = ss.layer as id;
    let size: NSSize = unsafe { msg_send![layer, drawableSize] };
    ss.width = sat_u32_from_f64(size.width).max(1);
    ss.height = sat_u32_from_f64(size.height).max(1);
    ss.current_frame = (ss.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
    let frame_slot = ss.current_frame;
    Ok(AcquireSlot {
        device_handle: ss.device_handle,
        width: ss.width,
        height: ss.height,
        format: ss.format,
        frame_slot,
        bindless_slot: *ss.bindless_storage_slots.at(frame_slot)?,
    })
}

fn wait_for_slot(
    state: &MetalState,
    surface: SurfaceHandle,
    ctx: super::ContextHandle,
    device_handle: DeviceHandle,
    frame_slot: usize,
) -> Result<()> {
    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

    let ss = state
        .resources
        .surfaces
        .get(&surface)
        .context("Invalid surface handle")?;
    let mut slot_busy_until = *ss.bindless_slot_last_use.at(frame_slot)?;
    if ss.drawable_slots.at(frame_slot)?.is_some()
        && let Some(sc_arc) = state.contexts.map.get(&ctx)
    {
        slot_busy_until = slot_busy_until.max(
            sc_arc
                .lock_unpoisoned()
                .last_committed_timeline
                .unwrap_or(0),
        );
    }
    if slot_busy_until <= super::context::device_retired(state, device_handle) {
        return Ok(());
    }
    let _wz = crate::tracy_zone!("mtl.surface.acquire.wait_slot");
    anyhow::ensure!(
        super::context::wait_until_device_seq_at_least(
            state,
            device_handle,
            slot_busy_until,
            TIMEOUT,
        ),
        "surface acquire timed out waiting for timeline {slot_busy_until} to free bindless slot"
    );
    Ok(())
}

fn release_unpresented_drawable(
    state: &mut MetalState,
    surface: SurfaceHandle,
    frame_slot: usize,
) -> Result<()> {
    if let Some(tex_handle) = state
        .resources
        .surfaces
        .get(&surface)
        .map(|s| s.drawable_texture_handles.at(frame_slot).copied())
        .transpose()?
        .flatten()
    {
        tracing::warn!("Previous drawable in slot {frame_slot} was not presented; cleaning up");
        unregister_surface_texture(state, tex_handle);
    }
    if let Some(ss) = state.resources.surfaces.get_mut(&surface) {
        if let Some(d) = ss.drawable_slots.at_mut(frame_slot)?.take() {
            unsafe {
                let (): () = msg_send![d as id, release];
            }
        }
        *ss.drawable_texture_handles.at_mut(frame_slot)? = None;
    }
    Ok(())
}

fn next_drawable(
    state: &mut MetalState,
    layer: id,
    slot: &AcquireSlot,
) -> Result<(*mut std::ffi::c_void, TextureHandle)> {
    autoreleasepool(|_| {
        let _dz = crate::tracy_zone!("mtl.surface.nextDrawable");
        let drawable: id = unsafe { msg_send![layer, nextDrawable] };

        if super::api_log::enabled() {
            super::api_log::log_next_drawable(drawable != nil);
        }
        anyhow::ensure!(drawable != nil, crate::error::SurfaceError::Timeout);
        unsafe {
            let () = msg_send![drawable, retain];
        }

        let texture_ptr: *mut AnyObject = unsafe { msg_send![drawable, texture] };
        let texture: &mtl::TextureRef = unsafe { &*(texture_ptr as *const mtl::TextureRef) };
        let tex_handle = register_surface_texture(
            state,
            slot.device_handle,
            texture,
            slot.width,
            slot.height,
            slot.format,
            slot.bindless_slot,
        )?;
        Ok((drawable.cast::<std::ffi::c_void>(), tex_handle))
    })
}

fn record_acquired(
    state: &mut MetalState,
    surface: SurfaceHandle,
    frame_slot: usize,
    drawable_ptr: *mut std::ffi::c_void,
    tex_handle: TextureHandle,
) -> Result<u32> {
    let ss = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;
    let image_index = u32::try_from(frame_slot)?;
    *ss.drawable_slots.at_mut(frame_slot)? = Some(drawable_ptr);
    *ss.drawable_texture_handles.at_mut(frame_slot)? = Some(tex_handle);
    ss.current_texture_handle = Some(tex_handle);
    ss.last_acquired_image_index = Some(image_index);
    ss.pending_acquire_count = ss.pending_acquire_count.saturating_add(1);
    Ok(image_index)
}

/// `nextDrawable` in an autorelease pool; exactly one drawable and one texture
/// ref retained before the pool drains. Handle valid until `present()`.
pub(super) fn acquire(
    state: &mut MetalState,
    surface: SurfaceHandle,
    ctx: super::ContextHandle,
) -> Result<(SwapchainImageHandle, u32)> {
    let _tz = crate::tracy_zone!("mtl.surface.acquire");

    let slot = begin_acquire(state, surface)?;
    wait_for_slot(state, surface, ctx, slot.device_handle, slot.frame_slot)?;
    release_unpresented_drawable(state, surface, slot.frame_slot)?;

    let layer = state
        .resources
        .surfaces
        .get(&surface)
        .context("Invalid surface handle")?
        .layer as id;
    let (drawable_ptr, tex_handle) = next_drawable(state, layer, &slot)?;
    let image_index = record_acquired(state, surface, slot.frame_slot, drawable_ptr, tex_handle)?;

    if let Some(sc_arc) = state.contexts.map.get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainAcquired { image_index });
    }

    if let Some(ld) = state.devices.logical.get(&slot.device_handle) {
        if let Some(sc_arc) = state.contexts.map.get(&ctx) {
            super::drain_context_deletion_queue_to_signaled(sc_arc);
        }
        let retired = super::context::device_retired(state, slot.device_handle);
        ld.process_deletion_queue_up_to(
            retired,
            Some(&super::context::snapshot_context_completed_values(
                state,
                slot.device_handle,
            )),
        );
    }

    Ok((image_index as SwapchainImageHandle, image_index))
}

pub(super) fn frame_texture(state: &MetalState, surface: SurfaceHandle) -> Option<TextureHandle> {
    state
        .resources
        .surfaces
        .get(&surface)
        .and_then(|s| s.current_texture_handle)
}

pub(super) fn prepare_present_work(
    state: &mut MetalState,
    frame: crate::backend::FrameToken,
    _submit_tv: TimelineValue,
) -> Result<Box<dyn PresentGpuWork>> {
    let surface = frame.surface;
    let present_slot = frame.present_slot as usize;
    let ctx = frame.context;

    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;
    let device_handle = surface_state.device_handle;
    let return_image = surface_state.last_acquired_image_index;
    let drawable_ptr = surface_state.drawable_slots.at_mut(present_slot)?.take();
    let tex_handle = surface_state
        .drawable_texture_handles
        .at_mut(present_slot)?
        .take();
    if surface_state.current_texture_handle == tex_handle {
        surface_state.current_texture_handle = None;
    }
    surface_state.last_acquired_image_index = None;

    let Some(drawable_ptr) = drawable_ptr else {
        let present_timeline = if state.devices.logical.contains_key(&device_handle) {
            state.contexts.map.get(&ctx).map_or_else(
                || super::context::device_retired(state, device_handle),
                super::drain_context_deletion_queue_to_signaled,
            )
        } else {
            super::context::device_retired(state, device_handle)
        };
        let retired = super::context::device_retired(state, device_handle);
        if let Some(ld) = state.devices.logical.get(&device_handle) {
            ld.process_deletion_queue_up_to(
                retired,
                Some(&super::context::snapshot_context_completed_values(
                    state,
                    device_handle,
                )),
            );
        }
        return Ok(Box::new(MetalSkipPresentGpuWork {
            frame,
            present_timeline,
        }));
    };

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Runtime no longer valid")?
        .clone();
    let sc_arc = state
        .contexts
        .map
        .get(&ctx)
        .context("Invalid context handle")?
        .clone();
    let (timeline_event, waiter, signal_queue_present, return_pending) = {
        let sc = sc_arc.lock_unpoisoned();
        (
            sc.timeline_event.clone(),
            sc.timeline_waiter.clone(),
            Arc::clone(&sc.signal_queue),
            sc.pending_swapchain_returns.clone(),
        )
    };

    Ok(Box::new(MetalPresentGpuWork {
        frame,
        surface,
        drawable_ptr: drawable_ptr as usize,
        tex_handle,
        logical_device,
        sc_arc,
        timeline_event,
        waiter,
        signal_queue_present,
        return_pending,
        return_image,
    }))
}

pub(super) fn finish_present(
    state: &mut MetalState,
    finish: &PresentFinishState,
    _submit_tv: TimelineValue,
) -> Result<TimelineValue> {
    let surface = finish.frame.surface;
    let present_slot = finish.frame.present_slot as usize;
    let ctx = finish.frame.context;
    let device_handle = state
        .resources
        .surfaces
        .get(&surface)
        .map(|s| s.device_handle)
        .context("Invalid surface handle")?;

    if finish.present_ok {
        if let Some(th) = finish.scratch_texture {
            unregister_surface_texture(state, th);
        }
        if let Some(surface_state) = state.resources.surfaces.get_mut(&surface) {
            *surface_state.drawable_slots.at_mut(present_slot)? = None;
            *surface_state
                .drawable_texture_handles
                .at_mut(present_slot)? = None;
            let last_use = surface_state.bindless_slot_last_use.at_mut(present_slot)?;
            *last_use = (*last_use).max(finish.present_timeline);
        }
    }

    if let Some(signal_timeline) = finish.signal_timeline
        && let Some(sc_arc) = state.contexts.map.get(&ctx)
    {
        let sc = &mut *sc_arc.lock_unpoisoned();
        sc.last_submitted_seq = signal_timeline;
        super::drain_completed_cbs(sc);
    }

    if let Some(ld) = state.devices.logical.get(&device_handle) {
        if let Some(sc_arc) = state.contexts.map.get(&ctx) {
            super::drain_context_deletion_queue_to_signaled(sc_arc);
        }
        let retired = super::context::device_retired(state, device_handle);
        ld.process_deletion_queue_up_to(
            retired,
            Some(&super::context::snapshot_context_completed_values(
                state,
                device_handle,
            )),
        );
    }

    Ok(finish.present_timeline)
}

pub(super) fn submit_frame(state: &mut MetalState, frame: &FrameToken) -> Result<TimelineValue> {
    let pending = {
        let surf = state
            .resources
            .surfaces
            .get_mut(&frame.surface)
            .context("Invalid surface handle")?;
        std::mem::take(&mut surf.frame_pending_gpu_commands)
    };

    if !pending.is_empty() {
        return compute::submit(state, frame.context, &pending, None);
    }

    let sc_arc = state
        .contexts
        .map
        .get(&frame.context)
        .context("Invalid context handle")?;
    let sc = sc_arc.lock_unpoisoned();
    Ok(sc
        .timeline_event
        .signaledValue()
        .max(sc.last_committed_timeline.unwrap_or(0)))
}

struct MetalSkipPresentGpuWork {
    frame: crate::backend::FrameToken,
    present_timeline: TimelineValue,
}

impl PresentGpuWork for MetalSkipPresentGpuWork {
    fn run(self: Box<Self>) -> Result<PresentFinishState> {
        Ok(PresentFinishState {
            frame: self.frame,
            return_fence: 0,
            scratch_texture: None,
            scratch_layout_updated: false,
            present_timeline: self.present_timeline,
            copy_timeline: None,
            frame_compute_timeline: None,
            signal_timeline: None,
            render_pass_submitted: false,
            present_ok: false,
        })
    }
}

struct MetalPresentGpuWork {
    frame: crate::backend::FrameToken,
    surface: SurfaceHandle,
    /// Retained drawable as `usize` for `Send`.
    drawable_ptr: usize,
    tex_handle: Option<TextureHandle>,
    logical_device: SharedLogicalDevice,
    sc_arc: SharedMetalSubmissionContext,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    signal_queue_present: Arc<crate::signal::SignalQueue>,
    return_pending: Arc<std::sync::Mutex<Vec<(SurfaceHandle, u32)>>>,
    return_image: Option<u32>,
}

impl PresentGpuWork for MetalPresentGpuWork {
    fn run(self: Box<Self>) -> Result<PresentFinishState> {
        let _tz = crate::tracy_zone!("mtl.present.gpu");
        let owned_command_buffer = autoreleasepool(|_| {
            self.logical_device
                .command_queue
                .commandBuffer()
                .map(mtl::CommandBuffer::from)
                .ok_or_else(|| anyhow::anyhow!("commandBuffer returned nil"))
        })?;
        // Present must not signal ahead of an earlier-allocated submission still
        // enqueueing; see `LogicalDevice::commit_order_lock`.
        let _commit_order = self.logical_device.commit_order_lock.lock_unpoisoned();
        let signal_value = super::pending_submit::preallocate_device_timeline(&self.logical_device);
        super::pending_submit::enqueue_metal_present(
            &self.logical_device,
            owned_command_buffer,
            signal_value,
            self.timeline_event,
            self.waiter,
            &self.sc_arc,
            self.surface,
            self.drawable_ptr,
            self.return_image,
            self.signal_queue_present,
            self.return_pending,
        )?;

        Ok(PresentFinishState {
            frame: self.frame,
            return_fence: 0,
            scratch_texture: self.tex_handle,
            scratch_layout_updated: false,
            present_timeline: signal_value,
            copy_timeline: None,
            frame_compute_timeline: None,
            signal_timeline: Some(signal_value),
            render_pass_submitted: false,
            present_ok: true,
        })
    }
}

pub(super) fn capabilities(
    state: &MetalState,
    surface: SurfaceHandle,
) -> Result<crate::types::SurfaceCapabilities> {
    use crate::types::{SurfaceAlphaMode, SurfaceCapabilities};
    let surface_state = state
        .resources
        .surfaces
        .get(&surface)
        .context("Invalid surface handle")?;
    Ok(SurfaceCapabilities {
        formats: vec![surface_state.format],
        present_modes: vec![PresentMode::Fifo, PresentMode::Immediate],
        alpha_modes: vec![SurfaceAlphaMode::Opaque, SurfaceAlphaMode::PreMultiplied],
    })
}

pub(super) fn set_present_mode(
    state: &mut MetalState,
    surface: SurfaceHandle,
    mode: PresentMode,
) -> Result<()> {
    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;

    let layer = surface_state.layer as id;
    let sync_enabled = match mode {
        PresentMode::Immediate => false,
        PresentMode::Fifo | PresentMode::Mailbox | PresentMode::Auto => true,
    };
    unsafe {
        let () = msg_send![layer, setDisplaySyncEnabled: sync_enabled];
    }
    surface_state.present_mode = mode;
    tracing::debug!(
        "Set surface {} present mode to {:?} (displaySyncEnabled={})",
        surface,
        mode,
        sync_enabled
    );
    Ok(())
}

pub(super) fn resize(
    state: &mut MetalState,
    surface: SurfaceHandle,
    width: u32,
    height: u32,
) -> Result<()> {
    let surface_state = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;

    surface_state.width = width;
    surface_state.height = height;

    if let Some(df) = surface_state.depth_format {
        let logical_device = state
            .devices
            .logical
            .get(&surface_state.device_handle)
            .context("Runtime no longer valid")?;

        let w = width.max(1);
        let h = height.max(1);
        let depth_desc = mtl::MTLTextureDescriptor::new();
        unsafe {
            depth_desc.setWidth(mtl::ns_uint(w));
            depth_desc.setHeight(mtl::ns_uint(h));
        }
        depth_desc.setPixelFormat(depth_format_to_mtl(df));
        depth_desc.setUsage(MTLTextureUsage::RenderTarget);
        depth_desc.setStorageMode(MTLStorageMode::Private);
        surface_state.depth_texture = Some(
            logical_device
                .device
                .newTextureWithDescriptor(&depth_desc)
                .map(mtl::Texture::from)
                .ok_or_else(|| anyhow::anyhow!("newTextureWithDescriptor returned nil"))?,
        );
    }

    let layer = surface_state.layer as id;
    let size = NSSize::new(f64::from(width), f64::from(height));
    unsafe {
        #[cfg(target_os = "ios")]
        if surface_state.ios_hosted_as_sublayer {
            let superlayer: id = msg_send![layer, superlayer];
            if superlayer != nil {
                let bounds: NSRect = msg_send![superlayer, bounds];
                let () = msg_send![layer, setFrame: bounds];
            }
        }
        let () = msg_send![layer, setDrawableSize: size];
    }

    surface_state.pending_acquire_count = 0;
    if let Some(device_handle) = state
        .resources
        .surfaces
        .get(&surface)
        .map(|s| s.device_handle)
    {
        for sc_arc in state.contexts.map.values() {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device == device_handle {
                sc.pending_swapchain_returns.lock_unpoisoned().clear();
            }
        }
    }

    tracing::debug!("Resized surface {} to {}x{}", surface, width, height);
    Ok(())
}

pub(super) fn size(state: &MetalState, surface: SurfaceHandle) -> (u32, u32) {
    state
        .resources
        .surfaces
        .get(&surface)
        .map_or((0, 0), |s| (s.width, s.height))
}

pub(super) fn format(state: &MetalState, surface: SurfaceHandle) -> TextureFormat {
    state
        .resources
        .surfaces
        .get(&surface)
        .map_or(TextureFormat::Rgba8Unorm, |s| s.format)
}

/// Register the drawable texture at the surface's rotating slot; only the texture
/// object at that offset is rewritten per frame. Owned via an explicit retain
/// (never cast `&TextureRef` to `&Texture` and clone: UB / PAC faults).
fn register_surface_texture(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    texture: &mtl::TextureRef,
    width: u32,
    height: u32,
    format: TextureFormat,
    bindless_slot: u32,
) -> Result<TextureHandle> {
    let handle = state.resources.next_texture_handle;
    state.resources.next_texture_handle += 1;

    let texture_owned = objc2::Message::retain(texture);

    let global_idx = {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Runtime no longer valid")?;

        logical_device
            .resource_registry
            .bind_storage_image_slot(handle, bindless_slot);
        let global = ResourceRegistry::storage_image_global_index(bindless_slot);

        let encoded_length =
            mtl::u64_from_ns(logical_device.storage_image_encoder.encoded_length());
        let offset = u64::from(global) * encoded_length;
        if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
            logical_device.storage_image_encoder.encode_texture(
                logical_device.argument_buffer.as_ref(),
                offset,
                &texture_owned,
            );
        } else {
            tracing::error!(
                "register_surface_texture: argument buffer overflow — \
                 offset {offset} + encoded_length {encoded_length} exceeds \
                 ARGUMENT_BUFFER_SIZE {ARGUMENT_BUFFER_SIZE}; \
                 drawable will not be encoded and compute shaders may see a stale binding"
            );
        }

        global
    };

    state.resources.textures.insert(
        &handle,
        TextureState {
            device_handle,
            width,
            height,
            format,
            texture: texture_owned.into(),
            mip_levels: 1,
            storage_arg_indices: vec![bindless_slot],
            storage_views: Vec::new(),
            sampled_arg_buffer_index: None,
            is_storage_image: true,
            slot_owned_externally: true,
            is_heap_allocated: false,
        },
    );

    tracing::debug!(
        "Encoded surface drawable into texture {} ({}x{}, bindless storage local={}, global={})",
        handle,
        width,
        height,
        bindless_slot,
        global_idx,
    );

    Ok(handle)
}

/// Release the per-frame handle; the bindless slot stays reserved until destroy.
fn unregister_surface_texture(state: &mut MetalState, tex_handle: TextureHandle) {
    if let Some(tex_state) = state.resources.textures.remove(&tex_handle) {
        if let Some(device) = state.devices.logical.get(&tex_state.device_handle) {
            device.resource_registry.unregister_texture(tex_handle);
        }
        tracing::debug!("Unregistered surface drawable texture {}", tex_handle);
    }
}

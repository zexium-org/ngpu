//! Surface and swapchain management for window presentation.
//!
//! ## Presentation strategy — scratch-texture path (max throughput)
//!
//! Instead of writing compute results directly to the swapchain image, each
//! frame slot owns a device-local **scratch texture** (`ScratchTextureSlot`).
//! Compute shaders write to the scratch image in `GENERAL` layout, exactly as
//! they would on DX12's UAV scratch buffer.  At present time the scratch is
//! copied into the acquired swapchain image in a single `vkCmdCopyImage`.
//!
//! This decouples the CPU's render phase from WSI image availability:
//! `vkAcquireNextImageKHR` is called in `acquire()` immediately (semaphore-
//! only, no CPU fence wait), so CPU recording proceeds without stalling.
//! The GPU-side `image_available_semaphore` gates the copy submit.
//!
//! 1. **`acquire()`** — waits on the per-frame-slot timeline value (via
//!    `vkWaitSemaphores`, near-zero cost since the value from N frames ago is
//!    long past), calls `vkAcquireNextImageKHR` (semaphore-only, no CPU fence).
//!    CPU bookkeeping runs next.  The slot's `ScratchTextureSlot` is lazily
//!    created and its `TextureHandle` is returned as the frame texture.
//!
//! 2. **Middle of frame** — Ngpu's runtime submits compute work normally.
//!    Task-graph splitting/fusion remains a runtime decision; surface WSI
//!    only observes the final timeline value. Compute writes to the scratch
//!    image in `GENERAL` layout. The swapchain image is not touched.
//!
//! 3. **`present()`** — records a one-shot copy CB:
//!    `scratch GENERAL→TRANSFER_SRC`, `swapchain UNDEFINED→TRANSFER_DST`,
//!    `vkCmdCopyImage`, `scratch TRANSFER_SRC→GENERAL`,
//!    `swapchain TRANSFER_DST→PRESENT_SRC_KHR`.  When compute and graphics use
//!    different queue families the scratch image is created `CONCURRENT` across
//!    both families so layout barriers suffice (no queue-family ownership transfer).
//!    The copy CB is submitted in a **single `vkQueueSubmit2`** waiting on
//!    `image_available_semaphore` and the runtime's final timeline value,
//!    signalling `render_finished_semaphore` and advancing the timeline. Then
//!    `vkQueuePresentKHR`.
//!
//! NOTE: making the scratch-texture strategy opt-in / configurable (e.g. for
//! a latency-sensitive mode that sacrifices throughput for lower frame
//! latency) is future work.  The current design is pure max-throughput.
//!
//! ## Graphics (render-pass) path — unchanged
//!
//! When a caller submits a render pass via `surface::render()`, it still
//! writes directly to the swapchain image using the pre-recorded per-image
//! barrier CBs (`swapchain_prep_command_buffers` /
//! `swapchain_render_present_command_buffers`).  The scratch texture is not
//! touched in that path.

use super::types::{
    self, FrameSync, LogicalDevice, MAX_FRAMES_IN_FLIGHT, SharedTextureTable, SurfaceState,
    TextureState,
};
use super::utils::{depth_aspect_mask, depth_format_to_vk, find_memory_type, with_image_sharing};
use super::{DeviceHandle, SurfaceHandle, SwapchainImageHandle, TextureHandle};
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use crate::error::SurfaceError;
use crate::handle_map::HandleMapExt;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{
    DepthFormat, PresentMode, SurfaceAlphaMode, SurfaceCapabilities, SurfaceConfig,
    SurfaceFormatPreference, TextureFormat,
};
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::atomic::Ordering;

#[cfg(any(target_os = "windows", target_os = "linux", target_os = "android"))]
use raw_window_handle::RawWindowHandle;

#[cfg(target_os = "linux")]
use raw_window_handle::RawDisplayHandle;

/// スワップチェーン画像のミップ段数。
const SWAPCHAIN_MIP_LEVELS: u32 = 1;

/// Create platform-specific Vulkan surface.
pub(super) fn create_platform_surface(
    instance: &sys::Instance,
    window: &dyn raw_window_handle::HasWindowHandle,
    display: &dyn raw_window_handle::HasDisplayHandle,
) -> Result<sys::Surface> {
    #[cfg(any(target_os = "windows", target_os = "linux", target_os = "android"))]
    let window_handle = window
        .window_handle()
        .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e:?}"))?;

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    let _ = window;

    #[cfg(not(target_os = "linux"))]
    let _ = display;

    #[cfg(target_os = "windows")]
    {
        match window_handle.as_raw() {
            RawWindowHandle::Win32(h) => {
                let create_info = sys::vk_struct!(sys::VkWin32SurfaceCreateInfoKHR {
                    hwnd: h.hwnd.get() as *mut std::ffi::c_void,
                    hinstance: h
                        .hinstance
                        .map_or(std::ptr::null_mut(), |i| i.get() as *mut std::ffi::c_void)
                });

                let win32_surface = instance.clone();
                unsafe { win32_surface.create_win32_surface(&create_info) }
                    .context("Failed to create Win32 surface")
            }
            _ => anyhow::bail!("Expected Win32 window handle on Windows"),
        }
    }

    #[cfg(target_os = "linux")]
    {
        let display_handle = display
            .display_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get display handle: {e:?}"))?;

        match (window_handle.as_raw(), display_handle.as_raw()) {
            (RawWindowHandle::Wayland(w), RawDisplayHandle::Wayland(d)) => {
                let create_info = sys::vk_struct!(sys::VkWaylandSurfaceCreateInfoKHR {
                    display: d.display.as_ptr().cast(),
                    surface: w.surface.as_ptr().cast()
                });

                let wayland_surface = instance.clone();
                unsafe { wayland_surface.create_wayland_surface(&create_info) }
                    .context("Failed to create Wayland surface")
            }
            _ => anyhow::bail!(
                "Expected Wayland window/display handles on Linux (X11 not supported)"
            ),
        }
    }

    #[cfg(target_os = "android")]
    {
        match window_handle.as_raw() {
            RawWindowHandle::AndroidNdk(h) => {
                let create_info = sys::vk_struct!(sys::VkAndroidSurfaceCreateInfoKHR {
                    window: h.a_native_window.as_ptr().cast()
                });
                let android_surface = instance.clone();
                unsafe { android_surface.create_android_surface(&create_info, None) }
                    .context("Failed to create Android surface")
            }
            _ => anyhow::bail!("Expected Android NDK window handle (ANativeWindow)"),
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    {
        let _ = instance;
        anyhow::bail!(
            "Surface creation not supported on this platform - use Metal backend on macOS"
        )
    }
}

/// Command buffers recorded once per swapchain image.
struct PresentCommandBuffers {
    prep: Vec<sys::CommandBuffer>,
    compute_present: Vec<sys::CommandBuffer>,
    render_present: Vec<sys::CommandBuffer>,
}

/// Depth attachment image, its memory and its view.
#[derive(Clone, Copy)]
struct DepthAttachment {
    image: sys::Image,
    memory: sys::DeviceMemory,
    view: sys::ImageView,
}

/// Swapchain state produced by a resize, applied to [`SurfaceState`] in one step.
struct RecreatedSwapchain {
    swapchain: sys::Swapchain,
    images: Vec<sys::Image>,
    image_views: Vec<sys::ImageView>,
    command_buffers: PresentCommandBuffers,
    texture_handles: Vec<TextureHandle>,
    extent: sys::VkExtent2D,
    depth: Option<DepthAttachment>,
}

impl RecreatedSwapchain {
    fn apply_to(self, surface_state: &mut SurfaceState) {
        surface_state.swapchain = self.swapchain;
        surface_state.swapchain_images = self.images;
        surface_state.swapchain_image_views = self.image_views;
        surface_state.swapchain_prep_command_buffers = self.command_buffers.prep;
        surface_state.swapchain_compute_present_command_buffers =
            self.command_buffers.compute_present;
        surface_state.swapchain_render_present_command_buffers =
            self.command_buffers.render_present;
        surface_state.swapchain_texture_handles = self.texture_handles;
        surface_state.width = self.extent.width;
        surface_state.height = self.extent.height;
        surface_state.current_frame = 0;
        surface_state.current_image_index = None;
        surface_state.current_texture_handle = None;
        surface_state.depth_image = self.depth.map(|d| d.image);
        surface_state.depth_memory = self.depth.map(|d| d.memory);
        surface_state.depth_view = self.depth.map(|d| d.view);
        surface_state.present_mode_dirty = false;
        surface_state.pending_acquire_count = 0;
        surface_state.pending_swapchain_returns.clear();
    }
}

/// Whether `candidate` belongs to the format class `preference` names.
fn matches_preference(
    candidate: sys::KnownSurfaceFormat,
    preference: SurfaceFormatPreference,
) -> bool {
    let srgb_encoded =
        candidate.color_space == sys::VkColorSpaceKHR::COLOR_SPACE_SRGB_NONLINEAR_KHR;
    match preference {
        SurfaceFormatPreference::Auto => matches!(
            candidate.format,
            sys::VkFormat::FORMAT_B8G8R8A8_SRGB
                | sys::VkFormat::FORMAT_B8G8R8A8_UNORM
                | sys::VkFormat::FORMAT_R8G8B8A8_SRGB
                | sys::VkFormat::FORMAT_R8G8B8A8_UNORM
        ),
        SurfaceFormatPreference::NonSrgb => {
            srgb_encoded
                && matches!(
                    candidate.format,
                    sys::VkFormat::FORMAT_B8G8R8A8_UNORM | sys::VkFormat::FORMAT_R8G8B8A8_UNORM
                )
        }
        SurfaceFormatPreference::Srgb => {
            srgb_encoded
                && matches!(
                    candidate.format,
                    sys::VkFormat::FORMAT_B8G8R8A8_SRGB | sys::VkFormat::FORMAT_R8G8B8A8_SRGB
                )
        }
        SurfaceFormatPreference::Hdr => {
            candidate.format == sys::VkFormat::FORMAT_R16G16B16A16_SFLOAT
                && candidate.color_space
                    == sys::VkColorSpaceKHR::COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
        }
    }
}

/// Picks the first format matching `preference`, then the first 8-bit RGBA/BGRA format,
/// then the first reported format.
fn select_surface_format(
    formats: &[sys::SurfaceFormat],
    preference: SurfaceFormatPreference,
) -> Result<sys::KnownSurfaceFormat> {
    let known = || formats.iter().filter_map(|f| f.known());
    known()
        .find(|f| matches_preference(*f, preference))
        .or_else(|| known().find(|f| matches_preference(*f, SurfaceFormatPreference::Auto)))
        .or_else(|| known().next())
        .context("No suitable surface format")
}

/// Composite alpha for `requested`; an explicit mode the surface lacks is an error.
fn select_composite_alpha(
    supported: sys::CompositeAlpha,
    requested: SurfaceAlphaMode,
) -> Result<sys::CompositeAlpha> {
    let require = |flag: sys::CompositeAlpha| {
        supported
            .contains(flag)
            .then_some(flag)
            .with_context(|| format!("surface does not support {requested:?} composite alpha"))
    };
    match requested {
        SurfaceAlphaMode::Opaque => require(sys::CompositeAlpha::OPAQUE),
        SurfaceAlphaMode::PreMultiplied => require(sys::CompositeAlpha::PRE_MULTIPLIED),
        SurfaceAlphaMode::Auto => [
            sys::CompositeAlpha::OPAQUE,
            sys::CompositeAlpha::PRE_MULTIPLIED,
            sys::CompositeAlpha::POST_MULTIPLIED,
            sys::CompositeAlpha::INHERIT,
        ]
        .into_iter()
        .find(|flag| supported.contains(*flag))
        .context("surface reports no composite alpha mode"),
    }
}

/// Extent for a new swapchain: the surface's fixed extent, or 800x600 clamped to the driver limits.
fn initial_swapchain_extent(capabilities: &sys::VkSurfaceCapabilitiesKHR) -> sys::VkExtent2D {
    if capabilities.currentExtent.width != u32::MAX {
        return capabilities.currentExtent;
    }
    sys::vk_plain!(sys::VkExtent2D {
        width: capabilities
            .minImageExtent
            .width
            .max(800)
            .min(capabilities.maxImageExtent.width),
        height: capabilities
            .minImageExtent
            .height
            .max(600)
            .min(capabilities.maxImageExtent.height)
    })
}

/// Swapchain image count: above the driver minimum and the frame ring, within the driver maximum.
fn swapchain_image_count(capabilities: &sys::VkSurfaceCapabilitiesKHR) -> u32 {
    let driver_max = if capabilities.maxImageCount > 0 {
        capabilities.maxImageCount
    } else {
        u32::MAX
    };
    (capabilities.minImageCount + 1)
        .max(sat_u32(MAX_FRAMES_IN_FLIGHT) + 1)
        .min(driver_max)
}

fn swapchain_create_info(
    surface: sys::Surface,
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
    format: sys::KnownSurfaceFormat,
    extent: sys::VkExtent2D,
    present_mode: sys::VkPresentModeKHR,
    composite_alpha: sys::CompositeAlpha,
) -> sys::VkSwapchainCreateInfoKHR {
    sys::vk_struct!(sys::VkSwapchainCreateInfoKHR {
        surface: surface.raw(),
        minImageCount: swapchain_image_count(capabilities),
        imageFormat: format.format,
        imageColorSpace: format.color_space,
        imageExtent: extent,
        imageArrayLayers: 1,
        imageUsage: (sys::ImageUsage::COLOR_ATTACHMENT
            | sys::ImageUsage::STORAGE
            | sys::ImageUsage::TRANSFER_DST)
            .bits(),
        imageSharingMode: sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
        preTransform: capabilities.currentTransform,
        compositeAlpha: composite_alpha.bits(),
        presentMode: present_mode,
        clipped: 1
    })
}

fn create_swapchain_image_views(
    device: &sys::Device,
    images: &[sys::Image],
    format: sys::VkFormat,
) -> Result<Vec<sys::ImageView>> {
    images
        .iter()
        .map(|&image| {
            let view_info = sys::vk_struct!(sys::VkImageViewCreateInfo {
                image: image.raw(),
                viewType: sys::VkImageViewType::IMAGE_VIEW_TYPE_2D,
                format: format,
                subresourceRange: sys::VkImageSubresourceRange {
                    aspectMask: sys::ImageAspect::COLOR.bits(),
                    baseMipLevel: 0,
                    levelCount: 1,
                    baseArrayLayer: 0,
                    layerCount: 1
                }
            });
            unsafe { device.create_image_view(&view_info) }
        })
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("Failed to create swapchain image views")
}

fn create_frame_sync_slot(logical_device: &LogicalDevice) -> Result<FrameSync> {
    let semaphore_info = sys::vk_struct!(sys::VkSemaphoreCreateInfo {});
    let image_available_semaphore =
        unsafe { logical_device.device.create_semaphore(&semaphore_info) }
            .context("Failed to create image available semaphore")?;
    let render_finished_semaphore =
        unsafe { logical_device.device.create_semaphore(&semaphore_info) }
            .context("Failed to create render finished semaphore")?;
    let work_done_semaphore = unsafe { logical_device.device.create_semaphore(&semaphore_info) }
        .context("Failed to create work-done semaphore")?;

    let fence_info = sys::vk_struct!(sys::VkFenceCreateInfo {});
    let in_flight_fence = unsafe { logical_device.device.create_fence(&fence_info) }
        .context("Failed to create in-flight fence")?;

    let command_buffers = logical_device
        .allocate_device_cmd_buffers(2)
        .context("Failed to allocate command buffers")?;

    Ok(FrameSync {
        command_buffer: *command_buffers.at(0)?,
        copy_command_buffer: *command_buffers.at(1)?,
        image_available_semaphore,
        work_done_semaphore,
        render_finished_semaphore,
        in_flight_fence,
        fence_pending: false,
        render_pass_submitted: false,
        frame_timeline_value: None,
        last_compute_timeline_value: 0,
        copy_timeline_value: None,
    })
}

fn create_frame_sync(logical_device: &LogicalDevice) -> Result<Vec<FrameSync>> {
    (0..MAX_FRAMES_IN_FLIGHT)
        .map(|_| create_frame_sync_slot(logical_device))
        .collect()
}

/// Creates a `DEVICE_LOCAL` depth image with its memory and view.
fn create_depth_attachment(
    instance: &sys::Instance,
    logical_device: &LogicalDevice,
    depth_format: DepthFormat,
    extent: sys::VkExtent2D,
) -> Result<DepthAttachment> {
    let vk_depth_format = depth_format_to_vk(depth_format);
    let depth_info = sys::vk_struct!(sys::VkImageCreateInfo {
        imageType: sys::VkImageType::IMAGE_TYPE_2D,
        format: vk_depth_format,
        extent: sys::vk_plain!(sys::VkExtent3D {
            width: extent.width,
            height: extent.height,
            depth: 1
        }),
        mipLevels: 1,
        arrayLayers: 1,
        samples: sys::SampleCount::TYPE_1.bits(),
        tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
        usage: sys::ImageUsage::DEPTH_STENCIL_ATTACHMENT.bits(),
        sharingMode: sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
        initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
    });

    let image = unsafe { logical_device.device.create_image(&depth_info) }
        .context("Failed to create surface depth image")?;

    let mem_reqs = unsafe { logical_device.device.get_image_memory_requirements(image) };
    let memory_type = find_memory_type(
        instance,
        logical_device.physical_device,
        mem_reqs.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .context("Failed to find memory type for surface depth buffer")?;

    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_reqs.size,
        memoryTypeIndex: memory_type
    });
    let memory = unsafe { logical_device.device.allocate_memory(&alloc_info) }
        .context("Failed to allocate surface depth memory")?;

    unsafe { logical_device.device.bind_image_memory(image, memory, 0) }
        .context("Failed to bind surface depth memory")?;

    let view_info = sys::vk_struct!(sys::VkImageViewCreateInfo {
        image: image.raw(),
        viewType: sys::VkImageViewType::IMAGE_VIEW_TYPE_2D,
        format: vk_depth_format,
        subresourceRange: sys::VkImageSubresourceRange {
            aspectMask: (depth_aspect_mask(depth_format)).bits(),
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1
        }
    });
    let view = unsafe { logical_device.device.create_image_view(&view_info) }
        .context("Failed to create surface depth view")?;

    Ok(DepthAttachment {
        image,
        memory,
        view,
    })
}

fn alloc_present_command_buffers(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<PresentCommandBuffers> {
    Ok(PresentCommandBuffers {
        prep: alloc_and_record_prep_cbs(logical_device, swapchain_images)?,
        compute_present: alloc_and_record_compute_present_cbs(logical_device, swapchain_images)?,
        render_present: alloc_and_record_render_present_cbs(logical_device, swapchain_images)?,
    })
}

/// Registers one bindless storage texture per swapchain image.
fn register_swapchain_textures(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    images: &[sys::Image],
    format: sys::VkFormat,
    extent: sys::VkExtent2D,
) -> Result<Vec<TextureHandle>> {
    let ngpu_format = super::utils::vk_to_format(format).unwrap_or(TextureFormat::Bgra8UnormSrgb);
    images
        .iter()
        .map(|&image| {
            register_surface_texture(
                devices,
                textures,
                device_handle,
                image,
                format,
                ngpu_format,
                extent.width,
                extent.height,
            )
        })
        .collect()
}

/// Create a new surface for window presentation.
#[expect(clippy::too_many_arguments)]
pub(super) fn create(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    next_surface_handle: &mut SurfaceHandle,
    device_handle: DeviceHandle,
    window: &dyn raw_window_handle::HasWindowHandle,
    display: &dyn raw_window_handle::HasDisplayHandle,
    config: &SurfaceConfig,
) -> Result<SurfaceHandle> {
    let depth_format = config.depth_format;
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let physical_device = logical_device.physical_device;

    let surface = create_platform_surface(instance, window, display)?;

    let surface_loader = instance.clone();
    let capabilities = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
    }
    .context("Failed to get surface capabilities")?;
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
            .context("Failed to get surface formats")?;

    let format = select_surface_format(&formats, config.format_preference)?;
    let composite_alpha = select_composite_alpha(
        sys::CompositeAlpha::from_raw(capabilities.supportedCompositeAlpha),
        config.alpha_mode,
    )?;
    let present_mode = sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR;
    let extent = initial_swapchain_extent(&capabilities);
    let swapchain_info = swapchain_create_info(
        surface,
        &capabilities,
        format,
        extent,
        present_mode,
        composite_alpha,
    );

    let swapchain_loader = logical_device.device.clone();
    let swapchain = unsafe { swapchain_loader.create_swapchain(&swapchain_info) }
        .context("Failed to create swapchain")?;
    let swapchain_images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }
        .context("Failed to get swapchain images")?;
    let swapchain_image_views =
        create_swapchain_image_views(&logical_device.device, &swapchain_images, format.format)?;

    let frame_sync = create_frame_sync(logical_device)?;
    let depth = depth_format
        .map(|df| create_depth_attachment(instance, logical_device, df, extent))
        .transpose()?;

    let handle = *next_surface_handle;
    *next_surface_handle += 1;

    let command_buffers = alloc_present_command_buffers(logical_device, &swapchain_images)?;
    let swapchain_texture_handles = register_swapchain_textures(
        devices,
        textures,
        device_handle,
        &swapchain_images,
        format.format,
        extent,
    )?;

    surfaces.insert(
        handle,
        SurfaceState {
            device_handle,
            surface,
            swapchain,
            swapchain_images,
            swapchain_image_views,
            swapchain_prep_command_buffers: command_buffers.prep,
            swapchain_compute_present_command_buffers: command_buffers.compute_present,
            swapchain_render_present_command_buffers: command_buffers.render_present,
            swapchain_texture_handles,
            width: extent.width,
            height: extent.height,
            format: format.format,
            color_space: format.color_space,
            composite_alpha,
            suboptimal: false,
            present_mode,
            present_mode_dirty: false,
            current_frame: 0,
            current_image_index: None,
            frame_sync,
            depth_format,
            depth_image: depth.map(|d| d.image),
            depth_memory: depth.map(|d| d.memory),
            depth_view: depth.map(|d| d.view),
            scratch_texture_slots: (0..MAX_FRAMES_IN_FLIGHT).map(|_| None).collect(),
            current_texture_handle: None,
            frame_pending_gpu_commands: Vec::new(),
            pending_acquire_count: 0,
            pending_swapchain_returns: Vec::new(),
        },
    );

    tracing::info!(
        "Created surface {}x{} with {} images",
        extent.width,
        extent.height,
        swapchain_info.minImageCount
    );
    Ok(handle)
}

#[derive(Clone, Copy)]
enum DestroyDeviceRef<'a> {
    Owned(&'a types::LogicalDevice),
    Map(&'a HashMap<DeviceHandle, types::SharedLogicalDevice>),
}

impl DestroyDeviceRef<'_> {
    fn get_ld(&self, device_handle: DeviceHandle) -> Option<&types::LogicalDevice> {
        match self {
            Self::Owned(ld) => Some(ld),
            Self::Map(map) => map.get(&device_handle).map(std::convert::AsRef::as_ref),
        }
    }
}

/// Wait only for GPU work tied to `surface_handle`, not the entire device.
///
/// Multi-window apps destroy surfaces one at a time while others keep rendering;
/// `device_wait_idle` here would stall every live window on each close.
fn wait_surface_gpu_idle(state: &super::types::VulkanState, surface_handle: SurfaceHandle) {
    let Some(surface_state) = state.resources.surfaces.get(&surface_handle) else {
        return;
    };
    let device_handle = surface_state.device_handle;
    let Some(ld) = state.devices.logical.get(&device_handle) else {
        return;
    };

    for frame in &surface_state.frame_sync {
        if frame.fence_pending {
            unsafe {
                let _ = ld
                    .device
                    .wait_for_fences(&[frame.in_flight_fence], true, u64::MAX);
            }
        }
    }

    let max_copy_timeline = surface_state
        .frame_sync
        .iter()
        .filter_map(|f| f.copy_timeline_value)
        .max()
        .unwrap_or(0);
    let max_compute_timeline = surface_state
        .frame_sync
        .iter()
        .filter_map(|f| f.frame_timeline_value)
        .chain(
            surface_state
                .frame_sync
                .iter()
                .map(|f| f.last_compute_timeline_value),
        )
        .max()
        .unwrap_or(0);

    if max_copy_timeline > 0 {
        super::context::wait_until_owner_seq_at_least(state, device_handle, max_copy_timeline);
    }
    if max_compute_timeline > 0 {
        super::context::wait_until_device_seq_at_least(state, device_handle, max_compute_timeline);
    }

    if let Some(ld) = state.devices.logical.get(&device_handle) {
        let _ = ld.queues_wait_idle_locked();
    }
}

/// Destroy a surface and all associated resources.
pub(super) fn destroy(state: &mut super::types::VulkanState, surface_handle: SurfaceHandle) {
    wait_surface_gpu_idle(state, surface_handle);
    destroy_impl(
        &state.instance,
        DestroyDeviceRef::Map(&state.devices.logical),
        &mut state.resources.surfaces,
        &state.resources.textures,
        surface_handle,
    );
}

/// Like [`destroy`], but uses an already-resolved logical device (required during
/// `device::destroy`, which removes the device from the map before tearing down surfaces).
pub(super) fn destroy_with_logical_device(
    instance: &sys::Instance,
    logical_device: &types::LogicalDevice,
    _devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    surface_handle: SurfaceHandle,
    gpu_already_idle: bool,
) {
    if !gpu_already_idle {
        tracing::warn!(
            "destroy_with_logical_device called without gpu_already_idle during live teardown"
        );
    }
    destroy_impl(
        instance,
        DestroyDeviceRef::Owned(logical_device),
        surfaces,
        textures,
        surface_handle,
    );
}

fn destroy_impl(
    instance: &sys::Instance,
    device_ref: DestroyDeviceRef<'_>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    surface_handle: SurfaceHandle,
) {
    if let Some(s) = surfaces.get_mut(&surface_handle) {
        s.current_texture_handle = None;
    }
    let device_handle = surfaces.get(&surface_handle).map_or(0, |s| s.device_handle);
    if let Some(handles) = surfaces
        .get_mut(&surface_handle)
        .map(|s| std::mem::take(&mut s.swapchain_texture_handles))
    {
        for th in handles {
            if let Some(logical_device) = device_ref.get_ld(device_handle) {
                unregister_swapchain_texture_with_device(logical_device, textures, th);
            }
        }
    }
    let scratch_image_resources: Vec<(sys::Image, sys::DeviceMemory)> = surfaces
        .get_mut(&surface_handle)
        .map_or_default(|s| std::mem::take(&mut s.scratch_texture_slots))
        .into_iter()
        .flatten()
        .map(|slot| {
            if let Some(logical_device) = device_ref.get_ld(device_handle) {
                unregister_swapchain_texture_with_device(
                    logical_device,
                    textures,
                    slot.texture_handle,
                );
            }
            (slot.image, slot.memory)
        })
        .collect();

    if let Some(mut surface_state) = surfaces.remove(&surface_handle)
        && let Some(logical_device) = device_ref.get_ld(surface_state.device_handle)
    {
        unsafe {
            for frame in &mut surface_state.frame_sync {
                frame.frame_timeline_value = None;
                frame.copy_timeline_value = None;
            }

            for cbs in [
                &surface_state.swapchain_prep_command_buffers,
                &surface_state.swapchain_compute_present_command_buffers,
                &surface_state.swapchain_render_present_command_buffers,
            ] {
                logical_device.free_device_cmd_buffers_now(cbs);
            }

            for frame in surface_state.frame_sync {
                logical_device.free_device_cmd_buffers_now(&[
                    frame.command_buffer,
                    frame.copy_command_buffer,
                ]);
                logical_device
                    .device
                    .destroy_semaphore(frame.image_available_semaphore);
                logical_device
                    .device
                    .destroy_semaphore(frame.work_done_semaphore);
                logical_device
                    .device
                    .destroy_semaphore(frame.render_finished_semaphore);
                logical_device.device.destroy_fence(frame.in_flight_fence);
            }

            for view in surface_state.swapchain_image_views {
                logical_device.device.destroy_image_view(view);
            }

            for (image, memory) in scratch_image_resources {
                logical_device.device.destroy_image(image);
                logical_device.device.free_memory(memory);
            }

            if let Some(depth_view) = surface_state.depth_view {
                logical_device.device.destroy_image_view(depth_view);
            }
            if let Some(depth_image) = surface_state.depth_image {
                logical_device.device.destroy_image(depth_image);
            }
            if let Some(depth_memory) = surface_state.depth_memory {
                logical_device.device.free_memory(depth_memory);
            }

            let swapchain_loader = logical_device.device.clone();
            crate::backend::vulkan::utils::log_failed(
                swapchain_loader.destroy_swapchain(surface_state.swapchain),
                "destroy_swapchain",
            );

            let surface_loader = instance.clone();
            crate::backend::vulkan::utils::log_failed(
                surface_loader.destroy_surface(surface_state.surface),
                "destroy_surface",
            );
        }
    }
}

/// Per-frame-slot values read once at the start of [`acquire`].
struct AcquireFrame {
    device_handle: DeviceHandle,
    current_frame: usize,
    swapchain: sys::Swapchain,
    image_available_semaphore: sys::Semaphore,
}

fn read_acquire_frame(
    state: &super::types::VulkanState,
    surface_handle: SurfaceHandle,
) -> Result<AcquireFrame> {
    let _fz = crate::tracy_zone!("vk.surface.acquire.frame_state");
    let surface_state = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let frame = surface_state.frame_sync.at(surface_state.current_frame)?;
    Ok(AcquireFrame {
        device_handle: surface_state.device_handle,
        current_frame: surface_state.current_frame,
        swapchain: surface_state.swapchain,
        image_available_semaphore: frame.image_available_semaphore,
    })
}

/// Waits until the GPU work that last used `current_frame` and the next slot's compute work has retired.
fn wait_frame_slot_timelines(
    state: &super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    current_frame: usize,
) -> Result<()> {
    let _wz = crate::tracy_zone!("vk.surface.wait_compute");
    let timeline_checks = state
        .validation
        .contains(crate::validation_env::Validation::TIMELINE);
    let surface_state = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let slot_copy = surface_state
        .frame_sync
        .at(current_frame)?
        .copy_timeline_value
        .unwrap_or(0);
    let next_slot = (current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
    let next_compute = surface_state
        .frame_sync
        .at(next_slot)?
        .last_compute_timeline_value;
    if slot_copy > 0 {
        super::context::wait_until_owner_seq_at_least(state, device_handle, slot_copy);
    }
    if next_compute > 0 {
        super::context::wait_until_device_seq_at_least(state, device_handle, next_compute);
    }
    let slot_timeline = slot_copy.max(next_compute);
    if slot_timeline > 0 && timeline_checks {
        let completed = super::context::device_retired(state, device_handle);
        assert!(
            completed >= slot_timeline,
            "vk.acquire: post-wait semaphore counter {completed} < \
             slot_timeline {slot_timeline} \
             (frame={current_frame} next_slot={next_slot} \
             slot_copy={slot_copy} next_compute={next_compute})"
        );
    }
    if timeline_checks
        && next_compute == 0
        && surface_state
            .frame_sync
            .at(next_slot)?
            .copy_timeline_value
            .is_some()
    {
        tracing::warn!(
            current_frame,
            next_slot,
            "vk.acquire: next_slot has no last_compute_timeline_value \
             — RT cache guard will be 0"
        );
    }
    tracing::debug!(
        current_frame,
        next_slot,
        slot_copy,
        next_compute,
        slot_timeline,
        "vk.acquire: waited on timeline"
    );
    Ok(())
}

/// Waits for and resets the slot's in-flight fence when a submit left it pending.
fn wait_frame_fence(
    state: &mut super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    current_frame: usize,
) -> Result<()> {
    let frame = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?
        .frame_sync
        .at(current_frame)?;
    if !frame.fence_pending {
        return Ok(());
    }
    let in_flight_fence = frame.in_flight_fence;

    let _fz = crate::tracy_zone!("vk.surface.acquire.fence_wait");
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Surface's device is invalid")?;
    unsafe {
        logical_device
            .device
            .wait_for_fences(&[in_flight_fence], true, u64::MAX)
            .context("Failed to wait on in-flight fence")?;
        logical_device
            .device
            .reset_fences(&[in_flight_fence])
            .context("Failed to reset in-flight fence")?;
    }
    state
        .resources
        .surfaces
        .require_mut(&surface_handle)?
        .frame_sync
        .at_mut(current_frame)?
        .fence_pending = false;
    Ok(())
}

/// Releases command buffers of every context whose timeline has advanced.
fn reap_completed_timelines(
    state: &super::types::VulkanState,
    device_handle: DeviceHandle,
) -> Result<()> {
    let completed_by_ctx = super::types::snapshot_context_completed_values(
        &state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?
            .device,
        &state.contexts.map,
        device_handle,
    );

    let _tz = crate::tracy_zone!("vk.surface.acquire.reap_timeline");
    for (ctx, ctx_completed) in completed_by_ctx {
        super::compute::reap_timeline_cmd_buffers_up_to(state, ctx, ctx_completed);
    }
    Ok(())
}

fn reset_frame_slot(
    state: &mut super::types::VulkanState,
    surface_handle: SurfaceHandle,
) -> Result<()> {
    let _tz = crate::tracy_zone!("vk.surface.acquire.frame_slot_reset");
    let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
    let cf = surface_state.current_frame;
    surface_state.frame_sync.at_mut(cf)?.render_pass_submitted = false;
    surface_state.frame_sync.at_mut(cf)?.frame_timeline_value = None;
    surface_state
        .frame_sync
        .at_mut(cf)?
        .last_compute_timeline_value = 0;
    surface_state.frame_pending_gpu_commands.clear();
    Ok(())
}

/// Publishes a successfully acquired image: scratch texture, signal and frame advance.
fn commit_acquired_image(
    state: &mut super::types::VulkanState,
    surface_handle: SurfaceHandle,
    ctx: super::ContextHandle,
    frame: &AcquireFrame,
    image_index: u32,
) -> Result<()> {
    state
        .resources
        .surfaces
        .require_mut(&surface_handle)?
        .current_image_index = Some(image_index);

    let scratch_handle = ensure_scratch_texture_slot(
        state,
        surface_handle,
        frame.device_handle,
        frame.current_frame,
    )?;

    let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
    surface_state.current_texture_handle = Some(scratch_handle);
    surface_state.pending_acquire_count = surface_state.pending_acquire_count.saturating_add(1);

    if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainAcquired { image_index });
    }

    state
        .resources
        .surfaces
        .require_mut(&surface_handle)?
        .current_frame = (frame.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
    Ok(())
}

/// Acquire the next swapchain image for rendering.
///
/// Calls `vkAcquireNextImageKHR` with semaphore-only synchronisation (no CPU
/// fence) so the presentation engine's image handoff does not block the CPU.
/// The acquired image is used at `present()` time as the copy destination;
/// the caller writes to the per-slot **scratch texture** returned here.
pub(super) fn acquire(
    state: &mut super::types::VulkanState,
    surface_handle: SurfaceHandle,
    ctx: super::ContextHandle,
) -> Result<(SwapchainImageHandle, u32)> {
    let _tz = crate::tracy_zone!("vk.surface.acquire");
    let frame = read_acquire_frame(state, surface_handle)?;
    let device_handle = frame.device_handle;
    let current_frame = frame.current_frame;

    let _pending_deferred_len = {
        let _dz = crate::tracy_zone!("vk.surface.acquire.deferred_query");
        state
            .devices
            .logical
            .get(&device_handle)
            .map_or(0, |d| d.deletion_queue.lock_unpoisoned().pending_len())
    };

    wait_frame_slot_timelines(state, surface_handle, device_handle, current_frame)?;
    wait_frame_fence(state, surface_handle, device_handle, current_frame)?;
    reap_completed_timelines(state, device_handle)?;
    reset_frame_slot(state, surface_handle)?;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Surface's device is invalid")?;
    {
        let _dz = crate::tracy_zone!("vk.surface.deferred_deletions");
        logical_device.process_deletion_queue_for_device(&state.contexts.map, device_handle);
    }
    let acquire_result = {
        let swapchain_loader = logical_device.device.clone();
        unsafe {
            swapchain_loader.acquire_next_image(
                frame.swapchain,
                u64::MAX,
                frame.image_available_semaphore,
                sys::Fence::NULL,
            )
        }
    };

    match acquire_result {
        Ok((image_index, suboptimal)) => {
            if suboptimal {
                tracing::debug!("Swapchain suboptimal - consider resizing");
            }
            commit_acquired_image(state, surface_handle, ctx, &frame, image_index)?;
            state
                .resources
                .surfaces
                .require_mut(&surface_handle)?
                .suboptimal = suboptimal;
            Ok((image_index as SwapchainImageHandle, sat_u32(current_frame)))
        }
        Err(sys::Error::ERROR_OUT_OF_DATE_KHR) => {
            tracing::info!("Swapchain out of date - resize required");
            anyhow::bail!(SurfaceError::Outdated)
        }
        Err(sys::Error::ERROR_SURFACE_LOST_KHR) => {
            tracing::error!("Surface lost");
            anyhow::bail!(SurfaceError::Lost)
        }
        Err(e) => {
            tracing::warn!(
                surface_handle,
                %device_handle,
                current_frame,
                result = ?e,
                "acquire_next_image failed"
            );
            anyhow::bail!("Failed to acquire swapchain image: {e:?}")
        }
    }
}

/// Formats, present modes and composite alpha modes the platform surface reports.
pub(super) fn capabilities(
    state: &super::types::VulkanState,
    surface_handle: SurfaceHandle,
) -> Result<SurfaceCapabilities> {
    let surface_state = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let physical_device = state
        .devices
        .logical
        .get(&surface_state.device_handle)
        .context("Surface's device is invalid")?
        .physical_device;
    let loader = state.instance.clone();
    let (vk_formats, vk_modes, vk_capabilities) = unsafe {
        (
            loader.get_physical_device_surface_formats(physical_device, surface_state.surface),
            loader
                .get_physical_device_surface_present_modes(physical_device, surface_state.surface),
            loader.get_physical_device_surface_capabilities(physical_device, surface_state.surface),
        )
    };
    let (vk_formats, vk_modes, vk_capabilities) = (
        vk_formats.context("Failed to get surface formats")?,
        vk_modes.context("Failed to get present modes")?,
        vk_capabilities.context("Failed to get surface capabilities")?,
    );

    let mut formats = Vec::new();
    for format in vk_formats
        .iter()
        .filter_map(|f| f.format.known().and_then(super::utils::vk_to_format))
    {
        if !formats.contains(&format) {
            formats.push(format);
        }
    }
    let present_modes = vk_modes
        .iter()
        .filter_map(|mode| match mode.known()? {
            sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR => Some(PresentMode::Fifo),
            sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR => Some(PresentMode::Mailbox),
            sys::VkPresentModeKHR::PRESENT_MODE_IMMEDIATE_KHR => Some(PresentMode::Immediate),
            _ => None,
        })
        .collect();
    let alpha_modes = [
        (sys::CompositeAlpha::OPAQUE, SurfaceAlphaMode::Opaque),
        (
            sys::CompositeAlpha::PRE_MULTIPLIED,
            SurfaceAlphaMode::PreMultiplied,
        ),
    ]
    .into_iter()
    .filter(|(flag, _)| {
        sys::CompositeAlpha::from_raw(vk_capabilities.supportedCompositeAlpha).contains(*flag)
    })
    .map(|(_, mode)| mode)
    .collect();
    Ok(SurfaceCapabilities {
        formats,
        present_modes,
        alpha_modes,
    })
}

/// Whether the last acquire was suboptimal. Clears the flag.
pub(super) fn take_suboptimal(
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> bool {
    surfaces
        .get_mut(&surface_handle)
        .is_some_and(|surface_state| std::mem::take(&mut surface_state.suboptimal))
}

/// Get the texture handle for the currently acquired surface frame.
pub(super) fn frame_texture(
    surfaces: &HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> Option<TextureHandle> {
    surfaces
        .get(&surface_handle)
        .and_then(|s| s.current_texture_handle)
}

pub(super) fn submit_frame(
    state: &mut super::types::VulkanState,
    frame: &crate::backend::FrameToken,
) -> Result<crate::timeline::TimelineValue> {
    let dh = state
        .resources
        .surfaces
        .get(&frame.surface)
        .context("Invalid surface handle")?
        .device_handle;

    let pending = {
        let surf = state
            .resources
            .surfaces
            .get_mut(&frame.surface)
            .context("Invalid surface handle")?;
        std::mem::take(&mut surf.frame_pending_gpu_commands)
    };

    if !pending.is_empty() {
        return super::compute::submit(state, frame.context, &pending, None);
    }

    let ld = state
        .devices
        .logical
        .get(&dh)
        .context("Surface's device is invalid")?;
    Ok(ld.timeline_next.load(Ordering::Relaxed).saturating_sub(1))
}

/// Extent for a resized swapchain: the requested size clamped to the driver limits.
fn clamp_swapchain_extent(
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
    width: u32,
    height: u32,
) -> sys::VkExtent2D {
    sys::vk_plain!(sys::VkExtent2D {
        width: width.clamp(
            capabilities.minImageExtent.width,
            capabilities.maxImageExtent.width,
        ),
        height: height.clamp(
            capabilities.minImageExtent.height,
            capabilities.maxImageExtent.height,
        )
    })
}

/// Destroys depth, scratch, swapchain-texture, command-buffer and image-view resources
/// of the surface and leaves empty scratch slots behind.
///
/// Caller must have waited for the device to be idle.
fn release_swapchain_resources(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
) -> Result<()> {
    let logical_device = devices
        .get(&device_handle)
        .context("Surface's device is invalid")?;
    let surface_state = surfaces.require_mut(&surface_handle)?;

    unsafe {
        if let Some(depth_view) = surface_state.depth_view.take() {
            logical_device.device.destroy_image_view(depth_view);
        }
        if let Some(depth_image) = surface_state.depth_image.take() {
            logical_device.device.destroy_image(depth_image);
        }
        if let Some(depth_memory) = surface_state.depth_memory.take() {
            logical_device.device.free_memory(depth_memory);
        }
    }

    surface_state.current_texture_handle = None;
    for cbs in [
        std::mem::take(&mut surface_state.swapchain_prep_command_buffers),
        std::mem::take(&mut surface_state.swapchain_compute_present_command_buffers),
        std::mem::take(&mut surface_state.swapchain_render_present_command_buffers),
    ] {
        logical_device.free_device_cmd_buffers_now(&cbs);
    }
    for texture_handle in std::mem::take(&mut surface_state.swapchain_texture_handles) {
        unregister_swapchain_texture(devices, textures, texture_handle);
    }

    let empty_slots = (0..MAX_FRAMES_IN_FLIGHT).map(|_| None).collect();
    for slot in std::mem::replace(&mut surface_state.scratch_texture_slots, empty_slots)
        .into_iter()
        .flatten()
    {
        unregister_swapchain_texture(devices, textures, slot.texture_handle);
        unsafe {
            logical_device.device.destroy_image(slot.image);
            logical_device.device.free_memory(slot.memory);
        }
    }

    for view in surface_state.swapchain_image_views.drain(..) {
        unsafe { logical_device.device.destroy_image_view(view) };
    }
    Ok(())
}

/// Resize the surface's swapchain.
pub(super) fn resize(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    surfaces: &mut HashMap<SurfaceHandle, SurfaceState>,
    textures: &SharedTextureTable,
    surface_handle: SurfaceHandle,
    width: u32,
    height: u32,
) -> Result<()> {
    let (
        device_handle,
        surface,
        old_swapchain,
        format,
        depth_fmt,
        stored_present_mode,
        color_space,
        composite_alpha,
    ) = {
        let surface_state = surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        (
            surface_state.device_handle,
            surface_state.surface,
            surface_state.swapchain,
            surface_state.format,
            surface_state.depth_format,
            surface_state.present_mode,
            surface_state.color_space,
            surface_state.composite_alpha,
        )
    };

    let logical_device = devices
        .get(&device_handle)
        .context("Surface's device is invalid")?;

    let surface_loader = instance.clone();
    let capabilities = unsafe {
        surface_loader
            .get_physical_device_surface_capabilities(logical_device.physical_device, surface)
    }
    .context("Failed to get surface capabilities")?;

    let extent = clamp_swapchain_extent(&capabilities, width, height);

    let surface_state = surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    if surface_state.width == extent.width
        && surface_state.height == extent.height
        && !surface_state.present_mode_dirty
    {
        return Ok(());
    }

    logical_device.synchronized_device_wait_idle()?;
    release_swapchain_resources(devices, textures, surfaces, surface_handle, device_handle)?;

    let surface_format = sys::KnownSurfaceFormat {
        format,
        color_space,
    };
    let mut swapchain_info = swapchain_create_info(
        surface,
        &capabilities,
        surface_format,
        extent,
        stored_present_mode,
        composite_alpha,
    );
    swapchain_info.oldSwapchain = old_swapchain.raw();

    let swapchain_loader = logical_device.device.clone();
    let new_swapchain = unsafe { swapchain_loader.create_swapchain(&swapchain_info) }
        .context("Failed to recreate swapchain")?;
    unsafe { swapchain_loader.destroy_swapchain(old_swapchain)? };

    let images = unsafe { swapchain_loader.get_swapchain_images(new_swapchain) }
        .context("Failed to get swapchain images")?;
    let image_views = create_swapchain_image_views(&logical_device.device, &images, format)?;
    let depth = depth_fmt
        .map(|df| create_depth_attachment(instance, logical_device, df, extent))
        .transpose()
        .context("Failed to create surface depth attachment on resize")?;
    let command_buffers = alloc_present_command_buffers(logical_device, &images)?;
    let texture_handles =
        register_swapchain_textures(devices, textures, device_handle, &images, format, extent)?;

    if let Some(surface_state) = surfaces.get_mut(&surface_handle) {
        RecreatedSwapchain {
            swapchain: new_swapchain,
            images,
            image_views,
            command_buffers,
            texture_handles,
            extent,
            depth,
        }
        .apply_to(surface_state);
    }

    tracing::debug!(
        width = extent.width,
        height = extent.height,
        present_mode = ?stored_present_mode,
        "Resized surface"
    );

    Ok(())
}

/// Set swapchain present mode (vsync). Recreates the swapchain when the mode changes.
pub(super) fn set_present_mode(
    state: &mut super::types::VulkanState,
    surface_handle: SurfaceHandle,
    mode: crate::types::PresentMode,
) -> Result<()> {
    let (w, h, current_vk) = {
        let s = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        (s.width, s.height, s.present_mode)
    };

    let (physical_device, vk_surface) = {
        let surface_state = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        let pd = state
            .devices
            .logical
            .get(&surface_state.device_handle)
            .context("Surface's device is invalid")?
            .physical_device;
        (pd, surface_state.surface)
    };

    let surface_loader = state.instance.clone();
    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, vk_surface)
    }
    .context("Failed to get present modes")?;

    let vk_mode = pick_vk_present_mode(mode, &present_modes)?;
    if vk_mode == current_vk {
        return Ok(());
    }

    {
        let surface_state = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        surface_state.present_mode = vk_mode;
        surface_state.present_mode_dirty = true;
    }

    resize(
        &state.instance,
        &state.devices.logical,
        &mut state.resources.surfaces,
        &state.resources.textures,
        surface_handle,
        w,
        h,
    )
}

fn pick_vk_present_mode(
    requested: crate::types::PresentMode,
    present_modes: &[sys::Reported<sys::VkPresentModeKHR>],
) -> Result<sys::VkPresentModeKHR> {
    use crate::types::PresentMode;
    let vk_target = match requested {
        PresentMode::Fifo => sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR,
        PresentMode::Mailbox => sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR,
        PresentMode::Immediate => sys::VkPresentModeKHR::PRESENT_MODE_IMMEDIATE_KHR,
        PresentMode::Auto => {
            if present_modes.contains(&sys::Reported::Known(
                sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR,
            )) {
                sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR
            } else {
                sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR
            }
        }
    };
    if !present_modes.contains(&sys::Reported::Known(vk_target)) {
        anyhow::bail!("Requested present mode {requested:?} is not supported by this surface");
    }
    Ok(vk_target)
}

/// Get the current size of the surface.
pub(super) fn size(
    surfaces: &HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> (u32, u32) {
    surfaces
        .get(&surface_handle)
        .map_or((0, 0), |s| (s.width, s.height))
}

/// Get the format of the surface.
pub(super) fn format(
    surfaces: &HashMap<SurfaceHandle, SurfaceState>,
    surface_handle: SurfaceHandle,
) -> TextureFormat {
    surfaces
        .get(&surface_handle)
        .and_then(|s| super::utils::vk_to_format(s.format))
        .unwrap_or(TextureFormat::Bgra8UnormSrgb)
}

/// Handle of the slot's scratch texture when it exists at the surface size.
fn reusable_scratch_handle(
    state: &super::types::VulkanState,
    surface_handle: SurfaceHandle,
    frame_slot: usize,
    width: u32,
    height: u32,
) -> Option<TextureHandle> {
    let slot = state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| s.scratch_texture_slots.get(frame_slot))?
        .as_ref()?;
    let textures = state.resources.textures.read_unpoisoned();
    let texture = textures.entries.get(&slot.texture_handle)?;
    let size_matches = texture.width == width && texture.height == height;
    drop(textures);
    size_matches.then_some(slot.texture_handle)
}

/// Destroys the slot's previous scratch texture, if any.
fn release_scratch_slot(
    state: &mut super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    frame_slot: usize,
) -> Result<()> {
    let Some(old) = state
        .resources
        .surfaces
        .get_mut(&surface_handle)
        .and_then(|s| s.scratch_texture_slots.get_mut(frame_slot))
        .and_then(std::option::Option::take)
    else {
        return Ok(());
    };
    unregister_surface_texture(
        &state.devices.logical,
        &state.resources.textures,
        old.texture_handle,
    );
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Runtime invalid")?;
    unsafe {
        ld.device.destroy_image(old.image);
        ld.device.free_memory(old.memory);
    }
    Ok(())
}

/// Creates a `DEVICE_LOCAL` storage/transfer image with bound memory.
fn create_scratch_image(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    format: sys::VkFormat,
    width: u32,
    height: u32,
) -> Result<(sys::Image, sys::DeviceMemory)> {
    let qf = ld.concurrent_queue_families();
    let image_info = with_image_sharing(
        sys::vk_struct!(sys::VkImageCreateInfo {
            imageType: sys::VkImageType::IMAGE_TYPE_2D,
            format: format,
            extent: sys::vk_plain!(sys::VkExtent3D {
                width: width,
                height: height,
                depth: 1
            }),
            mipLevels: 1,
            arrayLayers: 1,
            samples: sys::SampleCount::TYPE_1.bits(),
            tiling: sys::VkImageTiling::IMAGE_TILING_OPTIMAL,
            usage: (sys::ImageUsage::STORAGE
                | sys::ImageUsage::TRANSFER_SRC
                | sys::ImageUsage::TRANSFER_DST)
                .bits(),
            initialLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        }),
        qf.as_ref(),
    );

    let image = unsafe { ld.device.create_image(&image_info) }
        .context("Failed to create scratch texture image")?;

    let mem_reqs = unsafe { ld.device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_reqs.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .context("Failed to find memory type for scratch texture")?;

    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_reqs.size,
        memoryTypeIndex: mem_type
    });
    let memory = unsafe { ld.device.allocate_memory(&alloc_info) }
        .context("Failed to allocate scratch texture memory")?;

    unsafe { ld.device.bind_image_memory(image, memory, 0) }
        .context("Failed to bind scratch texture memory")?;

    Ok((image, memory))
}

/// One-shot `UNDEFINED → GENERAL` transition so compute shaders can write immediately.
fn transition_scratch_image_to_general(ld: &LogicalDevice, image: sys::Image) -> Result<()> {
    let cb = ld.acquire_device_cmd_buffer()?;
    unsafe {
        let begin = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
            flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
        });
        ld.device
            .begin_command_buffer(cb, &begin)
            .context("begin scratch init CB")?;

        let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::TOP_OF_PIPE.bits(),
            srcAccessMask: sys::AccessFlags2::NONE.bits(),
            dstStageMask: sys::PipelineStageFlags2::COMPUTE_SHADER.bits(),
            dstAccessMask: (sys::AccessFlags2::SHADER_READ | sys::AccessFlags2::SHADER_WRITE)
                .bits(),
            oldLayout: sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
            newLayout: sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
            image: image.raw(),
            subresourceRange: sys::VkImageSubresourceRange {
                aspectMask: sys::ImageAspect::COLOR.bits(),
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1
            }
        });
        let dep = sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
        });
        ld.device.cmd_pipeline_barrier2(cb, &dep)?;

        ld.device
            .end_command_buffer(cb)
            .context("end scratch init CB")?;

        let cb_info = sys::vk_struct!(sys::VkCommandBufferSubmitInfo {
            commandBuffer: cb.raw()
        });
        let submit = sys::vk_struct!(sys::VkSubmitInfo2 {
            commandBufferInfoCount: sys::slice_len(std::slice::from_ref(&cb_info)),
            pCommandBufferInfos: sys::slice_ptr(std::slice::from_ref(&cb_info))
        });
        ld.synchronized_queue_submit2(std::slice::from_ref(&submit), sys::Fence::NULL)
            .context("Failed to submit scratch texture init")?;
        ld.synchronized_queue_wait_idle()
            .context("queue_wait_idle after scratch init")?;
        ld.recycle_device_cmd_buffer(cb);
    }
    Ok(())
}

/// Ensure the per-slot scratch texture exists for `frame_slot` at the current
/// surface size.  Creates (or replaces) the slot if it is `None`, then
/// performs a one-shot `UNDEFINED → GENERAL` layout transition so compute
/// shaders can write to it immediately.
///
/// Returns the `TextureHandle` registered in the bindless descriptor set.
fn ensure_scratch_texture_slot(
    state: &mut super::types::VulkanState,
    surface_handle: SurfaceHandle,
    device_handle: DeviceHandle,
    frame_slot: usize,
) -> Result<super::TextureHandle> {
    let (width, height, format) = {
        let s = state.resources.surfaces.require(&surface_handle)?;
        (s.width, s.height, s.format)
    };

    if let Some(handle) = reusable_scratch_handle(state, surface_handle, frame_slot, width, height)
    {
        return Ok(handle);
    }

    release_scratch_slot(state, surface_handle, device_handle, frame_slot)?;

    let (image, memory) = {
        let ld = state
            .devices
            .logical
            .get(&device_handle)
            .context("Runtime invalid")?;
        let (image, memory) = create_scratch_image(&state.instance, ld, format, width, height)?;
        transition_scratch_image_to_general(ld, image)?;
        (image, memory)
    };

    let texture_handle = register_surface_texture(
        &state.devices.logical,
        &state.resources.textures,
        device_handle,
        image,
        format,
        super::utils::vk_to_format(format).unwrap_or(crate::types::TextureFormat::Bgra8UnormSrgb),
        width,
        height,
    )?;

    let slot = types::ScratchTextureSlot {
        image,
        memory,
        texture_handle,
    };

    let surface_state = state.resources.surfaces.require_mut(&surface_handle)?;
    if let Some(s) = surface_state.scratch_texture_slots.get_mut(frame_slot) {
        *s = Some(slot);
    }

    tracing::debug!(
        "Created scratch texture slot {frame_slot} ({}x{}, handle={texture_handle})",
        width,
        height,
    );

    Ok(texture_handle)
}

/// Register a swapchain image as a transient storage texture.
///
/// Creates a `VkImageView` with GENERAL layout intent and writes a storage-image
/// descriptor into the bindless set. Returns a `TextureHandle` that the caller
/// stores in `SurfaceState::current_texture_handle`.
#[expect(clippy::too_many_arguments)]
fn register_surface_texture(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    device_handle: DeviceHandle,
    image: sys::Image,
    vk_format: sys::VkFormat,
    ngpu_format: TextureFormat,
    width: u32,
    height: u32,
) -> Result<TextureHandle> {
    let handle = textures.write_unpoisoned().alloc_handle();

    let logical_device = devices
        .get(&device_handle)
        .context("Runtime no longer valid")?;

    let views = super::texture::create_texture_views(
        &logical_device.device,
        image,
        vk_format,
        (SWAPCHAIN_MIP_LEVELS, true),
        "surface texture",
    )?;

    let Some(storage_view) = views.storage.first().copied() else {
        unsafe { views.destroy_all(&logical_device.device) };
        anyhow::bail!("surface texture has no storage view");
    };

    let bindless_index = logical_device
        .resource_registry
        .register_storage_texture(handle);

    if let Some(descriptor_set) = logical_device.bindless_descriptor_set {
        let image_info = sys::vk_plain!(sys::VkDescriptorImageInfo {
            imageView: storage_view.raw(),
            imageLayout: sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        });

        let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
            dstSet: descriptor_set.raw(),
            dstBinding: types::bindless_bindings::STORAGE_IMAGES,
            dstArrayElement: bindless_index,
            descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: sys::slice_len(std::slice::from_ref(&image_info)),
            pImageInfo: sys::slice_ptr(std::slice::from_ref(&image_info))
        });

        unsafe {
            logical_device
                .device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }

        tracing::trace!(
            "Registered surface texture {} at storage image bindless index {}",
            handle,
            bindless_index,
        );
    }

    textures.write_unpoisoned().entries.insert(
        handle,
        TextureState {
            device_handle,
            width,
            height,
            format: ngpu_format,
            image,
            memory: sys::DeviceMemory::NULL,
            views,
            mip_levels: SWAPCHAIN_MIP_LEVELS,
            staging_buffer: None,
            staging_memory: None,
            storage_indices: vec![bindless_index],
            sampled_bindless_index: None,
            current_layout: std::sync::atomic::AtomicI32::new(
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL.to_raw(),
            ),
            is_storage_image: true,
            transient_heap_suballoc: false,
            external_owner: None,
            debug_name: std::sync::Mutex::new(None),
        },
    );

    tracing::debug!(
        "Registered surface texture {} ({}x{}, bindless={})",
        handle,
        width,
        height,
        bindless_index,
    );

    Ok(handle)
}

/// Unregister a swapchain image texture (destroy view + bindless slot).
/// Does NOT destroy the `VkImage` — it is owned by the swapchain.
fn unregister_swapchain_texture_with_device(
    logical_device: &types::LogicalDevice,
    textures: &SharedTextureTable,
    tex_handle: TextureHandle,
) {
    let value = textures.write_unpoisoned().entries.remove(&tex_handle);
    if let Some(tex_state) = value {
        logical_device
            .descriptors
            .lock_unpoisoned()
            .reclaim_texture_slots(tex_handle);
        unsafe {
            tex_state.views.destroy_all(&logical_device.device);
        }
        tracing::debug!("Unregistered swapchain texture {}", tex_handle);
    }
}

/// Unregister a swapchain image texture (destroy view + bindless slot).
/// Does NOT destroy the `VkImage` — it is owned by the swapchain.
fn unregister_swapchain_texture(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    tex_handle: TextureHandle,
) {
    let value = textures.write_unpoisoned().entries.remove(&tex_handle);
    if let Some(tex_state) = value {
        if let Some(device) = devices.get(&tex_state.device_handle) {
            device
                .descriptors
                .lock_unpoisoned()
                .reclaim_texture_slots(tex_handle);
            unsafe {
                tex_state.views.destroy_all(&device.device);
            }
        }
        tracing::debug!("Unregistered swapchain texture {}", tex_handle);
    }
}

/// Kept for compatibility with the `destroy()` path which unregisters via the
/// same name used before the rename.  Delegates to `unregister_swapchain_texture`.
#[inline]
fn unregister_surface_texture(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    textures: &SharedTextureTable,
    tex_handle: TextureHandle,
) {
    unregister_swapchain_texture(devices, textures, tex_handle);
}

/// Allocate one primary command buffer per swapchain image and pre-record a
/// reusable `UNDEFINED → GENERAL` barrier for each.  Always using `UNDEFINED`
/// as `old_layout` lets the driver discard stale contents, which is correct
/// since every frame overwrites the entire image.  The CBs are submitted as the
/// first entry of each frame's `vkQueueSubmit2`, waiting on the acquire
/// semaphore, so the images are only accessed after WSI has released them.
fn alloc_and_record_prep_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<Vec<sys::CommandBuffer>> {
    alloc_and_record_present_cbs(
        logical_device,
        swapchain_images,
        sys::PipelineStageFlags2::TOP_OF_PIPE,
        sys::AccessFlags2::NONE,
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
        sys::PipelineStageFlags2::ALL_COMMANDS,
        sys::AccessFlags2::SHADER_WRITE
            | sys::AccessFlags2::SHADER_READ
            | sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
            | sys::AccessFlags2::TRANSFER_WRITE,
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
    )
}

/// Pre-record `GENERAL → PRESENT_SRC_KHR` barriers (one per swapchain image).
/// Used as Submit 2 in the compute present path.
fn alloc_and_record_compute_present_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<Vec<sys::CommandBuffer>> {
    alloc_and_record_present_cbs(
        logical_device,
        swapchain_images,
        sys::PipelineStageFlags2::COMPUTE_SHADER | sys::PipelineStageFlags2::TRANSFER,
        sys::AccessFlags2::SHADER_WRITE | sys::AccessFlags2::TRANSFER_WRITE,
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
        sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
        sys::AccessFlags2::NONE,
        sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR,
    )
}

/// Pre-record `COLOR_ATTACHMENT_OPTIMAL → PRESENT_SRC_KHR` barriers (one per swapchain
/// image). Used as Submit 2 in the graphics (render) present path.
fn alloc_and_record_render_present_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
) -> Result<Vec<sys::CommandBuffer>> {
    alloc_and_record_present_cbs(
        logical_device,
        swapchain_images,
        sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        sys::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
        sys::AccessFlags2::NONE,
        sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR,
    )
}

/// Generic helper: allocate one reusable CB per image and record a single
/// image-memory barrier with the given parameters.
#[expect(clippy::too_many_arguments)]
fn alloc_and_record_present_cbs(
    logical_device: &LogicalDevice,
    swapchain_images: &[sys::Image],
    src_stage: sys::PipelineStageFlags2,
    src_access: sys::AccessFlags2,
    old_layout: sys::VkImageLayout,
    dst_stage: sys::PipelineStageFlags2,
    dst_access: sys::AccessFlags2,
    new_layout: sys::VkImageLayout,
) -> Result<Vec<sys::CommandBuffer>> {
    let count = sat_u32(swapchain_images.len());
    let cbs = logical_device
        .allocate_device_cmd_buffers(count)
        .context("Failed to allocate barrier command buffers")?;

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {});
    for (&cb, &image) in cbs.iter().zip(swapchain_images.iter()) {
        unsafe { logical_device.device.begin_command_buffer(cb, &begin_info) }
            .context("Failed to begin barrier command buffer")?;

        let barrier = sys::vk_struct!(sys::VkImageMemoryBarrier2 {
            srcStageMask: src_stage.bits(),
            srcAccessMask: src_access.bits(),
            dstStageMask: dst_stage.bits(),
            dstAccessMask: dst_access.bits(),
            oldLayout: old_layout,
            newLayout: new_layout,
            image: image.raw(),
            subresourceRange: sys::VkImageSubresourceRange {
                aspectMask: sys::ImageAspect::COLOR.bits(),
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1
            }
        });
        let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
            imageMemoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
            pImageMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
        });
        unsafe { logical_device.device.cmd_pipeline_barrier2(cb, &dep_info)? };

        unsafe { logical_device.device.end_command_buffer(cb) }
            .context("Failed to end barrier command buffer")?;
    }

    Ok(cbs)
}

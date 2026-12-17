//! Command wrappers of ``Instance`` (names follow `ash`).
//!
//! Invariants referenced by the `SAFETY` comments:
//!
//! - I1: every function pointer was resolved from the dispatch table at construction and
//!   has the signature of its `vk.xml` command (`command::required`).
//! - I2: every pointer argument is derived from a live reference or slice that outlives
//!   the call; counts never exceed the slice length (`slice_parts`, `count`).
//! - I3: handle validity, external synchronisation, and the lifetime of pointers embedded
//!   in the passed structures are the caller's obligations, stated by the `unsafe fn`
//!   contract of each wrapper. The allocator is always null.
//!
//! Commands that may be absent (extension not enabled, or core of a later API version)
//! return `ERROR_EXTENSION_NOT_PRESENT` / `ERROR_FEATURE_NOT_PRESENT`.

use core::ffi::c_void;
use core::ptr;

use vulkane::raw::bindings::{
    VkDeviceCreateInfo, VkExtensionProperties, VkFormat, VkImageFormatProperties, VkImageTiling,
    VkImageType, VkPhysicalDeviceFeatures, VkPhysicalDeviceFeatures2,
    VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceProperties, VkPhysicalDeviceProperties2,
    VkPresentModeKHR, VkQueueFamilyProperties, VkSurfaceCapabilitiesKHR,
};

use super::command::fill_vec;
use super::device::Device;
use super::error::{Error, InitError, RawResult, Result, check};
use super::flags::{ImageCreate, ImageUsage};
use super::handle::{DeviceHandle, PhysicalDevice, Surface};
use super::instance::Instance;
use super::reported::{RawSurfaceFormat, Reported, SurfaceFormat};

impl Instance {
    /// Destroys the instance. All child objects must be destroyed first.
    pub unsafe fn destroy_instance(&self) {
        unsafe { (self.f().destroy_instance)(self.handle.raw(), ptr::null()) };
    }

    pub unsafe fn enumerate_physical_devices(&self) -> Result<Vec<PhysicalDevice>> {
        let call = self.f().enumerate_physical_devices;
        unsafe {
            fill_vec::<PhysicalDevice>(|total, data| {
                call(self.handle.raw(), total, data.cast::<*mut c_void>())
            })
        }
    }

    /// Creates a device and loads its tables for the negotiated API version, the minimum
    /// of the instance and physical-device versions. The allocator is null.
    pub unsafe fn create_device(
        &self,
        physical_device: PhysicalDevice,
        info: &VkDeviceCreateInfo,
    ) -> Result<Device, InitError> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe {
            (self.f().create_device)(physical_device.raw(), info, ptr::null(), &raw mut raw)
        })?;
        let device_api = unsafe { self.get_physical_device_properties(physical_device) }.apiVersion;
        let api_version = self.api_version().min(device_api);
        unsafe {
            Device::from_raw_parts(
                self.library().clone(),
                self.handle,
                DeviceHandle::from_raw(raw),
                api_version,
            )
        }
    }

    pub unsafe fn get_physical_device_features(
        &self,
        physical_device: PhysicalDevice,
    ) -> VkPhysicalDeviceFeatures {
        let mut out = VkPhysicalDeviceFeatures::default();
        unsafe { (self.f().get_physical_device_features)(physical_device.raw(), &raw mut out) };
        out
    }

    pub unsafe fn get_physical_device_features2(
        &self,
        physical_device: PhysicalDevice,
        out: &mut VkPhysicalDeviceFeatures2,
    ) {
        unsafe { (self.f().get_physical_device_features2)(physical_device.raw(), out) };
    }

    /// `deviceType` is written by the driver; the registry has fixed it to 0..=4.
    pub unsafe fn get_physical_device_properties(
        &self,
        physical_device: PhysicalDevice,
    ) -> VkPhysicalDeviceProperties {
        let mut out = VkPhysicalDeviceProperties::default();
        unsafe { (self.f().get_physical_device_properties)(physical_device.raw(), &raw mut out) };
        out
    }

    pub unsafe fn get_physical_device_properties2(
        &self,
        physical_device: PhysicalDevice,
        out: &mut VkPhysicalDeviceProperties2,
    ) {
        unsafe { (self.f().get_physical_device_properties2)(physical_device.raw(), out) };
    }

    pub unsafe fn get_physical_device_memory_properties(
        &self,
        physical_device: PhysicalDevice,
    ) -> VkPhysicalDeviceMemoryProperties {
        let mut out = VkPhysicalDeviceMemoryProperties::default();
        unsafe {
            (self.f().get_physical_device_memory_properties)(physical_device.raw(), &raw mut out);
        };
        out
    }

    pub unsafe fn get_physical_device_queue_family_properties(
        &self,
        physical_device: PhysicalDevice,
    ) -> Vec<VkQueueFamilyProperties> {
        let call = self.f().get_physical_device_queue_family_properties;
        let result = unsafe {
            fill_vec(|total, data| {
                call(physical_device.raw(), total, data);
                RawResult::SUCCESS
            })
        };
        result.unwrap_or_default()
    }

    pub unsafe fn get_physical_device_image_format_properties(
        &self,
        physical_device: PhysicalDevice,
        format: VkFormat,
        image_type: VkImageType,
        tiling: VkImageTiling,
        usage: ImageUsage,
        flags: ImageCreate,
    ) -> Result<VkImageFormatProperties> {
        let mut out = VkImageFormatProperties::default();
        check(unsafe {
            (self.f().get_physical_device_image_format_properties)(
                physical_device.raw(),
                format,
                image_type,
                tiling,
                usage.bits(),
                flags.bits(),
                &raw mut out,
            )
        })?;
        Ok(out)
    }

    pub unsafe fn enumerate_device_extension_properties(
        &self,
        physical_device: PhysicalDevice,
    ) -> Result<Vec<VkExtensionProperties>> {
        let call = self.f().enumerate_device_extension_properties;
        unsafe { fill_vec(|total, data| call(physical_device.raw(), ptr::null(), total, data)) }
    }

    pub unsafe fn destroy_surface(&self, surface: Surface) -> Result<()> {
        let f = self
            .f()
            .destroy_surface
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        unsafe { f(self.handle.raw(), surface.raw(), ptr::null()) };
        Ok(())
    }

    pub unsafe fn get_physical_device_surface_capabilities(
        &self,
        physical_device: PhysicalDevice,
        surface: Surface,
    ) -> Result<VkSurfaceCapabilitiesKHR> {
        let f = self
            .f()
            .get_physical_device_surface_capabilities
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let mut out = VkSurfaceCapabilitiesKHR::default();
        check(unsafe { f(physical_device.raw(), surface.raw(), &raw mut out) })?;
        Ok(out)
    }

    /// Formats whose enumerants are unknown to the registry are reported as `Unknown`.
    pub unsafe fn get_physical_device_surface_formats(
        &self,
        physical_device: PhysicalDevice,
        surface: Surface,
    ) -> Result<Vec<SurfaceFormat>> {
        let f = self
            .f()
            .get_physical_device_surface_formats
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let raw = unsafe {
            fill_vec::<RawSurfaceFormat>(|total, data| {
                f(physical_device.raw(), surface.raw(), total, data)
            })
        }?;
        Ok(raw.into_iter().map(SurfaceFormat::from).collect())
    }

    pub unsafe fn get_physical_device_surface_present_modes(
        &self,
        physical_device: PhysicalDevice,
        surface: Surface,
    ) -> Result<Vec<Reported<VkPresentModeKHR>>> {
        let f = self
            .f()
            .get_physical_device_surface_present_modes
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let raw = unsafe {
            fill_vec::<i32>(|total, data| f(physical_device.raw(), surface.raw(), total, data))
        }?;
        Ok(raw.into_iter().map(Reported::from_raw).collect())
    }

    /// Creates a platform surface; allocator is null.
    #[cfg(target_os = "windows")]
    pub unsafe fn create_win32_surface(
        &self,
        info: &vulkane::raw::bindings::VkWin32SurfaceCreateInfoKHR,
    ) -> Result<Surface> {
        let f = self
            .f()
            .create_win32_surface
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let mut raw = 0u64;
        check(unsafe { f(self.handle.raw(), info, ptr::null(), &raw mut raw) })?;
        Ok(Surface::from_raw(raw))
    }

    /// Creates a platform surface; allocator is null.
    #[cfg(target_os = "linux")]
    pub unsafe fn create_wayland_surface(
        &self,
        info: &vulkane::raw::bindings::VkWaylandSurfaceCreateInfoKHR,
    ) -> Result<Surface> {
        let f = self
            .f()
            .create_wayland_surface
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let mut raw = 0u64;
        check(unsafe { f(self.handle.raw(), info, ptr::null(), &raw mut raw) })?;
        Ok(Surface::from_raw(raw))
    }

    /// Creates a platform surface; allocator is null.
    #[cfg(target_os = "android")]
    pub unsafe fn create_android_surface(
        &self,
        info: &vulkane::raw::bindings::VkAndroidSurfaceCreateInfoKHR,
    ) -> Result<Surface> {
        let f = self
            .f()
            .create_android_surface
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let mut raw = 0u64;
        check(unsafe { f(self.handle.raw(), info, ptr::null(), &raw mut raw) })?;
        Ok(Surface::from_raw(raw))
    }
}

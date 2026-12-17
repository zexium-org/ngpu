//! Vulkan shared library and entry-level commands.

use core::ffi::{CStr, c_void};
use core::ptr;
use std::sync::Arc;

use vulkane::raw::VulkanLibrary;
use vulkane::raw::bindings::{VkExtensionProperties, VkInstanceCreateInfo, VkLayerProperties};

use super::command::fill_vec;
use super::error::{InitError, Result, check};
use super::fns::EntryFns;
use super::handle::InstanceHandle;
use super::instance::Instance;

/// `VK_API_VERSION_1_0`, the version assumed when the application gives none.
const API_VERSION_1_0: u32 = 1 << 22;

struct LibraryShared {
    library: VulkanLibrary,
    entry: EntryFns,
}

/// Loaded Vulkan library. Clones share one library; every [`Instance`] and
/// [`Device`](super::Device) holds a clone, so the library outlives all dispatch state
/// (the role of `ash::Entry`).
#[derive(Clone)]
pub struct Library {
    shared: Arc<LibraryShared>,
}

impl Library {
    /// Loads the platform Vulkan library and its entry-level commands.
    pub fn load() -> Result<Self, InitError> {
        let library =
            VulkanLibrary::new().map_err(|error| InitError::Library(error.to_string()))?;
        let table = unsafe { library.load_entry() };
        let entry = EntryFns::resolve(&table)?;
        Ok(Self {
            shared: Arc::new(LibraryShared { library, entry }),
        })
    }

    pub(super) fn raw(&self) -> &VulkanLibrary {
        &self.shared.library
    }

    fn entry(&self) -> &EntryFns {
        &self.shared.entry
    }

    /// Creates an instance. The allocator is null.
    ///
    /// # Safety
    ///
    /// `info` and every structure and string reachable from it must be valid.
    pub unsafe fn create_instance(
        &self,
        info: &VkInstanceCreateInfo,
    ) -> Result<Instance, InitError> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { (self.entry().create_instance)(info, ptr::null(), &raw mut raw) })?;
        let api_version = if info.pApplicationInfo.is_null() {
            API_VERSION_1_0
        } else {
            unsafe { (*info.pApplicationInfo).apiVersion }.max(API_VERSION_1_0)
        };
        unsafe {
            Instance::from_raw_parts(self.clone(), InstanceHandle::from_raw(raw), api_version)
        }
    }

    /// # Safety
    ///
    /// The library must be a conforming Vulkan loader.
    pub unsafe fn enumerate_instance_layer_properties(&self) -> Result<Vec<VkLayerProperties>> {
        let call = self.entry().enumerate_instance_layer_properties;
        unsafe { fill_vec(|total, data| call(total, data)) }
    }

    /// Extensions of `layer`, or of the implementation when `layer` is `None`.
    ///
    /// # Safety
    ///
    /// The library must be a conforming Vulkan loader.
    pub unsafe fn enumerate_instance_extension_properties(
        &self,
        layer: Option<&CStr>,
    ) -> Result<Vec<VkExtensionProperties>> {
        let call = self.entry().enumerate_instance_extension_properties;
        let layer = layer.map_or(ptr::null(), CStr::as_ptr);
        unsafe { fill_vec(|total, data| call(layer, total, data)) }
    }

    /// Instance-level API version, `None` for a Vulkan 1.0 loader.
    ///
    /// # Safety
    ///
    /// The library must be a conforming Vulkan loader.
    pub unsafe fn try_enumerate_instance_version(&self) -> Result<Option<u32>> {
        let Some(call) = self.entry().enumerate_instance_version else {
            return Ok(None);
        };
        let mut version = 0u32;
        check(unsafe { call(&raw mut version) })?;
        Ok(Some(version))
    }
}

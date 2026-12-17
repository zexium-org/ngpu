//! Instance state: raw handle, dispatch table, resolved commands.

use core::ptr;
use std::sync::Arc;

use vulkane::raw::bindings::VkInstanceDispatchTable;

use super::error::InitError;
use super::fns::InstanceFns;
use super::handle::InstanceHandle;
use super::library::Library;

pub(super) struct InstanceShared {
    /// Keeps the loaded library alive for the instance and every clone.
    _library: Library,
    table: VkInstanceDispatchTable,
    fns: InstanceFns,
    api_version: u32,
}

/// Instance with its dispatch tables. Clones share the tables (`ash::Instance`
/// equivalent). Destruction is explicit: [`Instance::destroy_instance`].
#[derive(Clone)]
pub struct Instance {
    pub(super) handle: InstanceHandle,
    shared: Arc<InstanceShared>,
}

impl Instance {
    /// Loads the instance tables and verifies the required commands. On failure the
    /// instance is destroyed.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid instance created by `library` with `api_version`.
    pub(super) unsafe fn from_raw_parts(
        library: Library,
        handle: InstanceHandle,
        api_version: u32,
    ) -> Result<Self, InitError> {
        let table = unsafe { library.raw().load_instance(handle.raw()) };
        let fns = match InstanceFns::resolve(&table) {
            Ok(fns) => fns,
            Err(error) => {
                if let Some(destroy) = table.vkDestroyInstance {
                    unsafe { destroy(handle.raw(), ptr::null()) };
                }
                return Err(error);
            }
        };
        Ok(Self {
            handle,
            shared: Arc::new(InstanceShared {
                _library: library,
                table,
                fns,
                api_version,
            }),
        })
    }

    pub fn handle(&self) -> InstanceHandle {
        self.handle
    }

    /// Negotiated instance API version (packed `VK_MAKE_API_VERSION`).
    pub fn api_version(&self) -> u32 {
        self.shared.api_version
    }

    pub(super) fn f(&self) -> &InstanceFns {
        &self.shared.fns
    }

    pub(super) fn table(&self) -> &VkInstanceDispatchTable {
        &self.shared.table
    }

    pub(super) fn library(&self) -> &Library {
        &self.shared._library
    }
}

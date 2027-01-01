//! Backend-facing external import descriptor: the public
//! `ExternalTextureDesc` with the plane count erased to a slice.
//! Crate-private so the erased form is not public API.

use crate::types::{ExternalFence, ExternalHandle, ExternalPlane};

#[derive(Debug)]
pub struct ExternalImportDesc<'a> {
    /// Debug name; only the Vulkan dma-buf import records it.
    #[cfg(all(feature = "vulkan", unix))]
    pub label: Option<&'a str>,
    pub planes: &'a [ExternalPlane],
    pub handle: &'a ExternalHandle,
    pub acquire: Option<&'a ExternalFence>,
}

//! # ngpu
//!
//! Slang-native bindless GPU API for Vulkan 1.4+, DX12, and Metal.
//! [`api`] is the sole public API; implementation modules are crate-private.
//! Root items besides [`api`] are macros, which must export at crate root.

#![warn(missing_docs)]

extern crate self as ngpu;

pub mod api;

pub(crate) use api::{shader_cache, shaders, slang, video};

pub(crate) mod accel;
pub(crate) mod backend;
pub(crate) mod barrier;
pub(crate) mod buffer;
pub(crate) mod checked;
pub(crate) mod compute;
pub(crate) mod context;
pub(crate) mod error;
pub(crate) mod external_import;
pub(crate) mod frame_arena;
pub(crate) mod frame_table;
pub(crate) mod gpu_profiler;
pub(crate) mod handle_map;
pub(crate) mod handles;
pub(crate) mod observer;
#[cfg(feature = "graphics")]
pub(crate) mod pipeline;
#[cfg(feature = "graphics")]
pub(crate) mod render_target;
pub(crate) mod rt_pipeline;
pub(crate) mod runtime;
pub(crate) mod shader;
pub(crate) mod shader_library;
pub(crate) mod shader_timing;
pub(crate) mod signal;
pub(crate) mod sync;
pub(crate) mod texture;
pub(crate) mod texture_pool;
pub(crate) mod timeline;
pub(crate) mod types;
pub(crate) mod use_stamp;
pub(crate) mod validation_env;

#[doc(hidden)]
pub mod __private {
    pub use bytemuck::{Pod, Zeroable};

    /// Headless mock device/queue (`mock` only, unsupported API); executes
    /// nothing, validates barriers in software. Branded closure form,
    /// like `Device::with`: values cannot escape.
    ///
    /// # Errors
    /// Mock device or context creation fails.
    #[cfg(feature = "mock")]
    pub fn mock_device_with<R>(
        f: impl for<'brand> FnOnce(
            crate::api::device::Device<'brand>,
            crate::api::device::Queue<'brand>,
        ) -> R,
    ) -> crate::api::error::Result<R> {
        let runtime = crate::runtime::Runtime::from_backend(Box::new(
            crate::backend::mock::MockBackend::new(),
        ))
        .map_err(crate::error::NgpuError::from_backend)?;
        crate::api::device::Device::with(runtime, f)
    }
}

#[cfg(feature = "tracy")]
#[doc(hidden)]
pub use tracy_client as _tracy_client;

/// Mock-backed runtime for unit tests.
#[cfg(test)]
pub(crate) mod test_support {
    use crate::api::device::Runtime;
    use crate::backend::mock::MockBackend;
    use std::sync::Arc;

    pub fn mock_runtime() -> Arc<Runtime> {
        Arc::new(Runtime::from_backend(Box::new(MockBackend::new())).expect("mock device"))
    }

    pub fn mock_runtime_with_validation(
        validation: crate::validation_env::Validation,
    ) -> Arc<Runtime> {
        let mut backend = MockBackend::new();
        backend.validation = validation;
        Arc::new(Runtime::from_backend(Box::new(backend)).expect("mock device"))
    }

    /// Run `f` inside a fresh mock device's brand. Unit tests use
    /// this instead of a fixture constructor returning a device:
    /// branded values cannot escape the closure, exactly as in
    /// real code.
    pub fn with_mock_device<R>(
        f: impl for<'d> FnOnce(crate::api::device::Device<'d>, crate::api::device::Queue<'d>) -> R,
    ) -> R {
        with_device((*mock_runtime()).clone(), f)
    }

    /// [`with_mock_device`] over a caller-built runtime (shared
    /// runtime, validation-enabled mock, ...).
    pub fn with_device<R>(
        runtime: Runtime,
        f: impl for<'d> FnOnce(crate::api::device::Device<'d>, crate::api::device::Queue<'d>) -> R,
    ) -> R {
        crate::api::device::Device::with(runtime, f).expect("mock device")
    }
}

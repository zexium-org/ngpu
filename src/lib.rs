//! # ngpu
//!
//! Slang-native bindless GPU API for Vulkan 1.4+, DX12, and Metal.
//!
//! [`api`] is the sole public API. Implementation modules are crate-private;
//! canonical value types and entry points are re-exported from [`api`], with
//! specialized functionality under [`api::readback`], [`api::video`],
//! [`api::slang`], [`api::shader_cache`], [`api::instrumentation`], and
//! [`api::tracy`]. The only root items besides [`api`] are macros, which Rust
//! requires to be exported at the crate root.
//!
//! ## Quick start
//!
//! ```rust,no_run
//! use ngpu::api::{Device, Instance, RequestAdapterOptions, RuntimeDescriptor};
//!
//! let instance = Instance::new().unwrap();
//! let adapter = instance
//!     .request_adapter(&RequestAdapterOptions::default())
//!     .unwrap();
//! let runtime = adapter
//!     .request_runtime(&RuntimeDescriptor::default())
//!     .unwrap();
//! let (device, queue) = Device::new(runtime).unwrap();
//! # let _ = (device, queue);
//! ```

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

    /// Headless mock-backed device and queue (`mock` feature only).
    ///
    /// This is not part of the supported public API: it exists so benchmarks
    /// and downstream tests can record and submit work without a GPU. The
    /// mock executes nothing on hardware and validates barriers in software.
    ///
    /// # Errors
    /// Mock device or submission-context creation fails.
    #[cfg(feature = "mock")]
    pub fn mock_device() -> crate::api::Result<(crate::api::Device, crate::api::Queue)> {
        let runtime = crate::runtime::Runtime::from_backend(Box::new(
            crate::backend::mock::MockBackend::new(),
        ))
        .map_err(crate::error::NgpuError::from_backend)?;
        crate::api::Device::new(runtime)
    }
}

#[cfg(feature = "tracy")]
#[doc(hidden)]
pub use tracy_client as _tracy_client;

/// Mock-backed runtime for unit tests.
#[cfg(test)]
pub(crate) mod test_support {
    use crate::api::Runtime;
    use crate::backend::mock::MockBackend;
    use std::sync::Arc;

    pub fn mock_runtime() -> Arc<Runtime> {
        Arc::new(Runtime::from_backend(Box::new(MockBackend::new())).expect("mock device"))
    }
}

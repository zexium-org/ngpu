//! `&self` backend facade; [`SerialBackend`] serializes a `GpuBackendMut` behind one mutex.

mod backend;
mod gpu_backend;
mod graphics;
mod impl_backend;

pub use backend::SerialBackend;
pub use gpu_backend::{GpuBackend, SharedBackend};
pub use graphics::GpuBackendGraphicsShared;

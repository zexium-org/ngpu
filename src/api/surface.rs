//! Window presentation: acquire swapchain image, submit, present.

#[path = "surface/frame.rs"]
mod frame;
#[path = "surface/handle.rs"]
mod handle;
#[path = "surface/inner.rs"]
mod inner;
#[cfg(test)]
#[path = "surface/tests.rs"]
mod tests;

pub use frame::{SurfaceFrame, SurfaceTexture};
pub use handle::Surface;

//! Window presentation: acquire swapchain image, submit, present.

mod frame;
mod handle;
mod inner;
#[cfg(test)]
mod tests;

pub use frame::{SurfaceFrame, SurfaceTexture};
pub use handle::Surface;

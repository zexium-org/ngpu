//! Window presentation: acquire swapchain image, submit, present.

mod frame;
mod handle;
mod inner;
#[cfg(test)]
mod tests;

pub use frame::SurfaceFrame;
pub use handle::Surface;

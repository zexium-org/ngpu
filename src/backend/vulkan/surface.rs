//! Scratch-texture presentation: compute writes a per-slot device-local scratch
//! image in `GENERAL`; present copies it into the acquired swapchain image.
//! Acquire is semaphore-only, so recording never stalls on WSI. Cross-family
//! scratch images are `CONCURRENT`, so barriers suffice (no ownership transfer).
//! The graphics path still renders directly to the swapchain image.

mod abandon;
mod acquire;
mod create;
mod destroy;
mod platform;
mod present;
mod query;
mod registry;
mod resize;
mod scratch;
mod select;
mod swapchain;

pub(super) use abandon::abandon_frame;
pub(super) use acquire::acquire;
pub(super) use create::create;
pub(super) use destroy::{destroy, destroy_with_logical_device};
pub(super) use query::{capabilities, frame_texture, submit_frame, take_suboptimal};
pub(super) use resize::{format, resize, set_present_mode, size};

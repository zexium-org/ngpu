//! Facade over `vulkane::raw`: library/instance/device dispatch state, handle
//! and flag newtypes, `ash`-named command wrappers verified at construction,
//! extension groups, and `sType`/`pNext` construction macros. Raw structures
//! and enumerations are re-exported from `vulkane`.

mod command;
mod device;
mod device_commands;
mod error;
pub mod ext;
mod flags;
mod fns;
mod handle;
mod instance;
mod instance_commands;
mod library;
mod pnext;
mod reported;
mod slice;
#[cfg(test)]
mod tests;

pub use device::Device;
pub use error::{Error, InitError, Result};
pub use flags::*;
pub use handle::*;
pub use instance::Instance;
pub use library::Library;
pub use pnext::{Chained, with_fields};
pub(super) use pnext::{chain, vk_plain, vk_struct};
pub use reported::{KnownSurfaceFormat, Reported, SurfaceFormat};
pub use slice::{slice_bytes, slice_len, slice_ptr};
pub use vulkane::raw::PNextChainable;
pub use vulkane::raw::bindings::*;

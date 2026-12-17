//! Facade over `vulkane::raw`, replacing `ash` in the Vulkan backend.
//!
//! - `Library` / `Instance` / `Device`: loaded library and dispatch state; clones share it.
//! - Handle and flag newtypes: one type per Vulkan object / flag kind.
//! - Command wrappers: `ash`-named methods; required commands verified at construction.
//! - `ext`: extension command groups.
//! - `vk_struct!` / `vk_plain!` / `chain!`: structure construction with `sType` and `pNext`.
//! - `slice_len` / `slice_ptr` / `slice_bytes`: count and pointer fields of structures.
//! - Raw structures, enumerations and `PNextChainable` are re-exported from `vulkane`.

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
pub use reported::{KnownSurfaceFormat, Reported, SurfaceFormat, VkEnum};
pub use slice::{slice_bytes, slice_len, slice_ptr};
pub use vulkane::raw::PNextChainable;
pub use vulkane::raw::bindings::*;

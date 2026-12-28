//! Dispatch tables resolved at construction; required commands are verified
//! once, optional/later-core commands stay `Option`.

mod device;
mod device_resolve;
mod entry;
mod instance;

pub(super) use device::DeviceFns;
pub(super) use entry::EntryFns;
pub(super) use instance::InstanceFns;

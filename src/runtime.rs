//! GPU runtime, the device-scoped root.
//!
//! Recording does not lock the backend; creation/submission call
//! [`crate::backend::GpuBackend`] (`&self`), each backend owning its synchronization.

mod adapter;
mod capabilities;
mod device;
mod instance;
mod methods;
mod partition;
mod registry;
mod submit_lock;

pub use adapter::Adapter;
pub use capabilities::{RuntimeCapabilities, RuntimeFeatures};
pub use device::Runtime;
pub use instance::{
    AdapterInfo, AdapterSelection, BufferHeapStats, DEFAULT_BINDLESS_CAPACITY,
    DEFAULT_RETAINED_MEMORY_BUDGET, Instance, PowerPreference, RequestAdapterOptions,
    RuntimeDescriptor, TextureHeapStats, VideoMemoryInfo,
};
pub use methods::SlotPolicy;
pub use partition::ComputePartitionSplit;

#[cfg(test)]
mod tests;

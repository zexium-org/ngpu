//! Barrier vocabulary and usage tracker, shared by API and backends.
//!
//! [`BufferUse`]/[`TextureUse`] are the public vocabulary: direction+kind
//! access at exact pipeline stages, construction limited to named
//! constants. [`Usage`] is the shared internal form; backends decide
//! layout/access from its kind bits.

#[cfg(test)]
mod tests;
mod tracker;
mod usage;

pub use tracker::UsageTracker;
#[cfg(any(test, feature = "mock"))]
pub use tracker::{BarrierViolation, BarrierViolationKind};
pub use usage::{Access, Stage, Usage};
pub use usage::{BufferUse, TextureUse};

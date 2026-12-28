//! Barrier vocabulary and usage tracker, shared by API and backends.
//!
//! [`Usage`] is direction+kind ([`Access`]) with pipeline [`Stage`];
//! kind-less legacy forms are completed by [`Usage::resolved`], and
//! backends decide layout/access from the resolved kind bits.

#[cfg(test)]
mod tests;
mod tracker;
mod usage;

pub use tracker::{BarrierViolation, BarrierViolationKind, UsageTracker};
pub use usage::{Access, Stage, Usage};

//! Synchronous observers keeping derived caches coherent with resource-
//! table mutations, patched at the point of change (unlike queued
//! [`crate::signal`] notifications).
#![cfg_attr(
    not(all(feature = "metal", any(target_os = "macos", target_os = "ios"))),
    allow(dead_code)
)]

mod refcounted;
mod signal;
mod table;
#[cfg(test)]
mod tests;

#[cfg_attr(
    all(
        not(test),
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ),
    expect(unused_imports)
)]
pub use refcounted::RefCountedSet;
#[expect(unused_imports)]
pub use signal::ScopedSignal;
#[cfg_attr(
    all(
        not(test),
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ),
    expect(unused_imports)
)]
pub use signal::{Signal, Subscription};
#[cfg_attr(
    all(
        not(test),
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ),
    expect(unused_imports)
)]
pub use table::{ObservableTable, TableEvent};

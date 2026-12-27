//! Invariants for the `SAFETY` comments: I1 function pointers were resolved at
//! construction with their `vk.xml` signatures; I2 pointer arguments derive from
//! live references/slices and counts never exceed slice lengths; I3 handle
//! validity, external synchronisation, and embedded-pointer lifetimes are the
//! caller's `unsafe fn` obligations. The allocator is always null. Absent
//! commands return `ERROR_EXTENSION_NOT_PRESENT`/`ERROR_FEATURE_NOT_PRESENT`.

mod commands;
mod lifecycle;
mod operations;

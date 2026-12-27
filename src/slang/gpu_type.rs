//! Rust-authored GPU types lowered to generated Slang structs.
//!
//! Host `#[repr(C)]` structs keep logical fields only. Ngpu packs them into the
//! Slang structured-buffer ABI (16-byte no-straddle) at upload and when emitting
//! `__ngpu_padN` fields.
//!
//! Three-component vectors are emitted as three scalars plus a Slang `property`
//! (`v.pos` still type-checks as `float3`). A native `float3` field is 16 bytes
//! in Metal structured buffers, which would desync the packer from reflection.

mod field;
mod generate;
mod kind;
mod macros;
mod packing;

pub use field::{GpuField, GpuFieldType, GpuType, PackedGpuField, PackedGpuLayout};
pub use kind::{GpuFieldKind, has_reserved_field_prefix};

#[cfg(test)]
mod tests;

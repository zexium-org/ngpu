//! Structured-buffer element ABI.

use std::borrow::Cow;

/// Types allowed as structured-buffer elements.
///
/// This is implemented for common multi-byte primitives, arrays of those types, and
/// `#[repr(C)]` structs via [`gpu_struct!`](crate::gpu_struct) or an empty manual `impl`.
///
/// **Not** implemented for `u8` / `i8`: passing `&[u8]` (e.g. from `bytemuck::bytes_of`) would
/// set element stride to 1 while shaders usually expect a larger struct stride. Use
/// [`BufferDesc::element_stride`](crate::api::BufferDesc) with raw bytes instead.
///
/// Unit type `()` is included so empty slices type-check.
///
/// [`GpuType`](struct@crate::slang::GpuType) types pack into the Slang structured-buffer ABI in
/// [`Self::gpu_encode_slice`] / [`Self::gpu_element_stride`]. Other types memcpy as `repr(C)`.
pub trait StructuredBufferElement: bytemuck::Pod {
    /// Element stride used for structured-buffer views.
    #[must_use]
    fn gpu_element_stride() -> usize {
        std::mem::size_of::<Self>()
    }

    /// Host slice encoded for GPU upload.
    fn gpu_encode_slice(items: &[Self]) -> Cow<'_, [u8]> {
        Cow::Borrowed(bytemuck::cast_slice(items))
    }
}

macro_rules! impl_structured_buffer_element_for_primitives {
    ($($t:ty),+ $(,)?) => {
        $(impl StructuredBufferElement for $t {})+
    };
}

impl_structured_buffer_element_for_primitives!(
    (),
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    i128,
    u128,
    isize,
    usize,
    f32,
    f64,
);

impl StructuredBufferElement for crate::types::DispatchShape {}

impl<T: StructuredBufferElement, const N: usize> StructuredBufferElement for [T; N] where
    [T; N]: bytemuck::Pod
{
}

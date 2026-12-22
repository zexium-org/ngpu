//! Structured-buffer element ABI.

use std::borrow::Cow;

/// Structured-buffer element types.
///
/// Not for `u8`/`i8` (stride 1 mismatches shader structs; use raw bytes
/// with explicit [`BufferDesc::element_stride`](crate::api::BufferDesc)).
/// `()` allows empty slices. [`GpuType`](struct@crate::slang::GpuType)
/// packs to the Slang ABI; other types memcpy as `repr(C)`.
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

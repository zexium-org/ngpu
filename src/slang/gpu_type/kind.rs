use super::field::GpuFieldType;

mod sealed {
    pub trait Sealed {}
}

/// Host field type with a portable GPU representation.
///
/// Implemented for `f32`, `u32`, `i32`, `[T; 2..=4]` of those, and square
/// `[[f32; N]; N]`. Sealed: a hand-written impl could claim a
/// [`GpuFieldType`] that disagrees with the host layout.
///
/// ```compile_fail
/// #[derive(Clone, Copy)]
/// struct Lying(f32);
/// unsafe impl ngpu::__private::Zeroable for Lying {}
/// unsafe impl ngpu::__private::Pod for Lying {}
/// impl ngpu::api::GpuFieldKind for Lying {
///     const FIELD_TYPE: ngpu::api::GpuFieldType = ngpu::api::GpuFieldType::F32x4;
/// }
/// ```
pub trait GpuFieldKind: bytemuck::Pod + sealed::Sealed {
    /// Matching [`GpuFieldType`].
    const FIELD_TYPE: GpuFieldType;
}

macro_rules! impl_gpu_field_kind {
    ($($ty:ty => $variant:ident),+ $(,)?) => {
        $(impl sealed::Sealed for $ty {}
        impl GpuFieldKind for $ty {
            const FIELD_TYPE: GpuFieldType = GpuFieldType::$variant;
        })+
    };
}

impl_gpu_field_kind!(
    f32 => F32, u32 => U32, i32 => I32,
    [f32; 2] => F32x2, [f32; 3] => F32x3, [f32; 4] => F32x4,
    [u32; 2] => U32x2, [u32; 3] => U32x3, [u32; 4] => U32x4,
    [i32; 2] => I32x2, [i32; 3] => I32x3, [i32; 4] => I32x4,
    [[f32; 2]; 2] => F32x2x2, [[f32; 3]; 3] => F32x3x3, [[f32; 4]; 4] => F32x4x4,
);

/// Whether `name` uses the prefix reserved for generated Slang padding.
#[doc(hidden)]
#[must_use]
pub const fn has_reserved_field_prefix(name: &str) -> bool {
    const PREFIX: &[u8] = b"__ngpu_pad";
    let (mut bytes, mut prefix) = (name.as_bytes(), PREFIX);
    while let [expected, prefix_tail @ ..] = prefix {
        match bytes {
            [byte, bytes_tail @ ..] if *byte == *expected => {
                bytes = bytes_tail;
                prefix = prefix_tail;
            }
            _ => return false,
        }
    }
    true
}

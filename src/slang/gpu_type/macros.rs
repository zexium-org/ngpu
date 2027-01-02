/// Declare a `#[repr(C)]` host struct with GPU metadata.
///
/// Supplies `repr(C)`, `Clone`, `Copy`, `Pod`, `Zeroable`, `Self::GPU_TYPE`, and
/// [`StructuredBufferElement`](crate::api::resource::StructuredBufferElement). Fields use the types of
/// [`GpuFieldKind`](crate::api::reflection::GpuFieldKind); the host layout must have no padding.
///
/// ```rust,ignore
/// ngpu::gpu_struct! {
///     struct Uniforms {
///         width: u32,
///         height: u32,
///         time: f32,
///     }
/// }
/// ```
#[macro_export]
macro_rules! gpu_struct {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $($(#[$fmeta:meta])* $fvis:vis $field:ident : $ty:ty),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Clone, Copy)]
        $vis struct $name {
            $($(#[$fmeta])* $fvis $field: $ty),*
        }

        const _: () = {
            ::core::assert!(
                ::core::mem::size_of::<$name>() == 0 $(+ ::core::mem::size_of::<$ty>())*,
                "gpu_struct host layout has padding; use only 4-byte-aligned fields"
            );
            $(::core::assert!(
                !matches!(
                    ::core::stringify!($field).as_bytes(),
                    [b'_', b'_', b'n', b'g', b'p', b'u', b'_', b'p', b'a', b'd', ..]
                ),
                "field names beginning with `__ngpu_pad` are reserved"
            );)*
        };

        unsafe impl $crate::__private::Zeroable for $name {}
        unsafe impl $crate::__private::Pod for $name {}

        impl $name {
            /// Rust-authored GPU type descriptor used to generate the matching Slang struct.
            pub const GPU_TYPE: $crate::api::reflection::GpuType<'static> = $crate::api::reflection::GpuType {
                type_name: ::core::stringify!($name),
                rust_size: ::core::mem::size_of::<$name>(),
                fields: &[$($crate::api::reflection::GpuField {
                    name: ::core::stringify!($field),
                    offset: ::core::mem::offset_of!($name, $field),
                    size: ::core::mem::size_of::<$ty>(),
                    ty: <$ty as $crate::api::reflection::GpuFieldKind>::FIELD_TYPE,
                }),*],
            };
        }

        // SAFETY: stride and encoding derive from the generated
        // GpuType descriptor for this struct.
        unsafe impl $crate::api::resource::StructuredBufferElement for $name {
            fn gpu_element_stride() -> usize {
                $name::GPU_TYPE.storage_stride().expect("GpuType storage stride")
            }

            fn gpu_encode_slice(items: &[Self]) -> ::std::borrow::Cow<'_, [u8]> {
                if items.is_empty() {
                    return ::std::borrow::Cow::Borrowed(&[]);
                }
                match $name::GPU_TYPE.encode_pod_slice(items) {
                    Ok(bytes) => ::std::borrow::Cow::Owned(bytes),
                    Err(err) => panic!("{err}"),
                }
            }
        }
    };
}

/// Define `Self::LAYOUT_CHECK` for an existing `#[repr(C)]` struct.
///
/// ```rust,ignore
/// ngpu::layout_check!(SceneUniforms { projection: [[f32; 4]; 4], time: f32 });
/// ```
#[macro_export]
macro_rules! layout_check {
    ($name:ident { $($field:ident : $ty:ty),* $(,)? }) => {
        impl $name {
            /// Struct layout descriptor for Slang reflection validation.
            pub const LAYOUT_CHECK: $crate::api::reflection::LayoutCheck<'static> = $crate::api::reflection::LayoutCheck {
                type_name: ::core::stringify!($name),
                rust_size: ::core::mem::size_of::<$name>(),
                rust_fields: &[$((
                    ::core::stringify!($field),
                    ::core::mem::offset_of!($name, $field),
                    ::core::mem::size_of::<$ty>(),
                )),*],
            };
        }
    };
}

//! `vk_struct!` sets `sType`, `vk_plain!` does not; unlisted fields are zero.
//! `chain!` links structures behind a head in order.

use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr;

use vulkane::raw::PNextChainable;
use vulkane::raw::bindings::VkBaseOutStructure;

/// Avoids struct-update syntax, which clippy rejects when all fields are listed.
#[inline]
pub fn with_fields<T>(mut base: T, assign: impl FnOnce(&mut T)) -> T {
    assign(&mut base);
    base
}

macro_rules! vk_struct {
    ($($ty:ident)::+ {}) => {
        <$($ty)::+ as $crate::backend::vulkan::sys::PNextChainable>::new_pnext()
    };
    ($($ty:ident)::+ { $($field:ident : $value:expr),+ $(,)? }) => {
        $crate::backend::vulkan::sys::with_fields(
            <$($ty)::+ as $crate::backend::vulkan::sys::PNextChainable>::new_pnext(),
            |built| {
                $(built.$field = $value;)+
            },
        )
    };
}

macro_rules! vk_plain {
    ($($ty:ident)::+ {}) => {
        <$($ty)::+ as ::core::default::Default>::default()
    };
    ($($ty:ident)::+ { $($field:ident : $value:expr),+ $(,)? }) => {
        $crate::backend::vulkan::sys::with_fields(
            <$($ty)::+ as ::core::default::Default>::default(),
            |built| {
                $(built.$field = $value;)+
            },
        )
    };
}

macro_rules! chain {
    ($head:expr $(; $($next:expr),+ $(,)?)?) => {
        $crate::backend::vulkan::sys::Chained::new($head)
            $($(.push($next))+)?
    };
}

pub(crate) use {chain, vk_plain, vk_struct};

/// `'a` is the shortest borrow among linked structures; the chain cannot
/// outlive or move them.
pub struct Chained<'a, H: PNextChainable> {
    head: H,
    /// Points into a structure borrowed for `'a`; null while unlinked.
    last: *mut VkBaseOutStructure,
    _borrow: PhantomData<&'a mut ()>,
}

impl<H: PNextChainable> Chained<'_, H> {
    pub const fn new(head: H) -> Self {
        Self {
            head,
            last: ptr::null_mut(),
            _borrow: PhantomData,
        }
    }
}

impl<'a, H: PNextChainable> Chained<'a, H> {
    /// Its `pNext` is overwritten by the next `push`.
    pub fn push<'b, N: PNextChainable>(mut self, next: &'b mut N) -> Chained<'b, H>
    where
        'a: 'b,
    {
        let node = next.as_base_mut_ptr();
        let tail = if self.last.is_null() {
            self.head.as_base_mut_ptr()
        } else {
            self.last
        };
        unsafe {
            (*tail).pNext = node;
        }
        Chained {
            head: self.head,
            last: node,
            _borrow: PhantomData,
        }
    }
}

impl<H: PNextChainable> Deref for Chained<'_, H> {
    type Target = H;

    fn deref(&self) -> &H {
        &self.head
    }
}

impl<H: PNextChainable> DerefMut for Chained<'_, H> {
    fn deref_mut(&mut self) -> &mut H {
        &mut self.head
    }
}

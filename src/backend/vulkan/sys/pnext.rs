//! Typed construction of structures with `sType` / `pNext`.
//!
//! - `vk_struct!(T { field: value })` builds a `PNextChainable` structure with `sType` set.
//! - `vk_plain!(T { field: value })` builds a structure without `sType`.
//! - `chain!(head; &mut a, &mut b)` links `a` and `b` behind `head`.

use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr;

use vulkane::raw::PNextChainable;
use vulkane::raw::bindings::VkBaseOutStructure;

/// Structure with `sType` set by `PNextChainable::new_pnext`; unlisted fields are zero.
macro_rules! vk_struct {
    ($($ty:ident)::+ { $($field:ident : $value:expr),* $(,)? }) => {
        $($ty)::+ {
            $($field: $value,)*
            ..<$($ty)::+ as $crate::backend::vulkan::sys::PNextChainable>::new_pnext()
        }
    };
}

/// Structure without `sType`; unlisted fields are zero.
macro_rules! vk_plain {
    ($($ty:ident)::+ { $($field:ident : $value:expr),* $(,)? }) => {
        $($ty)::+ {
            $($field: $value,)*
            ..<$($ty)::+ as ::core::default::Default>::default()
        }
    };
}

/// `pNext` chain: `head` followed by the listed structures, in order.
macro_rules! chain {
    ($head:expr $(; $($next:expr),+ $(,)?)?) => {
        $crate::backend::vulkan::sys::Chained::new($head)
            $($(.push($next))+)?
    };
}

pub(crate) use {chain, vk_plain, vk_struct};

/// `head` whose `pNext` chain points into borrowed structures.
///
/// The lifetime `'a` is the shortest borrow among the linked structures. The chain cannot
/// outlive any linked structure and no linked structure can be moved or accessed while
/// the chain is alive.
pub struct Chained<'a, H: PNextChainable> {
    head: H,
    /// Last linked node, or null while nothing is linked. Points into a structure
    /// borrowed for `'a`.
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
    /// Appends `next` to the chain. Its `pNext` is overwritten by the next `push`.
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

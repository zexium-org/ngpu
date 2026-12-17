//! Handle newtypes. Dispatchable handles wrap the loader pointer; non-dispatchable
//! handles wrap `u64`. Each Vulkan object kind is a distinct type, so handles of
//! different kinds cannot be exchanged (`vulkane` aliases them all to `u64`).

use core::ffi::c_void;
use core::fmt;
use core::ptr;

macro_rules! define_handle {
    ($($(#[$meta:meta])* $name:ident,)*) => {$(
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
        #[repr(transparent)]
        pub struct $name(u64);

        impl $name {
            pub const NULL: Self = Self(0);

            #[inline]
            pub const fn from_raw(raw: u64) -> Self {
                Self(raw)
            }

            #[inline]
            pub const fn raw(self) -> u64 {
                self.0
            }

            #[inline]
            pub const fn is_null(self) -> bool {
                self.0 == 0
            }
        }

        const _: () = {
            assert!($name::NULL.is_null());
            assert!($name::from_raw(0).raw() == 0);
        };

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({:#x})"), self.0)
            }
        }
    )*};
}

define_handle! {
    Buffer,
    Image,
    ImageView,
    Sampler,
    Semaphore,
    Fence,
    DeviceMemory,
    CommandPool,
    DescriptorPool,
    DescriptorSet,
    DescriptorSetLayout,
    Pipeline,
    PipelineLayout,
    PipelineCache,
    ShaderModule,
    QueryPool,
    /// `VkSwapchainKHR`.
    Swapchain,
    /// `VkSurfaceKHR`.
    Surface,
    /// `VkAccelerationStructureKHR`.
    AccelerationStructureHandle,
    /// `VkDebugUtilsMessengerEXT`.
    DebugUtilsMessenger,
    /// `VkDeferredOperationKHR`.
    DeferredOperation,
}

macro_rules! define_dispatchable_handle {
    ($($(#[$meta:meta])* $name:ident,)*) => {$(
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(transparent)]
        pub struct $name(*mut c_void);

        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}

        impl $name {
            pub const NULL: Self = Self(ptr::null_mut());

            #[inline]
            pub const fn from_raw(raw: *mut c_void) -> Self {
                Self(raw)
            }

            #[inline]
            pub const fn raw(self) -> *mut c_void {
                self.0
            }

            #[inline]
            pub const fn is_null(self) -> bool {
                self.0.is_null()
            }
        }

        const _: () = assert!($name::from_raw(ptr::null_mut()).is_null());

        impl Default for $name {
            fn default() -> Self {
                Self::NULL
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({:p})"), self.0)
            }
        }
    )*};
}

define_dispatchable_handle! {
    /// `VkInstance`.
    InstanceHandle,
    PhysicalDevice,
    /// `VkDevice`.
    DeviceHandle,
    Queue,
    CommandBuffer,
}

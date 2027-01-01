//! One newtype per flag kind, so kinds cannot be exchanged. Values are the
//! `vk.xml` values of the pinned vulkane release (0.50); names follow `ash`.

use core::fmt;
use core::ops::{BitAnd, BitOr, BitOrAssign};

macro_rules! define_flags {
    ($($(#[$meta:meta])* $name:ident($repr:ty) {
        $($(#[$cmeta:meta])* $konst:ident = $value:expr;)*
    })*) => {$(
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
        #[repr(transparent)]
        pub struct $name($repr);

        impl $name {
            $($(#[$cmeta])* pub const $konst: Self = Self($value);)*

            #[inline]
            pub const fn empty() -> Self {
                Self(0)
            }

            #[inline]
            pub const fn from_raw(bits: $repr) -> Self {
                Self(bits)
            }

            #[inline]
            pub const fn bits(self) -> $repr {
                self.0
            }

            #[inline]
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }

            #[inline]
            pub const fn contains(self, other: Self) -> bool {
                self.0 & other.0 == other.0
            }

            #[inline]
            pub const fn intersects(self, other: Self) -> bool {
                self.0 & other.0 != 0
            }
        }

        const _: () = {
            let empty = $name::empty();
            assert!(empty.is_empty());
            assert!(empty.contains(empty));
            assert!(!empty.intersects(empty));
            assert!($name::from_raw(empty.bits()).is_empty());
        };

        impl BitOr for $name {
            type Output = Self;

            #[inline]
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }

        impl BitOrAssign for $name {
            #[inline]
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }

        impl BitAnd for $name {
            type Output = Self;

            #[inline]
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({:#x})"), self.0)
            }
        }
    )*};
}

define_flags! {
    AccessFlags2(u64) {
        ACCELERATION_STRUCTURE_READ_KHR = 0x0020_0000;
        ACCELERATION_STRUCTURE_WRITE_KHR = 0x0040_0000;
        COLOR_ATTACHMENT_READ = 0x80;
        COLOR_ATTACHMENT_WRITE = 0x100;
        DEPTH_STENCIL_ATTACHMENT_READ = 0x200;
        DEPTH_STENCIL_ATTACHMENT_WRITE = 0x400;
        HOST_WRITE = 0x4000;
        INDEX_READ = 2;
        INDIRECT_COMMAND_READ = 1;
        MEMORY_READ = 0x8000;
        MEMORY_WRITE = 0x0001_0000;
        NONE = 0;
        SHADER_READ = 0x20;
        SHADER_SAMPLED_READ = 0x0001_0000_0000;
        SHADER_WRITE = 0x40;
        TRANSFER_READ = 0x800;
        TRANSFER_WRITE = 0x1000;
        UNIFORM_READ = 8;
        VERTEX_ATTRIBUTE_READ = 4;
    }
    BufferCreate(u32) {
        SPARSE_BINDING = 1;
        SPARSE_RESIDENCY = 2;
    }
    BufferUsage(u32) {
        ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR = 0x0008_0000;
        ACCELERATION_STRUCTURE_STORAGE_KHR = 0x0010_0000;
        INDEX_BUFFER = 0x40;
        INDIRECT_BUFFER = 0x100;
        SHADER_BINDING_TABLE_KHR = 0x400;
        SHADER_DEVICE_ADDRESS = 0x0002_0000;
        STORAGE_BUFFER = 0x20;
        TRANSFER_DST = 2;
        TRANSFER_SRC = 1;
        UNIFORM_BUFFER = 0x10;
        VERTEX_BUFFER = 0x80;
    }
    ColorComponent(u32) {
        A = 8;
        B = 4;
        G = 2;
        R = 1;
    }
    CommandBufferReset(u32) {
    }
    CommandBufferUsage(u32) {
        ONE_TIME_SUBMIT = 1;
    }
    CommandPoolCreate(u32) {
        RESET_COMMAND_BUFFER = 2;
    }
    CullMode(u32) {
        NONE = 0;
    }
    DescriptorBinding(u32) {
        PARTIALLY_BOUND = 4;
        UPDATE_AFTER_BIND = 1;
    }
    DescriptorPoolCreate(u32) {
        UPDATE_AFTER_BIND = 2;
    }
    DescriptorSetLayoutCreate(u32) {
        UPDATE_AFTER_BIND_POOL = 2;
    }
    ExternalMemoryHandleType(u32) {
        #[cfg(unix)]
        DMA_BUF_EXT = 0x200;
    }
    ExternalSemaphoreHandleType(u32) {
        #[cfg(unix)]
        OPAQUE_FD = 1;
    }
    ImageAspect(u32) {
        COLOR = 1;
        DEPTH = 2;
        #[cfg(unix)]
        MEMORY_PLANE_0_EXT = 0x80;
        #[cfg(unix)]
        MEMORY_PLANE_1_EXT = 0x100;
        #[cfg(unix)]
        MEMORY_PLANE_2_EXT = 0x200;
        #[cfg(unix)]
        MEMORY_PLANE_3_EXT = 0x400;
        #[cfg(unix)]
        PLANE_0 = 0x10;
        #[cfg(unix)]
        PLANE_1 = 0x20;
        #[cfg(unix)]
        PLANE_2 = 0x40;
        STENCIL = 4;
    }
    ImageCreate(u32) {
        #[cfg(unix)]
        DISJOINT = 0x200;
        #[cfg(unix)]
        MUTABLE_FORMAT = 8;
    }
    ImageUsage(u32) {
        COLOR_ATTACHMENT = 0x10;
        DEPTH_STENCIL_ATTACHMENT = 0x20;
        SAMPLED = 4;
        STORAGE = 8;
        TRANSFER_DST = 2;
        TRANSFER_SRC = 1;
    }
    MemoryAllocate(u32) {
        DEVICE_ADDRESS = 2;
    }
    MemoryProperty(u32) {
        DEVICE_LOCAL = 1;
        HOST_COHERENT = 4;
        HOST_VISIBLE = 2;
    }
    PipelineStageFlags2(u64) {
        ACCELERATION_STRUCTURE_BUILD_KHR = 0x0200_0000;
        ALL_COMMANDS = 0x0001_0000;
        ALL_GRAPHICS = 0x8000;
        BOTTOM_OF_PIPE = 0x2000;
        COLOR_ATTACHMENT_OUTPUT = 0x400;
        COMPUTE_SHADER = 0x800;
        DRAW_INDIRECT = 2;
        EARLY_FRAGMENT_TESTS = 0x100;
        FRAGMENT_SHADER = 0x80;
        HOST = 0x4000;
        LATE_FRAGMENT_TESTS = 0x200;
        MESH_SHADER_EXT = 0x0010_0000;
        RAY_TRACING_SHADER_KHR = 0x0020_0000;
        TASK_SHADER_EXT = 0x0008_0000;
        TOP_OF_PIPE = 1;
        TRANSFER = 0x1000;
        VERTEX_ATTRIBUTE_INPUT = 0x0020_0000_0000;
        VERTEX_INPUT = 4;
        VERTEX_SHADER = 8;
    }
    QueryResult(u32) {
        TYPE_64 = 1;
        WAIT = 2;
    }
    QueueFlags(u32) {
        COMPUTE = 2;
        GRAPHICS = 1;
        SPARSE_BINDING = 8;
    }
    ResolveMode(u32) {
        AVERAGE = 2;
    }
    SampleCount(u32) {
        TYPE_1 = 1;
        TYPE_2 = 2;
        TYPE_4 = 4;
        TYPE_8 = 8;
    }
    ShaderStage(u32) {
        ALL = 0x7fff_ffff;
        CLOSEST_HIT_KHR = 0x400;
        COMPUTE = 0x20;
        FRAGMENT = 0x10;
        MESH_EXT = 0x80;
        MISS_KHR = 0x800;
        RAYGEN_KHR = 0x100;
        TASK_EXT = 0x40;
        VERTEX = 1;
    }
    SparseMemoryBind(u32) {
    }
    SubgroupFeature(u32) {
        BASIC = 1;
        SHUFFLE = 0x10;
    }
    BuildAccelerationStructureFlags(u32) {
        PREFER_FAST_TRACE = 4;
    }
    CompositeAlpha(u32) {
        OPAQUE = 1;
        PRE_MULTIPLIED = 2;
        POST_MULTIPLIED = 4;
        INHERIT = 8;
    }
    DebugUtilsMessageSeverity(u32) {
        INFO = 0x10;
        WARNING = 0x100;
        ERROR = 0x1000;
    }
    DebugUtilsMessageType(u32) {
        GENERAL = 1;
        VALIDATION = 2;
        PERFORMANCE = 4;
    }
    GeometryFlags(u32) {
        OPAQUE = 1;
    }
    GeometryInstanceFlags(u32) {
        TRIANGLE_FACING_CULL_DISABLE = 1;
    }
    FormatFeature(u32) {
        #[cfg(unix)]
        SAMPLED_IMAGE = 1;
        #[cfg(unix)]
        TRANSFER_SRC = 0x4000;
        #[cfg(unix)]
        TRANSFER_DST = 0x8000;
        #[cfg(unix)]
        DISJOINT = 0x0040_0000;
    }
}

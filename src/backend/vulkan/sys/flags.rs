//! Flag newtypes. One type per flag kind, so flags of different kinds cannot be
//! exchanged (`vulkane` aliases all 32-bit flags to `u32`).
//!
//! Constant names follow `ash`. Values are the `vk.xml` values of the pinned vulkane
//! release (0.50); the specification name is given in each constant's doc comment.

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
    /// `VkAccessFlagBits2`.
    AccessFlags2(u64) {
        /// `VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR`
        ACCELERATION_STRUCTURE_READ_KHR = 0x0020_0000;
        /// `VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR`
        ACCELERATION_STRUCTURE_WRITE_KHR = 0x0040_0000;
        /// `VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT`
        COLOR_ATTACHMENT_READ = 0x80;
        /// `VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT`
        COLOR_ATTACHMENT_WRITE = 0x100;
        /// `VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT`
        DEPTH_STENCIL_ATTACHMENT_READ = 0x200;
        /// `VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT`
        DEPTH_STENCIL_ATTACHMENT_WRITE = 0x400;
        /// `VK_ACCESS_2_HOST_WRITE_BIT`
        HOST_WRITE = 0x4000;
        /// `VK_ACCESS_2_INDEX_READ_BIT`
        INDEX_READ = 2;
        /// `VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT`
        INDIRECT_COMMAND_READ = 1;
        /// `VK_ACCESS_2_MEMORY_READ_BIT`
        MEMORY_READ = 0x8000;
        /// `VK_ACCESS_2_MEMORY_WRITE_BIT`
        MEMORY_WRITE = 0x0001_0000;
        /// `VK_ACCESS_2_NONE`
        NONE = 0;
        /// `VK_ACCESS_2_SHADER_READ_BIT`
        SHADER_READ = 0x20;
        /// `VK_ACCESS_2_SHADER_SAMPLED_READ_BIT`
        SHADER_SAMPLED_READ = 0x0001_0000_0000;
        /// `VK_ACCESS_2_SHADER_WRITE_BIT`
        SHADER_WRITE = 0x40;
        /// `VK_ACCESS_2_TRANSFER_READ_BIT`
        TRANSFER_READ = 0x800;
        /// `VK_ACCESS_2_TRANSFER_WRITE_BIT`
        TRANSFER_WRITE = 0x1000;
        /// `VK_ACCESS_2_UNIFORM_READ_BIT`
        UNIFORM_READ = 8;
        /// `VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT`
        VERTEX_ATTRIBUTE_READ = 4;
    }
    /// `VkBufferCreateFlagBits`.
    BufferCreate(u32) {
        /// `VK_BUFFER_CREATE_SPARSE_BINDING_BIT`
        SPARSE_BINDING = 1;
        /// `VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT`
        SPARSE_RESIDENCY = 2;
    }
    /// `VkBufferUsageFlagBits`.
    BufferUsage(u32) {
        /// `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR`
        ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR = 0x0008_0000;
        /// `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR`
        ACCELERATION_STRUCTURE_STORAGE_KHR = 0x0010_0000;
        /// `VK_BUFFER_USAGE_INDEX_BUFFER_BIT`
        INDEX_BUFFER = 0x40;
        /// `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT`
        INDIRECT_BUFFER = 0x100;
        /// `VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR`
        SHADER_BINDING_TABLE_KHR = 0x400;
        /// `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`
        SHADER_DEVICE_ADDRESS = 0x0002_0000;
        /// `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`
        STORAGE_BUFFER = 0x20;
        /// `VK_BUFFER_USAGE_TRANSFER_DST_BIT`
        TRANSFER_DST = 2;
        /// `VK_BUFFER_USAGE_TRANSFER_SRC_BIT`
        TRANSFER_SRC = 1;
        /// `VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT`
        UNIFORM_BUFFER = 0x10;
        /// `VK_BUFFER_USAGE_VERTEX_BUFFER_BIT`
        VERTEX_BUFFER = 0x80;
    }
    /// `VkColorComponentFlagBits`.
    ColorComponent(u32) {
        /// `VK_COLOR_COMPONENT_A_BIT`
        A = 8;
        /// `VK_COLOR_COMPONENT_B_BIT`
        B = 4;
        /// `VK_COLOR_COMPONENT_G_BIT`
        G = 2;
        /// `VK_COLOR_COMPONENT_R_BIT`
        R = 1;
    }
    /// `VkCommandBufferResetFlagBits`.
    CommandBufferReset(u32) {
    }
    /// `VkCommandBufferUsageFlagBits`.
    CommandBufferUsage(u32) {
        /// `VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT`
        ONE_TIME_SUBMIT = 1;
    }
    /// `VkCommandPoolCreateFlagBits`.
    CommandPoolCreate(u32) {
        /// `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`
        RESET_COMMAND_BUFFER = 2;
    }
    /// `VkCullModeFlagBits`.
    CullMode(u32) {
        /// `VK_CULL_MODE_NONE`
        NONE = 0;
    }
    /// `VkDescriptorBindingFlagBits`.
    DescriptorBinding(u32) {
        /// `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT`
        PARTIALLY_BOUND = 4;
        /// `VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT`
        UPDATE_AFTER_BIND = 1;
    }
    /// `VkDescriptorPoolCreateFlagBits`.
    DescriptorPoolCreate(u32) {
        /// `VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT`
        UPDATE_AFTER_BIND = 2;
    }
    /// `VkDescriptorSetLayoutCreateFlagBits`.
    DescriptorSetLayoutCreate(u32) {
        /// `VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT`
        UPDATE_AFTER_BIND_POOL = 2;
    }
    /// `VkExternalMemoryHandleTypeFlagBits`.
    ExternalMemoryHandleType(u32) {
        /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`
        #[cfg(unix)]
        DMA_BUF_EXT = 0x200;
    }
    /// `VkExternalSemaphoreHandleTypeFlagBits`.
    ExternalSemaphoreHandleType(u32) {
        /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`
        #[cfg(unix)]
        OPAQUE_FD = 1;
    }
    /// `VkImageAspectFlagBits`.
    ImageAspect(u32) {
        /// `VK_IMAGE_ASPECT_COLOR_BIT`
        COLOR = 1;
        /// `VK_IMAGE_ASPECT_DEPTH_BIT`
        DEPTH = 2;
        /// `VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT`
        #[cfg(unix)]
        MEMORY_PLANE_0_EXT = 0x80;
        /// `VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT`
        #[cfg(unix)]
        MEMORY_PLANE_1_EXT = 0x100;
        /// `VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT`
        #[cfg(unix)]
        MEMORY_PLANE_2_EXT = 0x200;
        /// `VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT`
        #[cfg(unix)]
        MEMORY_PLANE_3_EXT = 0x400;
        /// `VK_IMAGE_ASPECT_PLANE_0_BIT`
        #[cfg(unix)]
        PLANE_0 = 0x10;
        /// `VK_IMAGE_ASPECT_PLANE_1_BIT`
        #[cfg(unix)]
        PLANE_1 = 0x20;
        /// `VK_IMAGE_ASPECT_PLANE_2_BIT`
        #[cfg(unix)]
        PLANE_2 = 0x40;
        /// `VK_IMAGE_ASPECT_STENCIL_BIT`
        STENCIL = 4;
    }
    /// `VkImageCreateFlagBits`.
    ImageCreate(u32) {
        /// `VK_IMAGE_CREATE_DISJOINT_BIT`
        #[cfg(unix)]
        DISJOINT = 0x200;
        /// `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`
        #[cfg(unix)]
        MUTABLE_FORMAT = 8;
    }
    /// `VkImageUsageFlagBits`.
    ImageUsage(u32) {
        /// `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT`
        COLOR_ATTACHMENT = 0x10;
        /// `VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT`
        DEPTH_STENCIL_ATTACHMENT = 0x20;
        /// `VK_IMAGE_USAGE_SAMPLED_BIT`
        SAMPLED = 4;
        /// `VK_IMAGE_USAGE_STORAGE_BIT`
        STORAGE = 8;
        /// `VK_IMAGE_USAGE_TRANSFER_DST_BIT`
        TRANSFER_DST = 2;
        /// `VK_IMAGE_USAGE_TRANSFER_SRC_BIT`
        TRANSFER_SRC = 1;
    }
    /// `VkMemoryAllocateFlagBits`.
    MemoryAllocate(u32) {
        /// `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`
        DEVICE_ADDRESS = 2;
    }
    /// `VkMemoryMapFlagBits`.
    MemoryMap(u32) {
    }
    /// `VkMemoryPropertyFlagBits`.
    MemoryProperty(u32) {
        /// `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`
        DEVICE_LOCAL = 1;
        /// `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`
        HOST_COHERENT = 4;
        /// `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`
        HOST_VISIBLE = 2;
    }
    /// `VkPipelineStageFlagBits2`.
    PipelineStageFlags2(u64) {
        /// `VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR`
        ACCELERATION_STRUCTURE_BUILD_KHR = 0x0200_0000;
        /// `VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT`
        ALL_COMMANDS = 0x0001_0000;
        /// `VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT`
        ALL_GRAPHICS = 0x8000;
        /// `VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT`
        BOTTOM_OF_PIPE = 0x2000;
        /// `VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT`
        COLOR_ATTACHMENT_OUTPUT = 0x400;
        /// `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT`
        COMPUTE_SHADER = 0x800;
        /// `VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT`
        DRAW_INDIRECT = 2;
        /// `VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT`
        EARLY_FRAGMENT_TESTS = 0x100;
        /// `VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT`
        FRAGMENT_SHADER = 0x80;
        /// `VK_PIPELINE_STAGE_2_HOST_BIT`
        HOST = 0x4000;
        /// `VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT`
        LATE_FRAGMENT_TESTS = 0x200;
        /// `VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR`
        RAY_TRACING_SHADER_KHR = 0x0020_0000;
        /// `VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT`
        TOP_OF_PIPE = 1;
        /// `VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT`
        TRANSFER = 0x1000;
        /// `VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT`
        VERTEX_ATTRIBUTE_INPUT = 0x0020_0000_0000;
        /// `VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT`
        VERTEX_INPUT = 4;
        /// `VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT`
        VERTEX_SHADER = 8;
    }
    /// `VkQueryResultFlagBits`.
    QueryResult(u32) {
        /// `VK_QUERY_RESULT_64_BIT`
        TYPE_64 = 1;
        /// `VK_QUERY_RESULT_WAIT_BIT`
        WAIT = 2;
    }
    /// `VkQueueFlagBits`.
    QueueFlags(u32) {
        /// `VK_QUEUE_COMPUTE_BIT`
        COMPUTE = 2;
        /// `VK_QUEUE_GRAPHICS_BIT`
        GRAPHICS = 1;
        /// `VK_QUEUE_SPARSE_BINDING_BIT`
        SPARSE_BINDING = 8;
    }
    /// `VkResolveModeFlagBits`.
    ResolveMode(u32) {
        /// `VK_RESOLVE_MODE_AVERAGE_BIT`
        AVERAGE = 2;
    }
    /// `VkSampleCountFlagBits`.
    SampleCount(u32) {
        /// `VK_SAMPLE_COUNT_1_BIT`
        TYPE_1 = 1;
        /// `VK_SAMPLE_COUNT_2_BIT`
        TYPE_2 = 2;
        /// `VK_SAMPLE_COUNT_4_BIT`
        TYPE_4 = 4;
        /// `VK_SAMPLE_COUNT_8_BIT`
        TYPE_8 = 8;
    }
    /// `VkShaderStageFlagBits`.
    ShaderStage(u32) {
        /// `VK_SHADER_STAGE_ALL`
        ALL = 0x7fff_ffff;
        /// `VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR`
        CLOSEST_HIT_KHR = 0x400;
        /// `VK_SHADER_STAGE_COMPUTE_BIT`
        COMPUTE = 0x20;
        /// `VK_SHADER_STAGE_FRAGMENT_BIT`
        FRAGMENT = 0x10;
        /// `VK_SHADER_STAGE_MESH_BIT_EXT`
        MESH_EXT = 0x80;
        /// `VK_SHADER_STAGE_MISS_BIT_KHR`
        MISS_KHR = 0x800;
        /// `VK_SHADER_STAGE_RAYGEN_BIT_KHR`
        RAYGEN_KHR = 0x100;
        /// `VK_SHADER_STAGE_TASK_BIT_EXT`
        TASK_EXT = 0x40;
        /// `VK_SHADER_STAGE_VERTEX_BIT`
        VERTEX = 1;
    }
    /// `VkSparseMemoryBindFlagBits`.
    SparseMemoryBind(u32) {
    }
    /// `VkSubgroupFeatureFlagBits`.
    SubgroupFeature(u32) {
        /// `VK_SUBGROUP_FEATURE_BASIC_BIT`
        BASIC = 1;
        /// `VK_SUBGROUP_FEATURE_SHUFFLE_BIT`
        SHUFFLE = 0x10;
    }
    /// `VkBuildAccelerationStructureFlagBitsKHR`.
    BuildAccelerationStructureFlags(u32) {
        /// `VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR`
        PREFER_FAST_TRACE = 4;
    }
    /// `VkCompositeAlphaFlagBitsKHR`.
    CompositeAlpha(u32) {
        /// `VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR`
        OPAQUE = 1;
        /// `VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR`
        PRE_MULTIPLIED = 2;
        /// `VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR`
        POST_MULTIPLIED = 4;
        /// `VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR`
        INHERIT = 8;
    }
    /// `VkDebugUtilsMessageSeverityFlagBitsEXT`.
    DebugUtilsMessageSeverity(u32) {
        /// `VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT`
        INFO = 0x10;
        /// `VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT`
        WARNING = 0x100;
        /// `VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT`
        ERROR = 0x1000;
    }
    /// `VkDebugUtilsMessageTypeFlagBitsEXT`.
    DebugUtilsMessageType(u32) {
        /// `VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT`
        GENERAL = 1;
        /// `VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT`
        VALIDATION = 2;
        /// `VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT`
        PERFORMANCE = 4;
    }
    /// `VkGeometryFlagBitsKHR`.
    GeometryFlags(u32) {
        /// `VK_GEOMETRY_OPAQUE_BIT_KHR`
        OPAQUE = 1;
    }
    /// `VkGeometryInstanceFlagBitsKHR`.
    GeometryInstanceFlags(u32) {
        /// `VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR`
        TRIANGLE_FACING_CULL_DISABLE = 1;
    }
}

use std::ffi::c_void;
use std::os::raw::c_int;

// ============================================================================
// Reflection API types
// ============================================================================

/// Opaque reflection handle (returned after compilation)
pub type SlangReflection = c_void;

/// Opaque reflection parameter handle
pub type SlangReflectionParameter = c_void;

/// Opaque reflection type layout handle
pub type SlangReflectionTypeLayout = c_void;

/// Opaque reflection type handle
pub type SlangReflectionType = c_void;

/// Opaque reflection variable layout handle
pub type SlangReflectionVariableLayout = c_void;

/// Opaque entry-point reflection handle (`SlangReflectionEntryPoint`).
pub type SlangReflectionEntryPoint = c_void;

/// Slang type kind enum
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlangTypeKind {
    Struct = 1,
    Array = 2,
    Vector = 4,
    Scalar = 5,
    ConstantBuffer = 6,
    Resource = 7,
    SamplerState = 8,
    ShaderStorageBuffer = 10,
    ParameterBlock = 11,
}

/// Slang binding type enum (for reflection)
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlangBindingType {
    Sampler = 1,
    Texture = 2,
    ConstantBuffer = 3,
    TypedBuffer = 5,
    RawBuffer = 6,
    RayTracingAccelerationStructure = 10,
    MutableTexture = 0x102,     // Texture | MutableFlag
    MutableTypedBuffer = 0x105, // TypedBuffer | MutableFlag
    MutableRawBuffer = 0x106,   // RawBuffer | MutableFlag
}

/// Slang parameter category (for layout)
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlangParameterCategory {
    Mixed = 1,
    ConstantBuffer = 2,
    ShaderResource = 3,
    UnorderedAccess = 4,
    VaryingInput = 5,
    VaryingOutput = 6,
    Uniform = 8,
    PushConstantBuffer = 11,
    RayPayload = 14,
    MetalArgumentBufferElement = 22,
    MetalPayload = 24,
}

/// Result type (HRESULT-style)
pub type SlangResult = i32;

/// Floating point modes
pub const SLANG_FLOATING_POINT_MODE_PRECISE: c_int = 2;

/// Check if result is successful
#[inline]
#[must_use]
pub const fn slang_succeeded(result: SlangResult) -> bool {
    result >= 0
}

/// Compile target enum
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlangCompileTarget {
    Unknown = 0,
    Spirv = 6,
    Dxil = 10,
    CudaSource = 17,
    Ptx = 18,
    Metal = 24,
    Wgsl = 28,
}

/// Shader stage enum
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlangStage {
    Vertex = 1,
    Fragment = 5,
    Compute = 6,
    RayGeneration = 7,
    ClosestHit = 10,
    Miss = 11,
    Mesh = 13,
    Amplification = 14,
}

/// Source language enum
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlangSourceLanguage {
    Slang = 1,
}

/// Profile ID type (opaque integral type for shader profiles like `sm_6_6`)
pub type SlangProfileID = c_int;

/// Slang optimization levels (matches `SlangOptimizationLevel` in slang.h).
pub const SLANG_OPTIMIZATION_LEVEL_NONE: c_int = 0;
pub const SLANG_OPTIMIZATION_LEVEL_HIGH: c_int = 2;
pub const SLANG_OPTIMIZATION_LEVEL_MAXIMAL: c_int = 3;

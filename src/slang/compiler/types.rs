use super::{
    ISlangBlob, Result, SlangCompileRequest, SlangCompileTarget, SlangLibrary, blob_get_data,
    blob_release, ptr, slang_succeeded,
};

// Reflection data structures
// ============================================================================

/// Kind of resource in a parameter block field
#[derive(Debug, Clone, Copy, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum ResourceKind {
    /// A buffer (`StructuredBuffer`, `RWStructuredBuffer`, etc.)
    Buffer,
    /// A mutable buffer (`RWStructuredBuffer`, `RWByteAddressBuffer`)
    MutableBuffer,
    /// A texture (`Texture2D`, etc.)
    Texture,
    /// A mutable texture (`RWTexture2D`)
    MutableTexture,
    /// A sampler state
    Sampler,
    /// A constant buffer / uniform block
    ConstantBuffer,
    /// A nested parameter block
    ParameterBlock,
    /// Other/unknown
    Other,
    /// A ray-tracing acceleration structure (`RaytracingAccelerationStructure`)
    AccelerationStructure,
}

/// Layout information for a single field within a `ParameterBlock`
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct FieldLayout {
    /// Name of the field
    pub name: String,
    /// Offset in bytes from the start of the containing struct
    pub offset: usize,
    /// Size in bytes
    pub size: usize,
    /// What kind of resource this field represents
    pub resource_kind: ResourceKind,
    /// Type name (e.g., `StructuredBuffer<Particle>`)
    pub type_name: String,
}

/// Layout information for a `ParameterBlock`
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ParameterBlockLayout {
    /// Name of the parameter (from shader)
    pub name: String,
    /// Binding slot (for Metal: buffer index)
    pub binding_slot: u32,
    /// Binding space/set
    pub binding_space: u32,
    /// Total size of the argument buffer in bytes
    pub size: usize,
    /// Alignment requirement
    pub alignment: usize,
    /// Fields within the parameter block
    pub fields: Vec<FieldLayout>,
}

/// Complete reflection information for a compiled shader
#[derive(Debug, Clone, Default, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ShaderReflection {
    /// All parameter blocks found in the shader
    pub parameter_blocks: Vec<ParameterBlockLayout>,
    /// Per push-constant slot, the [`crate::types::ResourceCategory`]
    /// the shader expects. Populated from `[ngpu_*]` entry-point analysis at compile time.
    /// Used by backend validation when `BindResourcesTyped` is used to catch category
    /// mismatches against the shader's reflected expectations.
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    /// Per push-constant slot, the DX12 bindless view kind the shader expects
    /// (`Scattered<T>` → UAV, `BufRO<T>` → SRV). Empty when source has no
    /// `[ngpu_*]` annotations. Re-derived from source at compile time (not archived).
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    #[rkyv(with = rkyv::with::Skip)]
    pub(crate) push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    /// Per push-constant slot, the expected element stride (bytes) of the bound
    /// buffer. Populated from `[ngpu_*]` source analysis + Slang reflection at
    /// compile time.  At dispatch time, backends compare each bound buffer's
    /// `element_stride` against this value when layout validation is enabled
    /// (`NGPU_VALIDATE_LAYOUTS`, `NGPU_VALIDATION=layout`).
    pub binding_element_strides: Vec<Option<u32>>,
    /// Per-entry graphics stage I/O (vertex attributes, interpolants, fragment outputs).
    pub stage_interfaces: Vec<crate::slang::graphics_link::StageInterface>,
    /// Uniform-layout extent in bytes of the ray payload struct
    /// declared by a miss / closest-hit entry point (`inout`
    /// payload parameter), from Slang reflection. Exact for common
    /// shapes, an upper bound under constant-buffer packing.
    /// `None` when the shader declares no ray payload.
    /// DX12 derives `MaxPayloadSizeInBytes` from this instead of a
    /// fixed cap; Vulkan reads the size from SPIR-V itself.
    pub ray_payload_size: Option<u32>,
}

/// Byte layout of a Slang `struct` under uniform / constant-buffer rules (`SlangLayoutRules::Default`).
///
/// Used with [`StructLayout::validate`] to compare against a Rust `#[repr(C)]` type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructLayout {
    /// Reflected type name (as requested, e.g. `SceneUniforms`).
    pub name: String,
    /// Total size in bytes.
    pub size: usize,
    /// Alignment in bytes (Slang-reported for the uniform category).
    pub alignment: usize,
    /// Struct fields in declaration order.
    pub fields: Vec<StructFieldLayout>,
}

/// One field in a [`StructLayout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructFieldLayout {
    /// Field name.
    pub name: String,
    /// Byte offset from the start of the struct.
    pub offset: usize,
    /// Size in bytes.
    pub size: usize,
    /// Slang type name (e.g. `float4x4`, `float2`).
    pub type_name: String,
}

impl StructLayout {
    /// Compare this Slang layout against Rust `size_of` / `offset_of!` / per-field `size_of`.
    ///
    /// Validation rules:
    /// - Every field declared in the shader must exist in the Rust struct with a matching name,
    ///   byte offset, and size. A missing or mismatched shader field is a hard error.
    /// - The Rust struct must be large enough to cover all shader-declared data (i.e. ≥ the last
    ///   shader field's end byte). Tail padding added by constant-buffer alignment rules is *not*
    ///   required to be present in the Rust struct.
    /// - Extra Rust fields that have no counterpart in the shader are allowed (they are padding or
    ///   bookkeeping). A warning is emitted for non-`_`-prefixed extras so genuine "forgot to add
    ///   this field to the shader" mistakes are visible. Prefix with `_` to silence the warning.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn validate(&self, rust_size: usize, rust_fields: &[(&str, usize, usize)]) -> Result<()> {
        let mut errors: Vec<String> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();

        // Data extent: the last byte actually declared by the shader (excludes CB tail padding).
        let slang_data_extent = self
            .fields
            .iter()
            .map(|f| f.offset + f.size)
            .max()
            .unwrap_or(0);

        if rust_size < slang_data_extent {
            errors.push(format!(
                "Rust struct ({rust_size} bytes) is smaller than the shader's data extent \
                 ({slang_data_extent} bytes); all shader fields must fit inside the Rust struct"
            ));
        }

        // Direction 1: every Slang field must exist in Rust with matching offset and size.
        for sf in &self.fields {
            match rust_fields.iter().find(|&&(name, _, _)| name == sf.name) {
                Some(&(_, rust_offset, rust_size_field)) => {
                    if sf.offset != rust_offset {
                        errors.push(format!(
                            "field `{}`: offset Slang {} vs Rust {}",
                            sf.name, sf.offset, rust_offset
                        ));
                    }
                    if sf.size != rust_size_field {
                        errors.push(format!(
                            "field `{}`: size Slang {} vs Rust {}",
                            sf.name, sf.size, rust_size_field
                        ));
                    }
                }
                None => {
                    errors.push(format!(
                        "field `{}` is declared in the shader but missing from the Rust struct",
                        sf.name
                    ));
                }
            }
        }

        // Direction 2: Rust fields absent from the shader — warn for non-`_`-prefixed ones.
        for &(name, _, _) in rust_fields {
            if !self.fields.iter().any(|sf| sf.name == name) && !name.starts_with('_') {
                warnings.push(format!(
                    "field `{name}` is in the Rust struct but not in the shader \
                     (prefix with `_` to suppress this warning)"
                ));
            }
        }

        if !warnings.is_empty() {
            tracing::warn!("Layout check for `{}`: {}", self.name, warnings.join("; "));
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Struct layout mismatch for `{}`:\n{}",
                self.name,
                errors.join("\n")
            )))
        }
    }
}

/// Opt-in Rust vs Slang struct layout checks run during the same compile as GPU codegen.
///
/// Checks only run when `NGPU_VALIDATE_LAYOUTS=1` is set.
#[derive(Debug, Clone, Copy)]
pub struct LayoutCheck<'a> {
    /// Slang type name.
    pub type_name: &'a str,
    /// Rust struct size in bytes.
    pub rust_size: usize,
    /// Rust fields as (name, offset, size).
    pub rust_fields: &'a [(&'a str, usize, usize)],
}

/// Stored on backend shader state for deferred per-stage compilation.
#[derive(Debug, Clone)]
pub struct OwnedLayoutCheck {
    pub type_name: String,
    pub rust_size: usize,
    pub rust_fields: Vec<(String, usize, usize)>,
}

impl OwnedLayoutCheck {
    #[must_use]
    pub fn from_layout_check(c: &LayoutCheck<'_>) -> Self {
        Self {
            type_name: c.type_name.to_string(),
            rust_size: c.rust_size,
            rust_fields: c
                .rust_fields
                .iter()
                .map(|(n, o, s)| ((*n).to_string(), *o, *s))
                .collect(),
        }
    }
}

/// Compiled shader output with optional reflection data.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct CompiledShaderWithReflection {
    /// Code for `entry_points[0]` of the compile request.
    pub shader: CompiledShader,
    /// Reflection data (if requested)
    pub reflection: ShaderReflection,
    /// Code for `entry_points[1..]` in request order. Empty for a single-entry compile.
    pub extra_entry_points: Vec<CompiledShader>,
}

impl CompiledShaderWithReflection {
    /// Compiled blob for `entry_points[index]` from the compile request.
    #[must_use]
    pub fn entry_point(&self, index: usize) -> Option<&CompiledShader> {
        match index {
            0 => Some(&self.shader),
            i => self.extra_entry_points.get(i - 1),
        }
    }
}

/// Shader compilation target.
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub enum ShaderTarget {
    /// SPIR-V bytecode for Vulkan
    Spirv,
    /// DXIL bytecode for DirectX 12 (binary, SM 6.6 for bindless)
    Dxil,
    /// Metal Shading Language
    Metal,
    /// WebGPU Shading Language
    Wgsl,
    /// CUDA PTX (Slang → CUDA C++ → NVRTC)
    Ptx,
    /// CUDA C++ generated by Slang (`NGPU_DUMP_SHADERS`). Not a runtime backend.
    CudaSource,
}

impl ShaderTarget {
    pub(super) const fn to_slang_target(self) -> SlangCompileTarget {
        match self {
            Self::Spirv => SlangCompileTarget::Spirv,
            Self::Dxil => SlangCompileTarget::Dxil,
            Self::Metal => SlangCompileTarget::Metal,
            Self::Wgsl => SlangCompileTarget::Wgsl,
            Self::Ptx => SlangCompileTarget::Ptx,
            Self::CudaSource => SlangCompileTarget::CudaSource,
        }
    }

    /// Returns true if this target produces binary bytecode (not text).
    #[must_use]
    pub const fn is_binary(self) -> bool {
        matches!(self, Self::Spirv | Self::Dxil)
    }
}

/// Compiled shader output.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct CompiledShader {
    /// The compiled bytecode or source code
    pub data: Vec<u8>,
    /// The target format
    pub target: ShaderTarget,
}

impl CompiledShader {
    /// Get the data as a string (for text-based targets like Metal).
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self.target {
            ShaderTarget::Metal
            | ShaderTarget::Wgsl
            | ShaderTarget::Ptx
            | ShaderTarget::CudaSource => std::str::from_utf8(&self.data).ok(),
            ShaderTarget::Spirv | ShaderTarget::Dxil => None,
        }
    }

    /// Get the data as SPIR-V words (for Vulkan).
    #[must_use]
    pub fn as_spirv(&self) -> Option<&[u32]> {
        if self.target == ShaderTarget::Spirv && self.data.len().is_multiple_of(4) {
            Some(bytemuck::cast_slice(&self.data))
        } else {
            None
        }
    }

    /// Get the data as DXIL bytecode (for DirectX 12).
    #[must_use]
    pub fn as_dxil(&self) -> Option<&[u8]> {
        if self.target == ShaderTarget::Dxil {
            Some(&self.data)
        } else {
            None
        }
    }
}

pub(super) fn entry_point_code_blob(
    library: &SlangLibrary,
    request: *mut SlangCompileRequest,
    entry_index: i32,
    target_index: i32,
) -> Result<Vec<u8>> {
    let mut blob: *mut ISlangBlob = ptr::null_mut();
    let result = unsafe {
        (library.get_entry_point_code_blob)(request, entry_index, target_index, &raw mut blob)
    };
    if !slang_succeeded(result) || blob.is_null() {
        return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
            "Failed to get compiled shader code for entry point {entry_index}"
        )));
    }
    let (data_ptr, data_size) = unsafe { blob_get_data(blob) };
    let data = unsafe { std::slice::from_raw_parts(data_ptr, data_size) }.to_vec();
    unsafe { blob_release(blob) };
    Ok(data)
}

/// Return the byte stride of a Slang built-in scalar/vector/matrix type, or
/// `None` for user-defined structs that require Slang reflection.
pub fn builtin_type_stride(name: &str) -> Option<u32> {
    match name {
        "half" | "float16_t" => Some(2),
        "double" | "uint64_t" | "int64_t" | "uint2" | "int2" | "float2" | "half4" => Some(8),
        "uint" | "int" | "float" | "bool" | "dword" | "half2" => Some(4),
        "uint3" | "int3" | "float3" | "DispatchShape" => Some(12),
        "half3" => Some(6),
        "uint4" | "int4" | "float4" | "float2x2" => Some(16),
        "float3x3" => Some(36),
        "float4x4" => Some(64),
        _ => {
            // `Interlocked<T>` is a 4-byte atomic cell (see ngpu_std). Default Slang
            // layout treats the wrapper struct as uniform-padded (~16B/field).
            let trimmed = name.trim();
            let inner = trimmed
                .strip_prefix("Interlocked<")
                .and_then(|rest| rest.strip_suffix('>'))
                .map(str::trim);
            inner.and_then(builtin_type_stride)
        }
    }
}

pub(super) fn slang_type_basename(name: &str) -> &str {
    name.rsplit(['.', ':']).next().unwrap_or(name).trim()
}

pub(super) fn is_interlocked_type_name(name: &str) -> bool {
    let base = slang_type_basename(name);
    base == "Interlocked" || base.starts_with("Interlocked<")
}

pub(super) const fn align_up_u32(value: u32, align: u32) -> u32 {
    if align <= 1 {
        return value;
    }
    value.div_ceil(align) * align
}

pub(super) const fn natural_field_align(size: u32) -> u32 {
    match size {
        8 => 8,
        16 | 36 | 64 => 16,
        _ => 4,
    }
}

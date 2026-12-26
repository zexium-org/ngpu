use super::cuda_lower::CudaEntryLowering;
use super::cuda_rewrite::inject_direct_spatial_float4_packed_overloads;
use super::entry_transform::apply_entry_transforms;
use super::types::{Param, ParamItem, ParamKind, Stage, find_all_entries};
use crate::checked::{CheckedAt, CheckedSpan};
use crate::error::NgpuError;

/// Kind of CUDA kernel launch argument corresponding to one author-facing
/// `[ngpu_compute]` parameter (system values are omitted — they come from the
/// launch grid, not host-passed args).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaLaunchArgKind {
    /// Consumes the next `BindResourcesRaw.indices` registry key → `CudaBufferArg`.
    Buffer,
    /// Consumes the next registry key → `CUtexObject` (`Interpolated<T>` / `Texture2D`).
    SampledTexture {
        /// Inner element type string (e.g. `"float4"`).
        element: String,
    },
    /// Consumes the next registry key → `CUsurfObject` (`DirectSpatial<T>` / `RWTexture2D`).
    StorageTexture {
        /// Inner element type string (e.g. `"float4"`).
        element: String,
    },
    /// Consumes the next registry key → ignored `SamplerState` word (`Filter`).
    ///
    /// Slang still emits a pointer-sized kernel parameter; the host passes zero.
    /// Filtering is baked into each `CUtexObject` from the bound sampler desc.
    Sampler,
    /// Consumes the next `BindResourcesRaw.user` u32 word.
    Scalar,
}

impl CudaLaunchArgKind {
    /// True when this kind consumes one entry from `BindResourcesRaw.indices`.
    #[must_use]
    pub const fn consumes_registry_index(&self) -> bool {
        !matches!(self, Self::Scalar)
    }
}

/// Per-`DirectSpatial` CUDA specialization for typed-UAV format conversion.
///
/// Indexed in author order among `DirectSpatial<*>` parameters only (not all
/// launch-layout slots). Identity keeps size-matched raw surfaces; `Float4Rgba8Unorm`
/// rewrites that entry parameter to `DirectSpatial<float4, uint8_t4>`.
///
/// Specs are applied **per binding**: a single dispatch may mix `Rgba32Float`
/// (identity `DirectSpatial<float4>`) and `Rgba8Unorm` (`DirectSpatial<float4, uint8_t4>`)
/// slots. Helpers that take `DirectSpatial<float4>` get a matching
/// `DirectSpatial<float4, uint8_t4>` overload injected by specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CudaStorageTextureSpec {
    /// Raw `DirectSpatial<T>` ↔ size-matched texture format (`S = T`).
    #[default]
    Identity,
    /// `DirectSpatial<float4>` bound to `Rgba8Unorm` → `DirectSpatial<float4, uint8_t4>`.
    Float4Rgba8Unorm,
    /// `DirectSpatial<float4>` bound to `Bgra8Unorm` (WebGPU `bgra8unorm` storage).
    Float4Bgra8Unorm,
}

impl CudaStorageTextureSpec {
    /// Derive specialization from logical shader element type and bound texture format.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_element_and_format(
        element: &str,
        format: crate::types::TextureFormat,
    ) -> Result<Self, String> {
        use crate::types::TextureFormat;
        let element = element.trim();
        match (element, format) {
            ("float4", TextureFormat::Rgba32Float)
            | ("half4", TextureFormat::Rgba16Float)
            | (
                "uint8_t4" | "vector<uint8_t, 4>" | "vector<uint8_t,4>",
                TextureFormat::Rgba8Unorm,
            ) => Ok(Self::Identity),
            ("float4", TextureFormat::Rgba8Unorm) => Ok(Self::Float4Rgba8Unorm),
            ("float4", TextureFormat::Bgra8Unorm) => Ok(Self::Float4Bgra8Unorm),
            _ => Err(format!(
                "DirectSpatial<{element}> cannot access {format:?}; \
                 supported: float4↔Rgba32Float|Rgba8Unorm|Bgra8Unorm (packed), half4↔Rgba16Float, uint8_t4↔Rgba8Unorm"
            )),
        }
    }

    /// True when this specialization packs logical float4 through an rgba8 surface.
    #[must_use]
    pub const fn packs_float4_as_rgba8(self) -> bool {
        matches!(self, Self::Float4Rgba8Unorm)
    }

    /// WGSL storage texel format to rewrite from Slang's identity `rgba32float`, if any.
    #[must_use]
    pub const fn wgsl_storage_texel_format(self) -> Option<&'static str> {
        match self {
            Self::Identity => None,
            Self::Float4Rgba8Unorm => Some("rgba8unorm"),
            Self::Float4Bgra8Unorm => Some("bgra8unorm"),
        }
    }
}

/// Build per-`DirectSpatial` specs for a launch layout given bound storage-texture formats
/// in launch-layout order among `StorageTexture` slots only.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn derive_cuda_storage_texture_specs(
    layout: &[CudaLaunchArgKind],
    storage_formats: &[crate::types::TextureFormat],
) -> crate::error::Result<Vec<CudaStorageTextureSpec>> {
    derive_cuda_storage_texture_specs_inner(layout, storage_formats).map_err(NgpuError::Validation)
}

pub(super) fn derive_cuda_storage_texture_specs_inner(
    layout: &[CudaLaunchArgKind],
    storage_formats: &[crate::types::TextureFormat],
) -> Result<Vec<CudaStorageTextureSpec>, String> {
    let mut specs = Vec::new();
    let mut format_i = 0usize;
    for kind in layout {
        let CudaLaunchArgKind::StorageTexture { element } = kind else {
            continue;
        };
        let format = storage_formats.get(format_i).copied().ok_or_else(|| {
            format!(
                "CUDA: missing texture format for DirectSpatial slot {format_i} (have {} formats)",
                storage_formats.len()
            )
        })?;
        format_i += 1;
        specs.push(CudaStorageTextureSpec::from_element_and_format(
            element, format,
        )?);
    }
    if format_i != storage_formats.len() {
        return Err(format!(
            "CUDA: expected {} storage texture formats, got {}",
            format_i,
            storage_formats.len()
        ));
    }
    Ok(specs)
}

pub(super) fn cuda_texture_element(ty: &str, prefix: &str) -> Result<String, String> {
    let ty = ty.trim();
    if ty.starts_with(prefix) && ty.ends_with('>') {
        let inner = ty
            .span(prefix.len()..ty.len() - 1)
            .map_err(|e| e.to_string())?
            .trim();
        if inner.is_empty() {
            return Err(format!(
                "CUDA texture type `{ty}` has an empty element type"
            ));
        }
        Ok(inner.to_string())
    } else {
        Err(format!("expected `{prefix}T>`, got `{ty}`"))
    }
}

/// Resolve `#ifdef` parameter blocks using the same preprocessor defines Slang
/// will see for this compilation (e.g. `msaa` for fine MSAA variants).
pub(super) fn resolve_cuda_params(params: &[ParamItem], defines: &[(&str, &str)]) -> Vec<Param> {
    let defined_names: std::collections::HashSet<&str> = defines.iter().map(|(k, _)| *k).collect();
    let mut out = Vec::new();
    for item in params {
        match item {
            ParamItem::Single(param) => out.push(param.clone()),
            ParamItem::Conditional {
                condition,
                then_params,
                else_params,
            } => {
                if defined_names.contains(condition.as_str()) {
                    out.extend(then_params.iter().cloned());
                } else {
                    out.extend(else_params.iter().cloned());
                }
            }
        }
    }
    out
}

/// Extract the CUDA launch-arg layout for the primary `[ngpu_compute]` entry.
///
/// Order matches author parameter order with system values skipped. Empty when
/// the source has no `[ngpu_compute]` entries (plain Slang compute passthrough).
///
/// `#ifdef` parameter blocks are resolved against `defines` (must match the
/// defines passed to Slang for this shader variant).
///
/// # Errors
/// Returns an error if the operation fails.
pub fn extract_cuda_compute_launch_layout(
    source: &str,
    defines: &[(&str, &str)],
) -> crate::error::Result<Vec<CudaLaunchArgKind>> {
    extract_cuda_compute_launch_layout_inner(source, defines).map_err(NgpuError::Validation)
}

pub(super) fn extract_cuda_compute_launch_layout_inner(
    source: &str,
    defines: &[(&str, &str)],
) -> Result<Vec<CudaLaunchArgKind>, String> {
    let entries = find_all_entries(source);
    let Some(entry) = entries.iter().find(|e| e.stage == Stage::Compute) else {
        return Ok(Vec::new());
    };
    if entries.iter().any(|e| e.stage != Stage::Compute) {
        return Err("CUDA prototype only lowers [ngpu_compute] entry points".to_string());
    }

    let mut layout = Vec::new();
    for param in resolve_cuda_params(&entry.params, defines) {
        match &param.kind {
            ParamKind::Broadcast => layout.push(CudaLaunchArgKind::Buffer),
            ParamKind::Resource => {
                let ty = param.ty.trim();
                if ty.starts_with("Interpolated<") {
                    layout.push(CudaLaunchArgKind::SampledTexture {
                        element: cuda_texture_element(ty, "Interpolated<")?,
                    });
                } else if ty.starts_with("DirectSpatial<") {
                    layout.push(CudaLaunchArgKind::StorageTexture {
                        element: cuda_texture_element(ty, "DirectSpatial<")?,
                    });
                } else if ty == "Filter" {
                    layout.push(CudaLaunchArgKind::Sampler);
                } else if ty.starts_with("Scattered<")
                    || ty == "ByteAddress"
                    || ty.starts_with("BufRO<")
                {
                    layout.push(CudaLaunchArgKind::Buffer);
                } else {
                    return Err(format!("unsupported CUDA resource parameter type `{ty}`"));
                }
            }
            ParamKind::Scalar => {
                hlsl_scalar_from_uint_word(&param.ty, "_")?;
                layout.push(CudaLaunchArgKind::Scalar);
            }
            ParamKind::SystemValue(_) => {}
            ParamKind::PassThrough => {
                return Err(format!(
                    "CUDA compute entry has unsupported pass-through parameter `{}`",
                    param.name
                ));
            }
        }
    }
    Ok(layout)
}

/// Reinterpret a `uniform uint` word into the author scalar type (HLSL).
pub(super) fn hlsl_scalar_from_uint_word(ty: &str, word: &str) -> Result<String, String> {
    match ty.trim() {
        "uint" => Ok(word.to_string()),
        "float" => Ok(format!("asfloat({word})")),
        "int" => Ok(format!("asint({word})")),
        "bool" => Ok(format!("{word} != 0u")),
        other => Err(format!(
            "compute prototype only lowers single-word scalar types (uint/float/int/bool); \
             got `{other}` — bind a broadcast buffer for wider uniforms"
        )),
    }
}

/// CUDA compute lowering for `[ngpu_compute]` entry points.
///
/// Unlike the native push-constant / bindless-heap lowering, each buffer resource
/// becomes a `uniform StructuredBuffer` / `RWStructuredBuffer` entry-point
/// parameter. Slang's CUDA target lowers those to `{T* data; size_t count}`
/// descriptors that the backend fills from `CUdeviceptr` at launch time.
///
/// Textures become `uniform Texture2D` / `RWTexture2D` (→ `CUtexObject` /
/// `CUsurfObject`); samplers become `uniform SamplerState` (pointer-sized,
/// ignored by Slang — filtering is baked into each texture object).
///
/// Broadcast structs are passed as a one-element read-only structured buffer and
/// loaded at index 0. Single-word scalars (`uint`/`float`/`int`/`bool`) become
/// `uniform uint` kernel args (Ngpu `with_param` words). Multi-word scalars and
/// graphics stages are rejected.
///
/// `#ifdef` parameter blocks are resolved against `defines` so MSAA fine variants
/// get a concrete CUDA launch signature matching the Slang preprocessor view.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn transform_virtual_main_cuda_compute(
    source: &str,
    defines: &[(&str, &str)],
) -> crate::error::Result<String> {
    transform_virtual_main_cuda_compute_specialized(source, defines, &[])
}

/// CUDA `[ngpu_compute]` lowering with optional per-`DirectSpatial` format specialization.
///
/// `storage_specs` is indexed in author order among `DirectSpatial<*>` parameters for each
/// entry. An empty slice means identity (size-matched raw surfaces) for every slot.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn transform_virtual_main_cuda_compute_specialized(
    source: &str,
    defines: &[(&str, &str)],
    storage_specs: &[CudaStorageTextureSpec],
) -> crate::error::Result<String> {
    transform_virtual_main_cuda_compute_specialized_inner(source, defines, storage_specs)
        .map_err(NgpuError::Validation)
}

pub(super) fn transform_virtual_main_cuda_compute_specialized_inner(
    source: &str,
    defines: &[(&str, &str)],
    storage_specs: &[CudaStorageTextureSpec],
) -> Result<String, String> {
    let entries = find_all_entries(source);
    if entries.is_empty() {
        return Ok(source.to_string());
    }

    // `(user_fn_name, param_name, new_type)` — rewrite user helper signatures after rename.
    let mut user_param_rewrites: Vec<(String, String, String)> = Vec::new();

    let mut generated =
        String::from("// [generated by ngpu virtual_main CUDA lowering — do not edit]\n");
    for entry in &entries {
        if entry.stage != Stage::Compute {
            return Err("CUDA prototype only lowers [ngpu_compute] entry points".to_string());
        }
        let lowering = CudaEntryLowering::lower(entry, defines, storage_specs)?;
        lowering.write_to(&mut generated);
        user_param_rewrites.extend(lowering.user_param_rewrites);
    }

    let mut modified = source.to_string();
    for entry in entries.iter().rev() {
        apply_entry_transforms(&mut modified, entry);
    }
    // Per-binding: only rewrite packed rgba8 entry params to DirectSpatial<float4, uint8_t4>.
    // Identity DirectSpatial<float4> slots stay as-is so mixed float+unorm dispatches work.
    let needs_packed_helper_overloads = !user_param_rewrites.is_empty();
    for (user_fn, param_name, new_ty) in &user_param_rewrites {
        rewrite_cuda_user_direct_spatial_param(&mut modified, user_fn, param_name, new_ty)?;
    }
    if needs_packed_helper_overloads {
        inject_direct_spatial_float4_packed_overloads(
            &mut modified,
            "DirectSpatial<float4, uint8_t4>",
        )?;
    }
    Ok(generated + "#line 1\n" + &modified)
}

/// Rewrite `DirectSpatial<float4> {param}` → `{new_ty} {param}` in a renamed user helper signature.
///
/// Replaces **all** occurrences inside the parameter list so `#ifdef` / `#else` branches that
/// repeat the same parameter name (e.g. ekrano `fine.slang` filter layers) both get updated.
pub(super) fn rewrite_cuda_user_direct_spatial_param(
    source: &mut String,
    user_fn: &str,
    param_name: &str,
    new_ty: &str,
) -> Result<(), String> {
    let needle = format!("{user_fn}(");
    let start = source.find(&needle).ok_or_else(|| {
        format!("CUDA specialization: renamed user function `{user_fn}` not found for param `{param_name}`")
    })?;
    let sig_start = start + needle.len();
    let bytes = source.as_bytes();
    let mut depth = 1i32;
    let mut i = sig_start;
    while i < bytes.len() && depth > 0 {
        match *bytes.at(i).map_err(|e| e.to_string())? {
            b'(' => depth += 1,
            b')' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return Err(format!(
            "CUDA specialization: could not parse signature of `{user_fn}`"
        ));
    }
    let sig_end = i - 1;
    let old_pat = format!("DirectSpatial<float4> {param_name}");
    let new_pat = format!("{new_ty} {param_name}");
    let sig = source.span(sig_start..sig_end).map_err(|e| e.to_string())?;
    if !sig.contains(&old_pat) {
        return Err(format!(
            "CUDA specialization: expected `{old_pat}` in `{user_fn}` signature for rgba8 view rewrite"
        ));
    }
    let rewritten = sig.replace(&old_pat, &new_pat);
    source.replace_range(sig_start..sig_end, &rewritten);
    Ok(())
}

use super::cuda_layout::{
    CudaStorageTextureSpec, cuda_texture_element, hlsl_scalar_from_uint_word, resolve_cuda_params,
};
use super::entry_transform::{
    apply_entry_transforms, rewrite_graphics_scattered_as_bufro, scalar_specialization_macro,
};
use super::native::StageRemaps;
use super::types::{EntryDef, Param, ParamKind, Stage, find_all_entries};
use super::webgpu::{
    WebgpuGraphicsLowering, WrapperParts, cuda_resource_param_ty, lower_webgpu_compute_entry,
    write_webgpu_compute_entry, write_wrapper_function,
};
use super::wrapper::{write_numthreads_attribute, write_stage_attribute};
use crate::error::NgpuError;
use std::fmt::Write as _;

/// One `[ngpu_compute]` entry lowered to CUDA: kernel signature, prologue and call.
pub(super) struct CudaEntryLowering<'a> {
    pub(super) entry: &'a EntryDef,
    pub(super) storage_specs: &'a [CudaStorageTextureSpec],
    pub(super) user_fn: String,
    pub(super) parts: WrapperParts,
    pub(super) binding: u32,
    pub(super) scalar_count: u32,
    pub(super) storage_spec_index: usize,
    pub(super) scalar_macros: Vec<(String, String)>,
    /// `(user_fn_name, param_name, new_type)` — rewrite user helper signatures after rename.
    pub(super) user_param_rewrites: Vec<(String, String, String)>,
}

impl<'a> CudaEntryLowering<'a> {
    pub(super) fn lower(
        entry: &'a EntryDef,
        defines: &[(&str, &str)],
        storage_specs: &'a [CudaStorageTextureSpec],
    ) -> Result<Self, String> {
        let mut lowering = Self {
            entry,
            storage_specs,
            user_fn: format!("_ngpu_user_{}", entry.fn_name),
            parts: WrapperParts::default(),
            binding: 0,
            scalar_count: 0,
            storage_spec_index: 0,
            scalar_macros: Vec::new(),
            user_param_rewrites: Vec::new(),
        };
        for param in resolve_cuda_params(&entry.params, defines) {
            match &param.kind {
                ParamKind::Resource | ParamKind::Broadcast => lowering.lower_resource(&param)?,
                ParamKind::SystemValue(sv) => lowering.parts.push_system_value(&param, *sv),
                ParamKind::Scalar => lowering.lower_scalar(&param)?,
                ParamKind::PassThrough => {
                    return Err(format!(
                        "CUDA compute entry has unsupported pass-through parameter `{}`",
                        param.name
                    ));
                }
            }
        }
        lowering.check_storage_spec_count()?;
        Ok(lowering)
    }

    pub(super) fn lower_resource(&mut self, param: &Param) -> Result<(), String> {
        let global = format!("_ngpu_cuda_binding_{}", self.binding);
        let ty = param.ty.trim();
        if ty == "ByteAddress" {
            // CUDA/NVRTC has no RWByteAddressBuffer.Store; bind as
            // Scattered<uint> and wrap into ByteAddressView.
            self.parts
                .signature
                .push(format!("uniform Scattered<uint> {global}"));
            self.parts.push_typed_local(
                "ByteAddress",
                &param.name,
                &format!("ByteAddress({global})"),
            );
        } else if ty.starts_with("DirectSpatial<") {
            self.lower_direct_spatial(param, ty, &global)?;
        } else {
            let param_ty = cuda_resource_param_ty(param)?;
            self.parts
                .signature
                .push(format!("uniform {param_ty} {global}"));
            if matches!(param.kind, ParamKind::Broadcast) {
                self.parts.push_local(param, &format!("{global}[0]"));
            } else {
                self.parts.call_args.push(global);
            }
        }
        self.binding += 1;
        Ok(())
    }

    pub(super) fn lower_direct_spatial(
        &mut self,
        param: &Param,
        ty: &str,
        global: &str,
    ) -> Result<(), String> {
        let spec = if self.storage_specs.is_empty() {
            CudaStorageTextureSpec::Identity
        } else {
            *self.storage_specs.get(self.storage_spec_index).ok_or_else(|| {
                format!(
                    "CUDA specialization: missing storage-texture spec for DirectSpatial slot {}",
                    self.storage_spec_index
                )
            })?
        };
        self.storage_spec_index += 1;
        let logical = cuda_texture_element(ty, "DirectSpatial<")?;
        // Author `DirectSpatial<T>` may include commas only in nested
        // forms; identity uses the first type argument as storage.
        let logical_elem = logical.split(',').next().unwrap_or(&logical).trim();
        match spec {
            CudaStorageTextureSpec::Identity => {
                // Bind the raw UAV and wrap into DirectSpatial<T>.
                self.parts
                    .signature
                    .push(format!("uniform RWTexture2D<{logical_elem}> {global}"));
                let _ = writeln!(
                    self.parts.body,
                    "    DirectSpatial<{logical_elem}> {} = DirectSpatial<{logical_elem}>({});\n",
                    param.name, global
                );
                self.parts.call_args.push(param.name.clone());
            }
            CudaStorageTextureSpec::Float4Rgba8Unorm => {
                if logical_elem != "float4" {
                    return Err(format!(
                        "CUDA specialization Float4Rgba8Unorm requires DirectSpatial<float4>, got `{ty}`"
                    ));
                }
                let wrapped_ty = "DirectSpatial<float4, uint8_t4>";
                self.parts
                    .signature
                    .push(format!("uniform RWTexture2D<uint8_t4> {global}"));
                self.parts.push_typed_local(
                    wrapped_ty,
                    &param.name,
                    &format!("{wrapped_ty}({global})"),
                );
                self.user_param_rewrites.push((
                    self.user_fn.clone(),
                    param.name.clone(),
                    wrapped_ty.to_string(),
                ));
            }
            CudaStorageTextureSpec::Float4Bgra8Unorm => {
                return Err(
                    "CUDA does not specialize DirectSpatial<float4> to Bgra8Unorm storage".into(),
                );
            }
        }
        Ok(())
    }

    pub(super) fn lower_scalar(&mut self, param: &Param) -> Result<(), String> {
        let word = format!("_ngpu_cuda_user_{}", self.scalar_count);
        let macro_name = scalar_specialization_macro(&self.entry.fn_name, self.scalar_count);
        self.scalar_macros.push((macro_name.clone(), word.clone()));
        let init = hlsl_scalar_from_uint_word(&param.ty, &macro_name)?;
        // The kernel argument stays in the signature even when the value is baked,
        // so the launch layout is unchanged and unbaked slots keep their positions.
        self.parts.signature.push(format!("uniform uint {word}"));
        self.parts.push_local(param, &init);
        self.scalar_count += 1;
        Ok(())
    }

    pub(super) fn check_storage_spec_count(&self) -> Result<(), String> {
        if !self.storage_specs.is_empty() && self.storage_spec_index != self.storage_specs.len() {
            return Err(format!(
                "CUDA specialization: expected {} DirectSpatial slots, found {}",
                self.storage_specs.len(),
                self.storage_spec_index
            ));
        }
        Ok(())
    }

    pub(super) fn write_to(&self, generated: &mut String) {
        for (macro_name, default_expr) in &self.scalar_macros {
            let _ = writeln!(
                generated,
                "#ifndef {macro_name}\n#define {macro_name} {default_expr}\n#endif"
            );
        }
        write_stage_attribute(generated, self.entry);
        write_numthreads_attribute(generated, self.entry);
        write_wrapper_function(generated, self.entry, "", &self.parts);
    }
}

/// WebGPU compute lowering for `[ngpu_compute]` entry points.
///
/// Unlike the native lowering, resources become fixed `@group(0)` bindings
/// (expressed as HLSL registers for Slang) and are passed directly to the
/// renamed user function. Single-word scalars (`uint`/`float`/`int`/`bool`) are
/// packed into a trailing `ConstantBuffer` of eight `uint` words, filled from
/// `BindResourcesRaw.user`.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn transform_virtual_main_webgpu_compute(
    source: &str,
    defines: &[(&str, &str)],
) -> crate::error::Result<String> {
    transform_virtual_main_webgpu_compute_inner(source, defines).map_err(NgpuError::Validation)
}

pub(super) fn transform_virtual_main_webgpu_compute_inner(
    source: &str,
    defines: &[(&str, &str)],
) -> Result<String, String> {
    let entries = find_all_entries(source);
    if entries.is_empty() {
        return Ok(source.to_string());
    }

    let mut generated =
        String::from("// [generated by ngpu virtual_main WebGPU lowering — do not edit]\n");
    let compute_entries: Vec<&EntryDef> = entries
        .iter()
        .filter(|entry| entry.stage == Stage::Compute)
        .collect();
    for entry in &compute_entries {
        let lowered = lower_webgpu_compute_entry(entry, defines)?;
        write_webgpu_compute_entry(&mut generated, entry, &lowered);
    }

    if compute_entries.is_empty() {
        return Err("WebGPU compute lowering found no [ngpu_compute] entry point".to_string());
    }

    let mut modified = source.to_string();
    for entry in compute_entries.iter().rev() {
        apply_entry_transforms(&mut modified, entry);
    }
    Ok(generated + "#line 1\n" + &modified)
}

/// WebGPU vertex/fragment lowering for `[ngpu_vertex]` / `[ngpu_fragment]`.
///
/// Same packed `@group(0)` model as compute: resources become HLSL registers in
/// vertex-then-fragment author order. Stage inputs stay as pass-through parameters.
///
/// `Scattered<T>` is lowered as read-only `BufRO<T>` so WGSL uses `storage, read`
/// (portable WebGPU; no `VERTEX_WRITABLE_STORAGE`).
///
/// # Errors
/// Returns an error if the operation fails.
pub fn transform_virtual_main_webgpu_graphics(source: &str) -> crate::error::Result<String> {
    transform_virtual_main_webgpu_graphics_with_remaps(source, None)
}

/// Like [`transform_virtual_main_webgpu_graphics`], assigning `register(tN)` from pipeline slots.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn transform_virtual_main_webgpu_graphics_with_remaps(
    source: &str,
    remaps: Option<&StageRemaps>,
) -> crate::error::Result<String> {
    transform_virtual_main_webgpu_graphics_with_remaps_inner(source, remaps)
        .map_err(NgpuError::Validation)
}

pub(super) fn transform_virtual_main_webgpu_graphics_with_remaps_inner(
    source: &str,
    remaps: Option<&StageRemaps>,
) -> Result<String, String> {
    let entries = find_all_entries(source);
    if entries.is_empty() {
        return Ok(source.to_string());
    }

    let graphics_entries: Vec<&EntryDef> = entries
        .iter()
        .filter(|entry| matches!(entry.stage, Stage::Vertex | Stage::Fragment))
        .collect();
    if graphics_entries.is_empty() {
        return Err(
            "WebGPU graphics lowering found no [ngpu_vertex]/[ngpu_fragment] entry point"
                .to_string(),
        );
    }

    let mut lowering = WebgpuGraphicsLowering::new(remaps);
    for entry in &graphics_entries {
        lowering.lower_entry(entry)?;
    }
    let generated = lowering.finish();

    let mut modified = source.to_string();
    for entry in graphics_entries.iter().rev() {
        apply_entry_transforms(&mut modified, entry);
    }
    rewrite_graphics_scattered_as_bufro(&mut modified, &graphics_entries);
    Ok(generated + "#line 1\n" + &modified)
}

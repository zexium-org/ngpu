use crate::backend::GpuBackend;
use crate::error::Result;
use crate::shader::ShaderModule;
use crate::slang::ffi::SlangStage;
use crate::slang::graphics_link::{
    LinkedMeshPipeline, LinkedRasterPipeline, SlotRemap, remap_is_identity,
};
use crate::slang::virtual_main::Stage;
use crate::types::VertexBufferLayout;
use std::collections::HashMap;

pub(super) fn apply_stage_remap(
    backend: &dyn GpuBackend,
    shader: &ShaderModule<'_, impl crate::shader::ShaderStage>,
    slang_stage: SlangStage,
    vm_stage: Stage,
    remap: &SlotRemap,
) {
    let local_names: Vec<String> = crate::slang::virtual_main::find_all_entries(shader.source())
        .into_iter()
        .find(|e| e.stage == vm_stage)
        .map_or_else(Vec::new, |e| {
            crate::slang::virtual_main::flatten_bindless_params(&e.params)
                .into_iter()
                .map(|p| p.name)
                .collect()
        });
    if remap_is_identity(&local_names, remap) {
        backend.set_shader_stage_slot_remap(shader.handle(), slang_stage, HashMap::new());
        return;
    }
    backend.set_shader_stage_slot_remap(shader.handle(), slang_stage, remap.clone());
}

pub(super) fn refine_raster_from_reflection(
    backend: &dyn GpuBackend,
    vertex_shader: &ShaderModule<'_, impl crate::shader::ShaderStage>,
    fragment_shader: &ShaderModule<'_, impl crate::shader::ShaderStage>,
    vertex_layout: &VertexBufferLayout,
    link: &mut LinkedRasterPipeline,
) -> Result<()> {
    let Some(vs_io) = backend.shader_stage_interface(vertex_shader.handle(), SlangStage::Vertex)
    else {
        return Ok(());
    };
    let Some(fs_io) =
        backend.shader_stage_interface(fragment_shader.handle(), SlangStage::Fragment)
    else {
        return Ok(());
    };
    if vs_io.payload_outputs.is_empty()
        && fs_io.payload_inputs.is_empty()
        && vs_io.vertex_inputs.is_empty()
    {
        return Ok(());
    }
    if !vs_io.vertex_inputs.is_empty() {
        crate::slang::graphics_link::validate_vertex_layout(vertex_layout, &vs_io.vertex_inputs)?;
        link.interface.vertex_input.clone_from(&vs_io.vertex_inputs);
    }
    if !vs_io.payload_outputs.is_empty() || !fs_io.payload_inputs.is_empty() {
        link.interface.payload_links =
            crate::slang::graphics_link::refine_payload_link("vertex", "fragment", &vs_io, &fs_io)?;
    }
    if !fs_io.fragment_outputs.is_empty() {
        link.interface.fragment_outputs = fs_io.fragment_outputs;
    }
    Ok(())
}

pub(super) fn refine_mesh_from_reflection(
    backend: &dyn GpuBackend,
    mesh: &ShaderModule<'_, impl crate::shader::ShaderStage>,
    fragment: &ShaderModule<'_, impl crate::shader::ShaderStage>,
    amp: Option<&ShaderModule<'_, impl crate::shader::ShaderStage>>,
    link: &mut LinkedMeshPipeline,
) -> Result<()> {
    let Some(mesh_io) = backend.shader_stage_interface(mesh.handle(), SlangStage::Mesh) else {
        return Ok(());
    };
    let Some(fs_io) = backend.shader_stage_interface(fragment.handle(), SlangStage::Fragment)
    else {
        return Ok(());
    };
    if looks_like_interpolated_payload(&mesh_io.payload_outputs) && !fs_io.payload_inputs.is_empty()
    {
        link.interface.payload_links =
            crate::slang::graphics_link::refine_payload_link("mesh", "fragment", &mesh_io, &fs_io)?;
    } else if mesh_io.payload_outputs.is_empty()
        && looks_like_interpolated_payload(&mesh_io.payload_inputs)
        && !fs_io.payload_inputs.is_empty()
    {
        let mut producer = mesh_io.clone();
        producer.payload_outputs.clone_from(&mesh_io.payload_inputs);
        link.interface.payload_links = crate::slang::graphics_link::refine_payload_link(
            "mesh", "fragment", &producer, &fs_io,
        )?;
    }
    if let Some(amp) = amp
        && let Some(amp_io) =
            backend.shader_stage_interface(amp.handle(), SlangStage::Amplification)
    {
        let _ = crate::slang::graphics_link::refine_payload_link(
            "amplification",
            "mesh",
            &amp_io,
            &mesh_io,
        )?;
    }
    if !fs_io.fragment_outputs.is_empty() {
        link.interface.fragment_outputs = fs_io.fragment_outputs;
    }
    Ok(())
}

fn looks_like_interpolated_payload(fields: &[crate::slang::graphics_link::StageIoField]) -> bool {
    fields.iter().any(|f| {
        let s = f.semantic.to_ascii_uppercase();
        s.starts_with("SV_POSITION")
            || s.starts_with("TEXCOORD")
            || s.starts_with("COLOR")
            || s == "POSITION"
    })
}

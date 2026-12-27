use super::super::super::shared::ShaderDesc;
use super::super::super::{DeviceHandle, ShaderHandle};
use super::super::types::ShaderState;
use anyhow::{Context, Result};
use std::collections::HashMap;

pub(in crate::backend::metal) fn create(
    devices: &HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    shaders: &mut HashMap<ShaderHandle, ShaderState>,
    next_shader_handle: &mut ShaderHandle,
    desc: ShaderDesc<'_>,
) -> Result<ShaderHandle> {
    devices.get(&desc.device).context("Invalid device handle")?;

    let handle = *next_shader_handle;
    *next_shader_handle += 1;

    shaders.insert(
        handle,
        ShaderState {
            device_handle: desc.device,
            slang_source: desc.slang_source.to_string(),
            search_paths: desc
                .search_paths
                .iter()
                .map(std::string::ToString::to_string)
                .collect(),
            defines: desc
                .defines
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            optimization_level: desc.optimization_level,
            vertex_library: None,
            fragment_library: None,
            compute_library: None,
            extra_libraries: HashMap::new(),
            reflection: None,
            layout_checks: desc.layout_checks,
            stage_slot_remaps: HashMap::new(),
            remapped_libraries: HashMap::new(),
        },
    );

    tracing::debug!("Created shader handle {} (compilation deferred)", handle);
    Ok(handle)
}

pub(in crate::backend::metal) fn destroy(
    _devices: &HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    shaders: &mut HashMap<ShaderHandle, ShaderState>,
    shader_handle: ShaderHandle,
) {
    shaders.remove(&shader_handle);
}

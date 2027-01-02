use crate::slang::OwnedLayoutCheck;
use crate::types::{
    ColorTargetState, DepthStencilState, OptimizationLevel, PrimitiveTopology, VertexBufferLayout,
};

use super::super::DeviceHandle;
#[cfg(any(
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    all(feature = "dx12", target_os = "windows"),
))]
use super::super::ShaderHandle;

#[derive(Debug)]
pub struct ShaderDesc<'a> {
    pub device: DeviceHandle,
    pub slang_source: &'a str,
    pub search_paths: &'a [&'a str],
    pub defines: &'a [(&'a str, &'a str)],
    pub optimization_level: OptimizationLevel,
    pub layout_checks: Vec<OwnedLayoutCheck>,
}

impl<'a> ShaderDesc<'a> {
    #[inline]
    pub const fn new(
        device: DeviceHandle,
        slang_source: &'a str,
        search_paths: &'a [&'a str],
        defines: &'a [(&'a str, &'a str)],
        optimization_level: OptimizationLevel,
    ) -> Self {
        Self {
            device,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            layout_checks: Vec::new(),
        }
    }

    #[inline]
    pub fn with_layout_checks(mut self, layout_checks: Vec<OwnedLayoutCheck>) -> Self {
        self.layout_checks = layout_checks;
        self
    }
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
#[derive(Debug, Clone, Copy)]
pub struct ShaderStageCompileDesc<'a> {
    pub slang_source: &'a str,
    pub search_paths: &'a [&'a str],
    pub entry_point: &'a str,
    pub stage: crate::slang::SlangStage,
    pub extra_defines: &'a [(&'a str, &'a str)],
    pub layout_checks: &'a [OwnedLayoutCheck],
    pub optimization_level: OptimizationLevel,
}

#[derive(Debug, Clone, Copy)]
pub struct PipelineDesc<'a> {
    pub vertex_layout: &'a VertexBufferLayout,
    pub topology: PrimitiveTopology,
    /// Color targets; `targets[i]` is pass slot `i`.
    pub targets: &'a [ColorTargetState],
    pub depth_stencil: Option<&'a DepthStencilState>,
    pub samples: crate::types::SampleCount,
}

impl<'a> PipelineDesc<'a> {
    #[inline]
    pub const fn new(
        vertex_layout: &'a VertexBufferLayout,
        topology: PrimitiveTopology,
        targets: &'a [ColorTargetState],
    ) -> Self {
        Self {
            vertex_layout,
            topology,
            targets,
            depth_stencil: None,
            samples: crate::types::SampleCount::X1,
        }
    }

    #[inline]
    pub const fn with_depth_stencil(
        mut self,
        depth_stencil: Option<&'a DepthStencilState>,
    ) -> Self {
        self.depth_stencil = depth_stencil;
        self
    }

    #[inline]
    pub const fn with_samples(mut self, samples: crate::types::SampleCount) -> Self {
        self.samples = samples;
        self
    }
}

#[cfg(any(
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    all(feature = "dx12", target_os = "windows"),
))]
#[derive(Debug, Clone, Copy)]
pub struct GraphicsPipelineCreateDesc<'a> {
    pub device_handle: DeviceHandle,
    pub vertex_shader: ShaderHandle,
    pub fragment_shader: ShaderHandle,
    pub raster: &'a PipelineDesc<'a>,
    /// Caller label for the pipeline debug name; `None` derives
    /// one from the shader handles.
    pub debug_name: Option<&'a str>,
}

pub fn shader_source_with_stage_remap<'a>(
    original: &'a str,
    stage: crate::slang::SlangStage,
    remap: Option<&std::collections::HashMap<String, u32>>,
) -> std::borrow::Cow<'a, str> {
    let Some(remap) = remap.filter(|m| !m.is_empty()) else {
        return std::borrow::Cow::Borrowed(original);
    };
    let vm_stage = crate::slang::slang_stage_to_virtual_main(stage);
    let mut maps = std::collections::HashMap::new();
    maps.insert(vm_stage, remap.clone());
    std::borrow::Cow::Owned(
        crate::slang::virtual_main::transform_virtual_main_with_remaps(original, Some(&maps)),
    )
}

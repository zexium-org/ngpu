use super::link::{apply_stage_remap, refine_raster_from_reflection};
use crate::backend::{PipelineHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::shader::{FragmentStage, ShaderModule, VertexStage};
use crate::slang::ffi::SlangStage;
use crate::slang::graphics_link::GraphicsPipelineInterface;
use crate::slang::virtual_main::Stage;
use crate::types::{
    ColorTargetState, DepthFormat, DepthStencilState, MAX_COLOR_TARGETS, PrimitiveTopology,
    SampleCount, VertexBufferLayout,
};
use std::sync::Arc;

/// Render pipeline description; `targets[i].format` must match pass
/// attachment `i`. Built from [`crate::api::pipeline::RenderPipelineDesc`].
#[derive(Clone, Debug)]
pub struct RenderPipelineDesc {
    pub vertex_layout: VertexBufferLayout,
    pub topology: PrimitiveTopology,
    /// Color targets (1 to [`MAX_COLOR_TARGETS`]); `targets[i]` is pass slot `i`.
    pub targets: Vec<ColorTargetState>,
    /// Depth/stencil state (optional, None = no depth testing).
    pub depth_stencil: Option<DepthStencilState>,
    /// Samples per pixel; must equal the render target's.
    pub sample_count: SampleCount,
}

impl Default for RenderPipelineDesc {
    fn default() -> Self {
        Self {
            vertex_layout: VertexBufferLayout::default(),
            topology: PrimitiveTopology::default(),
            targets: vec![ColorTargetState::default()],
            depth_stencil: None,
            sample_count: SampleCount::X1,
        }
    }
}

impl Default for VertexBufferLayout {
    /// Empty layout (no attributes, stride 0) for `SV_VertexID` geometry.
    fn default() -> Self {
        Self {
            stride: 0,
            attributes: Vec::new(),
        }
    }
}

pub struct RenderPipeline {
    _device: Runtime,
    backend: SharedBackend,
    pub(crate) handle: PipelineHandle,
    interface: GraphicsPipelineInterface,
    targets: Vec<ColorTargetState>,
    sample_count: SampleCount,
    depth_write_enabled: bool,
    depth_format: Option<DepthFormat>,
}

impl RenderPipeline {
    /// Create, auto-linking `[ngpu_vertex]`/`[ngpu_fragment]` stages.
    ///
    /// # Errors
    /// Stage linking, descriptor validation, or backend pipeline creation fails.
    #[cfg(test)]
    pub fn new<'d>(
        device: &Runtime,
        vertex_shader: &ShaderModule<'d, crate::shader::VertexStage>,
        fragment_shader: &ShaderModule<'d, crate::shader::FragmentStage>,
        desc: &RenderPipelineDesc,
    ) -> Result<Self> {
        Self::builder(device)
            .vertex(vertex_shader)
            .fragment(fragment_shader)
            .vertex_layout(desc.vertex_layout.clone())
            .topology(desc.topology)
            .targets(desc.targets.clone())
            .depth_stencil(desc.depth_stencil.clone())
            .sample_count(desc.sample_count)
            .build()
    }

    /// Start a pipeline builder that reflects and links stage I/O.
    #[must_use]
    pub fn builder<'d>(device: &Runtime) -> RenderPipelineBuilder<'_, 'd> {
        RenderPipelineBuilder {
            device,
            vertex: None,
            fragment: None,
            label: None,
            desc: RenderPipelineDesc::default(),
        }
    }

    /// Reflected vertex input, payload links, fragment outputs, and resource contract.
    #[must_use]
    pub const fn interface(&self) -> &GraphicsPipelineInterface {
        &self.interface
    }

    /// Color targets the pipeline was created with.
    #[must_use]
    pub fn targets(&self) -> &[ColorTargetState] {
        &self.targets
    }

    pub(crate) const fn sample_count(&self) -> SampleCount {
        self.sample_count
    }

    /// Whether draws write depth; classifies implicit depth-attachment use.
    pub(crate) const fn depth_write_enabled(&self) -> bool {
        self.depth_write_enabled
    }

    pub(crate) const fn depth_format(&self) -> Option<DepthFormat> {
        self.depth_format
    }
}

pub struct RenderPipelineBuilder<'a, 'd> {
    device: &'a Runtime,
    vertex: Option<&'a ShaderModule<'d, VertexStage>>,
    fragment: Option<&'a ShaderModule<'d, FragmentStage>>,
    label: Option<&'a str>,
    desc: RenderPipelineDesc,
}

impl<'a, 'd> RenderPipelineBuilder<'a, 'd> {
    #[must_use]
    pub const fn vertex(mut self, shader: &'a ShaderModule<'d, VertexStage>) -> Self {
        self.vertex = Some(shader);
        self
    }

    #[must_use]
    pub const fn fragment(mut self, shader: &'a ShaderModule<'d, FragmentStage>) -> Self {
        self.fragment = Some(shader);
        self
    }

    /// GPU-debugger label, forwarded to the backend as the
    /// pipeline debug name (as on mesh/compute pipelines).
    #[must_use]
    pub const fn label(mut self, label: Option<&'a str>) -> Self {
        self.label = label;
        self
    }

    #[must_use]
    pub fn vertex_layout(mut self, layout: VertexBufferLayout) -> Self {
        self.desc.vertex_layout = layout;
        self
    }

    #[must_use]
    pub const fn topology(mut self, topology: PrimitiveTopology) -> Self {
        self.desc.topology = topology;
        self
    }

    #[must_use]
    pub fn targets(mut self, targets: Vec<ColorTargetState>) -> Self {
        self.desc.targets = targets;
        self
    }

    #[must_use]
    pub const fn depth_stencil(mut self, state: Option<DepthStencilState>) -> Self {
        self.desc.depth_stencil = state;
        self
    }

    #[must_use]
    pub const fn sample_count(mut self, samples: SampleCount) -> Self {
        self.desc.sample_count = samples;
        self
    }

    /// Rejects an out-of-range color-target count and sample counts the adapter does not support for a target format.
    fn validate_targets(&self) -> Result<()> {
        let desc = &self.desc;
        if !((1..=MAX_COLOR_TARGETS).contains(&desc.targets.len())) {
            return Err(crate::error::NgpuError::Validation(format!(
                "RenderPipeline requires 1..={MAX_COLOR_TARGETS} color targets, got {}",
                desc.targets.len()
            )));
        }
        let capabilities = self.device.capabilities();
        for target in &desc.targets {
            if !(capabilities
                .supported_sample_counts(target.format.get())
                .contains(desc.sample_count.flag()))
            {
                return Err(crate::error::NgpuError::Validation(format!(
                    "{:?} is not supported for {:?}",
                    desc.sample_count, target.format
                )));
            }
        }
        Ok(())
    }

    /// # Errors
    /// A required stage is missing, descriptor validation fails, or backend pipeline creation fails.
    pub fn build(self) -> Result<RenderPipeline> {
        let vertex_shader = self.vertex.ok_or_else(|| {
            crate::error::NgpuError::Validation(
                "RenderPipeline::builder requires .vertex(&shader)".to_owned(),
            )
        })?;
        let fragment_shader = self.fragment.ok_or_else(|| {
            crate::error::NgpuError::Validation(
                "RenderPipeline::builder requires .fragment(&shader)".to_owned(),
            )
        })?;
        self.validate_targets()?;
        let desc = &self.desc;

        tracing::debug!(
            targets = ?desc.targets,
            topology = ?desc.topology,
            has_depth = desc.depth_stencil.is_some(),
            "Creating render pipeline"
        );

        let mut linked = crate::slang::graphics_link::link_raster_pipeline(
            vertex_shader.source(),
            fragment_shader.source(),
            Some(&desc.vertex_layout),
        )?;

        let backend = &self.device.inner.backend;
        if let Some(ref mut link) = linked {
            apply_stage_remap(
                &**backend,
                vertex_shader,
                SlangStage::Vertex,
                Stage::Vertex,
                &link.vs_remap,
            );
            apply_stage_remap(
                &**backend,
                fragment_shader,
                SlangStage::Fragment,
                Stage::Fragment,
                &link.fs_remap,
            );
            let _ = backend.compile_shader_stage(vertex_shader.handle(), SlangStage::Vertex);
            let _ = backend.compile_shader_stage(fragment_shader.handle(), SlangStage::Fragment);
            refine_raster_from_reflection(
                &**backend,
                vertex_shader,
                fragment_shader,
                &desc.vertex_layout,
                link,
            )?;
        }

        let raster = crate::backend::shared::PipelineDesc::new(
            &desc.vertex_layout,
            desc.topology,
            &desc.targets,
        )
        .with_depth_stencil(desc.depth_stencil.as_ref())
        .with_samples(desc.sample_count);
        let handle = backend
            .create_pipeline(
                self.device.inner.handle,
                vertex_shader.handle(),
                fragment_shader.handle(),
                &raster,
                self.label,
            )
            .map_err(crate::error::NgpuError::from_backend)?;

        let interface = if let Some(link) = linked {
            backend.apply_graphics_resource_contract(handle, &link.interface.resources);
            link.interface
        } else {
            GraphicsPipelineInterface::default()
        };

        tracing::debug!("Render pipeline created");

        Ok(RenderPipeline {
            _device: self.device.clone(),
            backend: Arc::clone(&self.device.inner.backend),
            handle,
            interface,
            targets: self.desc.targets,
            sample_count: self.desc.sample_count,
            depth_write_enabled: self
                .desc
                .depth_stencil
                .as_ref()
                .is_some_and(|state| state.depth_write.enabled()),
            depth_format: self.desc.depth_stencil.as_ref().map(|state| state.format),
        })
    }
}

impl Drop for RenderPipeline {
    fn drop(&mut self) {
        tracing::trace!("Destroying render pipeline");
        {
            let backend = &self.backend;
            backend.destroy_pipeline(self.handle);
        }
    }
}

use super::link::{apply_stage_remap, refine_mesh_from_reflection};
use crate::backend::{PipelineHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::shader::{AmplificationStage, FragmentStage, MeshStage, ShaderModule};
use crate::slang::ffi::SlangStage;
use crate::slang::graphics_link::GraphicsPipelineInterface;
use crate::slang::virtual_main::Stage;
use crate::types::{ColorTargetState, DepthFormat, DepthStencilState, TextureFormat};
use std::sync::Arc;

/// Mesh (+ optional amplification) pipeline; replaces the vertex stage.
pub struct MeshPipeline {
    _device: Runtime,
    backend: SharedBackend,
    pub(crate) handle: PipelineHandle,
    interface: GraphicsPipelineInterface,
    target_format: crate::types::RenderFormat,
    depth_write_enabled: bool,
    depth_format: Option<DepthFormat>,
}

/// Shader modules and raster state for [`MeshPipeline::new`].
#[cfg(test)]
pub struct MeshPipelineDesc<'a> {
    /// `[ngpu_mesh]` / `mesh_main` module.
    pub mesh: &'a ShaderModule<MeshStage>,
    /// `[ngpu_fragment]` / `fs_main` module.
    pub fragment: &'a ShaderModule<FragmentStage>,
    /// Optional `[ngpu_amplification]` / `amp_main` module.
    pub amplification: Option<&'a ShaderModule<AmplificationStage>>,
    /// Pixel format of the render target — must match the leased target.
    pub target_format: crate::types::RenderFormat,
    /// Depth/stencil state (optional, None = no depth testing).
    pub depth_stencil: Option<DepthStencilState>,
}

impl MeshPipeline {
    /// Create a mesh pipeline when [`crate::runtime::RuntimeFeatures::MESH_SHADERS`] is set.
    ///
    /// # Errors
    /// Operation fails.
    #[cfg(test)]
    pub fn new(device: &Runtime, desc: &MeshPipelineDesc<'_>) -> Result<Self> {
        Self::builder(device)
            .mesh(desc.mesh)
            .fragment(desc.fragment)
            .amplification(desc.amplification)
            .target_format(desc.target_format)
            .depth_stencil(desc.depth_stencil.clone())
            .build()
    }

    /// Start a mesh pipeline builder that reflects and links stage I/O.
    #[must_use]
    pub fn builder(device: &Runtime) -> MeshPipelineBuilder<'_> {
        MeshPipelineBuilder {
            device,
            mesh: None,
            fragment: None,
            amplification: None,
            target_format: crate::types::RenderFormat::default(),
            depth_stencil: None,
            label: None,
        }
    }

    #[must_use]
    pub const fn interface(&self) -> &GraphicsPipelineInterface {
        &self.interface
    }

    pub(crate) const fn target_format(&self) -> TextureFormat {
        self.target_format.get()
    }

    /// Whether draws with this pipeline write depth. See [`super::RenderPipeline::depth_write_enabled`].
    pub(crate) const fn depth_write_enabled(&self) -> bool {
        self.depth_write_enabled
    }

    pub(crate) const fn depth_format(&self) -> Option<DepthFormat> {
        self.depth_format
    }
}

pub struct MeshPipelineBuilder<'a> {
    device: &'a Runtime,
    mesh: Option<&'a ShaderModule<MeshStage>>,
    fragment: Option<&'a ShaderModule<FragmentStage>>,
    amplification: Option<&'a ShaderModule<AmplificationStage>>,
    target_format: crate::types::RenderFormat,
    depth_stencil: Option<DepthStencilState>,
    label: Option<&'a str>,
}

impl<'a> MeshPipelineBuilder<'a> {
    #[must_use]
    pub const fn mesh(mut self, shader: &'a ShaderModule<MeshStage>) -> Self {
        self.mesh = Some(shader);
        self
    }

    #[must_use]
    pub const fn fragment(mut self, shader: &'a ShaderModule<FragmentStage>) -> Self {
        self.fragment = Some(shader);
        self
    }

    #[must_use]
    pub const fn amplification(
        mut self,
        shader: Option<&'a ShaderModule<AmplificationStage>>,
    ) -> Self {
        self.amplification = shader;
        self
    }

    #[must_use]
    pub const fn target_format(mut self, format: crate::types::RenderFormat) -> Self {
        self.target_format = format;
        self
    }

    #[must_use]
    pub const fn depth_stencil(mut self, state: Option<DepthStencilState>) -> Self {
        self.depth_stencil = state;
        self
    }

    #[must_use]
    pub const fn label(mut self, label: Option<&'a str>) -> Self {
        self.label = label;
        self
    }

    /// Rejects adapters lacking the mesh (and, when requested, amplification) shader features.
    fn check_features(&self) -> Result<()> {
        if !(self
            .device
            .capabilities()
            .features
            .contains(crate::runtime::RuntimeFeatures::MESH_SHADERS))
        {
            return Err(crate::error::NgpuError::Validation("this adapter does not support mesh shaders (RuntimeFeatures::MESH_SHADERS is clear). \
             hint: skip MeshPipeline::new, or pick an adapter with mesh shaders \
             (Vulkan VK_EXT_mesh_shader, DX12 mesh tier 1, Metal Apple7 / Mac2). \
             Query device.capabilities().features.".to_string()));
        }
        if self.amplification.is_some()
            && !(self
                .device
                .capabilities()
                .features
                .contains(crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS))
        {
            return Err(crate::error::NgpuError::Validation(
                "this adapter does not support amplification/task shaders \
                 (RuntimeFeatures::AMPLIFICATION_SHADERS is clear). \
                 hint: set MeshPipelineDesc::amplification to None, or pick an adapter that \
                 sets AMPLIFICATION_SHADERS."
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// # Errors
    /// Operation fails.
    pub fn build(self) -> Result<MeshPipeline> {
        let mesh = self.mesh.ok_or_else(|| {
            crate::error::NgpuError::Validation(
                "MeshPipeline::builder requires .mesh(&shader)".to_owned(),
            )
        })?;
        let fragment = self.fragment.ok_or_else(|| {
            crate::error::NgpuError::Validation(
                "MeshPipeline::builder requires .fragment(&shader)".to_owned(),
            )
        })?;
        self.check_features()?;
        tracing::debug!(?self.label, "Creating mesh pipeline");

        let mut linked = crate::slang::graphics_link::link_mesh_pipeline(
            mesh.source(),
            fragment.source(),
            self.amplification.map(crate::shader::ShaderModule::source),
        )?;

        let vertex_layout = crate::types::VertexBufferLayout::default();
        let targets = [ColorTargetState {
            format: self.target_format,
            ..Default::default()
        }];
        let raster = crate::backend::shared::PipelineDesc::new(
            &vertex_layout,
            crate::types::PrimitiveTopology::TriangleList,
            &targets,
        );
        let backend = &self.device.inner.backend;
        if let Some(ref mut link) = linked {
            apply_stage_remap(
                &**backend,
                mesh,
                SlangStage::Mesh,
                Stage::Mesh,
                &link.mesh_remap,
            );
            apply_stage_remap(
                &**backend,
                fragment,
                SlangStage::Fragment,
                Stage::Fragment,
                &link.fs_remap,
            );
            if let Some(amp) = self.amplification {
                apply_stage_remap(
                    &**backend,
                    amp,
                    SlangStage::Amplification,
                    Stage::Amplification,
                    &link.amp_remap,
                );
                let _ = backend.compile_shader_stage(amp.handle(), SlangStage::Amplification);
            }
            let _ = backend.compile_shader_stage(mesh.handle(), SlangStage::Mesh);
            let _ = backend.compile_shader_stage(fragment.handle(), SlangStage::Fragment);
            refine_mesh_from_reflection(&**backend, mesh, fragment, self.amplification, link)?;
        }
        let handle = backend
            .create_mesh_pipeline(
                self.device.inner.handle,
                crate::backend::GpuMeshPipelineDesc {
                    mesh: mesh.handle(),
                    fragment: fragment.handle(),
                    amplification: self.amplification.map(crate::shader::ShaderModule::handle),
                },
                &raster,
                self.depth_stencil.as_ref(),
                self.label,
            )
            .map_err(crate::error::NgpuError::from_backend)?;
        let interface = if let Some(link) = linked {
            backend.apply_graphics_resource_contract(handle, &link.interface.resources);
            link.interface
        } else {
            GraphicsPipelineInterface::default()
        };
        Ok(MeshPipeline {
            _device: self.device.clone(),
            backend: Arc::clone(&self.device.inner.backend),
            handle,
            interface,
            target_format: self.target_format,
            depth_write_enabled: self
                .depth_stencil
                .as_ref()
                .is_some_and(|state| state.depth_write.enabled()),
            depth_format: self.depth_stencil.as_ref().map(|state| state.format),
        })
    }
}

impl Drop for MeshPipeline {
    fn drop(&mut self) {
        tracing::trace!("Destroying mesh pipeline");
        {
            let backend = &self.backend;
            backend.destroy_pipeline(self.handle);
        }
    }
}

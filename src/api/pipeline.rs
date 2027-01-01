//! Pipelines and render targets, `Arc`-wrapped so recordings keep them alive.

use super::Result;
use super::encoder::Keepalive;
use super::resource::check_same_runtime;
#[cfg(feature = "graphics")]
use crate::error::NgpuError;
use crate::runtime::Runtime;
#[cfg(feature = "graphics")]
use crate::runtime::SlotPolicy;
use crate::shader::{
    AmplificationStage, ComputeStage, FragmentStage, MeshStage, ShaderModule, VertexStage,
};
use crate::types::{ResourceAccess, ResourceCategory};
#[cfg(feature = "graphics")]
use crate::types::{TextureFlags, TextureKind};
use std::sync::Arc;

#[derive(Clone)]
pub struct ComputePipelineDesc<'a> {
    pub label: Option<&'a str>,
    /// Shader with `cs_main`.
    pub shader: &'a ShaderModule<ComputeStage>,
}

/// Expected kind and descriptor access per slot; `None` skips
/// `set_bindings` validation for that slot.
pub(super) type ExpectedCategories = Arc<[Option<(ResourceCategory, ResourceAccess)>]>;

/// Extract expected kinds/accesses from `[ngpu_*]` arguments, in slot
/// order, matching backend push-constant kind extraction.
fn expected_categories<S>(shader: &ShaderModule<S>) -> ExpectedCategories {
    let categories = crate::slang::virtual_main::extract_push_constant_categories(shader.source());
    let accesses = crate::slang::virtual_main::extract_push_constant_accesses(shader.source());
    categories
        .into_iter()
        .zip(accesses)
        .map(|(category, access)| category.zip(access))
        .collect::<Vec<_>>()
        .into()
}

/// Compute pipeline; clones share one pipeline.
#[derive(Clone)]
pub struct ComputePipeline {
    runtime: Runtime,
    inner: Arc<crate::compute::ComputePipeline>,
    expected: ExpectedCategories,
}

impl ComputePipeline {
    pub(super) fn create(runtime: &Runtime, desc: &ComputePipelineDesc<'_>) -> Result<Self> {
        let inner =
            crate::compute::ComputePipeline::new_with_label(runtime, desc.shader, desc.label)?;
        Ok(Self {
            runtime: runtime.clone(),
            inner: Arc::new(inner),
            expected: expected_categories(desc.shader),
        })
    }

    pub(super) fn expected_categories(&self) -> ExpectedCategories {
        Arc::clone(&self.expected)
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        check_same_runtime(runtime, &self.runtime, "compute pipeline")
    }

    pub(super) fn raw(&self) -> u64 {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

/// Ray-tracing pipeline; clones share one pipeline.
#[derive(Clone)]
pub struct RayTracingPipeline {
    runtime: Runtime,
    inner: Arc<crate::rt_pipeline::RayTracingPipeline>,
    /// Binding slots are fixed by the raygen signature.
    expected: ExpectedCategories,
}

impl RayTracingPipeline {
    pub(super) fn create(
        runtime: &Runtime,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'_>,
    ) -> Result<Self> {
        let inner = crate::rt_pipeline::RayTracingPipeline::new(runtime, desc)?;
        Ok(Self {
            runtime: runtime.clone(),
            inner: Arc::new(inner),
            expected: expected_categories(desc.raygen),
        })
    }

    pub(super) fn expected_categories(&self) -> ExpectedCategories {
        Arc::clone(&self.expected)
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        check_same_runtime(runtime, &self.runtime, "ray tracing pipeline")
    }

    pub(super) fn raw(&self) -> u64 {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipelineDesc<'a> {
    pub vertex: &'a ShaderModule<VertexStage>,
    pub fragment: &'a ShaderModule<FragmentStage>,
    /// Empty means no vertex buffer.
    pub vertex_layout: crate::types::VertexBufferLayout,
    pub topology: crate::types::PrimitiveTopology,
    /// Color outputs (1 to [`crate::types::MAX_COLOR_TARGETS`]); `targets[i]` is pass slot `i`.
    pub targets: &'a [crate::types::ColorTargetState],
    /// `None` disables depth testing.
    pub depth_stencil: Option<crate::types::DepthStencilState>,
    /// Samples per pixel; must match the pass render target.
    pub sample_count: crate::types::SampleCount,
}

/// Render pipeline; clones share one pipeline.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipeline {
    runtime: Runtime,
    inner: Arc<crate::pipeline::RenderPipeline>,
}

#[cfg(feature = "graphics")]
impl RenderPipeline {
    pub(super) fn create(runtime: &Runtime, desc: &RenderPipelineDesc<'_>) -> Result<Self> {
        let inner = crate::pipeline::RenderPipeline::builder(runtime)
            .vertex(desc.vertex)
            .fragment(desc.fragment)
            .vertex_layout(desc.vertex_layout.clone())
            .topology(desc.topology)
            .targets(desc.targets.to_vec())
            .depth_stencil(desc.depth_stencil.clone())
            .sample_count(desc.sample_count)
            .build()?;
        Ok(Self {
            runtime: runtime.clone(),
            inner: Arc::new(inner),
        })
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        check_same_runtime(runtime, &self.runtime, "render pipeline")
    }

    /// Reflected vertex input, payload links, fragment outputs, and resource contract.
    #[must_use]
    pub fn interface(&self) -> &crate::slang::GraphicsPipelineInterface {
        self.inner.interface()
    }

    pub(super) fn sample_count(&self) -> crate::types::SampleCount {
        self.inner.sample_count()
    }

    pub(super) fn targets(&self) -> &[crate::types::ColorTargetState] {
        self.inner.targets()
    }

    /// Whether depth writes are enabled; decides implicit depth-attachment use.
    pub(super) fn depth_write_enabled(&self) -> bool {
        self.inner.depth_write_enabled()
    }

    pub(super) fn depth_format(&self) -> Option<crate::types::DepthFormat> {
        self.inner.depth_format()
    }

    pub(super) fn raw(&self) -> u64 {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct MeshPipelineDesc<'a> {
    pub label: Option<&'a str>,
    /// `[ngpu_mesh]` / `mesh_main` module.
    pub mesh: &'a ShaderModule<MeshStage>,
    /// `[ngpu_fragment]` / `fs_main` module.
    pub fragment: &'a ShaderModule<FragmentStage>,
    /// Optional `[ngpu_amplification]` / `amp_main` module.
    pub amplification: Option<&'a ShaderModule<AmplificationStage>>,
    /// Must match destination slot 0.
    pub target_format: crate::types::RenderFormat,
    /// `None` disables depth testing.
    pub depth_stencil: Option<crate::types::DepthStencilState>,
}

/// Mesh-shader pipeline; clones share one pipeline.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct MeshPipeline {
    runtime: Runtime,
    inner: Arc<crate::pipeline::MeshPipeline>,
}

#[cfg(feature = "graphics")]
impl MeshPipeline {
    pub(super) fn create(runtime: &Runtime, desc: &MeshPipelineDesc<'_>) -> Result<Self> {
        let inner = crate::pipeline::MeshPipeline::builder(runtime)
            .mesh(desc.mesh)
            .fragment(desc.fragment)
            .amplification(desc.amplification)
            .target_format(desc.target_format)
            .depth_stencil(desc.depth_stencil.clone())
            .label(desc.label)
            .build()?;
        Ok(Self {
            runtime: runtime.clone(),
            inner: Arc::new(inner),
        })
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        check_same_runtime(runtime, &self.runtime, "mesh pipeline")
    }

    /// Reflected mesh output, payload links, fragment outputs, and resource contract.
    #[must_use]
    pub fn interface(&self) -> &crate::slang::GraphicsPipelineInterface {
        self.inner.interface()
    }

    pub(super) fn target_format(&self) -> crate::types::TextureFormat {
        self.inner.target_format()
    }

    /// Whether depth writes are enabled; decides implicit depth-attachment use.
    pub(super) fn depth_write_enabled(&self) -> bool {
        self.inner.depth_write_enabled()
    }

    pub(super) fn depth_format(&self) -> Option<crate::types::DepthFormat> {
        self.inner.depth_format()
    }

    pub(super) fn raw(&self) -> u64 {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

#[cfg(feature = "graphics")]
#[derive(Debug, Clone)]
pub struct RenderTargetDesc {
    pub extent: crate::types::Extent2D,
    /// Color attachment formats (1 to [`crate::types::MAX_COLOR_TARGETS`]).
    pub color_formats: Vec<crate::types::RenderFormat>,
    /// `None` for no depth buffer.
    pub depth: Option<crate::types::DepthFormat>,
    /// Samples per pixel; above 1, resolves into [`RenderTarget::texture`] at pass end.
    ///
    /// `LoadOp::Load` reads the multisample side, ignoring external writes to
    /// the resolve target; `StoreOp::Discard` discards only the multisample side.
    pub sample_count: crate::types::SampleCount,
}

/// Offscreen render target; clones share one target.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderTarget {
    inner: Arc<crate::render_target::RenderTarget>,
}

#[cfg(feature = "graphics")]
impl RenderTarget {
    pub(super) fn create(runtime: &Runtime, desc: &RenderTargetDesc) -> Result<Self> {
        Self::create_with_policy(runtime, desc, SlotPolicy::Wait)
    }

    pub(super) fn create_with_policy(
        runtime: &Runtime,
        desc: &RenderTargetDesc,
        policy: SlotPolicy,
    ) -> Result<Self> {
        // One RTV (DX12) or attachment texture slot per color format.
        let colors = u32::try_from(desc.color_formats.len()).unwrap_or(u32::MAX);
        let inner = runtime.create_with_slot_policy(
            policy,
            |category| match category {
                crate::error::SlotCategory::RenderTarget
                | crate::error::SlotCategory::Texture
                | crate::error::SlotCategory::StorageImage
                | crate::error::SlotCategory::CbvSrvUav => colors.max(1),
                _ => 1,
            },
            || {
                crate::render_target::RenderTarget::new_with_depth(
                    runtime,
                    desc.extent.width().get(),
                    desc.extent.height().get(),
                    &desc
                        .color_formats
                        .iter()
                        .map(|format| format.get())
                        .collect::<Vec<_>>(),
                    desc.depth,
                    desc.sample_count,
                )
            },
        )?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        check_same_runtime(runtime, self.inner.runtime(), "render target")
    }

    pub(super) fn raw(&self) -> u64 {
        self.inner.backend_handle()
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }

    #[must_use]
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Bytes per row of the depth copied by
    /// [`CommandEncoder::copy_render_target_depth_to_buffer`](super::CommandEncoder::copy_render_target_depth_to_buffer).
    #[must_use]
    pub fn depth_row_bytes(&self) -> u32 {
        crate::types::depth_row_bytes(self.inner.width())
    }

    #[must_use]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Format of color attachment 0.
    #[must_use]
    pub fn format(&self) -> crate::types::RenderFormat {
        // Created from RenderFormat descriptors, so the stored
        // format is always in the render subset.
        crate::types::RenderFormat::from_texture_format(self.inner.format()).unwrap_or_default()
    }

    #[must_use]
    pub fn color_count(&self) -> usize {
        self.inner.formats().len()
    }

    pub(super) fn sample_count(&self) -> crate::types::SampleCount {
        self.inner.samples()
    }

    pub(super) fn formats(&self) -> &[crate::types::TextureFormat] {
        self.inner.formats()
    }

    /// Depth format, `None` for no depth buffer; decides whether barrier
    /// derivation records implicit depth-attachment use.
    pub(super) fn depth_format(&self) -> Option<crate::types::DepthFormat> {
        self.inner.depth_format()
    }

    /// Backend handle of color attachment `index`, for barrier derivation.
    pub(super) fn color_texture_raw(&self, index: u32) -> Option<u64> {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.inner.color_texture(index))
    }

    /// Return color attachment `index` as a sampleable texture without copying.
    ///
    /// It references target-owned storage and keeps the target alive; read it
    /// after the pass via `bindless_id(ResourceAccess::Read, 0)`.
    ///
    /// # Errors
    /// `index` is out of range or the backend does not expose the resource.
    pub fn texture(&self, index: usize) -> Result<super::Texture> {
        let format = *self.inner.formats().get(index).ok_or_else(|| {
            NgpuError::Validation(format!("color attachment {index} out of range"))
        })?;
        let handle = self.inner.color_texture(index).ok_or_else(|| {
            NgpuError::Validation(format!("color attachment {index} has no texture"))
        })?;
        Ok(super::Texture::borrowed(
            self.inner.runtime(),
            handle,
            (self.width(), self.height(), format),
            (
                TextureKind::Interpolated,
                TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
            ),
            Some(self.keepalive()),
            None,
        ))
    }
}

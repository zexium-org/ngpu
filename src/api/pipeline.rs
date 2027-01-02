//! Pipelines and render targets, `Arc`-wrapped so recordings keep them alive.

use super::Result;
use super::brand::{Brand, MeshShadersCap, RayQueryCap, RayTracingPipelinesCap};
use super::encoder::Keepalive;
#[cfg(feature = "graphics")]
use crate::error::NgpuError;
use crate::handles::{
    ComputePipelineHandle, PipelineHandle, RayTracingPipelineHandle, RenderTargetHandle,
    TextureHandle,
};
use crate::runtime::Runtime;
#[cfg(feature = "graphics")]
use crate::runtime::SlotPolicy;
use crate::shader::{
    AmplificationStage, ComputeStage, FragmentStage, MeshStage, ShaderModule, VertexStage,
};
use crate::types::{ResourceAccess, ResourceCategory};
#[cfg(feature = "graphics")]
use crate::types::{TextureFlags, TextureKind};
use std::marker::PhantomData;
use std::sync::Arc;

#[derive(Clone)]
pub struct ComputePipelineDesc<'a, 'd> {
    pub label: Option<&'a str>,
    /// Shader with `cs_main`.
    pub shader: &'a ShaderModule<'d, ComputeStage>,
}

/// Expected kind and descriptor access per slot; `None` skips
/// `set_bindings` validation for that slot.
pub(super) type ExpectedCategories = Arc<[Option<(ResourceCategory, ResourceAccess)>]>;

/// Extract expected kinds/accesses from `[ngpu_*]` arguments, in slot
/// order, matching backend push-constant kind extraction.
fn expected_categories<S>(shader: &ShaderModule<'_, S>) -> ExpectedCategories {
    let categories = crate::slang::virtual_main::extract_push_constant_categories(shader.source());
    let accesses = crate::slang::virtual_main::extract_push_constant_accesses(shader.source());
    categories
        .into_iter()
        .zip(accesses)
        .map(|(category, access)| category.zip(access))
        .collect::<Vec<_>>()
        .into()
}

/// Compute pipeline; clones share one pipeline. `Sig` is the
/// binding signature proven at creation; the default erased form
/// validates slots at record time instead.
#[derive(Clone)]
pub struct ComputePipeline<'d, Sig = super::signature::AnySignature> {
    inner: Arc<crate::compute::ComputePipeline>,
    expected: ExpectedCategories,
    _marker: PhantomData<Sig>,
    _brand: Brand<'d>,
}

impl<'d> ComputePipeline<'d> {
    pub(super) fn create(runtime: &Runtime, desc: &ComputePipelineDesc<'_, 'd>) -> Result<Self> {
        let expected = expected_categories(desc.shader);
        if expected
            .iter()
            .flatten()
            .any(|(category, _)| *category == ResourceCategory::Accel)
        {
            return Err(crate::error::NgpuError::Validation(
                "shader declares an acceleration-structure slot; create it with                  create_ray_query_compute_pipeline and a RayQueryCap"
                    .to_owned(),
            ));
        }
        Self::create_unchecked(runtime, desc, expected)
    }

    pub(super) fn create_ray_query(
        runtime: &Runtime,
        _cap: RayQueryCap<'d>,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<Self> {
        Self::create_unchecked(runtime, desc, expected_categories(desc.shader))
    }

    fn create_unchecked(
        runtime: &Runtime,
        desc: &ComputePipelineDesc<'_, 'd>,
        expected: ExpectedCategories,
    ) -> Result<Self> {
        let inner =
            crate::compute::ComputePipeline::new_with_label(runtime, desc.shader, desc.label)?;
        Ok(Self {
            inner: Arc::new(inner),
            expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }

    pub(super) fn create_ray_query_typed<Sig: super::signature::PipelineSignature<'d>>(
        runtime: &Runtime,
        cap: RayQueryCap<'d>,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d, Sig>> {
        let erased = Self::create_ray_query(runtime, cap, desc)?;
        Self::prove_signature(erased)
    }

    /// Create with signature proof: every declared slot must be
    /// known and match `Sig` (write/read-write normalized), once.
    pub(super) fn create_typed<Sig: super::signature::PipelineSignature<'d>>(
        runtime: &Runtime,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d, Sig>> {
        let erased = Self::create(runtime, desc)?;
        Self::prove_signature(erased)
    }

    fn prove_signature<Sig: super::signature::PipelineSignature<'d>>(
        erased: Self,
    ) -> Result<ComputePipeline<'d, Sig>> {
        let declared = &erased.expected;
        let matches = declared.len() == Sig::SLOTS.len()
            && declared
                .iter()
                .zip(Sig::SLOTS)
                .all(|(declared, slot)| match (declared, slot) {
                    (Some((category, access)), Some((want_category, want_access))) => {
                        category == want_category
                            && access.satisfies(*want_access)
                            && want_access.satisfies(*access)
                    }
                    _ => false,
                });
        if !matches {
            return Err(crate::error::NgpuError::Validation(format!(
                "pipeline signature does not match shader slots: declared {declared:?}, signature {:?}",
                Sig::SLOTS
            )));
        }
        Ok(ComputePipeline::<'d, Sig> {
            inner: erased.inner,
            expected: erased.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }
}

impl<Sig> ComputePipeline<'_, Sig> {}

impl<'d, Sig: super::signature::PipelineSignature<'d>> ComputePipeline<'d, Sig> {
    pub(super) fn expected_categories(&self) -> ExpectedCategories {
        Arc::clone(&self.expected)
    }

    pub(super) fn raw(&self) -> ComputePipelineHandle {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

/// Ray-tracing pipeline; clones share one pipeline.
#[derive(Clone)]
pub struct RayTracingPipeline<'d> {
    inner: Arc<crate::rt_pipeline::RayTracingPipeline>,
    /// Binding slots are fixed by the raygen signature.
    expected: ExpectedCategories,
    _brand: Brand<'d>,
}

impl<'d> RayTracingPipeline<'d> {
    pub(super) fn create(
        runtime: &Runtime,
        cap: RayTracingPipelinesCap<'d>,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'_, 'd>,
    ) -> Result<Self> {
        let inner = crate::rt_pipeline::RayTracingPipeline::new(runtime, cap, desc)?;
        Ok(Self {
            inner: Arc::new(inner),
            expected: expected_categories(desc.raygen),
            _brand: Brand::new(),
        })
    }

    pub(super) fn expected_categories(&self) -> ExpectedCategories {
        Arc::clone(&self.expected)
    }

    pub(super) fn raw(&self) -> RayTracingPipelineHandle {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipelineDesc<'a, 'd> {
    pub vertex: &'a ShaderModule<'d, VertexStage>,
    pub fragment: &'a ShaderModule<'d, FragmentStage>,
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
pub struct RenderPipeline<'d> {
    inner: Arc<crate::pipeline::RenderPipeline>,
    _brand: Brand<'d>,
}

#[cfg(feature = "graphics")]
impl<'d> RenderPipeline<'d> {
    pub(super) fn create(runtime: &Runtime, desc: &RenderPipelineDesc<'_, 'd>) -> Result<Self> {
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
            inner: Arc::new(inner),
            _brand: Brand::new(),
        })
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

    pub(super) fn raw(&self) -> PipelineHandle {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct MeshPipelineDesc<'a, 'd> {
    pub label: Option<&'a str>,
    /// `[ngpu_mesh]` / `mesh_main` module.
    pub mesh: &'a ShaderModule<'d, MeshStage>,
    /// `[ngpu_fragment]` / `fs_main` module.
    pub fragment: &'a ShaderModule<'d, FragmentStage>,
    /// Optional `[ngpu_amplification]` / `amp_main` module.
    pub amplification: Option<&'a ShaderModule<'d, AmplificationStage>>,
    /// Must match destination slot 0.
    pub target_format: crate::types::RenderFormat,
    /// `None` disables depth testing.
    pub depth_stencil: Option<crate::types::DepthStencilState>,
}

/// Mesh-shader pipeline; clones share one pipeline.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct MeshPipeline<'d> {
    inner: Arc<crate::pipeline::MeshPipeline>,
    _brand: Brand<'d>,
}

#[cfg(feature = "graphics")]
impl<'d> MeshPipeline<'d> {
    pub(super) fn create(
        runtime: &Runtime,
        cap: MeshShadersCap<'d>,
        desc: &MeshPipelineDesc<'_, 'd>,
    ) -> Result<Self> {
        let inner = crate::pipeline::MeshPipeline::builder(runtime, cap)
            .mesh(desc.mesh)
            .fragment(desc.fragment)
            .amplification(desc.amplification)
            .target_format(desc.target_format)
            .depth_stencil(desc.depth_stencil.clone())
            .label(desc.label)
            .build()?;
        Ok(Self {
            inner: Arc::new(inner),
            _brand: Brand::new(),
        })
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

    pub(super) fn raw(&self) -> PipelineHandle {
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
pub struct RenderTarget<'d> {
    inner: Arc<crate::render_target::RenderTarget>,
    _brand: Brand<'d>,
}

#[cfg(feature = "graphics")]
impl<'d> RenderTarget<'d> {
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
            _brand: Brand::new(),
        })
    }

    pub(super) fn raw(&self) -> RenderTargetHandle {
        self.inner.backend_handle()
    }

    /// Prove `rect` fits this target, once; the proof is bound to
    /// this target by identity and is what
    /// `RenderPass::set_scissor_rect` accepts. `None` when the
    /// rectangle reaches past the target extent.
    #[must_use]
    pub fn prove_scissor(&self, rect: crate::types::ScissorRect) -> Option<ProvenScissor<'d>> {
        let fits = rect
            .x()
            .checked_add(rect.width())
            .is_some_and(|end| end <= self.width())
            && rect
                .y()
                .checked_add(rect.height())
                .is_some_and(|end| end <= self.height());
        fits.then_some(ProvenScissor {
            rect,
            target_raw: self.raw(),
            _brand: Brand::new(),
        })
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
    pub(super) fn color_texture_raw(&self, index: u32) -> Option<TextureHandle> {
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
    pub fn texture(&self, index: usize) -> Result<super::Texture<'d>> {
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
        ))
    }
}

/// Scissor rectangle proven to fit one specific render target.
///
/// Minted by [`RenderTarget::prove_scissor`], bound to that target
/// by identity; a proof for another target is rejected at record
/// time by one handle comparison instead of an extent scan.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy)]
pub struct ProvenScissor<'d> {
    pub(super) rect: crate::types::ScissorRect,
    pub(super) target_raw: RenderTargetHandle,
    pub(super) _brand: Brand<'d>,
}

#[cfg(feature = "graphics")]
impl ProvenScissor<'_> {
    /// The proven rectangle.
    #[must_use]
    pub const fn rect(&self) -> crate::types::ScissorRect {
        self.rect
    }
}

/// Attachment signature with compile-time color count `N`
/// (1 to [`crate::types::MAX_COLOR_TARGETS`], enforced at
/// construction): color formats, depth format, and sample count.
///
/// A pipeline spec is compatible with a target spec when formats
/// and sample count match and the pipeline depth is either absent
/// (depth test off over a depth target stays legal) or equal.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttachmentSpec<const N: usize> {
    formats: [crate::types::RenderFormat; N],
    depth: Option<crate::types::DepthFormat>,
    sample_count: crate::types::SampleCount,
}

#[cfg(feature = "graphics")]
impl<const N: usize> AttachmentSpec<N> {
    #[must_use]
    pub const fn new(
        formats: [crate::types::RenderFormat; N],
        depth: Option<crate::types::DepthFormat>,
        sample_count: crate::types::SampleCount,
    ) -> Self {
        const {
            assert!(
                N >= 1 && N <= crate::types::MAX_COLOR_TARGETS,
                "color attachment count out of range"
            );
        }
        Self {
            formats,
            depth,
            sample_count,
        }
    }

    /// Color formats in attachment order.
    #[must_use]
    pub const fn formats(&self) -> &[crate::types::RenderFormat; N] {
        &self.formats
    }

    /// Depth format, if any.
    #[must_use]
    pub const fn depth(&self) -> Option<crate::types::DepthFormat> {
        self.depth
    }

    /// Sample count.
    #[must_use]
    pub const fn sample_count(&self) -> crate::types::SampleCount {
        self.sample_count
    }

    /// Whether a pipeline with spec `pipeline` may draw into a
    /// target with spec `self`.
    #[must_use]
    pub fn accepts_pipeline(&self, pipeline: &Self) -> bool {
        self.formats == pipeline.formats
            && self.sample_count == pipeline.sample_count
            && pipeline.depth.is_none_or(|depth| Some(depth) == self.depth)
    }
}

/// [`RenderTargetDesc`] with compile-time color count `N`.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy)]
pub struct RenderTargetDescN<const N: usize> {
    pub extent: crate::types::Extent2D,
    pub spec: AttachmentSpec<N>,
}

#[cfg(feature = "graphics")]
impl<const N: usize> RenderTargetDescN<N> {
    #[must_use]
    pub fn erase_count(&self) -> RenderTargetDesc {
        RenderTargetDesc {
            extent: self.extent,
            color_formats: self.spec.formats.to_vec(),
            depth: self.spec.depth,
            sample_count: self.spec.sample_count,
        }
    }
}

/// [`RenderPipelineDesc`] with compile-time color count `N`.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipelineDescN<'a, 'd, const N: usize> {
    pub vertex: &'a ShaderModule<'d, VertexStage>,
    pub fragment: &'a ShaderModule<'d, FragmentStage>,
    pub vertex_layout: crate::types::VertexBufferLayout,
    pub topology: crate::types::PrimitiveTopology,
    pub targets: [crate::types::ColorTargetState; N],
    pub depth_stencil: Option<crate::types::DepthStencilState>,
    pub sample_count: crate::types::SampleCount,
}

#[cfg(feature = "graphics")]
impl<'d, const N: usize> RenderPipelineDescN<'_, 'd, N> {
    #[must_use]
    pub fn spec(&self) -> AttachmentSpec<N> {
        AttachmentSpec::new(
            self.targets.map(|target| target.format),
            self.depth_stencil.as_ref().map(|state| state.format),
            self.sample_count,
        )
    }

    #[must_use]
    pub fn erase_count(&self) -> RenderPipelineDesc<'_, 'd> {
        RenderPipelineDesc {
            vertex: self.vertex,
            fragment: self.fragment,
            vertex_layout: self.vertex_layout.clone(),
            topology: self.topology,
            targets: &self.targets,
            depth_stencil: self.depth_stencil.clone(),
            sample_count: self.sample_count,
        }
    }
}

/// Render target proven to have exactly `N` color attachments.
///
/// The attachments carry a known [`AttachmentSpec`]. Erase to
/// [`RenderTarget<'static>`] for heterogeneous storage (surface
/// targets stay on the erased, runtime-checked path).
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderTargetN<'d, const N: usize> {
    target: RenderTarget<'d>,
    spec: AttachmentSpec<N>,
}

/// Render pipeline proven to have exactly `N` color targets with a
/// known [`AttachmentSpec`].
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipelineN<'d, const N: usize> {
    pipeline: RenderPipeline<'d>,
    spec: AttachmentSpec<N>,
}

/// Proof that one specific target and pipeline are attachment-
/// compatible, checked once by
/// [`RenderTargetN::prove_pipeline`].
///
/// Bound to both objects by
/// identity; a proof for another pair is rejected at record time
/// by one handle comparison instead of the full format/sample/
/// depth scan.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy)]
pub struct PassProof<'d, const N: usize> {
    pub(super) target_raw: RenderTargetHandle,
    pub(super) pipeline_raw: PipelineHandle,
    pub(super) _brand: Brand<'d>,
}

#[cfg(feature = "graphics")]
impl<'d, const N: usize> RenderTargetN<'d, N> {
    pub(super) fn create(runtime: &Runtime, desc: &RenderTargetDescN<N>) -> Result<Self> {
        Ok(Self {
            target: RenderTarget::create(runtime, &desc.erase_count())?,
            spec: desc.spec,
        })
    }

    /// Adopt an erased target; `None` unless it has exactly `N`
    /// color attachments, all in the render-format subset.
    #[must_use]
    pub fn try_from_erased(target: RenderTarget<'d>) -> Option<Self> {
        let formats: [crate::types::RenderFormat; N] = target
            .formats()
            .iter()
            .map(|format| crate::types::RenderFormat::from_texture_format(*format))
            .collect::<Option<Vec<_>>>()?
            .try_into()
            .ok()?;
        Some(Self {
            spec: AttachmentSpec::new(formats, target.depth_format(), target.sample_count()),
            target,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> &AttachmentSpec<N> {
        &self.spec
    }

    /// Erase the attachment-count proof, keeping the brand.
    #[must_use]
    pub fn erase_count(self) -> RenderTarget<'d> {
        self.target
    }

    #[must_use]
    pub const fn as_erased(&self) -> &RenderTarget<'d> {
        &self.target
    }

    /// Check attachment compatibility against `pipeline` once and
    /// mint the identity-bound proof for the proven pass path.
    #[must_use]
    pub fn prove_pipeline(&self, pipeline: &RenderPipelineN<'d, N>) -> Option<PassProof<'d, N>> {
        self.spec
            .accepts_pipeline(&pipeline.spec)
            .then_some(PassProof {
                target_raw: self.target.raw(),
                pipeline_raw: pipeline.pipeline.raw(),
                _brand: Brand::new(),
            })
    }
}

#[cfg(feature = "graphics")]
impl<'d, const N: usize> RenderPipelineN<'d, N> {
    pub(super) fn create(runtime: &Runtime, desc: &RenderPipelineDescN<'_, 'd, N>) -> Result<Self> {
        Ok(Self {
            spec: desc.spec(),
            pipeline: RenderPipeline::create(runtime, &desc.erase_count())?,
        })
    }

    /// Adopt an erased pipeline; `None` unless it has exactly `N`
    /// color targets.
    #[must_use]
    pub fn try_from_erased(pipeline: RenderPipeline<'d>) -> Option<Self> {
        let formats: [crate::types::RenderFormat; N] = pipeline
            .targets()
            .iter()
            .map(|target| target.format)
            .collect::<Vec<_>>()
            .try_into()
            .ok()?;
        Some(Self {
            spec: AttachmentSpec::new(formats, pipeline.depth_format(), pipeline.sample_count()),
            pipeline,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> &AttachmentSpec<N> {
        &self.spec
    }

    /// Erase the attachment-count proof, keeping the brand.
    #[must_use]
    pub fn erase_count(self) -> RenderPipeline<'d> {
        self.pipeline
    }

    #[must_use]
    pub const fn as_erased(&self) -> &RenderPipeline<'d> {
        &self.pipeline
    }
}

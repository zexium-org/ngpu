//! Pipelines and render targets, `Arc`-wrapped so recordings keep them alive.
//!
//! Every pipeline type carries its binding signature `Sig`
//! (`AnySignature` is the explicit erased form) and erases with
//! `erase_signature()`. Render pipelines and targets additionally
//! carry the compile-time color-attachment count `N`; the erased
//! forms are `AnyRenderPipeline` / `AnyRenderTarget`, reached with
//! `erase_count()` and narrowed with `try_from_erased()`.

use super::brand::{
    AmplificationCap, Brand, MeshShadersCap, RayQueryProof, RayTracingPipelinesCap,
};
use super::encoder_impl::Keepalive;
use super::error::Result;
use super::pipeline::{AnySignature, PipelineSignature};
use super::resource::Texture;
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
/// Compute pipeline descriptor.
pub struct ComputePipelineDesc<'d, 'a> {
    /// Optional GPU-debugger label; becomes the backend pipeline debug name.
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

/// Check `Sig` against the declared slots once: every declared slot
/// must be known and match (write/read-write normalized). The
/// erased signature proves nothing and always succeeds.
fn prove_signature<'d, Sig: PipelineSignature<'d>>(declared: &ExpectedCategories) -> Result<()> {
    if !Sig::PROVEN {
        return Ok(());
    }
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
    if matches {
        Ok(())
    } else {
        Err(crate::error::NgpuError::Validation(format!(
            "pipeline signature does not match shader slots: declared {declared:?}, signature {:?}",
            Sig::SLOTS
        )))
    }
}

/// Compute pipeline; clones share one pipeline. `Sig` is the
/// binding signature proven at creation; `AnySignature` validates
/// slots at record time instead.
#[derive(Clone)]
pub struct ComputePipeline<'d, Sig> {
    inner: Arc<crate::compute::ComputePipeline>,
    expected: ExpectedCategories,
    _marker: PhantomData<Sig>,
    _brand: Brand<'d>,
}

impl<'d, Sig: PipelineSignature<'d>> ComputePipeline<'d, Sig> {
    /// Create with signature `Sig` and ray-query proof `proof`
    /// (`()` rejects acceleration-structure slots, a
    /// `RayQueryCap` allows them).
    pub(super) fn create<P: RayQueryProof<'d>>(
        runtime: &Runtime,
        _proof: P,
        desc: &ComputePipelineDesc<'d, '_>,
    ) -> Result<Self> {
        let expected = expected_categories(desc.shader);
        if !P::ALLOWED
            && expected
                .iter()
                .flatten()
                .any(|(category, _)| *category == ResourceCategory::Accel)
        {
            return Err(crate::error::NgpuError::Validation(
                "shader declares an acceleration-structure slot; pass a RayQueryCap \
                 from Device::capability_ray_query"
                    .to_owned(),
            ));
        }
        prove_signature::<Sig>(&expected)?;
        let inner =
            crate::compute::ComputePipeline::new_with_label(runtime, desc.shader, desc.label)?;
        Ok(Self {
            inner: Arc::new(inner),
            expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }

    /// Erase the signature proof, keeping the pipeline.
    #[must_use]
    pub fn erase_signature(self) -> ComputePipeline<'d, AnySignature> {
        ComputePipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
    }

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

impl<'d> ComputePipeline<'d, AnySignature> {
    /// Prove signature `Sig` against the declared slots once.
    ///
    /// # Errors
    /// Signature mismatch or unknown declared slot.
    pub fn prove_signature<Sig: PipelineSignature<'d>>(self) -> Result<ComputePipeline<'d, Sig>> {
        prove_signature::<Sig>(&self.expected)?;
        Ok(ComputePipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }
}

/// Ray-tracing pipeline; clones share one pipeline. `Sig` is the
/// binding signature proven at creation, as on
/// [`ComputePipeline`].
#[derive(Clone)]
pub struct RayTracingPipeline<'d, Sig> {
    inner: Arc<crate::rt_pipeline::RayTracingPipeline>,
    /// Binding slots are fixed by the raygen signature.
    expected: ExpectedCategories,
    _marker: PhantomData<Sig>,
    _brand: Brand<'d>,
}

impl<'d, Sig: PipelineSignature<'d>> RayTracingPipeline<'d, Sig> {
    pub(super) fn create(
        runtime: &Runtime,
        cap: RayTracingPipelinesCap<'d>,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'d, '_>,
    ) -> Result<Self> {
        let expected = expected_categories(desc.raygen);
        prove_signature::<Sig>(&expected)?;
        let inner = crate::rt_pipeline::RayTracingPipeline::new(runtime, cap, desc)?;
        Ok(Self {
            inner: Arc::new(inner),
            expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }

    /// Erase the signature proof, keeping the pipeline.
    #[must_use]
    pub fn erase_signature(self) -> RayTracingPipeline<'d, AnySignature> {
        RayTracingPipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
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

impl<'d> RayTracingPipeline<'d, AnySignature> {
    /// Prove signature `Sig` against the raygen slots once.
    ///
    /// # Errors
    /// Signature mismatch or unknown declared slot.
    pub fn prove_signature<Sig: PipelineSignature<'d>>(
        self,
    ) -> Result<RayTracingPipeline<'d, Sig>> {
        prove_signature::<Sig>(&self.expected)?;
        Ok(RayTracingPipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }
}

/// Render pipeline descriptor with compile-time color count `N`
/// (1 to [`crate::types::MAX_COLOR_TARGETS`]).
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipelineDesc<'d, 'a, const N: usize> {
    /// Optional GPU-debugger label; becomes the backend pipeline
    /// debug name.
    pub label: Option<&'a str>,
    /// `[ngpu_vertex]` / `vs_main` module.
    pub vertex: &'a ShaderModule<'d, VertexStage>,
    /// `[ngpu_fragment]` / `fs_main` module.
    pub fragment: &'a ShaderModule<'d, FragmentStage>,
    /// Empty means no vertex buffer.
    pub vertex_layout: crate::types::VertexBufferLayout,
    /// Primitive topology.
    pub topology: crate::types::PrimitiveTopology,
    /// Color outputs; `targets[i]` is pass slot `i`.
    pub targets: [crate::types::ColorTargetState; N],
    /// `None` disables depth testing.
    pub depth_stencil: Option<crate::types::DepthStencilState>,
    /// Samples per pixel; must match the pass render target.
    pub sample_count: crate::types::SampleCount,
}

#[cfg(feature = "graphics")]
impl<const N: usize> RenderPipelineDesc<'_, '_, N> {
    /// The attachment descriptor this pipeline draws into.
    ///
    /// # Panics
    /// `N` is 0 or above [`crate::types::MAX_COLOR_TARGETS`]
    /// (const-asserted in [`AttachmentDesc::new`]).
    #[must_use]
    pub fn attachments(&self) -> AttachmentDesc<N> {
        AttachmentDesc::new(
            self.targets.map(|target| target.format),
            self.depth_stencil.as_ref().map(|state| state.format),
            self.sample_count,
        )
    }
}

/// Erased render pipeline: color count and signature are runtime
/// facts. Reached with `RenderPipeline::erase_count` (keeping
/// `Sig`) or by creating through the pipeline cache.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct AnyRenderPipeline<'d, Sig> {
    inner: Arc<crate::pipeline::RenderPipeline>,
    expected: ExpectedCategories,
    _marker: PhantomData<Sig>,
    _brand: Brand<'d>,
}

/// Render pipeline proven to have exactly `N` color targets;
/// clones share one pipeline. `Sig` is the binding signature
/// proven at creation, as on [`ComputePipeline`].
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipeline<'d, const N: usize, Sig> {
    pipeline: AnyRenderPipeline<'d, Sig>,
    attachments: AttachmentDesc<N>,
}

#[cfg(feature = "graphics")]
impl<'d, Sig: PipelineSignature<'d>> AnyRenderPipeline<'d, Sig> {
    pub(super) fn create<const N: usize>(
        runtime: &Runtime,
        desc: &RenderPipelineDesc<'d, '_, N>,
    ) -> Result<Self> {
        let _ = desc.attachments();
        tracing::trace!(label = ?desc.label, "creating render pipeline");
        let inner = crate::pipeline::RenderPipeline::builder(runtime)
            .vertex(desc.vertex)
            .fragment(desc.fragment)
            .vertex_layout(desc.vertex_layout.clone())
            .topology(desc.topology)
            .targets(desc.targets.to_vec())
            .depth_stencil(desc.depth_stencil.clone())
            .sample_count(desc.sample_count)
            .label(desc.label)
            .build()?;
        let expected: ExpectedCategories = inner.interface().resources.expected().into();
        prove_signature::<Sig>(&expected)?;
        Ok(Self {
            inner: Arc::new(inner),
            expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }

    /// Reflected vertex input, payload links, fragment outputs, and resource contract.
    #[must_use]
    pub fn interface(&self) -> &crate::slang::GraphicsPipelineInterface {
        self.inner.interface()
    }

    /// Erase the signature proof, keeping the pipeline.
    #[must_use]
    pub fn erase_signature(self) -> AnyRenderPipeline<'d, AnySignature> {
        AnyRenderPipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
    }

    pub(super) fn expected_categories(&self) -> ExpectedCategories {
        Arc::clone(&self.expected)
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
impl<'d> AnyRenderPipeline<'d, AnySignature> {
    /// Prove signature `Sig` against the declared slots once.
    ///
    /// # Errors
    /// Signature mismatch or unknown declared slot.
    pub fn prove_signature<Sig: PipelineSignature<'d>>(self) -> Result<AnyRenderPipeline<'d, Sig>> {
        prove_signature::<Sig>(&self.expected)?;
        Ok(AnyRenderPipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }
}

#[cfg(feature = "graphics")]
impl<'d, const N: usize, Sig: PipelineSignature<'d>> RenderPipeline<'d, N, Sig> {
    #[cfg(test)]
    pub(super) fn raw(&self) -> PipelineHandle {
        self.pipeline.raw()
    }

    /// Adopt an erased pipeline; `None` unless it has exactly `N`
    /// color targets.
    #[must_use]
    pub fn try_from_erased(pipeline: AnyRenderPipeline<'d, Sig>) -> Option<Self> {
        let formats: [crate::types::RenderFormat; N] = pipeline
            .targets()
            .iter()
            .map(|target| target.format)
            .collect::<Vec<_>>()
            .try_into()
            .ok()?;
        Some(Self {
            attachments: AttachmentDesc::new(
                formats,
                pipeline.depth_format(),
                pipeline.sample_count(),
            ),
            pipeline,
        })
    }

    /// The attachment descriptor this pipeline draws into.
    #[must_use]
    pub const fn attachments(&self) -> &AttachmentDesc<N> {
        &self.attachments
    }

    /// Reflected vertex input, payload links, fragment outputs, and resource contract.
    #[must_use]
    pub fn interface(&self) -> &crate::slang::GraphicsPipelineInterface {
        self.pipeline.interface()
    }

    /// Erase the attachment-count proof, keeping the signature.
    #[must_use]
    pub fn erase_count(self) -> AnyRenderPipeline<'d, Sig> {
        self.pipeline
    }

    /// Erase the signature proof, keeping the count.
    #[must_use]
    pub fn erase_signature(self) -> RenderPipeline<'d, N, AnySignature> {
        RenderPipeline {
            pipeline: self.pipeline.erase_signature(),
            attachments: self.attachments,
        }
    }

    /// The erased pipeline, borrowed.
    #[must_use]
    pub const fn as_erased(&self) -> &AnyRenderPipeline<'d, Sig> {
        &self.pipeline
    }
}

/// Amplification (task) stage choice for a mesh pipeline, as a type.
///
/// [`NoAmplification`] or [`WithAmplification`]. The capability
/// token travels with the shader, so an amplification stage
/// without its proof cannot be expressed and creation needs no
/// runtime presence check.
#[cfg(feature = "graphics")]
pub trait AmplificationOption<'d, 'a>: amplification_sealed::Sealed {
    /// The amplification shader, if any.
    fn shader(&self) -> Option<&'a ShaderModule<'d, AmplificationStage>>;
}

#[cfg(feature = "graphics")]
mod amplification_sealed {
    pub trait Sealed {}
}

/// Mesh pipeline without an amplification stage.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NoAmplification;

/// Mesh pipeline with an amplification stage and its capability
/// proof.
#[cfg(feature = "graphics")]
#[derive(Clone, Copy)]
pub struct WithAmplification<'d, 'a> {
    /// Amplification capability proof.
    pub cap: AmplificationCap<'d>,
    /// `[ngpu_amplification]` / `amp_main` module.
    pub shader: &'a ShaderModule<'d, AmplificationStage>,
}

#[cfg(feature = "graphics")]
impl amplification_sealed::Sealed for NoAmplification {}
#[cfg(feature = "graphics")]
impl<'d, 'a> AmplificationOption<'d, 'a> for NoAmplification {
    fn shader(&self) -> Option<&'a ShaderModule<'d, AmplificationStage>> {
        None
    }
}
#[cfg(feature = "graphics")]
impl amplification_sealed::Sealed for WithAmplification<'_, '_> {}
#[cfg(feature = "graphics")]
impl<'d, 'a> AmplificationOption<'d, 'a> for WithAmplification<'d, 'a> {
    fn shader(&self) -> Option<&'a ShaderModule<'d, AmplificationStage>> {
        Some(self.shader)
    }
}

/// Mesh-shader pipeline descriptor. `Amp` is [`NoAmplification`]
/// or [`WithAmplification`], chosen by the type of the
/// `amplification` field.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct MeshPipelineDesc<'d, 'a, Amp> {
    /// Optional GPU-debugger label; becomes the backend pipeline debug name.
    pub label: Option<&'a str>,
    /// `[ngpu_mesh]` / `mesh_main` module.
    pub mesh: &'a ShaderModule<'d, MeshStage>,
    /// `[ngpu_fragment]` / `fs_main` module.
    pub fragment: &'a ShaderModule<'d, FragmentStage>,
    /// Amplification stage choice, with its capability proof.
    pub amplification: Amp,
    /// Must match destination slot 0.
    pub target_format: crate::types::RenderFormat,
    /// `None` disables depth testing.
    pub depth_stencil: Option<crate::types::DepthStencilState>,
}

/// Mesh-shader pipeline; clones share one pipeline. `Sig` is the
/// binding signature proven at creation, as on
/// [`ComputePipeline`].
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct MeshPipeline<'d, Sig> {
    inner: Arc<crate::pipeline::MeshPipeline>,
    expected: ExpectedCategories,
    _marker: PhantomData<Sig>,
    _brand: Brand<'d>,
}

#[cfg(feature = "graphics")]
impl<'d, Sig: PipelineSignature<'d>> MeshPipeline<'d, Sig> {
    pub(super) fn create<'a, Amp: AmplificationOption<'d, 'a>>(
        runtime: &Runtime,
        cap: MeshShadersCap<'d>,
        desc: &MeshPipelineDesc<'d, 'a, Amp>,
    ) -> Result<Self> {
        let inner = crate::pipeline::MeshPipeline::builder(runtime, cap)
            .mesh(desc.mesh)
            .fragment(desc.fragment)
            .amplification(desc.amplification.shader())
            .target_format(desc.target_format)
            .depth_stencil(desc.depth_stencil.clone())
            .label(desc.label)
            .build()?;
        let expected: ExpectedCategories = inner.interface().resources.expected().into();
        prove_signature::<Sig>(&expected)?;
        Ok(Self {
            inner: Arc::new(inner),
            expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }

    /// Reflected mesh output, payload links, fragment outputs, and resource contract.
    #[must_use]
    pub fn interface(&self) -> &crate::slang::GraphicsPipelineInterface {
        self.inner.interface()
    }

    /// Erase the signature proof, keeping the pipeline.
    #[must_use]
    pub fn erase_signature(self) -> MeshPipeline<'d, AnySignature> {
        MeshPipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
    }

    pub(super) fn expected_categories(&self) -> ExpectedCategories {
        Arc::clone(&self.expected)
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
impl<'d> MeshPipeline<'d, AnySignature> {
    /// Prove signature `Sig` against the declared slots once.
    ///
    /// # Errors
    /// Signature mismatch or unknown declared slot.
    pub fn prove_signature<Sig: PipelineSignature<'d>>(self) -> Result<MeshPipeline<'d, Sig>> {
        prove_signature::<Sig>(&self.expected)?;
        Ok(MeshPipeline {
            inner: self.inner,
            expected: self.expected,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }
}

/// Attachment descriptor with compile-time color count `N`
/// (1 to [`crate::types::MAX_COLOR_TARGETS`], enforced at
/// construction): color formats, depth format, and sample count.
///
/// A pipeline descriptor is compatible with a target descriptor
/// when formats and sample count match and the pipeline depth is
/// either absent (depth test off over a depth target stays legal)
/// or equal.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttachmentDesc<const N: usize> {
    formats: [crate::types::RenderFormat; N],
    depth: Option<crate::types::DepthFormat>,
    sample_count: crate::types::SampleCount,
}

#[cfg(feature = "graphics")]
impl<const N: usize> AttachmentDesc<N> {
    /// # Panics
    /// `N` is 0 or above [`crate::types::MAX_COLOR_TARGETS`].
    /// This is a const assertion: an out-of-range `N` fails to
    /// compile when the call is const-evaluated, and panics
    /// otherwise.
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

    /// Whether a pipeline with descriptor `pipeline` may draw into
    /// a target with descriptor `self`.
    #[must_use]
    pub fn accepts_pipeline(&self, pipeline: &Self) -> bool {
        self.formats == pipeline.formats
            && self.sample_count == pipeline.sample_count
            && pipeline.depth.is_none_or(|depth| Some(depth) == self.depth)
    }
}

/// Render target descriptor with compile-time color count `N`.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy)]
pub struct RenderTargetDesc<'a, const N: usize> {
    /// Optional label.
    pub label: Option<&'a str>,
    /// Target extent.
    pub extent: crate::types::Extent2D,
    /// Color attachment formats; `color_formats[i]` is pass slot `i`.
    pub color_formats: [crate::types::RenderFormat; N],
    /// `None` for no depth buffer.
    pub depth: Option<crate::types::DepthFormat>,
    /// Samples per pixel; above 1, resolves into
    /// [`AnyRenderTarget::texture`] at pass end.
    ///
    /// `LoadOp::Load` reads the multisample side, ignoring external
    /// writes to the resolve target; `StoreOp::Discard` discards
    /// only the multisample side.
    pub sample_count: crate::types::SampleCount,
}

#[cfg(feature = "graphics")]
impl<const N: usize> RenderTargetDesc<'_, N> {
    /// The attachment descriptor of a target created from this.
    ///
    /// # Panics
    /// `N` is 0 or above [`crate::types::MAX_COLOR_TARGETS`]
    /// (const-asserted in [`AttachmentDesc::new`]).
    #[must_use]
    pub const fn attachments(&self) -> AttachmentDesc<N> {
        AttachmentDesc::new(self.color_formats, self.depth, self.sample_count)
    }
}

/// Erased render target: color count is a runtime fact. Reached
/// with `RenderTarget::erase_count`.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct AnyRenderTarget<'d> {
    inner: Arc<crate::render_target::RenderTarget>,
    _brand: Brand<'d>,
}

/// Offscreen render target proven to have exactly `N` color
/// attachments; clones share one target.
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderTarget<'d, const N: usize> {
    target: AnyRenderTarget<'d>,
    attachments: AttachmentDesc<N>,
}

#[cfg(feature = "graphics")]
impl<'d> AnyRenderTarget<'d> {
    pub(super) fn create<const N: usize>(
        runtime: &Runtime,
        policy: SlotPolicy,
        desc: &RenderTargetDesc<'_, N>,
    ) -> Result<Self> {
        let _ = desc.attachments();
        tracing::trace!(label = ?desc.label, "creating render target");
        // One RTV (DX12) or attachment texture slot per color format.
        let colors = u32::try_from(N).unwrap_or(u32::MAX);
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
        if let Some(label) = desc.label {
            let backend = super::resource_impl::backend_of(runtime);
            for index in 0..N {
                if let Some(handle) = inner.color_texture(index) {
                    backend.set_texture_debug_name(handle, label);
                }
            }
        }
        Ok(Self {
            inner: Arc::new(inner),
            _brand: Brand::new(),
        })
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

    pub(super) fn raw(&self) -> RenderTargetHandle {
        self.inner.backend_handle()
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }

    #[must_use]
    /// Target width.
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Bytes per row of the depth copied by
    /// [`CommandEncoder::copy_render_target_depth_to_buffer`](super::encoder::CommandEncoder::copy_render_target_depth_to_buffer).
    #[must_use]
    pub fn depth_row_bytes(&self) -> u32 {
        crate::types::depth_row_bytes(self.inner.width())
    }

    #[must_use]
    /// Target height.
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
    /// Number of color attachments.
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
    /// The kind is explicit in the return type:
    /// `Texture<'d, InterpolatedKind>`.
    ///
    /// # Errors
    /// `index` is out of range or the backend does not expose the resource.
    pub fn texture(&self, index: usize) -> Result<Texture<'d, super::resource::InterpolatedKind>> {
        let format = *self.inner.formats().get(index).ok_or_else(|| {
            NgpuError::Validation(format!("color attachment {index} out of range"))
        })?;
        let handle = self.inner.color_texture(index).ok_or_else(|| {
            NgpuError::Validation(format!("color attachment {index} has no texture"))
        })?;
        Ok(Texture::<'d, super::resource::InterpolatedKind>::borrowed(
            self.inner.runtime(),
            handle,
            (self.width(), self.height(), format),
            (
                TextureKind::Interpolated,
                TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
            ),
            Some(self.keepalive()),
        )
        .cast_kind())
    }
}

#[cfg(feature = "graphics")]
impl<'d, const N: usize> RenderTarget<'d, N> {
    pub(super) fn create(
        runtime: &Runtime,
        policy: SlotPolicy,
        desc: &RenderTargetDesc<'_, N>,
    ) -> Result<Self> {
        Ok(Self {
            attachments: desc.attachments(),
            target: AnyRenderTarget::create(runtime, policy, desc)?,
        })
    }

    /// Adopt an erased target; `None` unless it has exactly `N`
    /// color attachments, all in the render-format subset.
    #[must_use]
    pub fn try_from_erased(target: AnyRenderTarget<'d>) -> Option<Self> {
        let formats: [crate::types::RenderFormat; N] = target
            .formats()
            .iter()
            .map(|format| crate::types::RenderFormat::from_texture_format(*format))
            .collect::<Option<Vec<_>>>()?
            .try_into()
            .ok()?;
        Some(Self {
            attachments: AttachmentDesc::new(formats, target.depth_format(), target.sample_count()),
            target,
        })
    }

    /// The attachment descriptor of this target.
    #[must_use]
    pub const fn attachments(&self) -> &AttachmentDesc<N> {
        &self.attachments
    }

    /// Erase the attachment-count proof, keeping the brand.
    #[must_use]
    pub fn erase_count(self) -> AnyRenderTarget<'d> {
        self.target
    }

    /// The erased target, borrowed.
    #[must_use]
    pub const fn as_erased(&self) -> &AnyRenderTarget<'d> {
        &self.target
    }

    /// Check attachment compatibility against `pipeline` once and
    /// mint the identity-bound proof. Pass it in
    /// `RenderPassDesc::proof` to skip the format/sample/depth
    /// scan at `set_pipeline`.
    #[must_use]
    pub fn prove_pipeline<Sig: PipelineSignature<'d>>(
        &self,
        pipeline: &RenderPipeline<'d, N, Sig>,
    ) -> Option<PassProof<'d, N>> {
        self.attachments
            .accepts_pipeline(&pipeline.attachments)
            .then_some(PassProof {
                target_raw: self.target.raw(),
                pipeline_raw: pipeline.pipeline.raw(),
                _brand: Brand::new(),
            })
    }
}

#[cfg(feature = "graphics")]
impl<'d, const N: usize> std::ops::Deref for RenderTarget<'d, N> {
    type Target = AnyRenderTarget<'d>;
    fn deref(&self) -> &Self::Target {
        &self.target
    }
}

/// Scissor rectangle proven to fit one specific render target.
///
/// Minted by [`AnyRenderTarget::prove_scissor`], bound to that
/// target by identity; a proof for another target is rejected at
/// record time by one handle comparison instead of an extent scan.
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

/// Proof that one specific target and pipeline are attachment-
/// compatible, checked once by [`RenderTarget::prove_pipeline`].
///
/// Bound to both objects by identity; a proof for another pair is
/// rejected at record time by one handle comparison instead of the
/// full format/sample/depth scan. Carried in
/// `RenderPassDesc::proof`; there is no separate proven entry
/// point.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy)]
pub struct PassProof<'d, const N: usize> {
    pub(super) target_raw: RenderTargetHandle,
    pub(super) pipeline_raw: PipelineHandle,
    pub(super) _brand: Brand<'d>,
}

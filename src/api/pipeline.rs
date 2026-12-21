//! パイプラインとレンダーターゲット。既存実装を `Arc` で包み、記録済みコマンドが寿命を保持できるようにする。

use super::Result;
use super::encoder::Keepalive;
use super::resource::check_same_runtime;
#[cfg(feature = "graphics")]
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use crate::types::ResourceCategory;
#[cfg(feature = "graphics")]
use crate::types::{TextureFlags, TextureKind};
use std::sync::Arc;

/// [`Device::create_compute_pipeline`](super::Device::create_compute_pipeline) の記述子。
#[derive(Clone)]
pub struct ComputePipelineDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// `cs_main` を持つシェーダー。
    pub shader: &'a ShaderModule,
}

/// スロットごとの期待種別。`None` はリフレクションで判明しないスロットで、
/// `set_bindings` の種別検証を省く。
pub(super) type ExpectedCategories = Arc<[Option<ResourceCategory>]>;

/// シェーダーソースの `[ngpu_*]` 引数から期待種別を取り出す。バックエンドの
/// push-constant 種別抽出と同じ規則で、宣言順のスロットに対応する。
fn expected_categories(shader: &ShaderModule) -> ExpectedCategories {
    crate::slang::virtual_main::extract_push_constant_categories(shader.source()).into()
}

/// コンピュートパイプライン。複製は同一パイプラインへの参照。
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

/// レイトレーシングパイプライン。複製は同一パイプラインへの参照。
#[derive(Clone)]
pub struct RayTracingPipeline {
    runtime: Runtime,
    inner: Arc<crate::rt_pipeline::RayTracingPipeline>,
    /// 束縛スロットは raygen の署名で決まる。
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

/// [`Device::create_render_pipeline`](super::Device::create_render_pipeline) の記述子。
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipelineDesc<'a> {
    /// 頂点ステージ。
    pub vertex: &'a ShaderModule,
    /// フラグメントステージ。
    pub fragment: &'a ShaderModule,
    /// 頂点バッファレイアウト（空なら頂点バッファなし）。
    pub vertex_layout: crate::types::VertexBufferLayout,
    /// プリミティブトポロジ。
    pub topology: crate::types::PrimitiveTopology,
    /// カラー出力（1〜[`crate::types::MAX_COLOR_TARGETS`]）。`targets[i]` はパスのスロット `i` に対応する。
    pub targets: &'a [crate::types::ColorTargetState],
    /// 深度ステンシル状態。`None` で深度テストなし。
    pub depth_stencil: Option<crate::types::DepthStencilState>,
    /// ピクセルあたりのサンプル数。パスのレンダーターゲットと一致させる。
    pub sample_count: crate::types::SampleCount,
}

/// レンダーパイプライン。複製は同一パイプラインへの参照。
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

    /// 深度書き込みが有効か。深度アタッチメントの暗黙使用（書き込み／
    /// 読み取りのみ）の判定に使う。
    pub(super) fn depth_write_enabled(&self) -> bool {
        self.inner.depth_write_enabled()
    }

    pub(super) fn raw(&self) -> u64 {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

/// [`Device::create_mesh_pipeline`](super::Device::create_mesh_pipeline) の記述子。
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct MeshPipelineDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// `[ngpu_mesh]` / `mesh_main` モジュール。
    pub mesh: &'a ShaderModule,
    /// `[ngpu_fragment]` / `fs_main` モジュール。
    pub fragment: &'a ShaderModule,
    /// 任意の `[ngpu_amplification]` / `amp_main` モジュール。
    pub amplification: Option<&'a ShaderModule>,
    /// カラー出力形式。描画先スロット 0 と一致させる。
    pub target_format: crate::types::TextureFormat,
    /// 深度ステンシル状態。`None` で深度テストなし。
    pub depth_stencil: Option<crate::types::DepthStencilState>,
}

/// メッシュシェーダーパイプライン。複製は同一パイプラインへの参照。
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

    /// 深度書き込みが有効か。深度アタッチメントの暗黙使用（書き込み／
    /// 読み取りのみ）の判定に使う。
    pub(super) fn depth_write_enabled(&self) -> bool {
        self.inner.depth_write_enabled()
    }

    pub(super) fn raw(&self) -> u64 {
        self.inner.handle
    }

    pub(super) fn keepalive(&self) -> Keepalive {
        Arc::clone(&self.inner) as Keepalive
    }
}

/// [`Device::create_render_target`](super::Device::create_render_target) の記述子。
#[cfg(feature = "graphics")]
#[derive(Debug, Clone)]
pub struct RenderTargetDesc {
    /// 幅。
    pub width: u32,
    /// 高さ。
    pub height: u32,
    /// カラーアタッチメントの形式（1〜[`crate::types::MAX_COLOR_TARGETS`]）。
    pub color_formats: Vec<crate::types::TextureFormat>,
    /// 深度形式。`None` で深度バッファなし。
    pub depth: Option<crate::types::DepthFormat>,
    /// ピクセルあたりのサンプル数。2 以上ではパス終了時に [`RenderTarget::texture`] へ resolve する。
    ///
    /// `LoadOp::Load` はマルチサンプル側の内容を読むため、resolve 先への外部書き込みは反映しない。
    /// `StoreOp::Discard` はマルチサンプル側のみを破棄し、resolve は行う。
    pub sample_count: crate::types::SampleCount,
}

/// オフスクリーン描画先。複製は同一ターゲットへの参照。
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderTarget {
    inner: Arc<crate::render_target::RenderTarget>,
}

#[cfg(feature = "graphics")]
impl RenderTarget {
    pub(super) fn create(runtime: &Runtime, desc: &RenderTargetDesc) -> Result<Self> {
        let inner = crate::render_target::RenderTarget::new_with_depth(
            runtime,
            desc.width,
            desc.height,
            &desc.color_formats,
            desc.depth,
            desc.sample_count,
        )
        .map_err(crate::error::NgpuError::from_backend)?;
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

    /// 幅。
    #[must_use]
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// 高さ。
    #[must_use]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// カラーアタッチメント 0 の形式。
    #[must_use]
    pub fn format(&self) -> crate::types::TextureFormat {
        self.inner.format()
    }

    /// カラーアタッチメント数。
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

    /// 深度形式。`None` で深度バッファなし。バリア導出が深度アタッチメントの
    /// 暗黙使用を記録するか判定するために使う。
    pub(super) fn depth_format(&self) -> Option<crate::types::DepthFormat> {
        self.inner.depth_format()
    }

    /// カラーアタッチメント `index` のバックエンドテクスチャハンドル。
    /// バリア導出がアタッチメント書き込みを記録するために使う。
    pub(super) fn color_texture_raw(&self, index: u32) -> Option<u64> {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.inner.color_texture(index))
    }

    /// カラーアタッチメント `index` をコピーなしでサンプル可能なテクスチャとして返す。
    ///
    /// 返したテクスチャはレンダーターゲットが所有する資源を参照し、生存中はレンダーターゲットを保持する。
    /// 描画パスの完了後に `bindless_id(ResourceAccess::Read, 0)` で読める。
    ///
    /// # Errors
    /// `index` が範囲外、またはバックエンドが資源を公開しない場合。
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

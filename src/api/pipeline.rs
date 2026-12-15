//! パイプラインとレンダーターゲット。既存実装を `Arc` で包み、記録済みコマンドが寿命を保持できるようにする。

use super::Result;
use super::encoder::Keepalive;
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use std::sync::Arc;

/// [`Device::create_compute_pipeline`](super::Device::create_compute_pipeline) の記述子。
#[derive(Clone)]
pub struct ComputePipelineDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// `cs_main` を持つシェーダー。
    pub shader: &'a ShaderModule,
}

/// コンピュートパイプライン。複製は同一パイプラインへの参照。
#[derive(Clone)]
pub struct ComputePipeline {
    inner: Arc<crate::compute::ComputePipeline>,
}

impl ComputePipeline {
    pub(super) fn create(runtime: &Runtime, desc: &ComputePipelineDesc<'_>) -> Result<Self> {
        let inner = crate::compute::ComputePipeline::new_with_label(runtime, desc.shader, desc.label)?;
        Ok(Self { inner: Arc::new(inner) })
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
    inner: Arc<crate::rt_pipeline::RayTracingPipeline>,
}

impl RayTracingPipeline {
    pub(super) fn create(runtime: &Runtime, desc: &crate::rt_pipeline::RayTracingPipelineDesc<'_>) -> Result<Self> {
        let inner = crate::rt_pipeline::RayTracingPipeline::new(runtime, desc)?;
        Ok(Self { inner: Arc::new(inner) })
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
    /// 描画先のピクセル形式。
    pub target_format: crate::types::TextureFormat,
    /// 深度ステンシル状態。`None` で深度テストなし。
    pub depth_stencil: Option<crate::types::DepthStencilState>,
    /// ブレンド状態。`None` でフラグメント出力が描画先を置き換える。
    pub blend: Option<crate::types::BlendState>,
}

/// レンダーパイプライン。複製は同一パイプラインへの参照。
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct RenderPipeline {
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
            .target_format(desc.target_format)
            .depth_stencil(desc.depth_stencil.clone())
            .blend(desc.blend)
            .build()?;
        Ok(Self { inner: Arc::new(inner) })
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
    /// カラー形式。
    pub format: crate::types::TextureFormat,
    /// 深度形式。`None` で深度バッファなし。
    pub depth: Option<crate::types::DepthFormat>,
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
            desc.format,
            desc.depth,
        )?;
        Ok(Self { inner: Arc::new(inner) })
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

    /// カラー形式。
    #[must_use]
    pub fn format(&self) -> crate::types::TextureFormat {
        self.inner.format()
    }
}

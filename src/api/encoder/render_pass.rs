//! レンダーパスの記録。`Drop` でパスを確定し、エンコーダへ 1 つの描画セグメントとして追加する。

use super::CommandEncoder;
use crate::api::{BindlessId, Buffer, MeshPipeline, RenderPipeline, RenderTarget};
use crate::backend::{GraphCommand, RenderCommand};
use crate::types::{
    Color, ColorPassOps, IndexFormat, LoadOp, MAX_COLOR_TARGETS, SampleCount, StoreOp,
    TextureFormat,
};
use std::ops::Range;

/// レンダーパスのカラー出力 1 つ。`colors[i]` がパスのスロット `i`（パイプラインの `targets[i]`）に対応する。
pub struct ColorAttachment<'a> {
    /// 描画先。全アタッチメントで同一のレンダーターゲットでなければならない。
    pub target: &'a RenderTarget,
    /// レンダーターゲット内のアタッチメント番号。
    pub index: u32,
    /// ロード方法。
    pub load: LoadOp<Color>,
    /// ストア方法。
    pub store: StoreOp,
}

/// [`CommandEncoder::begin_render_pass`] の記述子。
pub struct RenderPassDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// カラー出力（1〜[`MAX_COLOR_TARGETS`]）。
    pub colors: &'a [ColorAttachment<'a>],
    /// 深度クリア値。`None` でクリアしない。
    pub depth_clear: Option<f32>,
}

/// レンダーパス。Drop で確定する。
pub struct RenderPass<'a> {
    encoder: &'a mut CommandEncoder,
    target: u64,
    colors: Vec<ColorPassOps>,
    slot_formats: Vec<TextureFormat>,
    sample_count: SampleCount,
    commands: Vec<RenderCommand>,
    pipeline_bound: bool,
    valid: bool,
}

/// 記述子を検証し、共有ターゲットのハンドルと各スロットの形式を返す。
fn validate_colors(colors: &[ColorAttachment<'_>]) -> Result<(u64, Vec<TextureFormat>), String> {
    let first = colors
        .first()
        .ok_or("render pass requires at least one color attachment")?;
    if colors.len() > MAX_COLOR_TARGETS {
        return Err(format!(
            "render pass supports at most {MAX_COLOR_TARGETS} color attachments"
        ));
    }
    let target = first.target.raw();
    let mut used = 0_u32;
    let mut formats = Vec::with_capacity(colors.len());
    for attachment in colors {
        if attachment.target.raw() != target {
            return Err("all color attachments must belong to one render target".to_owned());
        }
        let format = usize::try_from(attachment.index)
            .ok()
            .and_then(|index| attachment.target.formats().get(index).copied())
            .ok_or_else(|| format!("color attachment index {} out of range", attachment.index))?;
        let bit = 1_u32 << attachment.index;
        if used & bit != 0 {
            return Err(format!(
                "color attachment index {} used twice",
                attachment.index
            ));
        }
        used |= bit;
        formats.push(format);
    }
    Ok((target, formats))
}

impl CommandEncoder {
    /// レンダーパスを開始する。`RenderPass` の Drop でパスが確定する。
    pub fn begin_render_pass(&mut self, desc: &RenderPassDesc<'_>) -> RenderPass<'_> {
        tracing::trace!(label = ?desc.label, "begin render pass");
        for attachment in desc.colors {
            let outcome = attachment.target.check_runtime(&self.runtime);
            if !self.check(outcome) {
                break;
            }
        }
        let validated = validate_colors(desc.colors);
        let (target, slot_formats, valid) = match validated {
            Ok((target, formats)) => {
                if let Some(first) = desc.colors.first() {
                    self.hold(first.target.keepalive());
                }
                (target, formats, true)
            }
            Err(message) => {
                self.fail_validation(&message);
                (0, Vec::new(), false)
            }
        };
        let commands = desc
            .depth_clear
            .map(RenderCommand::ClearDepth)
            .into_iter()
            .collect();
        let colors = desc
            .colors
            .iter()
            .map(|attachment| ColorPassOps {
                index: attachment.index,
                load: attachment.load,
                store: attachment.store,
            })
            .collect();
        let sample_count = desc
            .colors
            .first()
            .map_or(SampleCount::X1, |first| first.target.sample_count());
        RenderPass {
            sample_count,
            encoder: self,
            target,
            colors,
            slot_formats,
            commands,
            pipeline_bound: false,
            valid,
        }
    }
}

impl RenderPass<'_> {
    fn require_pipeline(&mut self, operation: &str) -> bool {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation(&format!("{operation} before set_pipeline"));
        }
        self.pipeline_bound
    }

    fn count(&mut self, range: &Range<u32>, what: &str) -> Option<u32> {
        let count = range.end.checked_sub(range.start);
        if count.is_none() {
            self.encoder
                .fail_validation(&format!("{what} range is reversed"));
        }
        count
    }

    /// パイプラインを設定する。
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        let matches = pipeline.targets().len() == self.slot_formats.len()
            && pipeline
                .targets()
                .iter()
                .zip(&self.slot_formats)
                .all(|(target, format)| target.format == *format);
        if self.valid && pipeline.sample_count() != self.sample_count {
            self.encoder
                .fail_validation("pipeline sample count does not match the render target");
        }
        if self.valid && !matches {
            self.encoder
                .fail_validation("pipeline color targets do not match the pass color attachments");
        }
        self.encoder.hold(pipeline.keepalive());
        self.commands
            .push(RenderCommand::SetPipeline(pipeline.raw()));
        self.pipeline_bound = true;
    }

    /// メッシュシェーダーパイプラインを設定する。
    pub fn set_mesh_pipeline(&mut self, pipeline: &MeshPipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        if self.valid
            && self
                .slot_formats
                .first()
                .is_none_or(|format| *format != pipeline.target_format())
        {
            self.encoder
                .fail_validation("mesh pipeline target format does not match color attachment 0");
        }
        self.encoder.hold(pipeline.keepalive());
        self.commands
            .push(RenderCommand::SetMeshPipeline(pipeline.raw()));
        self.pipeline_bound = true;
    }

    /// メッシュタスクを描画する。
    pub fn draw_mesh_tasks(&mut self, x: u32, y: u32, z: u32) {
        if !self.require_pipeline("draw_mesh_tasks") {
            return;
        }
        self.commands.push(RenderCommand::DispatchMesh { x, y, z });
    }

    /// push constants（user words）を設定する。空スライスは何も記録しない。
    pub fn set_push_constants(&mut self, words: &[u32]) {
        if !self.require_pipeline("set_push_constants") {
            return;
        }
        self.bind(&[], words);
    }

    /// リソースと user words を設定する。`resources` はシェーダ宣言順のスロットに対応する。
    pub fn set_bindings(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.require_pipeline("set_bindings") {
            return;
        }
        self.bind(resources, words);
    }

    fn bind(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !resources.is_empty() || !words.is_empty() {
            self.commands.push(RenderCommand::BindResourcesRaw {
                indices: resources.iter().map(|id| id.get()).collect(),
                user: words.to_vec(),
                frame_table_base: 0,
            });
        }
    }

    /// 頂点バッファを設定する。
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &Buffer, offset: u64) {
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 0);
        if !self.encoder.check(in_range) {
            return;
        }
        self.encoder.hold(buffer.keepalive());
        self.commands.push(RenderCommand::SetVertexBuffer {
            slot,
            buffer: buffer.raw(),
            offset,
        });
    }

    /// インデックスバッファを設定する。
    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) {
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 0);
        if !self.encoder.check(in_range) {
            return;
        }
        self.encoder.hold(buffer.keepalive());
        self.commands.push(RenderCommand::SetIndexBuffer {
            buffer: buffer.raw(),
            offset,
            format,
        });
    }

    /// 非インデックス描画。
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        if !self.require_pipeline("draw") {
            return;
        }
        if let (Some(vertex_count), Some(instance_count)) = (
            self.count(&vertices, "vertex"),
            self.count(&instances, "instance"),
        ) {
            self.commands.push(RenderCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex: vertices.start,
                first_instance: instances.start,
            });
        }
    }

    /// インデックス描画。
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        if !self.require_pipeline("draw_indexed") {
            return;
        }
        if let (Some(index_count), Some(instance_count)) = (
            self.count(&indices, "index"),
            self.count(&instances, "instance"),
        ) {
            self.commands.push(RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index: indices.start,
                base_vertex,
                first_instance: instances.start,
            });
        }
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        if !self.valid {
            return;
        }
        let commands = std::mem::take(&mut self.commands);
        self.encoder.commands.push(GraphCommand::Render {
            target: self.target,
            colors: std::mem::take(&mut self.colors),
            commands,
        });
    }
}

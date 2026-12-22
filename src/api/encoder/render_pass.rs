//! レンダーパスの記録。`Drop` でパスを確定し、エンコーダへ 1 つの描画セグメントとして追加する。

use super::{Access, CommandEncoder, ResourceUse, Stage, Usage};
use crate::api::{BindlessId, Buffer, MeshPipeline, RenderPipeline, RenderTarget};
use crate::backend::{DeclaredUse, GpuCommand, GraphCommand, RenderCommand};
use crate::types::{
    Color, ColorPassOps, IndexFormat, LoadOp, MAX_COLOR_TARGETS, ResourceCategory, SampleCount,
    StoreOp, TextureFormat,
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

bitflags::bitflags! {
    /// レンダーパスの内部状態フラグ。
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    struct RenderPassState: u8 {
        /// ターゲットに深度バッファがある。提出時のバリア導出が深度
        /// アタッチメントの暗黙使用として記録する。
        const HAS_DEPTH = 1 << 0;
        /// 深度クリアするか（`depth_clear` が `Some`）。クリアは書き込み。
        const DEPTH_CLEAR = 1 << 1;
        /// 深度書き込み有効なパイプラインが 1 つでも束縛された。
        const DEPTH_WRITE = 1 << 2;
        /// パイプラインが束縛済み。
        const PIPELINE_BOUND = 1 << 3;
        /// 記述子検証に成功した。
        const VALID = 1 << 4;
    }
}

/// レンダーパス。Drop で確定する。
pub struct RenderPass<'a> {
    encoder: &'a mut CommandEncoder,
    target: u64,
    colors: Vec<ColorPassOps>,
    /// カラーアタッチメントのテクスチャハンドル（`colors` と同順）。
    /// 提出時のバリア導出がアタッチメント書き込みとして記録する。
    attachments: Vec<u64>,
    state: RenderPassState,
    slot_formats: Vec<TextureFormat>,
    sample_count: SampleCount,
    commands: Vec<RenderCommand>,
    /// 次の描画で消費される宣言使用。
    staged_uses: Vec<DeclaredUse>,
    /// 描画で消費済みの宣言使用。Drop でパス開始前のマーカーとして出す。
    declared_uses: Vec<DeclaredUse>,
    /// 現在のパイプラインのスロットごとの期待種別。
    expected: Vec<Option<ResourceCategory>>,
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
        let (target, slot_formats, attachments, valid) = match validated {
            Ok((target, formats)) => {
                if let Some(first) = desc.colors.first() {
                    self.hold(first.target.keepalive());
                }
                // アタッチメント書き込みをバリア導出へ渡すため、テクスチャ
                // ハンドルを解決しておく。解決できないアタッチメントがあると
                // 後続の宣言読み取りへバリアを導出できないので検証エラーにする。
                let attachments: Option<Vec<u64>> = desc
                    .colors
                    .iter()
                    .map(|attachment| attachment.target.color_texture_raw(attachment.index))
                    .collect();
                if let Some(attachments) = attachments {
                    (target, formats, attachments, true)
                } else {
                    self.fail_validation(
                        "render target color attachment has no texture for barrier tracking",
                    );
                    (target, formats, Vec::new(), false)
                }
            }
            Err(message) => {
                self.fail_validation(&message);
                (0, Vec::new(), Vec::new(), false)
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
        // 深度バッファはターゲットに属し、パスでは常にアタッチされる
        // （ロードはクリア／既存内容、ストアは常に Store）。
        let mut state = RenderPassState::empty();
        state.set(
            RenderPassState::HAS_DEPTH,
            desc.colors
                .first()
                .is_some_and(|first| first.target.depth_format().is_some()),
        );
        state.set(RenderPassState::DEPTH_CLEAR, desc.depth_clear.is_some());
        state.set(RenderPassState::VALID, valid);
        RenderPass {
            sample_count,
            encoder: self,
            target,
            colors,
            attachments,
            state,
            slot_formats,
            commands,
            staged_uses: Vec::new(),
            declared_uses: Vec::new(),
            expected: Vec::new(),
        }
    }
}

impl RenderPass<'_> {
    /// 次の描画が触る資源を宣言する。
    ///
    /// 提出時にキューが必要なバリアを導出してパス開始前に挿入する。
    /// 宣言は次の描画（[`Self::draw`] / [`Self::draw_indexed`] /
    /// [`Self::draw_mesh_tasks`]）で消費され、消費されずにパスが終わると
    /// [`CommandEncoder::finish`] で検証エラーになる。パス内の全宣言は
    /// パス開始前へ繰り上げられ、同一資源は和集合として扱われるため、
    /// パス内の描画同士のハザードはバリアで解消できない（パスを分けること）。
    /// カラーアタッチメント自体は宣言不要（アタッチメント書き込みとして
    /// 自動で記録され、後続パス／ディスパッチの宣言読み取りへバリアが導出される）。
    /// 深度アタッチメントも同様に自動で記録される（クリア／深度書き込みで
    /// 書き込み、ロード＋深度テストのみで読み取り）。
    /// 自パスのアタッチメントをサンプリング／ストレージとして宣言する
    /// フィードバックループは [`CommandEncoder::finish`] で検証エラーになる。
    ///
    /// 段はグラフィックスシェーダ（頂点／フラグメント／メッシュ）として
    /// 解決される。テクスチャ読み取りはサンプリング、書き込みはストレージ、
    /// バッファ読み取りはストレージ／ユニフォームとして補完される。
    /// 頂点／インデックスバッファを宣言する場合は
    /// `Access::READ | Access::VERTEX_FETCH` のように種別を指定すること。
    pub fn declare_uses(&mut self, uses: &[ResourceUse<'_>]) {
        // フィードバックループ: 自パスのカラーアタッチメントをシェーダから
        // 読む／書く宣言は弾く。種別未指定の読み取りはサンプリング、書き込みは
        // ストレージへ解決されるためどちらも対象。`ATTACHMENT` 種別の宣言は
        // パス開始前のバリア導出用として許す。深度アタッチメントはテクスチャ
        // として露出していないためここでは宣言できず、提出時の導出と mock
        // 検証が同じ判定を持つ。
        for declared in uses {
            if let ResourceUse::Texture { texture, access } = *declared
                && self.attachments.contains(&texture.raw())
                && ((access & Access::KIND).is_empty()
                    || access.intersects(Access::SAMPLED | Access::STORAGE))
            {
                self.encoder.fail_validation(
                    "render pass declares a sampled/storage use of its own color attachment (feedback loop)",
                );
                return;
            }
        }
        let staged = &mut self.staged_uses;
        self.encoder.stage_declared_uses_into(
            staged,
            uses,
            Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
        );
    }

    /// 積まれた宣言使用を描画で消費する。
    fn consume_declared_uses(&mut self) {
        self.declared_uses.append(&mut self.staged_uses);
    }

    fn require_pipeline(&mut self, operation: &str) -> bool {
        if !self.state.contains(RenderPassState::PIPELINE_BOUND) {
            self.encoder
                .fail_validation(&format!("{operation} before set_pipeline"));
        }
        self.state.contains(RenderPassState::PIPELINE_BOUND)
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
        if self.state.contains(RenderPassState::VALID)
            && pipeline.sample_count() != self.sample_count
        {
            self.encoder
                .fail_validation("pipeline sample count does not match the render target");
        }
        if self.state.contains(RenderPassState::VALID) && !matches {
            self.encoder
                .fail_validation("pipeline color targets do not match the pass color attachments");
        }
        self.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.commands
            .push(RenderCommand::SetPipeline(pipeline.raw()));
        self.state.insert(RenderPassState::PIPELINE_BOUND);
        self.expected = pipeline.interface().resources.categories();
    }

    /// メッシュシェーダーパイプラインを設定する。
    pub fn set_mesh_pipeline(&mut self, pipeline: &MeshPipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        if self.state.contains(RenderPassState::VALID)
            && self
                .slot_formats
                .first()
                .is_none_or(|format| *format != pipeline.target_format())
        {
            self.encoder
                .fail_validation("mesh pipeline target format does not match color attachment 0");
        }
        self.encoder.hold(pipeline.keepalive());
        if pipeline.depth_write_enabled() {
            self.state.insert(RenderPassState::DEPTH_WRITE);
        }
        self.commands
            .push(RenderCommand::SetMeshPipeline(pipeline.raw()));
        self.state.insert(RenderPassState::PIPELINE_BOUND);
        self.expected = pipeline.interface().resources.categories();
    }

    /// メッシュタスクを描画する。
    pub fn draw_mesh_tasks(&mut self, x: u32, y: u32, z: u32) {
        if !self.require_pipeline("draw_mesh_tasks") {
            return;
        }
        self.consume_declared_uses();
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
    ///
    /// 別デバイスで発行された ID、スロットの種別と合わない ID、失効した
    /// サーフェス画像の ID は検証エラーになり、[`CommandEncoder::finish`]
    /// で返る。
    ///
    /// [`CommandEncoder::finish`]: super::CommandEncoder::finish
    pub fn set_bindings(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.require_pipeline("set_bindings") {
            return;
        }
        self.bind(resources, words);
    }

    fn bind(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.encoder.validate_bindings(resources, &self.expected) {
            return;
        }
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
            self.consume_declared_uses();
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
            self.consume_declared_uses();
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
        if !self.staged_uses.is_empty() {
            self.encoder
                .fail_validation("declared uses were not consumed by a draw");
        }
        if !self.state.contains(RenderPassState::VALID) {
            return;
        }
        // 宣言使用はパス開始前のマーカーとして出し、提出時の導出バリアが
        // パス開始前に置かれるようにする。
        if !self.declared_uses.is_empty() {
            let uses = std::mem::take(&mut self.declared_uses);
            self.encoder
                .commands
                .push(GraphCommand::Compute(GpuCommand::DeclaredUses(uses)));
        }
        let commands = std::mem::take(&mut self.commands);
        // 深度ストアは常に Store。クリアか深度書き込みがあれば書き込み、
        // ロード＋深度テストのみなら読み取りとして記録する。
        let depth_attachment = self.state.contains(RenderPassState::HAS_DEPTH).then_some(
            if self
                .state
                .intersects(RenderPassState::DEPTH_CLEAR | RenderPassState::DEPTH_WRITE)
            {
                Usage::DEPTH_ATTACHMENT_WRITE
            } else {
                Usage::DEPTH_ATTACHMENT_READ
            },
        );
        self.encoder.commands.push(GraphCommand::Render {
            target: self.target,
            colors: std::mem::take(&mut self.colors),
            attachments: std::mem::take(&mut self.attachments),
            depth_attachment,
            commands,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Access, Usage};
    use super::*;
    use crate::api::{
        ComputePipeline, ComputePipelineDesc, Device, Queue, RenderPipelineDesc, RenderTargetDesc,
        Result, ShaderDesc, Texture, TextureDesc,
    };
    use crate::backend::BarrierResource;
    use crate::types::{
        Color, ColorTargetState, DepthFormat, DepthStencilState, PrimitiveTopology, ResourceAccess,
        SampleCount, TextureFlags, TextureFormat, TextureKind, VertexBufferLayout,
    };

    struct Fixture {
        device: Device,
        queue: Queue,
        target: RenderTarget,
        render_pipeline: RenderPipeline,
        compute_pipeline: ComputePipeline,
    }

    fn make_fixture() -> Result<Fixture> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let target = device.create_render_target(&RenderTargetDesc {
            width: 8,
            height: 8,
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth: None,
            sample_count: SampleCount::X1,
        })?;
        let shader = device.create_shader(&ShaderDesc {
            label: None,
            source: crate::shaders::TRIANGLE,
            gpu_types: &[],
        })?;
        let render_pipeline = device.create_render_pipeline(&RenderPipelineDesc {
            vertex: &shader,
            fragment: &shader,
            vertex_layout: VertexBufferLayout::empty(),
            topology: PrimitiveTopology::TriangleList,
            targets: &[ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                ..Default::default()
            }],
            depth_stencil: None,
            sample_count: SampleCount::X1,
        })?;
        // 束縛するサンプリング ID の種別（Texture）と一致するパイプライン。
        // 以前はミップ生成（StorageImage x2）を流用していたが、種別検証で
        // 弾かれるようになったため、意図どおりサンプリング読み取りにする。
        let compute_shader = device.create_shader(&ShaderDesc {
            label: None,
            source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                     void cs_main(Interpolated<float4> tex, ThreadId id) {}",
            gpu_types: &[],
        })?;
        let compute_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: None,
            shader: &compute_shader,
        })?;
        Ok(Fixture {
            device,
            queue,
            target,
            render_pipeline,
            compute_pipeline,
        })
    }

    fn texture(device: &Device) -> Result<Texture> {
        device.create_texture(&TextureDesc {
            label: None,
            width: 8,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::empty(),
            mip_levels: 1,
        })
    }

    impl Fixture {
        /// 描画 1 回のレンダーパスを記録する。`declared` があれば宣言し、
        /// `bound` があればサンプリング束縛する。
        fn record_draw(
            &self,
            encoder: &mut CommandEncoder,
            declared: Option<&Texture>,
            bound: Option<&Texture>,
        ) {
            let colors = [ColorAttachment {
                target: &self.target,
                index: 0,
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            }];
            let desc = RenderPassDesc {
                label: None,
                colors: &colors,
                depth_clear: None,
            };
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&self.render_pipeline);
            if let Some(texture) = declared {
                pass.declare_uses(&[ResourceUse::texture(texture, Access::Read)]);
            }
            if let Some(texture) = bound {
                let id = texture
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("sampled bindless id");
                pass.set_bindings(&[id], &[]);
            }
            pass.draw(0..3, 0..1);
        }

        fn record_dispatch(
            &self,
            encoder: &mut CommandEncoder,
            declared: Option<(&Texture, Access)>,
            bound: Option<&Texture>,
        ) {
            let mut pass = encoder.begin_compute_pass(None);
            pass.set_pipeline(&self.compute_pipeline);
            if let Some((texture, access)) = declared {
                pass.declare_uses(&[ResourceUse::texture(texture, access)]);
            }
            if let Some(texture) = bound {
                let id = texture
                    .bindless_id(ResourceAccess::Read, 0)
                    .expect("sampled bindless id");
                pass.set_bindings(&[id], &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    #[test]
    fn declare_uses_emits_marker_before_segment_with_attachments() -> Result<()> {
        let fixture = make_fixture()?;
        let sampled = texture(&fixture.device)?;
        let attachment = fixture.target.texture(0)?;

        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
        let recorded = encoder.finish()?;
        assert!(matches!(
            recorded.commands.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::DeclaredUses(uses)),
                GraphCommand::Render { attachments, .. },
            ] if uses.len() == 1
                && uses[0].resource == BarrierResource::Texture(sampled.raw())
                && uses[0].usage
                    == (Usage {
                        access: Access::READ | Access::SAMPLED,
                        stage: Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
                    })
                && attachments.as_slice() == [attachment.raw()]
        ));

        // 消費されない宣言は finish でエラー。
        let mut encoder = fixture.device.create_command_encoder(None);
        {
            let colors = [ColorAttachment {
                target: &fixture.target,
                index: 0,
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            }];
            let desc = RenderPassDesc {
                label: None,
                colors: &colors,
                depth_clear: None,
            };
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&fixture.render_pipeline);
            pass.declare_uses(&[ResourceUse::texture(&sampled, Access::Read)]);
        }
        assert!(encoder.finish().is_err());
        Ok(())
    }

    #[test]
    fn submit_render_then_compute_sampled_read_derives_barrier() -> Result<()> {
        let fixture = make_fixture()?;
        let attachment = fixture.target.texture(0)?;

        // アタッチメント書き込みの後、明示バリアなしで宣言読み取りできる。
        // mock のバリア検証が導出済みストリームを受け付けることまで含む。
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, None, None);
        fixture.record_dispatch(
            &mut encoder,
            Some((&attachment, Access::READ | Access::SAMPLED)),
            Some(&attachment),
        );
        fixture.queue.submit([encoder.finish()?])?;
        Ok(())
    }

    #[test]
    fn submit_compute_write_then_render_declared_read_derives_barrier() -> Result<()> {
        let fixture = make_fixture()?;
        let sampled = texture(&fixture.device)?;

        // コンピュート書き込み -> レンダー宣言読み取り -> コンピュート
        // 宣言読み取り（読み取り -> 読み取りはバリア不要）を通しで提出する。
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_dispatch(&mut encoder, Some((&sampled, Access::Write)), None);
        fixture.record_draw(&mut encoder, Some(&sampled), Some(&sampled));
        fixture.record_dispatch(
            &mut encoder,
            Some((&sampled, Access::READ | Access::SAMPLED)),
            Some(&sampled),
        );
        fixture.queue.submit([encoder.finish()?])?;
        Ok(())
    }

    #[test]
    fn submit_missing_declaration_is_rejected_by_mock_validation() -> Result<()> {
        // レンダー -> コンピュート: 宣言もバリアもなくアタッチメントを
        // サンプリング束縛すると mock 検証が弾く。
        let fixture = make_fixture()?;
        let attachment = fixture.target.texture(0)?;
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_draw(&mut encoder, None, None);
        fixture.record_dispatch(&mut encoder, None, Some(&attachment));
        assert!(fixture.queue.submit([encoder.finish()?]).is_err());

        // コンピュート書き込み -> レンダー: 宣言なく束縛した描画も弾く。
        let fixture = make_fixture()?;
        let sampled = texture(&fixture.device)?;
        let mut encoder = fixture.device.create_command_encoder(None);
        fixture.record_dispatch(&mut encoder, Some((&sampled, Access::Write)), None);
        fixture.record_draw(&mut encoder, None, Some(&sampled));
        assert!(fixture.queue.submit([encoder.finish()?]).is_err());
        Ok(())
    }

    /// 深度付きターゲットと、深度書き込み有効／無効のパイプライン。
    fn depth_fixture() -> Result<(Device, Queue, RenderTarget, RenderPipeline, RenderPipeline)> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let target = device.create_render_target(&RenderTargetDesc {
            width: 8,
            height: 8,
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth: Some(DepthFormat::Depth32Float),
            sample_count: SampleCount::X1,
        })?;
        let shader = device.create_shader(&ShaderDesc {
            label: None,
            source: crate::shaders::TRIANGLE,
            gpu_types: &[],
        })?;
        let pipeline = |depth_write_enabled: bool| {
            device.create_render_pipeline(&RenderPipelineDesc {
                vertex: &shader,
                fragment: &shader,
                vertex_layout: VertexBufferLayout::empty(),
                topology: PrimitiveTopology::TriangleList,
                targets: &[ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    ..Default::default()
                }],
                depth_stencil: Some(DepthStencilState {
                    format: DepthFormat::Depth32Float,
                    depth_write_enabled,
                    ..Default::default()
                }),
                sample_count: SampleCount::X1,
            })
        };
        let writing = pipeline(true)?;
        let read_only = pipeline(false)?;
        Ok((device, queue, target, writing, read_only))
    }

    fn record_depth_pass(
        device: &Device,
        target: &RenderTarget,
        pipeline: &RenderPipeline,
        depth_clear: Option<f32>,
    ) -> Result<Option<Usage>> {
        let colors = [ColorAttachment {
            target,
            index: 0,
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        }];
        let desc = RenderPassDesc {
            label: None,
            colors: &colors,
            depth_clear,
        };
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
        }
        let recorded = encoder.finish()?;
        match recorded.commands.as_slice() {
            [
                GraphCommand::Render {
                    depth_attachment, ..
                },
            ] => Ok(*depth_attachment),
            other => panic!("expected one render segment, got {other:?}"),
        }
    }

    #[test]
    fn depth_attachment_usage_follows_clear_and_depth_write() -> Result<()> {
        let (device, _queue, target, writing, read_only) = depth_fixture()?;
        // クリア＋深度書き込み、ロード＋深度書き込み、クリアのみは書き込み。
        assert_eq!(
            record_depth_pass(&device, &target, &writing, Some(1.0))?,
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        assert_eq!(
            record_depth_pass(&device, &target, &writing, None)?,
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        assert_eq!(
            record_depth_pass(&device, &target, &read_only, Some(1.0))?,
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        // ロード＋深度テストのみは読み取り。
        assert_eq!(
            record_depth_pass(&device, &target, &read_only, None)?,
            Some(Usage::DEPTH_ATTACHMENT_READ)
        );
        // 深度なしターゲットでは記録しない。
        let fixture = make_fixture()?;
        assert_eq!(
            record_depth_pass(
                &fixture.device,
                &fixture.target,
                &fixture.render_pipeline,
                Some(1.0)
            )?,
            None
        );
        Ok(())
    }

    #[test]
    fn submit_depth_pass_tracks_and_forgets_on_target_drop() -> Result<()> {
        let (device, queue, target, writing, _read_only) = depth_fixture()?;
        let depth = BarrierResource::DepthAttachment(target.raw());
        let colors = [ColorAttachment {
            target: &target,
            index: 0,
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        }];
        let desc = RenderPassDesc {
            label: None,
            colors: &colors,
            depth_clear: Some(1.0),
        };
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&writing);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()?])?;
        assert_eq!(
            queue.context().lock_usage_tracker().synced_usage(&depth),
            Some(Usage::DEPTH_ATTACHMENT_WRITE)
        );
        drop(target);
        assert_eq!(
            queue.context().lock_usage_tracker().synced_usage(&depth),
            None,
            "target drop must forget the depth attachment usage"
        );
        Ok(())
    }

    #[test]
    fn declare_own_color_attachment_sampled_is_feedback_loop() -> Result<()> {
        let fixture = make_fixture()?;
        let attachment = fixture.target.texture(0)?;
        let colors = [ColorAttachment {
            target: &fixture.target,
            index: 0,
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        }];
        let desc = RenderPassDesc {
            label: None,
            colors: &colors,
            depth_clear: None,
        };
        let mut encoder = fixture.device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_render_pass(&desc);
            pass.set_pipeline(&fixture.render_pipeline);
            pass.declare_uses(&[ResourceUse::texture(&attachment, Access::Read)]);
            pass.draw(0..3, 0..1);
        }
        assert!(encoder.finish().is_err());
        Ok(())
    }
}

//! 順序保存のコマンド記録。解析・ハッシュ・バリア推論は行わない。
//!
//! 不正な記録（範囲外・パイプライン未設定など）は最初の 1 件を保持し、
//! [`CommandEncoder::finish`] で返す。

use super::Result;
use super::frame::FrameSlice;
use super::pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
use super::resource::{BindlessId, Buffer, Texture, TextureDataLayout, TextureLease};
use crate::backend::{BarrierResource, GpuCommand, GraphCommand, TextureRegion};
pub use crate::barrier::{Access, Stage, Usage};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::types::{ResourceAccess, TextureKind};
use crate::use_stamp::StampGuard;
use std::any::Any;
use std::sync::{Arc, OnceLock};

mod accel;
#[cfg(feature = "graphics")]
mod render_pass;

pub use accel::AccelBuild;
#[cfg(feature = "graphics")]
pub use render_pass::{ColorAttachment, RenderPass, RenderPassDesc};

/// 記録済みコマンドが参照する資源を提出まで生存させる所有権。
pub(super) type Keepalive = Arc<dyn Any + Send + Sync>;

/// 明示的リソースバリア。
pub enum ResourceBarrier<'a> {
    /// バッファ。
    Buffer {
        /// 対象。
        buffer: &'a Buffer,
        /// 直前の使用。
        before: Usage,
        /// 直後の使用。
        after: Usage,
    },
    /// テクスチャ。
    Texture {
        /// 対象。
        texture: &'a Texture,
        /// 直前の使用。
        before: Usage,
        /// 直後の使用。
        after: Usage,
    },
}

/// テクスチャ間コピーの矩形。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureCopyRegion {
    /// コピー元の左端。
    pub src_x: u32,
    /// コピー元の上端。
    pub src_y: u32,
    /// コピー先の左端。
    pub dst_x: u32,
    /// コピー先の上端。
    pub dst_y: u32,
    /// 幅。
    pub width: u32,
    /// 高さ。
    pub height: u32,
}

/// コマンドエンコーダ。[`Self::finish`] で [`CommandBuffer`] になる。
pub struct CommandEncoder {
    runtime: Runtime,
    commands: Vec<GraphCommand>,
    keepalive: Vec<Keepalive>,
    leases: Vec<Arc<TextureLease>>,
    stamps: Vec<StampGuard>,
    error: Option<NgpuError>,
    mip_pipeline: Arc<OnceLock<ComputePipeline>>,
}

/// 提出可能な記録済みコマンド。
pub struct CommandBuffer {
    pub(super) runtime: Runtime,
    pub(super) commands: Vec<GraphCommand>,
    pub(super) leases: Vec<Arc<TextureLease>>,
    pub(super) stamps: Vec<StampGuard>,
    _keepalive: Vec<Keepalive>,
}

impl CommandEncoder {
    pub(super) fn new(
        runtime: &Runtime,
        label: Option<&str>,
        mip_pipeline: Arc<OnceLock<ComputePipeline>>,
    ) -> Self {
        tracing::trace!(?label, "begin command encoder");
        Self {
            runtime: runtime.clone(),
            commands: Vec::new(),
            keepalive: Vec::new(),
            leases: Vec::new(),
            stamps: Vec::new(),
            error: None,
            mip_pipeline,
        }
    }

    fn push(&mut self, command: GpuCommand) {
        self.commands.push(GraphCommand::Compute(command));
    }

    fn hold(&mut self, resource: Keepalive) {
        self.keepalive.push(resource);
    }

    fn check(&mut self, outcome: Result<()>) -> bool {
        match outcome {
            Ok(()) => true,
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    fn fail(&mut self, error: NgpuError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    fn fail_validation(&mut self, message: &str) {
        self.fail(NgpuError::Validation(message.to_owned()));
    }

    pub(super) fn check_buffer(&mut self, buffer: &Buffer) -> bool {
        let outcome = buffer.check_runtime(&self.runtime);
        self.check(outcome)
    }

    pub(super) fn check_texture(&mut self, texture: &Texture) -> bool {
        let outcome = texture.check_runtime(&self.runtime);
        if !self.check(outcome) {
            return false;
        }
        if let Some(lease) = texture.lease()
            && !self.leases.iter().any(|held| Arc::ptr_eq(held, &lease))
        {
            self.leases.push(lease);
        }
        if let Some(guard) = texture.stamp_guard() {
            self.add_stamp(guard);
        }
        true
    }

    fn add_stamp(&mut self, guard: StampGuard) {
        if !self.stamps.iter().any(|held| held.same_stamp(&guard)) {
            self.stamps.push(guard);
        }
    }

    /// フレーム領域をこの記録で参照することを宣言する。
    ///
    /// 宣言した記録は、提出の完了まで（提出も破棄もされない間も）フレーム領域の再利用を
    /// 抑止する。宣言のない参照は保護されない。
    pub fn use_frame_slice(&mut self, slice: &FrameSlice<'_>) {
        if self.check_buffer(slice.buffer()) {
            self.hold(slice.buffer().keepalive());
            self.add_stamp(slice.stamp_guard());
        }
    }

    fn bind(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !resources.is_empty() || !words.is_empty() {
            self.push(GpuCommand::BindResourcesRaw {
                indices: resources.iter().map(|id| id.get()).collect(),
                user: words.to_vec(),
                frame_table_base: 0,
            });
        }
    }

    /// コンピュートパスを開始する。
    pub fn begin_compute_pass(&mut self, label: Option<&str>) -> ComputePass<'_> {
        tracing::trace!(?label, "begin compute pass");
        ComputePass {
            encoder: self,
            pipeline_bound: false,
        }
    }

    /// レイトレーシングパスを開始する。
    pub fn begin_ray_tracing_pass(&mut self, label: Option<&str>) -> RayTracingPass<'_> {
        tracing::trace!(?label, "begin ray tracing pass");
        RayTracingPass {
            encoder: self,
            pipeline_bound: false,
        }
    }

    /// 明示的バリアを挿入する。
    pub fn barrier(&mut self, barriers: &[ResourceBarrier<'_>]) {
        if barriers.is_empty() {
            return;
        }
        for barrier in barriers {
            let valid = match barrier {
                ResourceBarrier::Buffer { buffer, .. } => self.check_buffer(buffer),
                ResourceBarrier::Texture { texture, .. } => self.check_texture(texture),
            };
            if !valid {
                return;
            }
        }
        let lowered = barriers
            .iter()
            .map(|barrier| self.lower_barrier(barrier))
            .collect();
        self.push(GpuCommand::ResourceBarrier(lowered));
    }

    fn lower_barrier(&mut self, barrier: &ResourceBarrier<'_>) -> crate::backend::ResourceBarrier {
        let (resource, keepalive, before, after) = match *barrier {
            ResourceBarrier::Buffer {
                buffer,
                before,
                after,
            } => (
                BarrierResource::Buffer(buffer.raw()),
                buffer.keepalive(),
                before,
                after,
            ),
            ResourceBarrier::Texture {
                texture,
                before,
                after,
            } => (
                BarrierResource::Texture(texture.raw()),
                texture.keepalive(),
                before,
                after,
            ),
        };
        self.hold(keepalive);
        crate::backend::ResourceBarrier {
            resource,
            before,
            after,
        }
    }

    /// バッファ間コピー。
    pub fn copy_buffer_to_buffer(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        dst: &Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        if !self.check_buffer(src) || !self.check_buffer(dst) {
            return;
        }
        let in_range = src
            .check_range(src_offset, size)
            .and_then(|()| dst.check_range(dst_offset, size));
        if !self.check(in_range) {
            return;
        }
        if size == 0 {
            self.fail_validation("copy_buffer_to_buffer size must be non-zero");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.raw(),
            src_offset,
            dst: dst.raw(),
            dst_offset,
            size,
        });
    }

    /// 密詰めバッファからテクスチャ矩形へコピー。
    pub fn copy_buffer_to_texture(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        dst: &Texture,
        region: &TextureDataLayout,
    ) {
        if !self.check_buffer(src) || !self.check_texture(dst) {
            return;
        }
        let valid = dst
            .check_region(region)
            .and_then(|()| src.check_range(src_offset, dst.region_bytes(region)));
        if !self.check(valid) {
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyBufferToTexture {
            src: src.raw(),
            src_offset,
            src_row_pitch: 0,
            dst: dst.raw(),
            region: region.into(),
        });
    }

    /// テクスチャ間コピー。同一テクスチャ内コピーは不可。
    pub fn copy_texture_to_texture(
        &mut self,
        src: &Texture,
        dst: &Texture,
        region: &TextureCopyRegion,
    ) {
        if !self.check_texture(src) || !self.check_texture(dst) {
            return;
        }
        let src_rect = TextureDataLayout {
            mip_level: 0,
            x: region.src_x,
            y: region.src_y,
            width: region.width,
            height: region.height,
        };
        let dst_rect = TextureDataLayout {
            mip_level: 0,
            x: region.dst_x,
            y: region.dst_y,
            width: region.width,
            height: region.height,
        };
        let valid = src
            .check_region(&src_rect)
            .and_then(|()| dst.check_region(&dst_rect));
        if !self.check(valid) {
            return;
        }
        if src.raw() == dst.raw() {
            self.fail_validation("copy_texture_to_texture requires distinct textures");
            return;
        }
        if src.format() != dst.format() {
            self.fail_validation("copy_texture_to_texture requires equal formats");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyTextureRegion {
            src: src.raw(),
            src_region: TextureRegion::base_level(
                region.src_x,
                region.src_y,
                region.width,
                region.height,
            ),
            dst: dst.raw(),
            dst_region: TextureRegion::base_level(
                region.dst_x,
                region.dst_y,
                region.width,
                region.height,
            ),
        });
    }

    /// ミップ 0 から全段を 2×2 ボックス平均で生成する。Slang の compute で 3 バックエンド共通。
    ///
    /// 対象は `Direct` / `DirectInterpolated`（段ごとの UAV を使う）。段間に自動でバリアを入れる。
    /// 奇数寸法の端は最終画素へクランプする。生成後に読む側は、自身でバリアを挿入すること。
    pub fn generate_mipmaps(&mut self, texture: &Texture) {
        if !self.check_texture(texture) {
            return;
        }
        if !matches!(
            texture.kind(),
            TextureKind::Direct | TextureKind::DirectInterpolated
        ) {
            self.fail_validation(
                "generate_mipmaps requires a Direct or DirectInterpolated texture",
            );
            return;
        }
        if texture.mip_levels() < 2 {
            return;
        }
        let pipeline = match self.mip_pipeline() {
            Ok(pipeline) => pipeline,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        self.hold(texture.keepalive());
        let compute = |access| Usage {
            access,
            stage: Stage::Compute,
        };
        for level in 1..texture.mip_levels() {
            let slots = (
                texture.bindless_id(ResourceAccess::ReadWrite, level - 1),
                texture.bindless_id(ResourceAccess::Write, level),
                texture.mip_extent(level),
            );
            let (Some(src), Some(dst), Some((width, height))) = slots else {
                self.fail_validation(
                    "generate_mipmaps: texture lacks a storage slot for a mip level",
                );
                return;
            };
            // Both mip operands are storage (src ReadWrite, dst Write) and the
            // barrier is whole-texture, so the after side must stay Write:
            // Compute/Read would transition the texture to a sampled-read layout
            // (DX12 SRV) immediately before the UAV dispatch writes dst.
            self.barrier(&[ResourceBarrier::Texture {
                texture,
                before: compute(Access::Write),
                after: compute(Access::Write),
            }]);
            let mut pass = self.begin_compute_pass(Some("generate_mipmaps"));
            pass.set_pipeline(&pipeline);
            pass.set_bindings(&[src, dst], &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
    }

    fn mip_pipeline(&self) -> Result<ComputePipeline> {
        if let Some(pipeline) = self.mip_pipeline.get() {
            return Ok(pipeline.clone());
        }
        let shader = crate::shader::ShaderModule::from_slang_with_gpu_types(
            &self.runtime,
            crate::shaders::GENERATE_MIPMAP,
            &[],
        )?;
        let created = ComputePipeline::create(
            &self.runtime,
            &ComputePipelineDesc {
                label: Some("generate_mipmap"),
                shader: &shader,
            },
        )?;
        Ok(self.mip_pipeline.get_or_init(|| created).clone())
    }

    /// 完了済みレンダーターゲットをテクスチャへコピー。寸法と形式は一致が必要。
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_to_texture(
        &mut self,
        src: &super::pipeline::RenderTarget,
        dst: &Texture,
    ) {
        if !self.check(src.check_runtime(&self.runtime)) || !self.check_texture(dst) {
            return;
        }
        if src.width() != dst.width()
            || src.height() != dst.height()
            || src.format() != dst.format()
        {
            self.fail_validation("copy_render_target_to_texture requires equal extent and format");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyRenderTarget {
            src: src.raw(),
            dst: dst.raw(),
        });
    }

    /// テクスチャからホスト可視ステージングへのコピーを記録する（`ReadbackRing` 用）。
    pub(crate) fn copy_texture_to_staging(
        &mut self,
        src: &Texture,
        staging: u64,
        layout: crate::texture::TextureCopyFootprint,
    ) {
        if !self.check_texture(src) {
            return;
        }
        self.hold(src.keepalive());
        self.push(GpuCommand::CopyTextureToReadback {
            src: src.raw(),
            dst: staging,
            layout,
        });
    }

    /// バッファ範囲からホスト可視ステージングへのコピーを記録する（`Queue::read_buffer` 用）。
    ///
    /// 範囲検証は呼び出し側が済ませる。
    pub(super) fn copy_buffer_to_staging(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        staging: u64,
        size: u64,
    ) {
        if !self.check_buffer(src) {
            return;
        }
        self.hold(src.keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.raw(),
            src_offset,
            dst: staging,
            dst_offset: 0,
            size,
        });
    }

    /// 記録を終了する。
    ///
    /// # Errors
    /// 記録中に不正が検出された場合、最初の 1 件を返す。
    pub fn finish(self) -> Result<CommandBuffer> {
        if let Some(error) = self.error {
            return Err(error);
        }
        for lease in &self.leases {
            lease.check()?;
        }
        Ok(CommandBuffer {
            runtime: self.runtime,
            commands: self.commands,
            leases: self.leases,
            stamps: self.stamps,
            _keepalive: self.keepalive,
        })
    }
}

/// コンピュートパス。
pub struct ComputePass<'a> {
    encoder: &'a mut CommandEncoder,
    pipeline_bound: bool,
}

impl ComputePass<'_> {
    /// パイプラインを設定する。
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        self.encoder.hold(pipeline.keepalive());
        self.encoder.push(GpuCommand::SetPipeline(pipeline.raw()));
        self.pipeline_bound = true;
    }

    /// push constants（user words）を設定する。`BindlessId::get` の値や即値を渡す。
    ///
    /// 空スライスは何も記録しない。直前の設定は次の設定まで維持される。
    pub fn set_push_constants(&mut self, words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_push_constants before set_pipeline");
            return;
        }
        self.encoder.bind(&[], words);
    }

    /// リソースと user words を設定する。
    ///
    /// `resources` はシェーダ宣言順のリソーススロット（`Scattered<T>` / `Broadcast` /
    /// テクスチャ / サンプラ）に対応する。frame table への配置は提出時に行う。
    /// 両方空なら何も記録しない。
    pub fn set_bindings(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_bindings before set_pipeline");
            return;
        }
        self.encoder.bind(resources, words);
    }

    /// ワークグループ数を直接指定してディスパッチする。
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("dispatch_workgroups before set_pipeline");
            return;
        }
        self.encoder.push(GpuCommand::Dispatch {
            label: None,
            workgroups_x: x,
            workgroups_y: y,
            workgroups_z: z,
        });
    }

    /// バッファ内の 3×`u32`（x, y, z）をワークグループ数としてディスパッチする。
    pub fn dispatch_workgroups_indirect(&mut self, buffer: &Buffer, offset: u64) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("dispatch_workgroups_indirect before set_pipeline");
            return;
        }
        if !self.encoder.check_buffer(buffer) {
            return;
        }
        let in_range = buffer.check_range(offset, 12);
        if !self.encoder.check(in_range) {
            return;
        }
        self.encoder.hold(buffer.keepalive());
        self.encoder.push(GpuCommand::DispatchIndirect {
            label: None,
            buffer: buffer.raw(),
            offset,
        });
    }
}

/// レイトレーシングパス。
pub struct RayTracingPass<'a> {
    encoder: &'a mut CommandEncoder,
    pipeline_bound: bool,
}

impl RayTracingPass<'_> {
    /// パイプラインを設定する。
    pub fn set_pipeline(&mut self, pipeline: &RayTracingPipeline) {
        let outcome = pipeline.check_runtime(&self.encoder.runtime);
        if !self.encoder.check(outcome) {
            return;
        }
        self.encoder.hold(pipeline.keepalive());
        self.encoder
            .push(GpuCommand::SetRayTracingPipeline(pipeline.raw()));
        self.pipeline_bound = true;
    }

    /// push constants（user words）を設定する。
    pub fn set_push_constants(&mut self, words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_push_constants before set_pipeline");
            return;
        }
        self.encoder.bind(&[], words);
    }

    /// リソースと user words を設定する。
    ///
    /// `resources` はシェーダ宣言順のリソーススロット（`Scattered<T>` / `Broadcast` /
    /// テクスチャ / サンプラ）に対応する。frame table への配置は提出時に行う。
    /// 両方空なら何も記録しない。
    pub fn set_bindings(&mut self, resources: &[BindlessId], words: &[u32]) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("set_bindings before set_pipeline");
            return;
        }
        self.encoder.bind(resources, words);
    }

    /// レイ数（ワークグループではない）を指定して `TraceRays` する。
    pub fn trace_rays(&mut self, width: u32, height: u32, depth: u32) {
        if !self.pipeline_bound {
            self.encoder
                .fail_validation("trace_rays before set_pipeline");
            return;
        }
        self.encoder.push(GpuCommand::TraceRays {
            label: None,
            width,
            height,
            depth,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{BufferDesc, Device};
    use crate::types::{BufferFlags, BufferKind};

    fn device() -> Result<Device> {
        Ok(Device::new((*crate::test_support::mock_runtime()).clone())?.0)
    }

    fn buffer(device: &Device, size: u64) -> Result<Buffer> {
        device.create_buffer(&BufferDesc {
            label: None,
            size,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::COPY_SRC | BufferFlags::COPY_DST,
        })
    }

    #[test]
    fn records_in_order_and_defers_validation_errors() -> Result<()> {
        let device = device()?;
        let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);

        let mut encoder = device.create_command_encoder(None);
        encoder.copy_buffer_to_buffer(&a, 0, &b, 0, 64);
        encoder.barrier(&[ResourceBarrier::Buffer {
            buffer: &b,
            before: Usage {
                access: Access::Write,
                stage: Stage::Transfer,
            },
            after: Usage {
                access: Access::Read,
                stage: Stage::Compute,
            },
        }]);
        let recorded = encoder.finish()?;
        assert!(matches!(
            recorded.commands.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::CopyBuffer { size: 64, .. }),
                GraphCommand::Compute(GpuCommand::ResourceBarrier(_))
            ]
        ));

        let mut invalid = device.create_command_encoder(None);
        invalid.copy_buffer_to_buffer(&a, 32, &b, 0, 64);
        assert!(invalid.finish().is_err());
        Ok(())
    }

    #[test]
    fn rejects_resources_and_submission_indices_from_another_device() -> Result<()> {
        let (device_a, queue_a) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let (device_b, queue_b) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let buffer_a = buffer(&device_a, 64)?;
        let buffer_b = buffer(&device_b, 64)?;

        assert!(queue_b.write_buffer(&buffer_a, 0, &[0; 4]).is_err());
        let mut encoder = device_b.create_command_encoder(None);
        encoder.copy_buffer_to_buffer(&buffer_a, 0, &buffer_b, 0, 64);
        assert!(encoder.finish().is_err());

        let index = queue_a.submit([])?;
        assert!(!queue_b.is_complete(index));
        assert!(
            queue_b
                .poll(crate::api::Maintain::WaitForSubmission(index))
                .is_err()
        );
        Ok(())
    }

    fn mip_texture(device: &Device, kind: TextureKind, mip_levels: u32) -> Result<Texture> {
        device.create_texture(&crate::api::TextureDesc {
            label: None,
            width: 8,
            height: 4,
            format: crate::types::TextureFormat::Rgba8Unorm,
            kind,
            flags: crate::types::TextureFlags::empty(),
            mip_levels,
        })
    }

    #[test]
    fn generate_mipmaps_records_one_dispatch_and_barrier_per_level() -> Result<()> {
        let device = device()?;
        let texture = mip_texture(&device, TextureKind::Direct, 0)?;
        assert_eq!(texture.mip_levels(), 4);
        let mut encoder = device.create_command_encoder(None);
        encoder.generate_mipmaps(&texture);
        let recorded = encoder.finish()?;
        let count = |matches: fn(&GpuCommand) -> bool| {
            recorded
                .commands
                .iter()
                .filter(|command| matches!(command, GraphCommand::Compute(c) if matches(c)))
                .count()
        };
        assert_eq!(count(|c| matches!(c, GpuCommand::Dispatch { .. })), 3);
        assert_eq!(count(|c| matches!(c, GpuCommand::ResourceBarrier(_))), 3);
        // Each barrier must keep the texture in storage-write state for the
        // dispatch that follows: src and dst mips are both UAV operands, so a
        // Compute/Read after side would move dst to a sampled layout (DX12 SRV)
        // right before it is written.
        let compute_write = Usage {
            access: Access::Write,
            stage: Stage::Compute,
        };
        let mut barriers = 0;
        for command in &recorded.commands {
            let GraphCommand::Compute(GpuCommand::ResourceBarrier(list)) = command else {
                continue;
            };
            for barrier in list {
                assert_eq!(barrier.before, compute_write);
                assert_eq!(barrier.after, compute_write);
                barriers += 1;
            }
        }
        assert_eq!(barriers, 3);
        Ok(())
    }

    #[test]
    fn generate_mipmaps_rejects_sampled_only_and_skips_single_level() -> Result<()> {
        let device = device()?;
        let sampled = mip_texture(&device, TextureKind::Interpolated, 3)?;
        let mut encoder = device.create_command_encoder(None);
        encoder.generate_mipmaps(&sampled);
        assert!(encoder.finish().is_err());

        let single = mip_texture(&device, TextureKind::Direct, 1)?;
        let mut encoder = device.create_command_encoder(None);
        encoder.generate_mipmaps(&single);
        assert!(encoder.finish()?.commands.is_empty());
        Ok(())
    }

    #[test]
    fn texture_slots_are_per_mip_and_region_checks_use_mip_extent() -> Result<()> {
        let device = device()?;
        let texture = mip_texture(&device, TextureKind::DirectInterpolated, 3)?;
        let ids: Vec<_> = (0..3)
            .map(|mip| texture.bindless_id(ResourceAccess::Write, mip))
            .collect();
        assert!(ids.iter().all(Option::is_some));
        assert_eq!(
            ids.iter()
                .flatten()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            3
        );
        assert_eq!(texture.bindless_id(ResourceAccess::Write, 3), None);
        assert_ne!(texture.bindless_id(ResourceAccess::Read, 0), ids[0]);
        let layout = |mip_level, width| TextureDataLayout {
            mip_level,
            x: 0,
            y: 0,
            width,
            height: 1,
        };
        assert!(texture.check_region(&layout(1, 4)).is_ok());
        assert!(texture.check_region(&layout(1, 5)).is_err());
        assert!(texture.check_region(&layout(3, 1)).is_err());
        assert!(mip_texture(&device, TextureKind::Direct, 5).is_err());
        Ok(())
    }
}

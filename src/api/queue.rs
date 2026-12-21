//! 提出とホスト書き込み。

use super::Result;
use super::encoder::{CommandBuffer, CommandEncoder};
use super::resource::{Buffer, Texture, TextureDataLayout, backend_of};
use crate::backend::{
    AccelBuildCommand, BarrierResource, GpuCommand, GraphCommand, RenderCommand, ResourceBarrier,
    coalesce_barriers,
};
use crate::barrier::{Access, Usage, UsageTracker};
use crate::checked::sat_u32;
use crate::context::{Context, ContextGpuTiming};
use crate::error::NgpuError;
use crate::frame_table::FrameTableStaging;
use crate::signal::Signal;
use crate::timeline::TimelineValue;
use crate::use_stamp::StampGuard;
use std::sync::Arc;
use std::time::Duration;

/// 提出の完了判定に使うタイムライン値。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubmissionIndex {
    value: TimelineValue,
    context_id: u64,
}

/// [`Queue::poll`] の動作。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maintain {
    /// 完了済み作業の回収のみ。ブロックしない。
    Poll,
    /// 指定提出の完了まで待つ。
    WaitForSubmission(SubmissionIndex),
    /// 指定提出の完了まで、最大で `timeout` だけ待つ。
    WaitForSubmissionTimeout {
        /// 待つ提出。
        index: SubmissionIndex,
        /// 最大待機時間。期限切れは [`NgpuError::SubmitTimeout`]。
        timeout: Duration,
    },
    /// 全提出の完了まで待つ。
    Wait,
}

/// 提出キュー。複製は同一コンテキストへの参照。
#[derive(Clone)]
pub struct Queue {
    context: Context,
}

/// 提出全体で 1 つの frame table staging を作り、コンピュートの束縛基点を確定する。
///
/// 描画パスの束縛はバックエンドが同じ staging へ統合する。
fn lower_compute_bindings(commands: &mut Vec<GraphCommand>) -> Result<()> {
    let mut staging = FrameTableStaging::new();
    for command in commands.iter_mut() {
        if let GraphCommand::Compute(GpuCommand::BindResourcesRaw {
            indices,
            frame_table_base,
            ..
        }) = command
            && !indices.is_empty()
        {
            *frame_table_base = staging.alloc_dispatch(sat_u32(indices.len()));
            staging.write_dispatch_indices(*frame_table_base, indices);
        }
    }
    staging.check()?;
    if staging.has_bindings() {
        commands.insert(
            0,
            GraphCommand::Compute(GpuCommand::FrameTableStaging {
                data: staging.as_arc(),
            }),
        );
    }
    Ok(())
}

/// バリア群を出力へ追加する。直前もバリアなら 1 コマンドへ結合する。
fn push_barriers(commands: &mut Vec<GraphCommand>, barriers: Vec<ResourceBarrier>) {
    if barriers.is_empty() {
        return;
    }
    if let Some(GraphCommand::Compute(GpuCommand::ResourceBarrier(existing))) = commands.last_mut()
    {
        coalesce_barriers(existing, barriers);
        return;
    }
    let mut batched = Vec::new();
    coalesce_barriers(&mut batched, barriers);
    if !batched.is_empty() {
        commands.push(GraphCommand::Compute(GpuCommand::ResourceBarrier(batched)));
    }
}

/// 提出コマンド列を走査し、宣言使用に対するバリアを導出して挿入する。
///
/// 明示的バリアとコピー（暗黙同期）はトラッカーを更新するだけであり、
/// 明示的バリアの `before` 不一致は提出を失敗させない（バリア自体は実行され、
/// トラッカーは `after` へ進む）。レンダー区間の宣言使用は区間直前の
/// マーカーとして現れるため、導出バリアはパス開始前に置かれる。
/// カラーアタッチメントは暗黙同期のアタッチメント書き込みとして記録され
/// （パス自体が遷移を行い、終了後はサンプリングレイアウトで休む）、
/// 後続の宣言読み取りにはアタッチメント書き込みからのバリアが導出される。
/// 深度アタッチメントも区間の `depth_attachment` 使用（クリア／深度書き込みで
/// 書き込み、ロード＋深度テストのみで読み取り）として同様に記録され、
/// 後続のコンピュート／レンダーの宣言サンプリング読み取りへバリアが導出される。
/// 区間直前のマーカーが自区間のカラー／深度アタッチメントをサンプリング／
/// ストレージとして宣言していたらフィードバックループとして提出を失敗させる
/// （`ATTACHMENT` 種別の宣言はパス開始前のバリア導出用として許す）。
/// 区間を跨いでも他の資源の未同期使用は保持されるので、描画側の宣言
/// 書き込みの後の宣言読み取りにもバリアが導出される。
fn derive_barriers(
    commands: Vec<GraphCommand>,
    tracker: &mut UsageTracker<BarrierResource>,
) -> Result<Vec<GraphCommand>> {
    let mut derived = Vec::with_capacity(commands.len());
    let mut commands = commands.into_iter().peekable();
    while let Some(command) = commands.next() {
        match command {
            GraphCommand::Compute(GpuCommand::ResourceBarrier(barriers)) => {
                for barrier in &barriers {
                    if let Err(violation) =
                        tracker.check_barrier(barrier.resource, barrier.before, barrier.after)
                    {
                        tracing::debug!(%violation, "explicit barrier before mismatch");
                    }
                }
                push_barriers(&mut derived, barriers);
            }
            GraphCommand::Compute(GpuCommand::DeclaredUses(uses)) => {
                // フィードバックループ: 直後のレンダー区間の自アタッチメントを
                // サンプリング／ストレージとして宣言していたら弾く。
                if let Some(GraphCommand::Render {
                    target,
                    attachments,
                    depth_attachment,
                    ..
                }) = commands.peek()
                {
                    for declared in &uses {
                        let own_attachment = match declared.resource {
                            BarrierResource::Texture(handle) => attachments.contains(&handle),
                            BarrierResource::DepthAttachment(handle) => {
                                handle == *target && depth_attachment.is_some()
                            }
                            BarrierResource::Buffer(_) => false,
                        };
                        if own_attachment
                            && declared
                                .usage
                                .access
                                .intersects(Access::SAMPLED | Access::STORAGE)
                        {
                            return Err(NgpuError::Validation(
                                "render pass declares a sampled/storage use of its own attachment (feedback loop)"
                                    .to_owned(),
                            ));
                        }
                    }
                }
                // 同一資源の宣言は和集合にまとめてから 1 回だけ判定する。
                let mut merged: Vec<(BarrierResource, Usage)> = Vec::new();
                for declared in &uses {
                    if let Some((_, usage)) = merged
                        .iter_mut()
                        .find(|(resource, _)| *resource == declared.resource)
                    {
                        *usage = usage.union(declared.usage);
                    } else {
                        merged.push((declared.resource, declared.usage));
                    }
                }
                let mut barriers = Vec::new();
                for (resource, usage) in merged {
                    if let Some((before, after)) = tracker.needed_barrier(&resource, usage) {
                        barriers.push(ResourceBarrier {
                            resource,
                            before,
                            after,
                        });
                        let _ = tracker.check_barrier(resource, before, after);
                    }
                    tracker
                        .check_use(resource, usage)
                        .map_err(|violation| NgpuError::Validation(violation.to_string()))?;
                }
                push_barriers(&mut derived, barriers);
                derived.push(GraphCommand::Compute(GpuCommand::DeclaredUses(uses)));
            }
            GraphCommand::Compute(ref gpu) => {
                record_implicit_uses(gpu, tracker);
                derived.push(command);
            }
            GraphCommand::Render {
                target,
                ref attachments,
                depth_attachment,
                ..
            } => {
                for attachment in attachments {
                    tracker.record_implicit_use(
                        BarrierResource::Texture(*attachment),
                        Usage::COLOR_ATTACHMENT_WRITE,
                    );
                }
                if let Some(usage) = depth_attachment {
                    tracker.record_implicit_use(BarrierResource::DepthAttachment(target), usage);
                }
                derived.push(command);
            }
        }
    }
    Ok(derived)
}

/// Every resource a submission names in a form barrier derivation (or the
/// backend's layout/state tracking) can observe: declared uses, explicit
/// barriers, implicit-sync copies/writes/clears, indirect and accel-build
/// buffers, render attachments, and render vertex/index/bind buffers.
/// Bindless slot indices (`BindResourcesRaw` / `BindResourcesTyped`) do not
/// name a resource handle, so resources reached only through them are
/// covered by their declared uses, exactly as derivation sees them.
///
/// Sorted and deduplicated, so callers can lock the set in a global order.
fn submit_resources(commands: &[GraphCommand]) -> Vec<BarrierResource> {
    let buffer = BarrierResource::Buffer;
    let texture = BarrierResource::Texture;
    let mut resources = Vec::new();
    for command in commands {
        match command {
            GraphCommand::Compute(gpu) => match gpu {
                GpuCommand::DeclaredUses(uses) => {
                    resources.extend(uses.iter().map(|declared| declared.resource));
                }
                GpuCommand::ResourceBarrier(barriers) => {
                    resources.extend(barriers.iter().map(|barrier| barrier.resource));
                }
                GpuCommand::DispatchIndirect {
                    buffer: indirect, ..
                } => {
                    resources.push(buffer(*indirect));
                }
                GpuCommand::ClearBuffer { buffer: target, .. }
                | GpuCommand::WriteBuffer { buffer: target, .. }
                | GpuCommand::CopyToCpuReadableTwin { src: target, .. } => {
                    resources.push(buffer(*target));
                }
                GpuCommand::WriteTexture {
                    texture: target, ..
                }
                | GpuCommand::WriteTextureRegion {
                    texture: target, ..
                } => resources.push(texture(*target)),
                GpuCommand::CopyTexture { src, dst }
                | GpuCommand::CopyTextureRegion { src, dst, .. } => {
                    resources.push(texture(*src));
                    resources.push(texture(*dst));
                }
                GpuCommand::CopyRenderTarget { dst, .. } => resources.push(texture(*dst)),
                GpuCommand::CopyBuffer { src, dst, .. } => {
                    resources.push(buffer(*src));
                    resources.push(buffer(*dst));
                }
                GpuCommand::CopyBufferToTexture { src, dst, .. } => {
                    resources.push(buffer(*src));
                    resources.push(texture(*dst));
                }
                GpuCommand::CopyTextureToReadback { src, dst, .. } => {
                    resources.push(texture(*src));
                    resources.push(buffer(*dst));
                }
                GpuCommand::BuildAccelerationStructure(AccelBuildCommand::BlasTriangles {
                    vertex_buffer,
                    index_buffer,
                    ..
                }) => {
                    resources.push(buffer(*vertex_buffer));
                    resources.extend(index_buffer.map(buffer));
                }
                GpuCommand::BuildAccelerationStructure(AccelBuildCommand::Tlas { .. })
                | GpuCommand::SetPipeline(_)
                | GpuCommand::BindResourcesRaw { .. }
                | GpuCommand::Dispatch { .. }
                | GpuCommand::DispatchBatch { .. }
                | GpuCommand::FrameTableStaging { .. }
                | GpuCommand::SetRayTracingPipeline(_)
                | GpuCommand::TraceRays { .. } => {}
            },
            GraphCommand::Render {
                target,
                attachments,
                depth_attachment,
                commands: render_commands,
                ..
            } => {
                resources.extend(attachments.iter().copied().map(texture));
                if depth_attachment.is_some() {
                    resources.push(BarrierResource::DepthAttachment(*target));
                }
                for render in render_commands {
                    match render {
                        RenderCommand::SetVertexBuffer { buffer: vertex, .. }
                        | RenderCommand::SetIndexBuffer { buffer: vertex, .. } => {
                            resources.push(buffer(*vertex));
                        }
                        RenderCommand::BindResources { buffers } => {
                            resources.extend(buffers.iter().copied().map(buffer));
                        }
                        RenderCommand::ClearDepth(_)
                        | RenderCommand::SetPipeline(_)
                        | RenderCommand::SetMeshPipeline(_)
                        | RenderCommand::BindResourcesRaw { .. }
                        | RenderCommand::BindResourcesTyped { .. }
                        | RenderCommand::Draw { .. }
                        | RenderCommand::DrawIndexed { .. }
                        | RenderCommand::DispatchMesh { .. } => {}
                    }
                }
            }
        }
    }
    resources.sort_unstable_by_key(|resource| match resource {
        BarrierResource::Buffer(handle) => (0, *handle),
        BarrierResource::Texture(handle) => (1, *handle),
        BarrierResource::DepthAttachment(handle) => (2, *handle),
    });
    resources.dedup();
    resources
}

/// コピー等の暗黙同期を伴うコマンドの使用をトラッカーへ記録する。
fn record_implicit_uses(command: &GpuCommand, tracker: &mut UsageTracker<BarrierResource>) {
    let buffer = BarrierResource::Buffer;
    let texture = BarrierResource::Texture;
    match *command {
        GpuCommand::CopyBuffer { src, dst, .. } => {
            tracker.record_implicit_use(buffer(src), Usage::COPY_READ);
            tracker.record_implicit_use(buffer(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyTexture { src, dst } | GpuCommand::CopyTextureRegion { src, dst, .. } => {
            tracker.record_implicit_use(texture(src), Usage::COPY_READ);
            tracker.record_implicit_use(texture(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyBufferToTexture { src, dst, .. } => {
            tracker.record_implicit_use(buffer(src), Usage::COPY_READ);
            tracker.record_implicit_use(texture(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyTextureToReadback { src, dst, .. } => {
            tracker.record_implicit_use(texture(src), Usage::COPY_READ);
            tracker.record_implicit_use(buffer(dst), Usage::COPY_WRITE);
        }
        GpuCommand::CopyRenderTarget { dst, .. } => {
            tracker.record_implicit_use(texture(dst), Usage::COPY_WRITE);
        }
        GpuCommand::WriteBuffer { buffer: target, .. }
        | GpuCommand::ClearBuffer { buffer: target, .. } => {
            tracker.record_implicit_use(buffer(target), Usage::COPY_WRITE);
        }
        GpuCommand::WriteTexture {
            texture: target, ..
        }
        | GpuCommand::WriteTextureRegion {
            texture: target, ..
        } => {
            tracker.record_implicit_use(texture(target), Usage::COPY_WRITE);
        }
        GpuCommand::BuildAccelerationStructure(AccelBuildCommand::BlasTriangles {
            vertex_buffer,
            index_buffer,
            ..
        }) => {
            let read = Usage {
                access: crate::barrier::Access::Read,
                stage: crate::barrier::Stage::ACCEL_BUILD,
            }
            .resolved(false);
            tracker.record_implicit_use(buffer(vertex_buffer), read);
            if let Some(index_buffer) = index_buffer {
                tracker.record_implicit_use(buffer(index_buffer), read);
            }
        }
        _ => {}
    }
}

impl SubmissionIndex {
    pub(crate) const fn new(context_id: u64, value: TimelineValue) -> Self {
        Self { value, context_id }
    }

    pub(crate) const fn value(self) -> TimelineValue {
        self.value
    }

    pub(crate) const fn belongs_to(self, context_id: u64) -> bool {
        self.context_id == context_id
    }
}

impl Queue {
    pub(super) const fn new(context: Context) -> Self {
        Self { context }
    }

    pub(crate) const fn context(&self) -> &Context {
        &self.context
    }

    /// コマンドバッファを順に提出する。`buffers` が空なら直近の提出を指す。
    ///
    /// # Errors
    /// 別デバイスのコマンドバッファを含む、またはバックエンドが提出に失敗した場合。
    pub fn submit(
        &self,
        buffers: impl IntoIterator<Item = CommandBuffer>,
    ) -> Result<SubmissionIndex> {
        let mut commands = Vec::new();
        let mut leases = Vec::new();
        let mut stamps: Vec<StampGuard> = Vec::new();
        // Hold every recorded resource until derivation + backend submission
        // are done. Dropping the keepalives with each `CommandBuffer` would
        // destroy-request (and tracker-forget) a resource whose last user
        // reference is gone *before* its own submission is derived, skipping
        // barriers that submission still needs.
        let mut keepalive = Vec::new();
        for buffer in buffers {
            if !Arc::ptr_eq(&buffer.runtime.inner, &self.context.runtime().inner) {
                return Err(NgpuError::Validation(
                    "command buffer was recorded on a different device".to_owned(),
                ));
            }
            commands.extend(buffer.commands);
            keepalive.extend(buffer.keepalive);
            for lease in buffer.leases {
                if !leases
                    .iter()
                    .any(|held: &Arc<super::resource::TextureLease>| Arc::ptr_eq(held, &lease))
                {
                    leases.push(lease);
                }
            }
            for guard in buffer.stamps {
                if !stamps.iter().any(|held| held.same_stamp(&guard)) {
                    stamps.push(guard);
                }
            }
        }
        let value = {
            let _lease_guards = leases
                .iter()
                .map(|lease| lease.lock_valid())
                .collect::<Result<Vec<_>>>()?;
            if commands.is_empty() {
                return Ok(SubmissionIndex::new(
                    self.context.id(),
                    self.context.high_water_timeline(),
                ));
            }
            // 資源ごとの提出ロックを導出からバックエンド提出完了まで保持する。
            // 導出は確定を先に行うため、同一資源に触れる提出同士では導出順と
            // バックエンド提出（記録時のレイアウト読み書きを含む）順が一致
            // しなければならない。一致しないと、後から導出された提出の
            // バリアが先に実行され、遷移が失われる／oldLayout がずれる。
            // 資源が重ならない提出は互いを待たず、記録は並行のまま。
            let resources = submit_resources(&commands);
            let _resource_guards = self.context.runtime().lock_submit_resources(&resources);
            lower_compute_bindings(&mut commands)?;
            // 導出と確定は短いトラッカーロック区間で済ませる。提出が失敗した
            // 場合トラッカーは進んだままになるが、導出は保守的（余分な
            // バリア）方向にしかずれない。
            let commands = {
                let mut tracker_guard = self.context.lock_usage_tracker();
                let mut tracker = tracker_guard.clone();
                let commands = derive_barriers(commands, &mut tracker)?;
                tracker.submit_boundary();
                *tracker_guard = tracker;
                commands
            };
            #[cfg(test)]
            self.context.run_submit_hook(&resources);
            let value = self
                .context
                .submit_session()?
                .submit_graph(self.context.backend_handle(), &commands, None)
                .map_err(|error| self.context.classify(error))?;
            self.context.advance_high_water_timeline(value);
            for guard in &stamps {
                guard.mark(value);
            }
            value
        };
        drop(keepalive);
        Ok(SubmissionIndex::new(self.context.id(), value))
    }

    /// バッファへホストデータを書き込む。
    ///
    /// # Errors
    /// 範囲外、またはバックエンドが書き込みに失敗した場合。
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        buffer.check_runtime(self.context.runtime())?;
        let len =
            u64::try_from(data.len()).map_err(|error| NgpuError::Validation(error.to_string()))?;
        buffer.check_range(offset, len)?;
        let backend = backend_of(self.context.runtime());
        backend
            .write_buffer(buffer.raw(), offset, data)
            .map_err(crate::error::NgpuError::from_backend)?;
        // Host writes synchronize outside the barrier model; forget in every
        // context, not just this queue, or another queue's tracker would
        // derive a barrier with a stale `before` for the next use.
        self.context
            .runtime()
            .forget_barrier_resource(BarrierResource::Buffer(buffer.raw()));
        Ok(())
    }

    /// テクスチャの 1 ミップ段の矩形へ密詰めのホストデータを書き込む。
    ///
    /// # Errors
    /// ミップ段または矩形が範囲外、`data` の長さが `width * height * bytes_per_pixel` と異なる、
    /// またはバックエンドが書き込みに失敗した場合。
    pub fn write_texture(
        &self,
        texture: &Texture,
        data: &[u8],
        region: &TextureDataLayout,
    ) -> Result<()> {
        texture.check_runtime(self.context.runtime())?;
        let _lease_guard = texture.lock_lease()?;
        texture.check_region(region)?;
        let expected = texture.region_bytes(region);
        let actual =
            u64::try_from(data.len()).map_err(|error| NgpuError::Validation(error.to_string()))?;
        if actual != expected {
            return Err(NgpuError::Validation(format!(
                "texture data is {actual} bytes, expected {expected}"
            )));
        }
        let backend = backend_of(self.context.runtime());
        backend
            .write_texture_region(texture.raw(), region.into(), data)
            .map_err(crate::error::NgpuError::from_backend)?;
        self.context
            .runtime()
            .forget_barrier_resource(BarrierResource::Texture(texture.raw()));
        Ok(())
    }

    /// `offset` から `out.len()` バイトを読み戻す。提出の完了まで待つブロッキング呼び出し。
    ///
    /// 直前のコンピュート書き込みとの順序付けは、バックエンドの `CopyBuffer` 内バリアが担う。
    /// 呼び出しごとにステージングを確保・解放する。毎フレームの読み戻しには不向き。
    ///
    /// # Errors
    /// 範囲外、またはバックエンドが確保・提出・待機・読み出しに失敗した場合。
    pub fn read_buffer(&self, buffer: &Buffer, offset: u64, out: &mut [u8]) -> Result<()> {
        buffer.check_runtime(self.context.runtime())?;
        let size =
            u64::try_from(out.len()).map_err(|error| NgpuError::Validation(error.to_string()))?;
        if size == 0 {
            return Ok(());
        }
        buffer.check_range(offset, size)?;
        let runtime = self.context.runtime();
        let staging = backend_of(runtime)
            .alloc_readback_buffer(runtime.inner.handle, size)
            .map_err(crate::error::NgpuError::from_backend)?;
        let read = self.copy_and_read(buffer, offset, staging, out);
        // The staging buffer entered the tracker as an implicit copy write;
        // forget before freeing so a reused staging handle starts clean.
        runtime.forget_barrier_resource(BarrierResource::Buffer(staging));
        {
            let backend = backend_of(runtime);
            backend.free_readback_buffer(staging);
        }
        read
    }

    fn copy_and_read(
        &self,
        buffer: &Buffer,
        offset: u64,
        staging: u64,
        out: &mut [u8],
    ) -> Result<()> {
        let size =
            u64::try_from(out.len()).map_err(|error| NgpuError::Validation(error.to_string()))?;
        let mut encoder =
            CommandEncoder::new(self.context.runtime(), Some("read_buffer"), Arc::default());
        encoder.copy_buffer_to_staging(buffer, offset, staging, size);
        let index = self.submit([encoder.finish()?])?;
        self.poll(Maintain::WaitForSubmission(index))?;
        let backend = backend_of(self.context.runtime());
        backend
            .read_readback_buffer(staging, out)
            .map_err(crate::error::NgpuError::from_backend)
    }

    /// GPU実行時間の累積スナップショット。
    #[must_use]
    pub fn gpu_timing(&self) -> ContextGpuTiming {
        self.context.gpu_timing()
    }

    /// バックエンドの保留シグナルを取り出し、境界到達分の回収も行う。
    #[must_use]
    pub fn poll_signals(&self) -> Vec<Signal> {
        self.context.poll_signals_and_service()
    }

    /// 実行中または完了待ちのコマンドバッファ数（診断用）。
    #[doc(hidden)]
    #[must_use]
    pub fn in_flight_command_buffer_count(&self) -> usize {
        self.context.in_flight_command_buffer_count()
    }

    /// このキューのコンテキストが保持する遅延破棄の待ち件数（テスト用）。
    #[doc(hidden)]
    #[must_use]
    pub fn deferred_deletion_pending_count(&self) -> usize {
        self.context.deferred_deletion_pending_count()
    }

    /// `index` までの提出が GPU で完了したか。
    #[must_use]
    pub fn is_complete(&self, index: SubmissionIndex) -> bool {
        index.belongs_to(self.context.id()) && self.context.gpu_progress() >= index.value()
    }

    /// `index` の完了まで最大で `timeout` だけ待ち、遅延破棄を回収する。
    ///
    /// 期限切れでも提出は取り消されず、後から再度待てる。
    ///
    /// # Errors
    /// 別キューの `index`、期限切れ（[`NgpuError::SubmitTimeout`]）、
    /// または待機中にデバイスロストなどが発生した場合。
    pub fn wait_timeout(&self, index: SubmissionIndex, timeout: Duration) -> Result<()> {
        self.poll(Maintain::WaitForSubmissionTimeout { index, timeout })
    }

    /// 全提出の完了まで最大で `timeout` だけ待ち、遅延破棄を回収する。
    ///
    /// # Errors
    /// 期限切れ（[`NgpuError::SubmitTimeout`]）、または待機中に
    /// デバイスロストなどが発生した場合。
    pub fn wait_until_idle_timeout(&self, timeout: Duration) -> Result<()> {
        self.context.wait_until_idle_timeout(timeout)?;
        self.context.flush_deferred_deletions();
        Ok(())
    }

    /// 完了待ちと遅延破棄の回収。
    ///
    /// # Errors
    /// 待機中にデバイスロストなどが発生した場合。
    pub fn poll(&self, maintain: Maintain) -> Result<()> {
        match maintain {
            Maintain::Poll => {}
            Maintain::WaitForSubmission(index) => {
                if !index.belongs_to(self.context.id()) {
                    return Err(NgpuError::Validation(
                        "submission index belongs to a different queue".to_owned(),
                    ));
                }
                self.context.wait_until(index.value())?;
            }
            Maintain::WaitForSubmissionTimeout { index, timeout } => {
                if !index.belongs_to(self.context.id()) {
                    return Err(NgpuError::Validation(
                        "submission index belongs to a different queue".to_owned(),
                    ));
                }
                self.context.wait_until_timeout(index.value(), timeout)?;
            }
            Maintain::Wait => self.context.wait_until_idle()?,
        }
        self.context.flush_deferred_deletions();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        Access, BufferDesc, ComputePipeline, ComputePipelineDesc, Device, ResourceUse, ShaderDesc,
        TextureDesc,
    };
    use crate::backend::DeclaredUse;
    use crate::types::{BufferFlags, BufferKind, TextureFlags, TextureFormat, TextureKind};

    fn buffer(device: &Device) -> Result<Buffer> {
        device.create_buffer(&BufferDesc {
            label: None,
            size: 64,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::empty(),
        })
    }

    fn pipeline(device: &Device) -> Result<ComputePipeline> {
        let shader = device.create_shader(&ShaderDesc {
            label: None,
            source: crate::shaders::GENERATE_MIPMAP,
            gpu_types: &[],
        })?;
        device.create_compute_pipeline(&ComputePipelineDesc {
            label: None,
            shader: &shader,
        })
    }

    fn submit_declared_buffer(
        device: &Device,
        queue: &Queue,
        buffer: &Buffer,
        access: Access,
    ) -> Result<()> {
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_compute_pass(None);
            pass.set_pipeline(&pipeline(device)?);
            pass.declare_uses(&[ResourceUse::buffer(buffer, access)]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()?])?;
        Ok(())
    }

    fn submit_declared_texture(
        device: &Device,
        queue: &Queue,
        texture: &Texture,
        access: Access,
    ) -> Result<()> {
        queue.submit([record_declared_texture(device, texture, access)?])?;
        Ok(())
    }

    fn record_declared_texture(
        device: &Device,
        texture: &Texture,
        access: Access,
    ) -> Result<CommandBuffer> {
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_compute_pass(None);
            pass.set_pipeline(&pipeline(device)?);
            pass.declare_uses(&[ResourceUse::texture(texture, access)]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.finish()
    }

    fn test_texture(device: &Device) -> Result<Texture> {
        device.create_texture(&TextureDesc {
            label: None,
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::Direct,
            flags: TextureFlags::empty(),
            mip_levels: 1,
        })
    }

    /// Post-derivation pause for one resource: the first submit touching
    /// `target` signals `entered` and blocks until `release` is sent;
    /// later submits pass through. Forces the interleaving where one
    /// submit has derived+committed its barriers but not yet reached the
    /// backend while a concurrent submit runs.
    struct PauseFirstSubmit {
        target: BarrierResource,
        entered: std::sync::mpsc::Sender<()>,
        release: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        paused: std::sync::atomic::AtomicBool,
    }

    impl PauseFirstSubmit {
        fn install(
            queue: &Queue,
            target: BarrierResource,
        ) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
            let (entered_tx, entered_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let pause = Arc::new(Self {
                target,
                entered: entered_tx,
                release: std::sync::Mutex::new(Some(release_rx)),
                paused: std::sync::atomic::AtomicBool::new(false),
            });
            queue
                .context
                .set_submit_hook(Some(Arc::new(move |resources| {
                    if resources.contains(&pause.target)
                        && !pause.paused.swap(true, std::sync::atomic::Ordering::SeqCst)
                    {
                        let release = pause
                            .release
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take();
                        let _ = pause.entered.send(());
                        if let Some(release) = release {
                            let _ = release.recv();
                        }
                    }
                })));
            (entered_rx, release_tx)
        }
    }

    /// Derivation order must match backend submission order for submits
    /// touching the same resource. The write submit derives and commits
    /// first, then pauses before the backend; the read submit (whose
    /// derived barrier is write -> read) must not overtake it. If it did,
    /// the backend would see the read first and then reject the write
    /// (synced read -> write with no barrier: the lost transition), and on
    /// Vulkan the recorded `oldLayout` chain would be wrong the same way.
    #[test]
    fn concurrent_same_texture_submits_keep_derivation_order() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let texture = test_texture(&device)?;
        let write = record_declared_texture(&device, &texture, Access::Write)?;
        let read = record_declared_texture(&device, &texture, Access::Read)?;
        let (entered, release) =
            PauseFirstSubmit::install(&queue, BarrierResource::Texture(texture.raw()));

        let write_queue = queue.clone();
        let (write_tx, write_rx) = std::sync::mpsc::channel();
        let write_thread = std::thread::spawn(move || {
            let _ = write_tx.send(
                write_queue
                    .submit([write])
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
            );
        });
        entered
            .recv_timeout(Duration::from_secs(10))
            .expect("write submit must reach the post-derivation pause");

        let read_queue = queue.clone();
        let (read_tx, read_rx) = std::sync::mpsc::channel();
        let read_thread = std::thread::spawn(move || {
            let _ = read_tx.send(
                read_queue
                    .submit([read])
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
            );
        });
        // The read submit must wait behind the paused write submit. A
        // completion here means it overtook (pre-fix behavior); the
        // timeout only bounds how long we wait to observe that.
        let overtook = read_rx.recv_timeout(Duration::from_millis(300)).ok();
        let _ = release.send(());
        let write_result = write_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("write submit must complete after release");
        let did_overtake = overtook.is_some();
        let read_result = match overtook {
            Some(result) => result,
            None => read_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("read submit must complete after the write submit"),
        };
        write_thread.join().expect("write thread");
        read_thread.join().expect("read thread");
        queue.context.set_submit_hook(None);
        assert!(
            !did_overtake,
            "read submit overtook the earlier-derived write submit"
        );
        write_result.expect("write submit ok");
        read_result.expect("read submit ok");
        Ok(())
    }

    /// The same pause on one texture must not block a submit touching only
    /// a different texture: serialization is per-resource, so disjoint
    /// submits still record/submit in parallel.
    #[test]
    fn concurrent_disjoint_texture_submits_still_overlap() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let paused_texture = test_texture(&device)?;
        let other_texture = test_texture(&device)?;
        let write = record_declared_texture(&device, &paused_texture, Access::Write)?;
        let other = record_declared_texture(&device, &other_texture, Access::Write)?;
        let (entered, release) =
            PauseFirstSubmit::install(&queue, BarrierResource::Texture(paused_texture.raw()));

        let write_queue = queue.clone();
        let (write_tx, write_rx) = std::sync::mpsc::channel();
        let write_thread = std::thread::spawn(move || {
            let _ = write_tx.send(
                write_queue
                    .submit([write])
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
            );
        });
        entered
            .recv_timeout(Duration::from_secs(10))
            .expect("write submit must reach the post-derivation pause");

        let other_queue = queue.clone();
        let (other_tx, other_rx) = std::sync::mpsc::channel();
        let other_thread = std::thread::spawn(move || {
            let _ = other_tx.send(
                other_queue
                    .submit([other])
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
            );
        });
        let other_result = other_rx.recv_timeout(Duration::from_secs(10));
        let _ = release.send(());
        let write_result = write_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("paused submit must complete after release");
        write_thread.join().expect("write thread");
        other_thread.join().expect("other thread");
        queue.context.set_submit_hook(None);
        other_result
            .expect("disjoint submit must complete while the first is paused")
            .expect("disjoint submit ok");
        write_result.expect("paused submit ok");
        Ok(())
    }

    /// Same-handle reuse at the derivation level: after destroy-time forget,
    /// the recreated resource's first use derives no spurious barrier with a
    /// stale `before`, and the barrier its *own* write->read transition needs
    /// is still derived (not skipped).
    #[test]
    fn derive_after_forget_treats_reused_handle_as_fresh() -> Result<()> {
        let resource = BarrierResource::Buffer(7);
        let declared = |usage| {
            vec![GraphCommand::Compute(GpuCommand::DeclaredUses(vec![
                DeclaredUse { resource, usage },
            ]))]
        };
        let barriers = |commands: &[GraphCommand]| match commands {
            [GraphCommand::Compute(GpuCommand::ResourceBarrier(list)), ..] => list.clone(),
            _ => Vec::new(),
        };
        let mut tracker = UsageTracker::new();
        tracker.record_implicit_use(resource, Usage::COMPUTE_STORAGE_WRITE);
        tracker.submit_boundary();
        // Destroy request forgets; the handle is then reused.
        tracker.forget(&resource);
        let derived = derive_barriers(declared(Usage::COMPUTE_STORAGE_READ), &mut tracker)?;
        assert!(
            barriers(&derived).is_empty(),
            "fresh incarnation must not get a stale-before barrier: {derived:?}"
        );
        tracker.submit_boundary();
        let derived = derive_barriers(declared(Usage::COMPUTE_STORAGE_WRITE), &mut tracker)?;
        let list = barriers(&derived);
        assert_eq!(list.len(), 1, "own read->write barrier must be derived");
        assert_eq!(list[0].before, Usage::COMPUTE_STORAGE_READ);
        assert_eq!(list[0].after, Usage::COMPUTE_STORAGE_WRITE);
        Ok(())
    }

    /// Dropping the last reference forgets the handle in *every* context
    /// tracker on the runtime, for buffers and textures alike, so whichever
    /// queue a reused handle is submitted on it starts clean.
    #[test]
    fn destroy_forgets_tracker_in_all_contexts() -> Result<()> {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let (device, queue) = Device::new(runtime.clone())?;
        let (_device2, queue2) = Device::new(runtime)?;
        let target = buffer(&device)?;
        let raw = BarrierResource::Buffer(target.raw());
        submit_declared_buffer(&device, &queue, &target, Access::Write)?;
        submit_declared_buffer(&device, &queue2, &target, Access::Write)?;
        assert_eq!(
            queue.context.lock_usage_tracker().synced_usage(&raw),
            Some(Usage::COMPUTE_STORAGE_WRITE)
        );
        assert_eq!(
            queue2.context.lock_usage_tracker().synced_usage(&raw),
            Some(Usage::COMPUTE_STORAGE_WRITE)
        );
        drop(target);
        assert_eq!(queue.context.lock_usage_tracker().synced_usage(&raw), None);
        assert_eq!(queue2.context.lock_usage_tracker().synced_usage(&raw), None);

        let texture = device.create_texture(&TextureDesc {
            label: None,
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::Direct,
            flags: TextureFlags::empty(),
            mip_levels: 1,
        })?;
        let raw = BarrierResource::Texture(texture.raw());
        submit_declared_texture(&device, &queue, &texture, Access::Write)?;
        assert!(
            queue
                .context
                .lock_usage_tracker()
                .synced_usage(&raw)
                .is_some()
        );
        drop(texture);
        assert_eq!(queue.context.lock_usage_tracker().synced_usage(&raw), None);
        Ok(())
    }

    /// A recorded-but-unsubmitted use keeps the resource alive, and submit
    /// retains that keepalive through derivation: dropping the user's last
    /// reference before submit must not forget the state the submission's
    /// own barrier derivation depends on.
    #[test]
    fn submit_after_user_drop_still_derives_needed_barrier() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let target = buffer(&device)?;
        submit_declared_buffer(&device, &queue, &target, Access::Write)?;
        let mut encoder = device.create_command_encoder(None);
        {
            let mut pass = encoder.begin_compute_pass(None);
            pass.set_pipeline(&pipeline(&device)?);
            pass.declare_uses(&[ResourceUse::buffer(&target, Access::Read)]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let recorded = encoder.finish()?;
        drop(target);
        // Mock validation would reject the read if derivation skipped the
        // write->read barrier because the drop forgot the synced write.
        queue.submit([recorded])?;
        Ok(())
    }

    /// `read_buffer`'s staging buffer is forgotten when freed; only the
    /// source buffer's implicit copy-read remains tracked.
    #[test]
    fn read_buffer_forgets_freed_staging() -> Result<()> {
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let source = buffer(&device)?;
        let mut out = [0u8; 16];
        queue.read_buffer(&source, 0, &mut out)?;
        let tracker = queue.context.lock_usage_tracker();
        assert_eq!(
            tracker.synced_usage(&BarrierResource::Buffer(source.raw())),
            Some(Usage::COPY_READ)
        );
        assert_eq!(tracker.len(), 1, "freed staging handle still tracked");
        Ok(())
    }

    /// Render-target color textures are borrowed: dropping a borrowed clone
    /// must not forget (the handle is still live), dropping the target must.
    #[cfg(feature = "graphics")]
    #[test]
    fn render_target_destroy_forgets_color_texture() -> Result<()> {
        use crate::api::RenderTargetDesc;
        let (device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let target = device.create_render_target(&RenderTargetDesc {
            width: 4,
            height: 4,
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth: None,
            sample_count: crate::types::SampleCount::X1,
        })?;
        let texture = target.texture(0)?;
        let raw = BarrierResource::Texture(texture.raw());
        submit_declared_texture(&device, &queue, &texture, Access::Read)?;
        assert!(
            queue
                .context
                .lock_usage_tracker()
                .synced_usage(&raw)
                .is_some()
        );
        drop(texture);
        assert!(
            queue
                .context
                .lock_usage_tracker()
                .synced_usage(&raw)
                .is_some(),
            "borrowed clone drop must not forget a live handle"
        );
        drop(target);
        assert_eq!(queue.context.lock_usage_tracker().synced_usage(&raw), None);
        Ok(())
    }

    use crate::barrier::Stage;

    /// テクスチャ読み取りをレンダーパスで宣言したときの解決済み使用
    /// （`RenderPass::declare_uses` が積む形）。
    const RENDER_SAMPLED_READ: Usage = Usage {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::VERTEX.union(Stage::FRAGMENT).union(Stage::MESH),
    };
    /// バッファ書き込みをレンダーパスで宣言したときの解決済み使用。
    const RENDER_STORAGE_WRITE: Usage = Usage {
        access: Access::READ.union(Access::WRITE).union(Access::STORAGE),
        stage: Stage::VERTEX.union(Stage::FRAGMENT).union(Stage::MESH),
    };

    fn declared(resource: BarrierResource, usage: Usage) -> GraphCommand {
        GraphCommand::Compute(GpuCommand::DeclaredUses(vec![DeclaredUse {
            resource,
            usage,
        }]))
    }

    fn dispatch() -> GraphCommand {
        GraphCommand::Compute(GpuCommand::Dispatch {
            label: None,
            workgroups_x: 1,
            workgroups_y: 1,
            workgroups_z: 1,
        })
    }

    fn render_segment(attachments: Vec<u64>) -> GraphCommand {
        render_segment_depth(attachments, None)
    }

    fn render_segment_depth(
        attachments: Vec<u64>,
        depth_attachment: Option<Usage>,
    ) -> GraphCommand {
        GraphCommand::Render {
            target: 1,
            colors: Vec::new(),
            attachments,
            depth_attachment,
            commands: Vec::new(),
        }
    }

    fn barriers(commands: &[GraphCommand]) -> Vec<ResourceBarrier> {
        commands
            .iter()
            .filter_map(|command| match command {
                GraphCommand::Compute(GpuCommand::ResourceBarrier(list)) => Some(list.clone()),
                _ => None,
            })
            .flatten()
            .collect()
    }

    #[test]
    fn derive_render_attachment_then_compute_sampled_read() -> Result<()> {
        let attachment = BarrierResource::Texture(10);
        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                render_segment(vec![10]),
                declared(attachment, Usage::COMPUTE_SAMPLED_READ),
                dispatch(),
            ],
            &mut tracker,
        )?;
        // アタッチメント書き込み -> コンピュートのサンプリング読み取りの
        // バリアが宣言マーカー直前（ディスパッチ前）へ導出される。
        assert!(matches!(
            derived.as_slice(),
            [
                GraphCommand::Render { .. },
                GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
                GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
                GraphCommand::Compute(GpuCommand::Dispatch { .. }),
            ]
        ));
        assert_eq!(
            barriers(&derived),
            vec![ResourceBarrier {
                resource: attachment,
                before: Usage::COLOR_ATTACHMENT_WRITE,
                after: Usage::COMPUTE_SAMPLED_READ,
            }]
        );
        Ok(())
    }

    #[test]
    fn derive_compute_write_then_render_declared_read() -> Result<()> {
        let texture = BarrierResource::Texture(11);
        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                declared(texture, Usage::COMPUTE_STORAGE_WRITE),
                dispatch(),
                declared(texture, RENDER_SAMPLED_READ),
                render_segment(vec![10]),
            ],
            &mut tracker,
        )?;
        // バリアはレンダー区間直前の宣言マーカーの前（パス開始前）に入る。
        assert!(matches!(
            derived.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
                GraphCommand::Compute(GpuCommand::Dispatch { .. }),
                GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
                GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
                GraphCommand::Render { .. },
            ]
        ));
        assert_eq!(
            barriers(&derived),
            vec![ResourceBarrier {
                resource: texture,
                before: Usage::COMPUTE_STORAGE_WRITE,
                after: RENDER_SAMPLED_READ,
            }]
        );
        Ok(())
    }

    #[test]
    fn derive_render_read_then_compute_read_needs_no_barrier() -> Result<()> {
        let texture = BarrierResource::Texture(11);
        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                declared(texture, RENDER_SAMPLED_READ),
                render_segment(vec![10]),
                declared(texture, Usage::COMPUTE_SAMPLED_READ),
                dispatch(),
            ],
            &mut tracker,
        )?;
        assert!(barriers(&derived).is_empty(), "{derived:?}");
        Ok(())
    }

    #[test]
    fn derive_render_declared_write_then_compute_read() -> Result<()> {
        // 描画側の宣言書き込みはレンダー区間を跨いでも保持され、
        // 後続の宣言読み取りへバリアが導出される。
        let buffer = BarrierResource::Buffer(20);
        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                declared(buffer, RENDER_STORAGE_WRITE),
                render_segment(vec![10]),
                declared(buffer, Usage::COMPUTE_STORAGE_READ),
                dispatch(),
            ],
            &mut tracker,
        )?;
        assert_eq!(
            barriers(&derived),
            vec![ResourceBarrier {
                resource: buffer,
                before: RENDER_STORAGE_WRITE,
                after: Usage::COMPUTE_STORAGE_READ,
            }]
        );
        Ok(())
    }

    #[test]
    fn derive_depth_write_then_compute_sampled_read() -> Result<()> {
        // 深度アタッチメント書き込み -> コンピュートのサンプリング読み取りの
        // バリアが宣言マーカー直前へ導出される。
        let depth = BarrierResource::DepthAttachment(1);
        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                render_segment_depth(vec![10], Some(Usage::DEPTH_ATTACHMENT_WRITE)),
                declared(depth, Usage::COMPUTE_SAMPLED_READ),
                dispatch(),
            ],
            &mut tracker,
        )?;
        assert!(matches!(
            derived.as_slice(),
            [
                GraphCommand::Render { .. },
                GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
                GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
                GraphCommand::Compute(GpuCommand::Dispatch { .. }),
            ]
        ));
        assert_eq!(
            barriers(&derived),
            vec![ResourceBarrier {
                resource: depth,
                before: Usage::DEPTH_ATTACHMENT_WRITE,
                after: Usage::COMPUTE_SAMPLED_READ,
            }]
        );
        Ok(())
    }

    #[test]
    fn derive_depth_write_then_render_sampled_read() -> Result<()> {
        // 深度書き込み -> 次パスの宣言サンプリング読み取り: バリアは
        // 次パス開始前（宣言マーカーの前）に入る。
        let depth = BarrierResource::DepthAttachment(1);
        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                render_segment_depth(vec![10], Some(Usage::DEPTH_ATTACHMENT_WRITE)),
                declared(depth, RENDER_SAMPLED_READ),
                render_segment(vec![11]),
            ],
            &mut tracker,
        )?;
        assert!(matches!(
            derived.as_slice(),
            [
                GraphCommand::Render { .. },
                GraphCommand::Compute(GpuCommand::ResourceBarrier(_)),
                GraphCommand::Compute(GpuCommand::DeclaredUses(_)),
                GraphCommand::Render { .. },
            ]
        ));
        assert_eq!(
            barriers(&derived),
            vec![ResourceBarrier {
                resource: depth,
                before: Usage::DEPTH_ATTACHMENT_WRITE,
                after: RENDER_SAMPLED_READ,
            }]
        );
        Ok(())
    }

    #[test]
    fn derive_depth_read_then_sampled_read_needs_no_barrier() -> Result<()> {
        // ロード＋深度テストのみ（読み取り）-> サンプリング読み取りは
        // 読み取り -> 読み取りでバリア不要。逆に深度読み取りの後の
        // 宣言書き込みにはバリアが導出される。
        let depth = BarrierResource::DepthAttachment(1);
        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                render_segment_depth(vec![10], Some(Usage::DEPTH_ATTACHMENT_READ)),
                declared(depth, Usage::COMPUTE_SAMPLED_READ),
                dispatch(),
            ],
            &mut tracker,
        )?;
        assert!(barriers(&derived).is_empty(), "{derived:?}");

        let mut tracker = UsageTracker::new();
        let derived = derive_barriers(
            vec![
                render_segment_depth(vec![10], Some(Usage::DEPTH_ATTACHMENT_READ)),
                declared(depth, Usage::COMPUTE_STORAGE_WRITE),
                dispatch(),
            ],
            &mut tracker,
        )?;
        assert_eq!(
            barriers(&derived),
            vec![ResourceBarrier {
                resource: depth,
                before: Usage::DEPTH_ATTACHMENT_READ,
                after: Usage::COMPUTE_STORAGE_WRITE,
            }]
        );
        Ok(())
    }

    #[test]
    fn derive_feedback_loop_declaration_is_rejected() {
        // 自パスの深度／カラーアタッチメントのサンプリング宣言は弾く。
        let depth = BarrierResource::DepthAttachment(1);
        let mut tracker = UsageTracker::new();
        assert!(
            derive_barriers(
                vec![
                    declared(depth, RENDER_SAMPLED_READ),
                    render_segment_depth(vec![10], Some(Usage::DEPTH_ATTACHMENT_WRITE)),
                ],
                &mut tracker,
            )
            .is_err()
        );
        let mut tracker = UsageTracker::new();
        assert!(
            derive_barriers(
                vec![
                    declared(BarrierResource::Texture(10), RENDER_SAMPLED_READ),
                    render_segment(vec![10]),
                ],
                &mut tracker,
            )
            .is_err()
        );
        // ATTACHMENT 種別の宣言はパス開始前のバリア導出用として許す。
        let mut tracker = UsageTracker::new();
        assert!(
            derive_barriers(
                vec![
                    declared(BarrierResource::Texture(10), Usage::COLOR_ATTACHMENT_WRITE),
                    render_segment(vec![10]),
                ],
                &mut tracker,
            )
            .is_ok()
        );
    }

    #[test]
    fn wait_timeout_returns_submit_timeout_for_incomplete_submission() -> Result<()> {
        let (_device, queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let completed = queue.submit([])?;
        queue.wait_timeout(completed, Duration::ZERO)?;

        let incomplete = SubmissionIndex::new(queue.context.id(), u64::MAX);
        let error = queue
            .wait_timeout(incomplete, Duration::from_millis(1))
            .expect_err("future submission cannot complete");
        assert!(matches!(
            error,
            NgpuError::SubmitTimeout { timeout } if timeout == Duration::from_millis(1)
        ));
        Ok(())
    }
}

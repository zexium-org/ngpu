//! 提出とホスト書き込み。

use super::Result;
use super::encoder::{CommandBuffer, CommandEncoder};
use super::resource::{Buffer, Texture, TextureDataLayout, backend_of};
use crate::backend::{GpuCommand, GraphCommand};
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
        for buffer in buffers {
            if !Arc::ptr_eq(&buffer.runtime.inner, &self.context.runtime().inner) {
                return Err(NgpuError::Validation(
                    "command buffer was recorded on a different device".to_owned(),
                ));
            }
            commands.extend(buffer.commands);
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
            lower_compute_bindings(&mut commands)?;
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
            .map_err(crate::error::NgpuError::from_backend)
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
            .map_err(crate::error::NgpuError::from_backend)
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
    use crate::api::Device;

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

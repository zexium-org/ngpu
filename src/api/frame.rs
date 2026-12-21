//! フレーム単位のリニアアロケータ。
//!
//! UI の頂点・インスタンス・毎フレームの定数など、フレーム終了で一括失効するデータ向け。
//! 領域確保はポインタ加算のみ（ロックなし）。1 フレームの領域は 1 本の CPU 書き込み可能
//! バッファの部分範囲で、`frames_in_flight` 本を輪番で使う。

use super::{BindlessId, Buffer, BufferDesc, Device, Queue, Result};
use crate::error::NgpuError;
use crate::frame_arena::{ArenaAlign, ArenaCursor, ArenaError, ArenaRange, FrameRing, RingError};
use crate::signal::{OversubscribedReason, Signal, push_sync_signal};
use crate::types::{BufferFlags, BufferKind, ResourceAccess};
use crate::use_stamp::{StampGuard, UseStamp};
use std::sync::Arc;

/// 領域の用途。用途ごとに開始アドレスの最小アラインメントが決まる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaUsage {
    /// ストレージバッファ読み取り（16 バイト境界）。
    Storage,
    /// 頂点入力（16 バイト境界）。
    Vertex,
    /// インデックス入力（4 バイト境界）。
    Index,
    /// 間接引数（4 バイト境界）。
    Indirect,
}

impl ArenaUsage {
    const fn min_align(self) -> ArenaAlign {
        match self {
            Self::Storage | Self::Vertex => ArenaAlign::A16,
            Self::Index | Self::Indirect => ArenaAlign::A4,
        }
    }
}

/// [`FrameArena::new`] の記述子。
#[derive(Debug, Clone)]
pub struct FrameArenaDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// 1 フレームあたりのバイト数（0 不可、4 の倍数）。
    pub capacity: u32,
    /// 輪番するフレーム数（0 不可）。
    pub frames_in_flight: u32,
}

/// フレーム単位のリニアアロケータ。1 つの [`Queue`] とだけ組で使う。
pub struct FrameArena {
    ring: FrameRing<Buffer>,
    capacity: u32,
}

impl FrameArena {
    /// アリーナを作る。
    ///
    /// # Errors
    /// `capacity` が 0 または 4 の倍数でない、`frames_in_flight` が 0、またはバッファ作成に失敗した場合。
    pub fn new(device: &Device, desc: &FrameArenaDesc<'_>) -> Result<Self> {
        if desc.capacity == 0 || !desc.capacity.is_multiple_of(4) {
            return Err(NgpuError::Validation(
                "frame arena capacity must be a non-zero multiple of 4".to_owned(),
            ));
        }
        let buffers = (0..desc.frames_in_flight)
            .map(|_| {
                device.create_buffer(&BufferDesc {
                    label: desc.label,
                    size: u64::from(desc.capacity),
                    kind: BufferKind::Scattered,
                    element_stride: Some(4),
                    flags: BufferFlags::CPU_WRITABLE,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ring = FrameRing::new(buffers, desc.capacity).ok_or_else(|| {
            NgpuError::Validation("frame arena needs at least one frame in flight".to_owned())
        })?;
        Ok(Self {
            ring,
            capacity: desc.capacity,
        })
    }

    /// 1 フレームあたりのバイト数。
    #[must_use]
    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// 容量不足で失敗した確保が要求した最大の終端オフセット。容量見直しの指標。
    #[must_use]
    pub fn high_water(&self) -> u64 {
        self.ring.high_water()
    }

    /// 次のフレームを開く。再利用するフレームの GPU 完了を必要なら待つ。
    ///
    /// 返したスコープの破棄でフレームが閉じる。
    ///
    /// # Errors
    /// 別のフレームが開いている、再利用するフレームを参照する記録が提出も破棄もされていない、
    /// または待機に失敗した場合。
    pub fn begin<'a>(&'a self, queue: &'a Queue) -> Result<FrameScope<'a>> {
        let context = queue.context();
        let frame = match self.ring.begin(context.gpu_progress()) {
            Err(RingError::Busy(token)) => {
                context.wait_until(token)?;
                self.ring.begin(context.gpu_progress())
            }
            outcome => outcome,
        }
        .map_err(|error| match error {
            RingError::AlreadyOpen => {
                NgpuError::Validation("a frame is already open on this arena".to_owned())
            }
            RingError::Pending => NgpuError::Validation(
                "a command buffer using the next frame slot is neither submitted nor dropped"
                    .to_owned(),
            ),
            RingError::Busy(_) | RingError::Empty => {
                NgpuError::Validation("frame slot is not reusable".to_owned())
            }
        })?;
        Ok(FrameScope {
            arena: self,
            queue,
            buffer: frame.resource,
            cursor: frame.cursor,
            stamp: frame.stamp,
            guard: Some(frame.guard),
        })
    }
}

/// 開いているフレーム。破棄で閉じる。
pub struct FrameScope<'a> {
    arena: &'a FrameArena,
    queue: &'a Queue,
    buffer: &'a Buffer,
    cursor: &'a ArenaCursor,
    stamp: Arc<UseStamp>,
    /// フレーム自身の使用ガード。生きている間スロット再利用を止める。
    guard: Option<StampGuard>,
}

impl FrameScope<'_> {
    /// `len` バイトの領域を確保する。内容は未定義。
    ///
    /// # Errors
    /// `len` が 0、またはフレームの容量を超える場合。
    pub fn alloc(&self, len: u32, usage: ArenaUsage) -> Result<FrameSlice<'_>> {
        let range = self
            .cursor
            .alloc(len, usage.min_align())
            .map_err(|error| match error {
                ArenaError::ZeroLength => {
                    NgpuError::Validation("frame allocation length must be non-zero".to_owned())
                }
                ArenaError::Exhausted {
                    requested,
                    capacity,
                } => {
                    push_sync_signal(Signal::Oversubscribed {
                        reason: OversubscribedReason::BufferHeap,
                        size_hint: u64::from(requested),
                    });
                    NgpuError::Validation(format!(
                        "frame arena exhausted: {requested} bytes requested, frame capacity {capacity}"
                    ))
                }
            })?;
        Ok(FrameSlice {
            buffer: self.buffer,
            queue: self.queue,
            stamp: &self.stamp,
            range,
        })
    }
}

impl Drop for FrameScope<'_> {
    fn drop(&mut self) {
        // 自分のガードを先に外してから閉じる。閉じた後に自フレーム起因の Pending を
        // 見せないため（記録側のガードが残っていればそちらで Pending になる）。
        // 閉じるまでは AlreadyOpen なので、この間に再利用が始まることもない。
        drop(self.guard.take());
        self.arena.ring.close();
    }
}

/// フレーム内の確保済み領域。フレームの終了後は使えない。
pub struct FrameSlice<'f> {
    buffer: &'f Buffer,
    queue: &'f Queue,
    stamp: &'f Arc<UseStamp>,
    range: ArenaRange,
}

impl FrameSlice<'_> {
    /// アリーナバッファ内の開始バイト位置。
    #[must_use]
    pub const fn offset(&self) -> u32 {
        self.range.offset
    }

    /// 領域のバイト数。
    #[must_use]
    pub const fn byte_len(&self) -> u32 {
        self.range.len
    }

    /// `data` を領域の先頭へ書き込む。
    ///
    /// # Errors
    /// `data` が領域より長い、またはバックエンドが書き込みに失敗した場合。
    pub fn write(&self, data: &[u8]) -> Result<()> {
        let fits = u32::try_from(data.len()).is_ok_and(|len| len <= self.range.len);
        if !fits {
            return Err(NgpuError::Validation(format!(
                "write of {} bytes exceeds frame slice of {} bytes",
                data.len(),
                self.range.len
            )));
        }
        self.queue
            .write_buffer(self.buffer, u64::from(self.range.offset), data)
    }

    /// シェーダーへ渡す push 値 `[バッファの bindless ID, 領域の開始バイト位置]`。
    ///
    /// 生のスロット番号を返すため `set_bindings` の検証は通らない。ID は
    /// 呼び出し時点で生きているアリーナバッファから発行されるので、この
    /// スライスとアリーナが生きている間だけ使うこと。
    ///
    /// # Errors
    /// バッファが bindless 登録されていない場合。
    pub fn push_words(&self) -> Result<[u32; 2]> {
        let id: BindlessId = self
            .buffer
            .bindless_id(ResourceAccess::Read)
            .ok_or_else(|| {
                NgpuError::Validation("frame arena buffer has no bindless id".to_owned())
            })?;
        Ok([id.get(), self.range.offset])
    }

    pub(super) const fn buffer(&self) -> &Buffer {
        self.buffer
    }

    pub(super) fn stamp_guard(&self) -> StampGuard {
        self.stamp.acquire()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Device, Queue) {
        Device::new((*crate::test_support::mock_runtime()).clone()).expect("mock device")
    }

    fn desc(capacity: u32, frames_in_flight: u32) -> FrameArenaDesc<'static> {
        FrameArenaDesc {
            label: Some("test_arena"),
            capacity,
            frames_in_flight,
        }
    }

    #[test]
    fn invalid_descriptors_are_rejected() {
        let (device, _queue) = fixture();
        assert!(FrameArena::new(&device, &desc(0, 2)).is_err());
        assert!(FrameArena::new(&device, &desc(10, 2)).is_err());
        assert!(FrameArena::new(&device, &desc(64, 0)).is_err());
    }

    #[test]
    fn second_open_frame_is_rejected() {
        let (device, queue) = fixture();
        let arena = FrameArena::new(&device, &desc(64, 2)).unwrap();
        let scope = arena.begin(&queue).unwrap();
        assert!(arena.begin(&queue).is_err());
        drop(scope);
        assert!(arena.begin(&queue).is_ok());
    }

    #[test]
    fn allocation_follows_usage_alignment_and_capacity() {
        let (device, queue) = fixture();
        let arena = FrameArena::new(&device, &desc(64, 2)).unwrap();
        let scope = arena.begin(&queue).unwrap();
        assert_eq!(scope.alloc(1, ArenaUsage::Storage).unwrap().offset(), 0);
        assert_eq!(scope.alloc(1, ArenaUsage::Index).unwrap().offset(), 4);
        assert_eq!(scope.alloc(1, ArenaUsage::Vertex).unwrap().offset(), 16);
        assert!(scope.alloc(64, ArenaUsage::Storage).is_err());
        assert!(scope.alloc(0, ArenaUsage::Storage).is_err());
        assert_eq!(arena.high_water(), 96);
    }

    #[test]
    fn write_longer_than_slice_is_rejected() {
        let (device, queue) = fixture();
        let arena = FrameArena::new(&device, &desc(64, 1)).unwrap();
        let scope = arena.begin(&queue).unwrap();
        let slice = scope.alloc(8, ArenaUsage::Storage).unwrap();
        assert!(slice.write(&[0; 9]).is_err());
        assert!(slice.write(&[1; 8]).is_ok());
    }

    #[test]
    fn unsubmitted_recording_blocks_slot_reuse_until_dropped() {
        let (device, queue) = fixture();
        let arena = FrameArena::new(&device, &desc(64, 1)).unwrap();
        let mut encoder = device.create_command_encoder(Some("frame_use"));
        {
            let scope = arena.begin(&queue).unwrap();
            let slice = scope.alloc(16, ArenaUsage::Storage).unwrap();
            encoder.use_frame_slice(&slice);
        }
        assert!(arena.begin(&queue).is_err(), "recording still pending");
        drop(encoder);
        assert!(arena.begin(&queue).is_ok());
    }

    #[test]
    fn submitted_recording_releases_slot() {
        let (device, queue) = fixture();
        let arena = FrameArena::new(&device, &desc(64, 1)).unwrap();
        let mut encoder = device.create_command_encoder(Some("frame_submit"));
        {
            let scope = arena.begin(&queue).unwrap();
            let slice = scope.alloc(16, ArenaUsage::Storage).unwrap();
            encoder.use_frame_slice(&slice);
        }
        queue.submit([encoder.finish().unwrap()]).unwrap();
        assert!(arena.begin(&queue).is_ok());
    }
}

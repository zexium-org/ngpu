//! 3 スロットのテクスチャ読み戻しリング。GPU 完了を待たずに次フレームを記録できる。
//!
//! 手順: `ReadbackRing::record_copy` → `Queue::submit` → `ReadbackRing::commit`
//! → 後続フレームで `ReadbackRing::try_read`。

use crate::api::{
    CommandEncoder, Device, Maintain, Queue, Result, SubmissionIndex, Texture, backend_of,
};
use crate::backend::BarrierResource;
use crate::error::NgpuError;
use crate::texture::TextureCopyFootprint;
use crate::types::TextureFormat;

/// リングのスロット数。
pub const READBACK_SLOTS: usize = 3;

/// 記録済みコピーを指すチケット。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadbackTicket(usize);

#[derive(Clone, Copy)]
enum SlotState {
    Free,
    Recorded,
    InFlight(SubmissionIndex),
}

struct Slot {
    staging: u64,
    state: SlotState,
}

/// 固定寸法・固定形式のテクスチャ読み戻しリング。
pub struct ReadbackRing {
    queue: Queue,
    layout: TextureCopyFootprint,
    slots: Vec<Slot>,
    next: usize,
}

impl ReadbackRing {
    /// `width` × `height` の `format` 用リングを確保する。
    ///
    /// # Errors
    /// 寸法が 0、またはステージング確保に失敗した場合。
    pub fn new(
        device: &Device,
        queue: &Queue,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<Self> {
        Self::for_extent(device, queue, (width, height, format), 0)
    }

    /// `texture` の `mip_level` 段用のリングを確保する。
    ///
    /// # Errors
    /// `mip_level` が範囲外、またはステージング確保に失敗した場合。
    pub fn for_mip(
        device: &Device,
        queue: &Queue,
        texture: &Texture,
        mip_level: u32,
    ) -> Result<Self> {
        let (width, height) = texture.mip_extent(mip_level).ok_or_else(|| {
            NgpuError::Validation(format!(
                "mip_level {mip_level} is out of range for the texture"
            ))
        })?;
        Self::for_extent(device, queue, (width, height, texture.format()), mip_level)
    }

    fn for_extent(
        device: &Device,
        queue: &Queue,
        (width, height, format): (u32, u32, TextureFormat),
        mip_level: u32,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(NgpuError::Validation(
                "readback extent must be non-zero".to_owned(),
            ));
        }
        let runtime = device.runtime();
        let layout = {
            let backend = backend_of(runtime);
            backend.query_texture_copy_footprint(runtime.inner.handle, width, height, format)
        }
        .map(|footprint| TextureCopyFootprint {
            mip_level,
            ..footprint
        })
        .map_err(crate::error::NgpuError::from_backend)?;
        let mut ring = Self {
            queue: queue.clone(),
            layout,
            slots: Vec::with_capacity(READBACK_SLOTS),
            next: 0,
        };
        for _ in 0..READBACK_SLOTS {
            let allocated = {
                let backend = backend_of(runtime);
                backend.alloc_texture_readback_staging(runtime.inner.handle, layout)
            };
            ring.slots.push(Slot {
                staging: allocated.map_err(crate::error::NgpuError::from_backend)?,
                state: SlotState::Free,
            });
        }
        Ok(ring)
    }

    /// 読み戻しに必要な出力バイト数。
    ///
    /// # Errors
    /// サイズが `usize` に収まらない場合。
    pub fn byte_len(&self) -> Result<usize> {
        usize::try_from(self.layout.logical_bytes)
            .map_err(|error| NgpuError::Validation(error.to_string()))
    }

    /// 次の空きスロットへ `texture` のコピーを記録する。`texture` は `COPY_SRC` 可能な状態であること。
    ///
    /// # Errors
    /// 寸法・形式がリングと不一致、または空きスロットが無い場合。
    pub fn record_copy(
        &mut self,
        encoder: &mut CommandEncoder,
        texture: &Texture,
    ) -> Result<ReadbackTicket> {
        if texture.mip_extent(self.layout.mip_level)
            != Some((self.layout.width, self.layout.height))
            || texture.format() != self.layout.format
        {
            return Err(NgpuError::Validation(
                "texture extent or format differs from the readback ring".to_owned(),
            ));
        }
        let index = self.next;
        let layout = self.layout;
        let slot = self
            .slots
            .get_mut(index)
            .filter(|slot| matches!(slot.state, SlotState::Free))
            .ok_or_else(|| {
                NgpuError::Validation(
                    "readback ring is full; read or drop pending copies".to_owned(),
                )
            })?;
        encoder.copy_texture_to_staging(texture, slot.staging, layout);
        slot.state = SlotState::Recorded;
        self.next = (index + 1) % READBACK_SLOTS;
        Ok(ReadbackTicket(index))
    }

    fn slot_in(&mut self, ticket: ReadbackTicket, expected: &str) -> Result<&mut Slot> {
        self.slots.get_mut(ticket.0).ok_or_else(|| {
            NgpuError::Validation(format!("unknown readback ticket; expected {expected}"))
        })
    }

    /// 提出済みコピーを `index` に紐付ける。
    ///
    /// # Errors
    /// チケットが `record_copy` 直後の状態でない場合。
    pub fn commit(&mut self, ticket: ReadbackTicket, index: SubmissionIndex) -> Result<()> {
        let slot = self.slot_in(ticket, "a recorded ticket")?;
        if !matches!(slot.state, SlotState::Recorded) {
            return Err(NgpuError::Validation(
                "ticket is not in the recorded state".to_owned(),
            ));
        }
        slot.state = SlotState::InFlight(index);
        Ok(())
    }

    /// 完了していれば `out` へ密詰めバイト列を読み出してスロットを解放する。未完了は `Ok(false)`。
    ///
    /// # Errors
    /// チケットが未コミット、`out` の長さが [`Self::byte_len`] と異なる、または読み出しに失敗した場合。
    pub fn try_read(&mut self, ticket: ReadbackTicket, out: &mut [u8]) -> Result<bool> {
        if out.len() != self.byte_len()? {
            return Err(NgpuError::Validation(format!(
                "output is {} bytes, expected {}",
                out.len(),
                self.layout.logical_bytes
            )));
        }
        let layout = self.layout;
        let queue = self.queue.clone();
        let slot = self.slot_in(ticket, "a committed ticket")?;
        let SlotState::InFlight(index) = slot.state else {
            return Err(NgpuError::Validation("ticket is not committed".to_owned()));
        };
        if !queue.is_complete(index) {
            return Ok(false);
        }
        let read = {
            let backend = backend_of(queue.context().runtime());
            backend.read_texture_readback_staging(slot.staging, layout, out)
        };
        read.map_err(crate::error::NgpuError::from_backend)?;
        slot.state = SlotState::Free;
        Ok(true)
    }
}

impl Drop for ReadbackRing {
    fn drop(&mut self) {
        for slot in &self.slots {
            if let SlotState::InFlight(index) = slot.state
                && let Err(error) = self.queue.poll(Maintain::WaitForSubmission(index))
            {
                tracing::warn!(
                    ?error,
                    "readback ring dropped while a copy could not be awaited"
                );
            }
        }
        // Staging buffers entered the tracker as implicit copy writes;
        // forget each before freeing so reused handles start clean. (While
        // the ring lives, slot reuse keeps its state: it is the same
        // physical buffer, like a pooled texture.)
        let runtime = self.queue.context().runtime();
        for slot in &self.slots {
            runtime.forget_barrier_resource(BarrierResource::Buffer(slot.staging));
        }
        {
            let backend = &runtime.inner.backend;
            for slot in &self.slots {
                backend.free_readback_buffer(slot.staging);
            }
        }
    }
}

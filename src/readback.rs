//! Texture readback ring with a caller-chosen slot count: record the
//! next frame without waiting while earlier copies are in flight.
//!
//! `record_copy` -> submit -> `commit` -> later `try_read`.

use crate::api::{
    CommandEncoder, Device, Maintain, Queue, Result, SubmissionIndex, Texture, backend_of,
};
use crate::backend::BarrierResource;
use crate::error::NgpuError;
use crate::texture::TextureCopyFootprint;
use crate::types::TextureFormat;

/// Ticket for a recorded copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "commit or read the ticket to obtain the copied data"]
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

/// Fixed-size/format texture readback ring.
pub struct ReadbackRing {
    queue: Queue,
    layout: TextureCopyFootprint,
    slots: Vec<Slot>,
    next: usize,
}

impl ReadbackRing {
    /// Allocate a ring of `slots` staging buffers for `width` x
    /// `height` `format`. More slots let more copies stay in flight
    /// before `record_copy` reports the ring full.
    ///
    /// # Errors
    /// Zero dimension or staging allocation fails.
    pub fn new(
        device: &Device,
        queue: &Queue,
        width: u32,
        height: u32,
        format: TextureFormat,
        slots: std::num::NonZeroUsize,
    ) -> Result<Self> {
        Self::for_extent(device, queue, (width, height, format), 0, slots)
    }

    /// Allocate a ring of `slots` staging buffers for `texture`'s
    /// `mip_level`.
    ///
    /// # Errors
    /// `mip_level` out of range or staging allocation fails.
    pub fn for_mip(
        device: &Device,
        queue: &Queue,
        texture: &Texture,
        mip_level: u32,
        slots: std::num::NonZeroUsize,
    ) -> Result<Self> {
        let (width, height) = texture.mip_extent(mip_level).ok_or_else(|| {
            NgpuError::Validation(format!(
                "mip_level {mip_level} is out of range for the texture"
            ))
        })?;
        Self::for_extent(
            device,
            queue,
            (width, height, texture.format()),
            mip_level,
            slots,
        )
    }

    fn for_extent(
        device: &Device,
        queue: &Queue,
        (width, height, format): (u32, u32, TextureFormat),
        mip_level: u32,
        slots: std::num::NonZeroUsize,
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
        let mut slot_vec = Vec::new();
        slot_vec.try_reserve_exact(slots.get()).map_err(|error| {
            NgpuError::Validation(format!("readback slot count too large: {error}"))
        })?;
        let mut ring = Self {
            queue: queue.clone(),
            layout,
            slots: slot_vec,
            next: 0,
        };
        for _ in 0..slots.get() {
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

    /// Output bytes needed.
    ///
    /// # Errors
    /// Size does not fit `usize`.
    pub fn byte_len(&self) -> Result<usize> {
        usize::try_from(self.layout.logical_bytes)
            .map_err(|error| NgpuError::Validation(error.to_string()))
    }

    /// Record a copy of `texture` (must be `COPY_SRC`-capable) to a free slot.
    ///
    /// # Errors
    /// Size/format mismatch or no free slot.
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
        self.next = (index + 1) % self.slots.len();
        Ok(ReadbackTicket(index))
    }

    fn slot_in(&mut self, ticket: ReadbackTicket, expected: &str) -> Result<&mut Slot> {
        self.slots.get_mut(ticket.0).ok_or_else(|| {
            NgpuError::Validation(format!("unknown readback ticket; expected {expected}"))
        })
    }

    /// Bind a submitted copy to `index`.
    ///
    /// # Errors
    /// Ticket is not in post-`record_copy` state.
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

    /// If complete, read tightly packed bytes into `out`, free the slot,
    /// return `true`; incomplete returns `Ok(false)`.
    ///
    /// # Errors
    /// Uncommitted ticket, wrong `out` length, or read fails.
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
        // Forget staging before freeing; while the ring lives, slot reuse
        // keeps state (same physical buffer, like a pooled texture).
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

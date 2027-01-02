//! Texture readback ring with a caller-chosen slot count: record the
//! next frame without waiting while earlier copies are in flight.
//!
//! `record_copy` -> submit -> `commit` -> later `try_read`. The ticket
//! state is a type parameter, so reading before `commit` (or committing
//! twice) does not compile:
//!
//! ```compile_fail
//! use ngpu::api::readback::{ReadbackRecorded, ReadbackRing, ReadbackTicket};
//! fn read_too_early(
//!     ring: &mut ReadbackRing<'d>,
//!     ticket: ReadbackTicket<'d, ReadbackRecorded>,
//!     out: &mut [u8],
//! ) {
//!     let _ = ring.try_read(ticket, out);
//! }
//! ```

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::api::device::{Device, Maintain, Queue, SubmissionIndex};
use crate::api::encoder::CommandEncoder;
use crate::api::error::Result;
use crate::api::resource::{Texture, TextureKindMarker};
use crate::api::resource_impl::backend_of;
use crate::backend::{BarrierResource, BufferHandle};
use crate::error::NgpuError;
use crate::texture::TextureCopyFootprint;
use crate::types::TextureFormat;

/// Ticket state: copy recorded, not yet bound to a submission.
#[derive(Debug, PartialEq, Eq)]
pub struct ReadbackRecorded;

/// Ticket state: copy bound to a submission, readable once complete.
#[derive(Debug, PartialEq, Eq)]
pub struct ReadbackCommitted;

/// Ticket for one ring slot, in state `S` ([`ReadbackRecorded`] or
/// [`ReadbackCommitted`]). Consumed by `commit` / `try_read`; dropping it
/// abandons the slot until the ring is dropped.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "commit or read the ticket to obtain the copied data"]
pub struct ReadbackTicket<'d, S> {
    ring: u64,
    slot: usize,
    state: PhantomData<(S, crate::api::brand::Brand<'d>)>,
}

/// Outcome of [`ReadbackRing::try_read`].
#[derive(Debug)]
#[must_use = "a pending ticket must be read again to obtain the copied data"]
pub enum ReadbackOutcome<'d> {
    /// Submission incomplete; read again later with the returned ticket.
    Pending(ReadbackTicket<'d, ReadbackCommitted>),
    /// Bytes written to the output slice; the slot is free again.
    Done,
}

/// Failed `commit` / `try_read`; the ticket is returned so the slot
/// is not abandoned by a recoverable error (wrong output length,
/// wrong ring). Converting to [`NgpuError`] with `?` drops it.
#[derive(Debug)]
#[must_use = "the returned ticket still owns its ring slot"]
pub struct ReadbackError<'d, S> {
    /// Why the operation failed.
    pub error: NgpuError,
    /// The ticket, unchanged, for a retry.
    pub ticket: ReadbackTicket<'d, S>,
}

impl<'d, S> From<ReadbackError<'d, S>> for NgpuError {
    fn from(failure: ReadbackError<'d, S>) -> Self {
        failure.error
    }
}

static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
enum SlotState<'d> {
    Free,
    Recorded,
    InFlight(SubmissionIndex<'d>),
}

struct Slot<'d> {
    staging: BufferHandle,
    state: SlotState<'d>,
}

/// Fixed-size/format texture readback ring.
pub struct ReadbackRing<'d> {
    id: u64,
    queue: Queue<'d>,
    layout: TextureCopyFootprint,
    slots: Vec<Slot<'d>>,
    next: usize,
}

impl<'d> ReadbackRing<'d> {
    /// Allocate a ring of `slots` staging buffers for `width` x
    /// `height` `format`. More slots let more copies stay in flight
    /// before `record_copy` reports the ring full.
    ///
    /// # Errors
    /// Zero dimension or staging allocation fails.
    pub fn new(
        device: &Device<'d>,
        queue: &Queue<'d>,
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
    pub fn for_mip<K: TextureKindMarker>(
        device: &Device<'d>,
        queue: &Queue<'d>,
        texture: &Texture<'d, K>,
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
        device: &Device<'d>,
        queue: &Queue<'d>,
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
            id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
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
    pub fn record_copy<K: TextureKindMarker>(
        &mut self,
        encoder: &mut CommandEncoder<'d>,
        texture: &Texture<'d, K>,
    ) -> Result<ReadbackTicket<'d, ReadbackRecorded>> {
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
        Ok(ReadbackTicket {
            ring: self.id,
            slot: index,
            state: PhantomData,
        })
    }

    /// The slot named by `ticket`, if the ticket was issued by this
    /// ring. Ticket state order is proven by the type parameter; ring
    /// identity is the one fact left to check at runtime.
    fn slot_in<S>(&mut self, ticket: &ReadbackTicket<'d, S>) -> Result<&mut Slot<'d>> {
        if ticket.ring != self.id {
            return Err(NgpuError::Validation(
                "readback ticket belongs to a different ring".to_owned(),
            ));
        }
        self.slots.get_mut(ticket.slot).ok_or_else(|| {
            NgpuError::Validation("readback ticket belongs to a different ring".to_owned())
        })
    }

    /// Bind a submitted copy to `index`.
    ///
    /// # Errors
    /// Ticket was issued by a different ring; the error returns it.
    pub fn commit(
        &mut self,
        ticket: ReadbackTicket<'d, ReadbackRecorded>,
        index: SubmissionIndex<'d>,
    ) -> std::result::Result<
        ReadbackTicket<'d, ReadbackCommitted>,
        ReadbackError<'d, ReadbackRecorded>,
    > {
        let slot = match self.slot_in(&ticket) {
            Ok(slot) => slot,
            Err(error) => return Err(ReadbackError { error, ticket }),
        };
        slot.state = SlotState::InFlight(index);
        Ok(ReadbackTicket {
            ring: ticket.ring,
            slot: ticket.slot,
            state: PhantomData,
        })
    }

    /// If complete, read tightly packed bytes into `out`, free the slot,
    /// and return [`ReadbackOutcome::Done`]; if incomplete, return
    /// [`ReadbackOutcome::Pending`] with the ticket for a later retry.
    ///
    /// # Errors
    /// Ticket was issued by a different ring, wrong `out` length, or
    /// read fails. The error returns the ticket for a retry.
    pub fn try_read(
        &mut self,
        ticket: ReadbackTicket<'d, ReadbackCommitted>,
        out: &mut [u8],
    ) -> std::result::Result<ReadbackOutcome<'d>, ReadbackError<'d, ReadbackCommitted>> {
        let fail = |error, ticket| ReadbackError { error, ticket };
        match self.byte_len() {
            Ok(expected) if out.len() == expected => {}
            Ok(_) => {
                return Err(fail(
                    NgpuError::Validation(format!(
                        "output is {} bytes, expected {}",
                        out.len(),
                        self.layout.logical_bytes
                    )),
                    ticket,
                ));
            }
            Err(error) => return Err(fail(error, ticket)),
        }
        let layout = self.layout;
        let queue = self.queue.clone();
        let slot = match self.slot_in(&ticket) {
            Ok(slot) => slot,
            Err(error) => return Err(fail(error, ticket)),
        };
        // A committed ticket from this ring always names an in-flight
        // slot: the ticket is consumed on read and cannot be copied.
        let SlotState::InFlight(index) = slot.state else {
            return Err(fail(
                NgpuError::Validation("readback ticket belongs to a different ring".to_owned()),
                ticket,
            ));
        };
        if !queue.is_complete(index) {
            return Ok(ReadbackOutcome::Pending(ticket));
        }
        let read = {
            let backend = backend_of(queue.context().runtime());
            backend.read_texture_readback_staging(slot.staging, layout, out)
        };
        if let Err(error) = read {
            return Err(fail(crate::error::NgpuError::from_backend(error), ticket));
        }
        slot.state = SlotState::Free;
        Ok(ReadbackOutcome::Done)
    }
}

impl Drop for ReadbackRing<'_> {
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

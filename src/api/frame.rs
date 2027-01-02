//! Per-frame linear arena: allocations are subranges of one CPU-writable buffer,
//! rotated over `frames_in_flight` frames and invalidated together at frame end.

use super::device::SlotPolicy;
use super::device::{Device, Queue};
use super::encoder::FrameCommandEncoder;
use super::error::Result;
use super::resource::BufferSlice;
use super::resource::{AnyAccess, AnyCategory, ScatteredKind};
use super::resource::{BindlessId, Buffer, BufferDesc};
use crate::error::NgpuError;
use crate::frame_arena::{ArenaAlign, ArenaError, ArenaRange, FrameRing, RingError};
use crate::signal::{OversubscribedReason, Signal, push_sync_signal};
use crate::types::{BufferUsage, MemoryPlacement, PushWords, ResourceAccess};
use crate::use_stamp::{StampGuard, UseStamp};
use std::sync::Arc;

/// Allocation use; determines minimum start alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaUsage {
    /// Storage-buffer read (16-byte alignment).
    Storage,
    /// Vertex input (16-byte alignment).
    Vertex,
    /// Index input (4-byte alignment).
    Index,
    /// Indirect arguments (4-byte alignment).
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

#[derive(Debug, Clone)]
/// Frame arena creation descriptor.
pub struct FrameArenaDesc<'a> {
    /// Optional label.
    pub label: Option<&'a str>,
    /// Bytes per frame (multiple of 4).
    pub capacity: std::num::NonZeroU32,
    /// Frames rotated through.
    pub frames_in_flight: std::num::NonZeroU32,
}

/// Per-frame linear allocator; pair with exactly one [`Queue`].
pub struct FrameArena<'d> {
    ring: FrameRing<Buffer<'d, ScatteredKind>>,
    capacity: u32,
}

impl<'d> FrameArena<'d> {
    /// Create an arena.
    ///
    /// # Errors
    /// `capacity` is not a multiple of 4, slots are exhausted
    /// under `policy`, or buffer creation fails.
    pub fn new(device: &Device<'d>, policy: SlotPolicy, desc: &FrameArenaDesc<'_>) -> Result<Self> {
        if !desc.capacity.get().is_multiple_of(4) {
            return Err(NgpuError::Validation(
                "frame arena capacity must be a multiple of 4".to_owned(),
            ));
        }
        let buffers = (0..desc.frames_in_flight.get())
            .map(|_| {
                device.create_buffer(
                    policy,
                    &BufferDesc {
                        label: desc.label,
                        size: std::num::NonZeroU64::from(desc.capacity),
                        kind: ScatteredKind {
                            element_stride: Some(crate::types::nonzero_u32::<4>()),
                            placement: MemoryPlacement::CpuWritable,
                        },
                        usage: BufferUsage::empty(),
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let ring = FrameRing::new(buffers, desc.capacity.get()).ok_or_else(|| {
            NgpuError::Validation("frame arena needs at least one frame in flight".to_owned())
        })?;
        Ok(Self {
            ring,
            capacity: desc.capacity.get(),
        })
    }

    /// Bytes per frame.
    #[must_use]
    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Largest end offset requested by a failed allocation; sizing hint.
    #[must_use]
    pub fn high_water(&self) -> u64 {
        self.ring.high_water()
    }

    /// Open the next frame, waiting for GPU completion of the reused frame if needed.
    /// Dropping the scope closes the frame.
    ///
    /// The scope holds the mutable borrow of the arena: opening a
    /// second frame while one is alive does not compile.
    ///
    /// ```compile_fail
    /// use ngpu::api::pool::FrameArena;
    /// use ngpu::api::device::Queue;
    /// fn twice(arena: &mut FrameArena<'_>, queue: &Queue<'_>) {
    ///     let _scope = arena.begin(queue);
    ///     let _again = arena.begin(queue);
    /// }
    /// ```
    ///
    /// # Errors
    /// A recording referencing the reused frame is neither submitted nor dropped, or waiting fails.
    pub fn begin<'a>(&'a mut self, queue: &'a Queue<'d>) -> Result<FrameScope<'d, 'a>> {
        let context = queue.context();
        let frame = match self.ring.begin(context.gpu_progress()) {
            Err(RingError::Busy(token)) => {
                context.wait_until(token)?;
                self.ring.begin(context.gpu_progress())
            }
            outcome => outcome,
        }
        .map_err(|error| match error {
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
            index: frame.index,
            stamp: frame.stamp,
            guard: Some(frame.guard),
        })
    }
}

/// An open frame; closes on drop. Holds the mutable borrow of the
/// arena, so no second frame can open while this one is alive.
#[must_use = "bind the scope to a variable and keep it alive for the frame"]
pub struct FrameScope<'d, 'a> {
    arena: &'a mut FrameArena<'d>,
    queue: &'a Queue<'d>,
    index: usize,
    stamp: Arc<UseStamp>,
    /// While alive, blocks slot reuse.
    guard: Option<StampGuard>,
}

impl<'d> FrameScope<'d, '_> {
    /// Largest end offset requested by a failed allocation; sizing
    /// hint (the arena itself is mutably borrowed by this scope).
    #[must_use]
    pub fn high_water(&self) -> u64 {
        self.arena.high_water()
    }

    /// Allocate `len` bytes; contents are undefined.
    ///
    /// # Errors
    /// `len` is 0 or exceeds frame capacity.
    pub fn alloc(&self, len: u32, usage: ArenaUsage) -> Result<FrameSlice<'d, '_>> {
        let (buffer, cursor) = self
            .arena
            .ring
            .slot(self.index)
            .ok_or_else(|| NgpuError::Validation("frame slot index out of range".to_owned()))?;
        let range = cursor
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
            buffer,
            queue: self.queue,
            stamp: &self.stamp,
            range,
        })
    }
}

impl Drop for FrameScope<'_, '_> {
    fn drop(&mut self) {
        // Releasing the guard lets the slot recycle once recordings
        // referencing it are submitted or dropped; the mutable arena
        // borrow ends with this scope, so no reuse can start before.
        drop(self.guard.take());
    }
}

/// Allocation within a frame; unusable after the frame ends.
/// Lifetime order is brand first, then frame borrow.
pub struct FrameSlice<'d, 'f> {
    buffer: &'f Buffer<'d, ScatteredKind>,
    queue: &'f Queue<'d>,
    stamp: &'f Arc<UseStamp>,
    range: ArenaRange,
}

impl<'d> FrameSlice<'d, '_> {
    /// Start byte offset in the arena buffer.
    #[must_use]
    pub const fn offset(&self) -> u32 {
        self.range.offset
    }

    #[must_use]
    /// Slice length in bytes.
    pub const fn byte_len(&self) -> u32 {
        self.range.len
    }

    fn check_write_len(&self, data: &[u8]) -> Result<()> {
        let fits = u32::try_from(data.len()).is_ok_and(|len| len <= self.range.len);
        if fits {
            Ok(())
        } else {
            Err(NgpuError::Validation(format!(
                "write of {} bytes exceeds frame slice of {} bytes",
                data.len(),
                self.range.len
            )))
        }
    }

    /// Record a write of `data` at the start of the slice into
    /// `encoder`, batched with the submission that reads it: no
    /// submit/wait. The recording holds the frame stamp, so the
    /// slot is not recycled until that submission retires. The
    /// arena buffer is host-mapped, so the usual caller
    /// synchronization caveat applies: no in-flight or
    /// earlier-recorded work may read the written range (the frame
    /// ring's slot rotation is what normally guarantees this).
    ///
    /// # Errors
    /// `data` exceeds the slice (nothing is recorded then).
    pub fn write(&self, encoder: &mut FrameCommandEncoder<'d, '_>, data: &[u8]) -> Result<()> {
        self.check_write_len(data)?;
        encoder.use_frame_slice(self);
        let slice = BufferSlice::new(
            self.buffer,
            u64::from(self.range.offset),
            u64::try_from(data.len()).unwrap_or(u64::MAX),
        )
        .map_err(|_| NgpuError::Validation("frame slice out of range".to_owned()))?;
        encoder.write_buffer(&slice, data);
        Ok(())
    }

    /// [`Self::write`] blocking until the copy completes (one
    /// submit + wait). Prefer recording into the reading submission.
    ///
    /// # Errors
    /// `data` exceeds the slice or the backend write fails.
    pub fn write_sync(&self, data: &[u8]) -> Result<()> {
        self.check_write_len(data)?;
        self.queue
            .write_buffer_sync(self.buffer, u64::from(self.range.offset), data)
    }

    /// Push words `[buffer bindless ID, slice start offset]` for shaders.
    ///
    /// The id enters as a typed word; no raw slot number is exposed.
    ///
    /// # Errors
    /// The buffer is not bindless-registered.
    pub fn push_words(&self) -> Result<PushWords<2>> {
        let id: BindlessId<'d, AnyCategory, AnyAccess> = self
            .buffer
            .bindless_id(ResourceAccess::Read)
            .ok_or_else(|| {
                NgpuError::Validation("frame arena buffer has no bindless id".to_owned())
            })?;
        Ok(PushWords::from((id, self.range.offset)))
    }

    pub(super) const fn buffer(&self) -> &Buffer<'d, ScatteredKind> {
        self.buffer
    }

    pub(super) fn stamp_guard(&self) -> StampGuard {
        self.stamp.acquire()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::device::SlotPolicy;
    use crate::api::encoder::CommandEncoderDesc;

    fn fixture<R>(f: impl for<'d> FnOnce(Device<'d>, Queue<'d>) -> R) -> R {
        crate::test_support::with_mock_device(f)
    }

    fn desc(capacity: u32, frames_in_flight: u32) -> FrameArenaDesc<'static> {
        FrameArenaDesc {
            label: Some("test_arena"),
            capacity: std::num::NonZeroU32::new(capacity).unwrap_or(std::num::NonZeroU32::MIN),
            frames_in_flight: std::num::NonZeroU32::new(frames_in_flight)
                .unwrap_or(std::num::NonZeroU32::MIN),
        }
    }

    #[test]
    fn invalid_descriptors_are_rejected() {
        fixture(|device, _queue| {
            // Zero capacity / frames are unrepresentable (`NonZeroU32`);
            // only the multiple-of-4 rule remains a runtime check.
            assert!(FrameArena::new(&device, SlotPolicy::Wait, &desc(10, 2)).is_err());
        });
    }

    #[test]
    fn frame_reopens_after_scope_drop() {
        fixture(|device, queue| {
            // A second concurrent frame does not compile (`begin` takes
            // `&mut self`, covered by the doctest); after drop it reopens.
            let mut arena = FrameArena::new(&device, SlotPolicy::Wait, &desc(64, 2)).unwrap();
            let scope = arena.begin(&queue).unwrap();
            drop(scope);
            assert!(arena.begin(&queue).is_ok());
        });
    }

    #[test]
    fn allocation_follows_usage_alignment_and_capacity() {
        fixture(|device, queue| {
            let mut arena = FrameArena::new(&device, SlotPolicy::Wait, &desc(64, 2)).unwrap();
            let scope = arena.begin(&queue).unwrap();
            assert_eq!(scope.alloc(1, ArenaUsage::Storage).unwrap().offset(), 0);
            assert_eq!(scope.alloc(1, ArenaUsage::Index).unwrap().offset(), 4);
            assert_eq!(scope.alloc(1, ArenaUsage::Vertex).unwrap().offset(), 16);
            assert!(scope.alloc(64, ArenaUsage::Storage).is_err());
            assert!(scope.alloc(0, ArenaUsage::Storage).is_err());
            assert_eq!(scope.high_water(), 96);
        });
    }

    #[test]
    fn write_longer_than_slice_is_rejected() {
        fixture(|device, queue| {
            let mut arena = FrameArena::new(&device, SlotPolicy::Wait, &desc(64, 1)).unwrap();
            let scope = arena.begin(&queue).unwrap();
            let slice = scope.alloc(8, ArenaUsage::Storage).unwrap();
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
                label: Some("frame_write"),
            });
            assert!(slice.write(&mut encoder, &[0; 9]).is_err());
            assert!(slice.write(&mut encoder, &[1; 8]).is_ok());
            assert!(slice.write_sync(&[0; 9]).is_err());
        });
    }

    #[test]
    fn unsubmitted_recording_blocks_slot_reuse_until_dropped() {
        fixture(|device, queue| {
            let mut arena = FrameArena::new(&device, SlotPolicy::Wait, &desc(64, 1)).unwrap();
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
                label: Some("frame_use"),
            });
            {
                let scope = arena.begin(&queue).unwrap();
                let slice = scope.alloc(16, ArenaUsage::Storage).unwrap();
                encoder.use_frame_slice(&slice);
            }
            assert!(arena.begin(&queue).is_err(), "recording still pending");
            drop(encoder);
            assert!(arena.begin(&queue).is_ok());
        });
    }

    #[test]
    fn submitted_recording_releases_slot() {
        fixture(|device, queue| {
            let mut arena = FrameArena::new(&device, SlotPolicy::Wait, &desc(64, 1)).unwrap();
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
                label: Some("frame_submit"),
            });
            {
                let scope = arena.begin(&queue).unwrap();
                let slice = scope.alloc(16, ArenaUsage::Storage).unwrap();
                encoder.use_frame_slice(&slice);
            }
            let _ = queue.submit([encoder.finish().unwrap()]).unwrap();
            assert!(arena.begin(&queue).is_ok());
        });
    }
}

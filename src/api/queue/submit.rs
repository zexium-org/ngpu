//! `Queue` submission, host writes, and completion polling.

use super::super::Result;
use super::super::encoder::{CommandBuffer, CommandEncoder};
use super::super::range::{BufferSlice, TextureRegion as ProvenTextureRegion};
use super::super::resource::{
    Buffer, BufferKindMarker, Texture, TextureDataLayout, TextureKindMarker, backend_of,
};
use super::TrySubmitError;
use super::derive::{derive_barriers, lower_compute_bindings, submit_resources};
use super::{InFlightBudget, Maintain, Queue, RetainedBudget, RetainedPressure, SubmissionIndex};
use crate::backend::{BarrierResource, GpuCommand, GraphCommand};
use crate::context::{Context, ContextGpuTiming};
use crate::error::NgpuError;
use crate::handles::BufferHandle;
use crate::signal::Signal;
use crate::use_stamp::StampGuard;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

impl<'d> Queue<'d> {
    pub(in super::super) const fn new(context: Context) -> Self {
        Self {
            context,
            _brand: super::super::brand::Brand::new(),
        }
    }

    /// Erase the device brand: the `'static` form, checked at
    /// runtime wherever it is used.
    #[must_use]
    pub fn erase(self) -> Queue<'static> {
        Queue::new(self.context)
    }

    pub(crate) const fn context(&self) -> &Context {
        &self.context
    }

    /// Set (or clear, with `None`) the in-flight budget for this
    /// queue. Default is unlimited. With a budget set, [`Self::submit`]
    /// waits for older submissions to retire instead of queueing
    /// without bound, and [`Self::try_submit`] reports
    /// [`TrySubmitError::WouldBlock`]. Submissions issued before the
    /// budget was set are not counted.
    pub fn set_in_flight_budget(&self, budget: Option<InFlightBudget>) {
        self.context.set_in_flight_budget(budget);
    }

    /// Set (or clear, with `None`) the retained (deferred-deletion)
    /// budget for this queue. Default is unlimited. With a budget set,
    /// a blocking [`Self::submit`] that finds retained pressure over
    /// budget flushes retired deletions and waits for the oldest
    /// pending epoch before deriving barriers.
    pub fn set_retained_budget(&self, budget: Option<RetainedBudget>) {
        self.context.set_retained_budget(budget);
    }

    /// Deferred deletions awaiting GPU retirement on this queue's
    /// context plus its device; see [`RetainedPressure`].
    #[must_use]
    pub fn retained_pressure(&self) -> RetainedPressure {
        self.context.retained_pressure()
    }

    /// Submit command buffers in order; empty `buffers` means the latest submission.
    ///
    /// With an in-flight budget set, waits (holding no locks) for the
    /// oldest in-flight submission to retire and retries until the
    /// submission fits; with a retained budget set, first relieves
    /// over-budget retained pressure the same way. Without budgets
    /// this never waits.
    ///
    /// # Errors
    /// A buffer belongs to another device, or backend submission fails.
    pub fn submit(
        &self,
        buffers: impl IntoIterator<Item = CommandBuffer<'d>>,
    ) -> Result<SubmissionIndex<'d>> {
        let mut buffers: Vec<CommandBuffer<'d>> = buffers.into_iter().collect();
        loop {
            self.context.enforce_retained_budget()?;
            match self.try_submit(buffers) {
                Ok(index) => return Ok(index),
                Err(TrySubmitError::Failed(error)) => return Err(error),
                Err(TrySubmitError::WouldBlock {
                    retry_after,
                    buffers: returned,
                }) => {
                    buffers = returned;
                    if retry_after.value() > self.context.gpu_progress() {
                        self.context.wait_until(retry_after.value())?;
                    } else {
                        // Blocked only by a concurrent reservation that
                        // has not issued a timeline value yet; yield
                        // until it issues or releases.
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
            }
        }
    }

    /// Submit command buffers without waiting for in-flight budget.
    /// The budget check runs before lease/resource locking and barrier
    /// derivation, so a [`TrySubmitError::WouldBlock`] leaves the
    /// buffers untouched for retry. Empty submissions always pass.
    /// Retained-budget relief here is non-blocking (flush only); the
    /// waiting form is [`Self::submit`].
    ///
    /// # Errors
    /// [`TrySubmitError::WouldBlock`] when the in-flight budget is
    /// exhausted; [`TrySubmitError::Failed`] when a buffer belongs to
    /// another device or backend submission fails.
    pub fn try_submit(
        &self,
        buffers: Vec<CommandBuffer<'d>>,
    ) -> std::result::Result<SubmissionIndex<'d>, TrySubmitError<'d>> {
        // Identity check retained for the erased ('static) path:
        // erased buffers/queues of different devices share the
        // brand. On branded paths it always passes.
        for buffer in &buffers {
            if !Arc::ptr_eq(&buffer.runtime.inner, &self.context.runtime().inner) {
                return Err(TrySubmitError::Failed(NgpuError::Validation(
                    "command buffer was recorded on a different device".to_owned(),
                )));
            }
        }
        if buffers.iter().all(|buffer| buffer.commands.is_empty()) {
            // Empty submit passes through without consuming budget;
            // lease validity is still checked, as in `submit_buffers`.
            let _lease_guards = buffers
                .iter()
                .flat_map(|buffer| &buffer.leases)
                .map(|lease| lease.lock_valid())
                .collect::<Result<Vec<_>>>()
                .map_err(TrySubmitError::Failed)?;
            return Ok(SubmissionIndex::new(
                self.context.id(),
                self.context.high_water_timeline(),
            ));
        }
        self.context.flush_retained_if_over_budget();
        let reservation = match self.context.reserve_in_flight(payload_bytes(&buffers)) {
            Ok(reservation) => reservation,
            Err(retry_after) => {
                return Err(TrySubmitError::WouldBlock {
                    retry_after: retry_after.rebrand(),
                    buffers,
                });
            }
        };
        match self.submit_buffers(buffers) {
            Ok(index) => {
                if let Some(id) = reservation {
                    self.context.confirm_in_flight(id, index.value());
                }
                Ok(index)
            }
            Err(error) => {
                if let Some(id) = reservation {
                    self.context.release_in_flight(id);
                }
                Err(TrySubmitError::Failed(error))
            }
        }
    }

    /// Submit reserved buffers; the caller holds the in-flight
    /// reservation (if any) and confirms/releases it.
    fn submit_buffers(&self, buffers: Vec<CommandBuffer<'d>>) -> Result<SubmissionIndex<'d>> {
        let mut commands = Vec::new();
        let mut leases = Vec::new();
        let mut seen_leases: HashSet<usize> = HashSet::new();
        let mut stamps: Vec<StampGuard> = Vec::new();
        let mut seen_stamps: HashSet<usize> = HashSet::new();
        // Hold recorded resources through derivation + submission; dropping
        // keepalives earlier would tracker-forget resources before their own
        // submission derives, skipping needed barriers.
        let mut keepalive = Vec::new();
        for buffer in buffers {
            if !Arc::ptr_eq(&buffer.runtime.inner, &self.context.runtime().inner) {
                return Err(NgpuError::Validation(
                    "command buffer was recorded on a different device".to_owned(),
                ));
            }
            commands.extend(buffer.commands);
            keepalive.extend(buffer.keepalive);
            // Hash-set dedup by identity: the linear scans were O(L^2)/O(S^2)
            // in leases/stamps per submit.
            for lease in buffer.leases {
                if seen_leases.insert(Arc::as_ptr(&lease) as usize) {
                    leases.push(lease);
                }
            }
            for guard in buffer.stamps {
                if seen_stamps.insert(guard.stamp_ptr()) {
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
            // Hold per-resource submit locks from derivation through backend
            // submission: derivation commits first, so derivation order must match
            // backend order for shared resources or transitions are lost and
            // oldLayout chains break. Disjoint submissions do not wait.
            let resources = submit_resources(&commands);
            let _resource_guards = self.context.runtime().lock_submit_resources(&resources);
            lower_compute_bindings(&mut commands)?;
            // Derive/commit under a short tracker lock. Derivation runs in a
            // tracker transaction (undo log, O(touched)) instead of cloning
            // the whole tracker O(tracked); on derivation failure it rolls
            // back. On backend submit failure the tracker stays advanced,
            // but only conservatively (extra barriers).
            let commands = {
                let mut tracker = self.context.lock_usage_tracker();
                let checkpoint = tracker.begin_transaction();
                match derive_barriers(commands, &mut tracker) {
                    Ok(commands) => {
                        tracker.submit_boundary();
                        tracker.commit_transaction(checkpoint);
                        drop(tracker);
                        commands
                    }
                    Err(error) => {
                        tracker.rollback_transaction(checkpoint);
                        drop(tracker);
                        return Err(error);
                    }
                }
            };
            #[cfg(test)]
            self.context.run_submit_hook(&resources);
            let value = self
                .context
                .submit_session()?
                .submit_graph(self.context.backend_handle(), commands, None)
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

    /// Write host data into a buffer, blocking until the copy completes.
    ///
    /// Synchronous: one submit + wait per call. Prefer
    /// [`CommandEncoder::write_buffer`] to batch uploads into a
    /// submission. Host-mapped (`CPU_WRITABLE`) writes are not
    /// synchronized with in-flight GPU work: the caller must ensure
    /// the GPU is not reading the written range (settled buffer, or a
    /// disjoint ring slice). Other buffers take a queue-ordered copy.
    ///
    /// # Errors
    /// Out of range or backend write fails.
    pub fn write_buffer_sync(&self, buffer: &Buffer<'d>, offset: u64, data: &[u8]) -> Result<()> {
        buffer.check_runtime(self.context.runtime())?;
        let len =
            u64::try_from(data.len()).map_err(|error| NgpuError::Validation(error.to_string()))?;
        buffer.check_range(offset, len)?;
        let backend = backend_of(self.context.runtime());
        backend
            .write_buffer(buffer.raw(), offset, data)
            .map_err(crate::error::NgpuError::from_backend)?;
        // Host writes sync outside the barrier model; forget in every context
        // or another queue derives from a stale `before`.
        self.context
            .runtime()
            .forget_barrier_resource(BarrierResource::Buffer(buffer.raw()));
        Ok(())
    }

    /// Write tightly packed host data into a texture mip rectangle,
    /// blocking until the copy completes.
    ///
    /// Synchronous: one submit + wait per call. Prefer
    /// [`CommandEncoder::write_texture`] to batch uploads into a
    /// submission.
    ///
    /// # Errors
    /// Mip/rectangle out of range, `data` length is not
    /// `width * height * bytes_per_pixel`, or backend write fails.
    pub fn write_texture_sync(
        &self,
        texture: &Texture<'d>,
        data: &[u8],
        region: &TextureDataLayout,
    ) -> Result<()> {
        texture.check_runtime(self.context.runtime())?;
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

    /// Read `out.len()` bytes from `offset`; blocks until complete.
    ///
    /// Ordering vs prior compute writes is the backend `CopyBuffer` barrier's.
    /// Allocates staging per call; not for per-frame readback.
    ///
    /// # Errors
    /// Out of range, or backend allocation/submit/wait/read fails.
    pub fn read_buffer(&self, buffer: &Buffer<'d>, offset: u64, out: &mut [u8]) -> Result<()> {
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
        // Forget staging before freeing so a reused handle starts clean.
        runtime.forget_barrier_resource(BarrierResource::Buffer(staging));
        {
            let backend = backend_of(runtime);
            backend.free_readback_buffer(staging);
        }
        read
    }

    /// [`Self::write_buffer_sync`] into a range-proven slice;
    /// `data` must fill the slice exactly. No range check runs here.
    ///
    /// # Errors
    /// Length mismatch, foreign buffer, or backend write fails.
    pub fn write_slice_sync<K: BufferKindMarker>(
        &self,
        slice: &BufferSlice<'_, 'd, K>,
        data: &[u8],
    ) -> Result<()> {
        let buffer = slice.buffer();
        buffer.check_runtime(self.context.runtime())?;
        if u64::try_from(data.len()).ok() != Some(slice.len()) {
            return Err(NgpuError::Validation(
                "write_slice_sync data must fill the slice exactly".to_string(),
            ));
        }
        let backend = backend_of(self.context.runtime());
        backend
            .write_buffer(buffer.raw(), slice.offset(), data)
            .map_err(NgpuError::from_backend)?;
        self.context
            .runtime()
            .forget_barrier_resource(BarrierResource::Buffer(buffer.raw()));
        Ok(())
    }

    /// [`Self::write_texture_sync`] into a proven region; `data`
    /// must be exactly the region byte size. No region check runs.
    ///
    /// # Errors
    /// Length mismatch, foreign or expired texture, or backend fails.
    pub fn write_texture_region_sync<K: TextureKindMarker>(
        &self,
        region: &ProvenTextureRegion<'_, 'd, K>,
        data: &[u8],
    ) -> Result<()> {
        let texture = region.texture();
        texture.check_runtime(self.context.runtime())?;
        if u64::try_from(data.len()).ok() != Some(region.bytes()) {
            return Err(NgpuError::Validation(
                "write_texture_region_sync data must fill the region exactly".to_string(),
            ));
        }
        let backend = backend_of(self.context.runtime());
        backend
            .write_texture_region(texture.raw(), region.layout().into(), data)
            .map_err(NgpuError::from_backend)?;
        self.context
            .runtime()
            .forget_barrier_resource(BarrierResource::Texture(texture.raw()));
        Ok(())
    }

    /// [`Self::read_buffer`] from a range-proven slice; `out` must
    /// be exactly the slice length. No range check runs here.
    ///
    /// # Errors
    /// Length mismatch, foreign buffer, or backend read fails.
    pub fn read_slice<K: BufferKindMarker>(
        &self,
        slice: &BufferSlice<'_, 'd, K>,
        out: &mut [u8],
    ) -> Result<()> {
        let buffer = slice.buffer();
        buffer.check_runtime(self.context.runtime())?;
        if u64::try_from(out.len()).ok() != Some(slice.len()) {
            return Err(NgpuError::Validation(
                "read_slice output must match the slice length".to_string(),
            ));
        }
        if out.is_empty() {
            return Ok(());
        }
        let runtime = self.context.runtime();
        let staging = backend_of(runtime)
            .alloc_readback_buffer(runtime.inner.handle, slice.len())
            .map_err(NgpuError::from_backend)?;
        let read = self.copy_and_read(buffer, slice.offset(), staging, out);
        runtime.forget_barrier_resource(BarrierResource::Buffer(staging));
        {
            let backend = backend_of(runtime);
            backend.free_readback_buffer(staging);
        }
        read
    }

    fn copy_and_read<K: BufferKindMarker>(
        &self,
        buffer: &Buffer<'d, K>,
        offset: u64,
        staging: BufferHandle,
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

    /// Accumulated GPU-time snapshot.
    #[must_use]
    pub fn gpu_timing(&self) -> ContextGpuTiming {
        self.context.gpu_timing()
    }

    /// Drain pending backend signals, reclaiming reached boundaries.
    #[must_use]
    pub fn poll_signals(&self) -> Vec<Signal> {
        self.context.poll_signals_and_service()
    }

    /// Command buffers executing or awaiting completion (diagnostics).
    #[doc(hidden)]
    #[must_use]
    pub fn in_flight_command_buffer_count(&self) -> usize {
        self.context.in_flight_command_buffer_count()
    }

    /// Pending deferred deletions in this context (tests).
    #[doc(hidden)]
    #[must_use]
    pub fn deferred_deletion_pending_count(&self) -> usize {
        self.context.deferred_deletion_pending_count()
    }

    /// Whether submissions up to `index` completed on the GPU.
    #[must_use]
    pub fn is_complete(&self, index: SubmissionIndex<'d>) -> bool {
        index.belongs_to(self.context.id()) && self.context.gpu_progress() >= index.value()
    }

    /// Wait at most `timeout` for `index`, reclaiming deferred deletions.
    /// Expiry does not cancel the submission; waiting again is allowed.
    ///
    /// # Errors
    /// `index` is from another queue, timeout ([`NgpuError::SubmitTimeout`]),
    /// or device loss while waiting.
    pub fn wait_timeout(&self, index: SubmissionIndex<'d>, timeout: Duration) -> Result<()> {
        self.poll(Maintain::WaitForSubmissionTimeout { index, timeout })
    }

    /// Wait at most `timeout` for all submissions, reclaiming deletions.
    ///
    /// # Errors
    /// Timeout ([`NgpuError::SubmitTimeout`]) or device loss while waiting.
    pub fn wait_until_idle_timeout(&self, timeout: Duration) -> Result<()> {
        self.context.wait_until_idle_timeout(timeout)?;
        self.context.flush_deferred_deletions();
        Ok(())
    }

    /// Wait for completion and reclaim deferred deletions.
    ///
    /// # Errors
    /// Device loss while waiting.
    pub fn poll(&self, maintain: Maintain<'d>) -> Result<()> {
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

/// Host payload bytes carried by `buffers`: write payloads,
/// dispatch-batch arguments, and frame-table staging. Render-pass
/// commands carry no host payload. This is the byte quantity an
/// [`InFlightBudget`] caps.
fn payload_bytes(buffers: &[CommandBuffer<'_>]) -> u64 {
    buffers
        .iter()
        .flat_map(|buffer| &buffer.commands)
        .fold(0u64, |total, command| {
            let bytes = match command {
                GraphCommand::Compute(
                    GpuCommand::WriteBuffer { data, .. }
                    | GpuCommand::WriteTexture { data, .. }
                    | GpuCommand::WriteTextureRegion { data, .. }
                    | GpuCommand::DispatchBatch { arg_data: data, .. },
                ) => u64::try_from(data.len()).unwrap_or(u64::MAX),
                GraphCommand::Compute(GpuCommand::FrameTableStaging { data }) => {
                    u64::try_from(data.len())
                        .unwrap_or(u64::MAX)
                        .saturating_mul(4)
                }
                GraphCommand::Compute(_) | GraphCommand::Render { .. } => 0,
            };
            total.saturating_add(bytes)
        })
}

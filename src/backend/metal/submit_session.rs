//! Lock-free per-context submit session.
//!
//! Cloned at [`crate::context::Context::new`] under a brief global lock;
//! recording + queue submit never touch the global backend mutex. This
//! mirrors the mock backend's `MockSubmitSession` over `Arc<MockShared>`:
//! the session holds a clone of [`MetalShared`] (the `Arc<RwLock<MetalState>>`
//! tables) plus its bound context handle, and nothing else. In particular it
//! does not retain the per-context `Arc<Mutex<MetalSubmissionContext>>`, so
//! context destroy can still take unique ownership of it.
//!
//! `submit_graph` holds the tables' read guard across
//! recording. Any number of sessions (and backend `submit_graph` calls)
//! therefore encode in parallel, while table mutation through
//! [`super::MetalBackend`] takes the write guard and waits for in-flight
//! recordings — the same recording-vs-mutation exclusion the global backend
//! mutex provided before, without serialising recording against recording.
//!
//! Thread-safety invariants from the `mtl` handle vocabulary are unchanged:
//! the `Exclusive` command buffer and its encoders are created, used, and
//! handed to the submission worker on the recording thread; argument
//! encoders are only reached through `SyncArgumentEncoder`; shared resources
//! are the sealed `Shared` handles; in-flight tracking keeps only the
//! wait-only `CommandBufferWait` alias. Timeline allocation and enqueue are
//! serialised per device by `LogicalDevice::commit_order_lock`, so parallel
//! recordings still commit and signal in timeline order.

use super::compute;
use super::types::MetalShared;
use super::{ContextHandle, GraphCommand, SubmitSync};
use crate::timeline::TimelineValue;
use anyhow::Result;
use std::sync::Arc;

/// Per-context submit session cloned at context creation.
pub(super) struct MetalSubmitSession {
    shared: MetalShared,
    ctx: ContextHandle,
}

impl MetalSubmitSession {
    /// Clone a session for `ctx` out of the shared tables.
    ///
    /// # Errors
    /// `ctx` is not a live context in the tables.
    pub(super) fn clone_from_shared(shared: &MetalShared, ctx: ContextHandle) -> Result<Arc<Self>> {
        let state = shared.read();
        anyhow::ensure!(
            state.contexts.map.contains_key(&ctx),
            "Invalid context handle {ctx}"
        );
        drop(state);
        Ok(Arc::new(Self {
            shared: shared.clone(),
            ctx,
        }))
    }
}

impl crate::backend::ContextSubmitSession for MetalSubmitSession {
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<TimelineValue> {
        debug_assert_eq!(
            ctx, self.ctx,
            "ContextSubmitSession invoked with wrong context handle"
        );
        // Read guard across recording: parallel sessions encode at once,
        // table writers wait. Nothing reachable from `compute::submit_graph`
        // takes the write guard (it receives only `&MetalState`), so this
        // cannot self-deadlock.
        let state = self.shared.read();
        compute::submit_graph(&state, self.ctx, commands, sync)
    }
}

#[cfg(test)]
mod tests {
    use super::super::MetalBackend;
    use crate::backend::{GpuBackendMut, GpuBackendSubmitSession};

    /// Two sessions on separate contexts submit concurrently without the
    /// global backend mutex and receive distinct timeline values. Empty
    /// graphs still allocate, enqueue, and signal a command buffer, which
    /// exercises the shared-tables read guard and the commit-order lock.
    #[test]
    fn parallel_sessions_submit_with_distinct_timelines() {
        let mut backend = MetalBackend::new().unwrap();
        if backend.enumerate_adapters().is_empty() {
            return;
        }
        let device = backend.create_device(0).unwrap();
        let ctx_a = backend.create_context(device).unwrap();
        let ctx_b = backend.create_context(device).unwrap();
        let dummy = || {
            std::sync::Arc::new(std::sync::Mutex::new(
                Box::new(MetalBackend::new().unwrap()) as Box<dyn GpuBackendMut>,
            ))
        };
        let session_a = backend
            .clone_context_submit_session(ctx_a, dummy())
            .unwrap();
        let session_b = backend
            .clone_context_submit_session(ctx_b, dummy())
            .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        for (session, ctx) in [(session_a, ctx_a), (session_b, ctx_b)] {
            let tx = tx.clone();
            std::thread::spawn(move || {
                let result = session
                    .submit_graph(ctx, &[], None)
                    .map_err(|err| err.to_string());
                let _ = tx.send(result);
            });
        }
        drop(tx);
        let first = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("first session submit must complete")
            .expect("first session submit ok");
        let second = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("second session submit must complete")
            .expect("second session submit ok");
        assert_ne!(first, second, "timeline values must be distinct");
        backend.destroy_device(device);
    }
}

//! Per-context submit session cloned at context creation under a brief lock.
//! Recording holds the shared tables' read guard, so sessions encode in parallel
//! while table mutation (write guard) waits; the session does not retain the
//! per-context mutex, so context destroy can take unique ownership. Timeline
//! allocation/enqueue are serialized by `LogicalDevice::commit_order_lock`.

use super::compute;
use super::types::MetalShared;
use super::{ContextHandle, GraphCommand, SubmitSync};
use crate::timeline::TimelineValue;
use anyhow::Result;
use std::sync::Arc;

pub(super) struct MetalSubmitSession {
    shared: MetalShared,
    ctx: ContextHandle,
}

impl MetalSubmitSession {
    /// Clone a session for `ctx` from the shared tables.
    ///
    /// # Errors
    /// `ctx` is not a live context.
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
        commands: Vec<GraphCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<TimelineValue> {
        debug_assert_eq!(
            ctx, self.ctx,
            "ContextSubmitSession invoked with wrong context handle"
        );
        // Read guard across recording; nothing reachable from `compute::submit_graph`
        // takes the write guard, so this cannot self-deadlock.
        let state = self.shared.read();
        compute::submit_graph(&state, self.ctx, &commands, sync)
    }
}

#[cfg(test)]
mod tests {
    use super::super::MetalBackend;
    use crate::backend::{GpuBackendMut, GpuBackendSubmitSession};

    /// Concurrent sessions on separate contexts get distinct timeline values.
    #[test]
    fn parallel_sessions_submit_with_distinct_timelines() {
        let mut backend = MetalBackend::new().unwrap();
        if backend.enumerate_adapters().is_empty() {
            return;
        }
        let device = backend
            .create_device(0, crate::backend::DeviceCreateParams::default())
            .unwrap();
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
                    .submit_graph(ctx, Vec::new(), None)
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

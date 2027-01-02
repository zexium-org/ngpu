use super::types_a::{MockBackend, MockShared};

use super::*;

/// Submits run on shared state without the global mutex, so concurrent submits overlap.
pub(super) struct MockSubmitSession {
    pub(super) shared: Arc<MockShared>,
    pub(super) ctx: ContextHandle,
}

impl crate::backend::ContextSubmitSession for MockSubmitSession {
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: Vec<GraphCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        debug_assert_eq!(
            ctx, self.ctx,
            "ContextSubmitSession invoked with wrong context handle"
        );
        self.shared.submit_graph(ctx, commands, sync)
    }
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl crate::backend::GpuBackendTimelineWait for MockBackend {
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<crate::backend::submission_worker::SubmissionEpochWait>> {
        if self.shared.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let device = self.shared.context_device(ctx)?;
        let Ok((_, worker)) = self.shared.device_parts(device) else {
            return Ok(None);
        };
        let horizon = self.shared.scheduled_horizon(device);
        if value == 0 || value > horizon {
            return Ok(None);
        }
        Ok(Some(
            crate::backend::submission_worker::SubmissionEpochWait::new(worker, value, horizon),
        ))
    }

    fn take_timeline_blocking_wait(
        &self,
        _ctx: ContextHandle,
        _value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn crate::backend::TimelineBlockingWait>>> {
        Ok(None)
    }

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        self.shared.finish_timeline_wait(ctx, value)
    }
}

#[cfg(feature = "graphics")]
impl crate::backend::GpuBackendPresentSplit for MockBackend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        _submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        let tex_handle = {
            let mut tables = self.tables_mut();
            let surface = tables
                .surfaces
                .get_mut(&frame.surface)
                .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
            surface.current_image = None;
            let tex_handle = surface.current_texture_handle.take();
            drop(tables);
            tex_handle
        };
        if let Some(tex_handle) = tex_handle {
            self.tables_mut().textures.remove(&tex_handle);
            self.shared
                .forget_resource(BarrierResource::Texture(tex_handle));
        }
        Ok(Box::new(MockPresentGpuWork { frame }))
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        _submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        let device = self
            .tables()
            .surfaces
            .get(&finish.frame.surface)
            .map(|surface| surface.device_handle)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
        self.log_mut().surface_present_count += 1;
        let image_index = u32::try_from(finish.frame.image.raw() - 1)?;
        self.shared.push_context_signal(
            finish.frame.context,
            crate::signal::Signal::SwapchainReturned { image_index },
        );
        if let Some(count) = self
            .tables_mut()
            .surface_pending_acquire
            .get_mut(&finish.frame.surface)
        {
            *count = count.saturating_sub(1);
        }
        let (timeline_next, _) = self.shared.device_parts(device)?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&timeline_next);
        {
            let state = self.shared.context_arc(finish.frame.context)?;
            let mut state = state.lock_unpoisoned();
            state.last_submitted_seq = state.last_submitted_seq.max(tv);
        }
        self.shared.enqueue_submit(finish.frame.context, tv)?;
        self.shared.await_submit(finish.frame.context, tv)?;
        Ok(tv)
    }
}

#[cfg(feature = "graphics")]
pub(super) struct MockPresentGpuWork {
    pub(super) frame: FrameToken,
}

#[cfg(feature = "graphics")]
impl crate::backend::PresentGpuWork for MockPresentGpuWork {
    fn run(self: Box<Self>) -> Result<crate::backend::PresentFinishState> {
        Ok(crate::backend::PresentFinishState {
            frame: self.frame,
            return_fence: 0,
            scratch_texture: None,
            scratch_layout_updated: false,
            present_timeline: 0,
            copy_timeline: None,
            frame_compute_timeline: None,
            signal_timeline: None,
            render_pass_submitted: false,
            present_ok: true,
            suboptimal: false,
            outdated: false,
        })
    }
}

impl crate::backend::GpuBackendSubmitSession for MockBackend {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        _backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        self.sync_barrier_validation();
        self.shared.context_arc(ctx)?;
        Ok(std::sync::Arc::new(MockSubmitSession {
            shared: Arc::clone(&self.shared),
            ctx,
        }))
    }
}

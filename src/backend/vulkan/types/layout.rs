use super::resource_state::TextureState;
use crate::backend::vulkan::sys;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

/// Stage/access pair that covers every access legal in `layout`, for use
/// as either side of a layout-transition barrier. Off the graphics queue,
/// graphics stages (and the access bits only they support) are masked out;
/// a side left empty falls back to `COMPUTE_SHADER` with no access, which
/// still orders the transition against compute work.
pub fn layout_stage_access(
    layout: sys::VkImageLayout,
    on_graphics_queue: bool,
) -> (sys::PipelineStageFlags2, sys::AccessFlags2) {
    use sys::AccessFlags2 as Access;
    use sys::PipelineStageFlags2 as Stage;
    let shader_stages = Stage::ALL_GRAPHICS | Stage::COMPUTE_SHADER | Stage::RAY_TRACING_SHADER_KHR;
    let (mut stage, mut access) = match layout {
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED => (Stage::TOP_OF_PIPE, Access::empty()),
        sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => (
            shader_stages,
            Access::SHADER_READ | Access::SHADER_SAMPLED_READ,
        ),
        sys::VkImageLayout::IMAGE_LAYOUT_GENERAL => (
            shader_stages,
            Access::SHADER_READ | Access::SHADER_SAMPLED_READ | Access::SHADER_WRITE,
        ),
        sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => (
            Stage::COLOR_ATTACHMENT_OUTPUT,
            Access::COLOR_ATTACHMENT_WRITE | Access::COLOR_ATTACHMENT_READ,
        ),
        sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
            Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => {
            (Stage::TRANSFER, Access::TRANSFER_READ)
        }
        sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => {
            (Stage::TRANSFER, Access::TRANSFER_WRITE)
        }
        // Present has no pipeline stage; synchronize against color output.
        sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR => {
            (Stage::COLOR_ATTACHMENT_OUTPUT, Access::empty())
        }
        _ => (
            Stage::ALL_COMMANDS,
            Access::MEMORY_READ | Access::MEMORY_WRITE,
        ),
    };
    if !on_graphics_queue {
        stage = stage
            & (Stage::COMPUTE_SHADER
                | Stage::TRANSFER
                | Stage::DRAW_INDIRECT
                | Stage::RAY_TRACING_SHADER_KHR
                | Stage::ACCELERATION_STRUCTURE_BUILD_KHR
                | Stage::TOP_OF_PIPE
                | Stage::BOTTOM_OF_PIPE);
        if stage.is_empty() {
            stage = Stage::COMPUTE_SHADER;
        }
        access = access
            & (Access::SHADER_READ
                | Access::SHADER_SAMPLED_READ
                | Access::SHADER_WRITE
                | Access::TRANSFER_READ
                | Access::TRANSFER_WRITE
                | Access::MEMORY_READ
                | Access::MEMORY_WRITE);
    }
    (stage, access)
}

struct LayoutJournalEntry {
    cell: Arc<AtomicI32>,
    /// Tracked layout before this submission first touched the texture.
    first_old: sys::VkImageLayout,
    /// Tracked layout after the latest recorded transition.
    last_new: sys::VkImageLayout,
}

/// Layout transitions recorded into one submission, applied to the tracked
/// state immediately (later commands in the same submission read them) but
/// reversible until the submission is known to have run: dropping an armed
/// journal rolls every texture back to its pre-submission layout, which
/// covers recording and enqueue failures. Once the worker is about to
/// submit, `arm_invalidate` switches the drop action to `UNDEFINED`: a
/// failed `vkQueueSubmit` leaves the real layout unknown, and naming
/// `UNDEFINED` as the next barrier's `oldLayout` is always legal (contents
/// are discarded). Premise: submissions recorded after this one may
/// already name its resulting layouts; invalidation only legalizes
/// barriers recorded after the failure is observed.
pub struct LayoutJournal {
    entries: Vec<LayoutJournalEntry>,
    armed: bool,
    invalidate_on_drop: bool,
}

impl Default for LayoutJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutJournal {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            armed: true,
            invalidate_on_drop: false,
        }
    }

    /// Note a transition the caller is about to apply to the tracked
    /// state. Only the first `old` per texture is kept.
    pub fn record(
        &mut self,
        state: &TextureState,
        old: sys::VkImageLayout,
        new: sys::VkImageLayout,
    ) {
        self.record_cell(&state.current_layout, old, new);
    }

    fn record_cell(
        &mut self,
        cell: &Arc<AtomicI32>,
        old: sys::VkImageLayout,
        new: sys::VkImageLayout,
    ) {
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| Arc::ptr_eq(&entry.cell, cell))
        {
            entry.last_new = new;
        } else if old != new {
            self.entries.push(LayoutJournalEntry {
                cell: Arc::clone(cell),
                first_old: old,
                last_new: new,
            });
        }
    }

    /// The submission ran; keep the tracked layouts.
    pub fn disarm(&mut self) {
        self.entries.clear();
        self.armed = false;
    }

    /// The worker is about to submit; a failure from here invalidates
    /// instead of rolling back.
    pub const fn arm_invalidate(&mut self) {
        self.invalidate_on_drop = true;
    }

    /// Settle after a failure: invalidate when submission was attempted,
    /// roll back when the work never ran.
    pub fn settle_failed(&mut self) {
        if self.invalidate_on_drop {
            self.invalidate();
        } else {
            self.rollback();
        }
    }

    fn rollback(&mut self) {
        for entry in self.entries.drain(..) {
            if entry.first_old != entry.last_new {
                entry.cell.store(entry.first_old as i32, Ordering::Relaxed);
            }
        }
        self.armed = false;
    }

    fn invalidate(&mut self) {
        for entry in self.entries.drain(..) {
            if entry.first_old != entry.last_new {
                entry.cell.store(
                    sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED as i32,
                    Ordering::Relaxed,
                );
            }
        }
        self.armed = false;
    }
}

impl Drop for LayoutJournal {
    fn drop(&mut self) {
        if self.armed {
            self.settle_failed();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LayoutJournal, layout_stage_access};
    use crate::backend::vulkan::sys;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI32, Ordering};

    fn cell(layout: sys::VkImageLayout) -> Arc<AtomicI32> {
        Arc::new(AtomicI32::new(layout as i32))
    }

    fn load(cell: &Arc<AtomicI32>) -> sys::VkImageLayout {
        sys::VkImageLayout::from_raw(cell.load(Ordering::Relaxed))
            .unwrap_or(sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED)
    }

    #[test]
    fn dropped_journal_rolls_back_to_first_old() {
        let cell = cell(sys::VkImageLayout::IMAGE_LAYOUT_GENERAL);
        {
            let mut journal = LayoutJournal::new();
            journal.record_cell(
                &cell,
                sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            );
            journal.record_cell(
                &cell,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
            );
        }
        assert_eq!(
            load(&cell),
            sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    #[test]
    fn armed_invalidate_drops_to_undefined() {
        let cell = cell(sys::VkImageLayout::IMAGE_LAYOUT_GENERAL);
        {
            let mut journal = LayoutJournal::new();
            journal.record_cell(
                &cell,
                sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
            );
            journal.arm_invalidate();
        }
        assert_eq!(load(&cell), sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED);
    }

    #[test]
    fn net_zero_transition_is_left_alone() {
        let cell = cell(sys::VkImageLayout::IMAGE_LAYOUT_GENERAL);
        {
            let mut journal = LayoutJournal::new();
            journal.record_cell(
                &cell,
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            );
            journal.record_cell(
                &cell,
                sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                sys::VkImageLayout::IMAGE_LAYOUT_GENERAL,
            );
            journal.arm_invalidate();
        }
        assert_eq!(load(&cell), sys::VkImageLayout::IMAGE_LAYOUT_GENERAL);
    }

    #[test]
    fn compute_queue_masks_graphics_stages_and_access() {
        let (stage, access) = layout_stage_access(
            sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            false,
        );
        assert_eq!(stage, sys::PipelineStageFlags2::COMPUTE_SHADER);
        assert!(access.is_empty());
        let (stage, access) = layout_stage_access(
            sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            false,
        );
        assert!(!stage.contains(sys::PipelineStageFlags2::ALL_GRAPHICS));
        assert!(access.contains(sys::AccessFlags2::SHADER_SAMPLED_READ));
    }
}

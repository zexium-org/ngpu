//! Submission and host writes.

use super::brand::Brand;
use super::encoder::CommandBuffer;
use crate::context::Context;
pub use crate::context::{InFlightBudget, RetainedBudget, RetainedPressure};
use crate::error::NgpuError;
pub use crate::timeline::SubmissionIndex;
use std::time::Duration;

mod derive;
mod submit;
#[cfg(test)]
mod tests;

/// [`Queue::poll`] behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maintain<'d> {
    /// Reclaim completed work only; never blocks.
    Poll,
    /// Wait for the given submission.
    WaitForSubmission(SubmissionIndex<'d>),
    /// Wait for the given submission, at most `timeout`.
    WaitForSubmissionTimeout {
        index: SubmissionIndex<'d>,
        /// Maximum wait; expiry is [`crate::error::NgpuError::SubmitTimeout`].
        timeout: Duration,
    },
    /// Wait for all submissions.
    Wait,
}

/// Submission queue; clones share one context.
#[derive(Clone)]
pub struct Queue<'d> {
    context: Context,
    _brand: Brand<'d>,
}

/// Failure of [`Queue::try_submit`].
pub enum TrySubmitError<'d> {
    /// The in-flight budget ([`InFlightBudget`]) is exhausted; nothing
    /// was submitted and the buffers are handed back for retry.
    /// Waiting for `retry_after` (e.g. via
    /// [`Maintain::WaitForSubmission`]) and retrying may succeed; a
    /// concurrent submission that has reserved budget but not yet
    /// issued can still block the retry.
    WouldBlock {
        retry_after: SubmissionIndex<'d>,
        buffers: Vec<CommandBuffer<'d>>,
    },
    /// Submission failed for a reason other than the budget; the
    /// buffers were consumed.
    Failed(NgpuError),
}

impl std::fmt::Debug for TrySubmitError<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WouldBlock {
                retry_after,
                buffers,
            } => f
                .debug_struct("WouldBlock")
                .field("retry_after", retry_after)
                .field("buffers", &buffers.len())
                .finish(),
            Self::Failed(error) => f.debug_tuple("Failed").field(error).finish(),
        }
    }
}

impl std::fmt::Display for TrySubmitError<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WouldBlock { .. } => {
                write!(
                    f,
                    "in-flight budget exhausted; retry after the oldest submission retires"
                )
            }
            Self::Failed(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for TrySubmitError<'_> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::WouldBlock { .. } => None,
            Self::Failed(error) => Some(error),
        }
    }
}

impl SubmissionIndex<'static> {
    /// Re-enter branded code: one runtime identity check against
    /// `queue`, then the index carries that queue's brand.
    ///
    /// # Errors
    /// The index was issued by a different queue.
    pub fn try_brand<'d>(self, queue: &Queue<'d>) -> super::Result<SubmissionIndex<'d>> {
        if !self.belongs_to(queue.context().id()) {
            return Err(NgpuError::Validation(
                "submission index belongs to a different queue".to_owned(),
            ));
        }
        Ok(self.rebrand())
    }
}

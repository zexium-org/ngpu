//! Submission and host writes.

use crate::context::Context;
use crate::timeline::TimelineValue;
use std::time::Duration;

mod derive;
mod submit;
#[cfg(test)]
mod tests;

/// Timeline value for submission-completion checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubmissionIndex {
    value: TimelineValue,
    context_id: u64,
}

/// [`Queue::poll`] behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maintain {
    /// Reclaim completed work only; never blocks.
    Poll,
    /// Wait for the given submission.
    WaitForSubmission(SubmissionIndex),
    /// Wait for the given submission, at most `timeout`.
    WaitForSubmissionTimeout {
        index: SubmissionIndex,
        /// Maximum wait; expiry is [`crate::error::NgpuError::SubmitTimeout`].
        timeout: Duration,
    },
    /// Wait for all submissions.
    Wait,
}

/// Submission queue; clones share one context.
#[derive(Clone)]
pub struct Queue {
    context: Context,
}

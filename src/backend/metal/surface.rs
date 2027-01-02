//! Surface presentation. `acquire` retains one drawable and one texture ref from
//! `nextDrawable` (autorelease pool) and registers the texture in a rotating
//! bindless slot; `render` uses that drawable, `present` unregisters it.
//!
//! Slots rotate over the surface's `frames_in_flight` because `acquire`
//! re-encodes the argument buffer before waiting on the previous frame, which
//! would overwrite a slot the GPU still reads (page fault). Each slot also
//! records its last present timeline; `acquire` waits for it, since the CPU
//! can run a full ring ahead.

mod acquire;
mod config;
mod layer;
mod lifecycle;
mod present;
mod registry;

pub(super) use acquire::{abandon_frame, acquire, frame_texture};
pub(super) use config::{capabilities, format, resize, set_debug_name, set_present_mode, size};
pub(super) use lifecycle::{create, destroy};
pub(super) use present::{finish_present, prepare_present_work, submit_frame};

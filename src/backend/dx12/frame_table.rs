//! DX12 frame-table rows and prologue (staging upload + device-local copy).
//! Each segment reserves its own row; see `crate::frame_table`.

mod context;
mod prepare;
mod prologue;

pub(super) use context::{
    ContextFrameTable, RowDeps, destroy_context_resources, init_context,
    reserve_device_bindless_slots,
};
pub(super) use prepare::prepare_render_commands;
pub(super) use prologue::{RowReservation, record_prologue, record_submission};

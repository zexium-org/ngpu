//! DX12 frame-table buffers and prologue (staging upload + device-local copy).

mod context;
mod prepare;
mod prologue;

pub(super) use context::{
    ContextFrameTable, destroy_context, destroy_context_resources, ensure_legacy_frame_table,
    init_context, reserve_device_bindless_slots,
};
pub(super) use prepare::prepare_render_commands;
pub(super) use prologue::{
    RowReservation, record_prologue, record_prologue_legacy, record_submission,
    sync_table_row_to_device,
};

mod context;
mod prepare;
mod prologue;

#[expect(unused_imports)]
pub use context::bind_to_bindless_heap;
pub use context::{
    ContextFrameTable, destroy_context, destroy_context_resources, device_owner_frame_table_stub,
    ensure_legacy_frame_table, init_context, reserve_device_bindless_slots,
};
pub use prepare::prepare_render_commands;
#[expect(unused_imports)]
pub use prologue::record_submission;
pub use prologue::{
    PrologueRecording, RowReservation, record_prologue, record_prologue_legacy,
    record_selector_restore,
};

/// Row reserved for CPU staging/recording; no other submitter may claim it until
/// the GPU timeline value (or `0` on abort) is recorded.
const ROW_IN_USE: u64 = u64::MAX;

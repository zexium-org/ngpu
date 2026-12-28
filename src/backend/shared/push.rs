/// Resources one dispatch may bind; indices live in the frame table, not push constants.
pub const MAX_DISPATCH_RESOURCES: usize = 24;
/// User words in [`PushLayout`]; entry scalar parameters and `set_bindings`
/// words beyond this are validation errors, never silently dropped.
pub const MAX_USER_SLOTS: usize = 8;

/// Reject `count` user words past [`MAX_USER_SLOTS`]; `what` names the source
/// (an entry point or a recording call) for the diagnostic.
pub fn check_user_word_count(count: usize, what: &str) -> Result<(), crate::error::NgpuError> {
    if count > MAX_USER_SLOTS {
        return Err(crate::error::NgpuError::Validation(format!(
            "{what} uses {count} user words, but push constants provide at most \
             {MAX_USER_SLOTS} (_uw0.._uw{}); move the excess into a broadcast struct",
            MAX_USER_SLOTS - 1
        )));
    }
    Ok(())
}

pub const ROUTING_WORDS: usize = 3;
/// Must match the generated wrapper words `_uw0.._uw7`, `_rs0.._rs2`.
pub const TOTAL_PUSH_BYTES: usize = (MAX_USER_SLOTS + ROUTING_WORDS) * 4;
/// Per entry: `[PushLayout] [wg_x] [wg_y] [wg_z]` (u32 each).
pub const DISPATCH_BATCH_STRIDE: usize = TOTAL_PUSH_BYTES + 3 * 4;

/// Packed 44-byte push/root-constant/`set_bytes` layout for all backends:
/// bytes 0-31 user params (8 x u32), bytes 32-43 frame-table routing (dispatch base,
/// selector slot, table slot). Resource indices live in the frame table, not here.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PushLayout {
    pub user: [u32; MAX_USER_SLOTS],
    pub routing: [u32; ROUTING_WORDS],
}

const _: () = assert!(std::mem::size_of::<PushLayout>() == TOTAL_PUSH_BYTES);

unsafe impl bytemuck::Pod for PushLayout {}
unsafe impl bytemuck::Zeroable for PushLayout {}

impl PushLayout {
    #[cfg(any(feature = "metal", feature = "vulkan"))]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

/// Fill for frame-table routing; `routing[0]` is the dispatch base. Callers
/// validate with [`check_user_word_count`]; excess words truncate here only
/// as a defensive bound, unreachable through the public API.
#[inline]
pub fn fill_frame_table_dispatch(layout: &mut PushLayout, dispatch_base: u32, user: &[u32]) {
    if let Some(word) = layout
        .routing
        .get_mut(crate::frame_table::dispatch_table_base_word_index())
    {
        *word = dispatch_base;
    }
    for (slot, &val) in layout.user.iter_mut().zip(user) {
        *slot = val;
    }
}

pub const FRAME_TABLE_SELECTOR_SLOT_WORD: usize = 1;
pub const FRAME_TABLE_TABLE_SLOT_WORD: usize = 2;

/// Record-time fill of the context's frame-table slots (`_rs1`/`_rs2`). Context-agnostic
/// lowering leaves them zero; backends set them per context so concurrent contexts
/// never share mutable descriptor slots.
#[inline]
pub const fn set_frame_table_slots(layout: &mut PushLayout, selector_slot: u32, table_slot: u32) {
    layout.routing[FRAME_TABLE_SELECTOR_SLOT_WORD] = selector_slot;
    layout.routing[FRAME_TABLE_TABLE_SLOT_WORD] = table_slot;
}

/// Patch frame-table slot words in every `DispatchBatch` entry (built zeroed; set at record time).
pub fn patch_dispatch_batch_frame_table_slots(
    arg_data: &mut [u8],
    count: usize,
    selector_slot: u32,
    table_slot: u32,
) {
    let sel_off = (MAX_USER_SLOTS + FRAME_TABLE_SELECTOR_SLOT_WORD) * 4;
    let tab_off = (MAX_USER_SLOTS + FRAME_TABLE_TABLE_SLOT_WORD) * 4;
    for entry in arg_data.chunks_mut(DISPATCH_BATCH_STRIDE).take(count) {
        if entry.len() < TOTAL_PUSH_BYTES {
            break;
        }
        for (offset, slot) in [(sel_off, selector_slot), (tab_off, table_slot)] {
            if let Some(bytes) = entry.get_mut(offset..offset + 4) {
                bytes.copy_from_slice(&slot.to_ne_bytes());
            }
        }
    }
}

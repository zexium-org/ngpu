mod bindless;
mod create;
mod destroy;
mod readback;
mod write;

pub(super) use bindless::{bindless_index, bindless_slot_kind_for_index, bindless_srv_index};
pub(super) use create::create;
pub(super) use destroy::destroy;
pub(super) use readback::{
    alloc_readback_buffer, alloc_texture_readback_staging, read_readback_buffer,
    read_texture_readback_staging,
};
#[expect(unused_imports)]
pub(super) use write::ensure_upload_buffer;
pub(super) use write::{ZERO_BUFFER_SIZE, cpu_writable_flat_slice, write};

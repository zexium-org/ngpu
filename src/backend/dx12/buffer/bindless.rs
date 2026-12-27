use super::super::BufferHandle;
use super::super::types::Dx12State;
use crate::sync::RwLockExt;

pub(in crate::backend::dx12) fn bindless_index(
    state: &Dx12State,
    buffer_handle: BufferHandle,
) -> Option<u32> {
    state
        .resources
        .buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .and_then(|b| b.bindless_offset)
}

pub(in crate::backend::dx12) fn bindless_slot_kind_for_index(
    buffers: &std::collections::HashMap<
        super::super::BufferHandle,
        super::super::types::BufferState,
    >,
    device_handle: super::super::DeviceHandle,
    index: u32,
) -> Option<crate::types::BindlessSlotKind> {
    use crate::types::BindlessSlotKind;
    for b in buffers.values() {
        if b.device_handle != device_handle {
            continue;
        }
        if b.bindless_srv_offset == Some(index) {
            return Some(BindlessSlotKind::ReadOnlySrv);
        }
        if b.bindless_offset == Some(index) {
            return Some(if b.is_storage() {
                BindlessSlotKind::StorageUav
            } else {
                BindlessSlotKind::UniformCbv
            });
        }
    }
    None
}
/// Scattered buffers: UAV at `bindless_offset`, SRV at `bindless_srv_offset`.
pub(in crate::backend::dx12) fn bindless_srv_index(
    state: &Dx12State,
    buffer_handle: BufferHandle,
) -> Option<u32> {
    state
        .resources
        .buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .and_then(|b| b.bindless_srv_offset.or(b.bindless_offset))
}

use super::super::BufferHandle;
use super::super::cast::saturating_u32;
use super::super::types::{
    BufferState, BufferTraits, Dx12State, LogicalDevice, SharedBufferTable, SharedContextFrameTable,
};
use crate::frame_table::{
    FRAME_TABLE_USER_SLOT_BASE, RowChoice, RowState, choose_row, row_capacity_words,
};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BUFFER_UAV, D3D12_BUFFER_UAV_FLAG_NONE, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_MEMORY_POOL_UNKNOWN, D3D12_RANGE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_UAV_DIMENSION_BUFFER, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// One segment's frame-table row: an independent device buffer with its
/// own bindless slot plus an upload staging buffer of the same
/// capacity. Rows are created on demand, grown (power-of-two) only
/// after their last submission token completed, and retained for reuse
/// without a fixed count; retained-memory bounds belong to the
/// in-flight budget, not to row exhaustion.
pub(in crate::backend::dx12) struct FrameTableRow {
    device_table: BufferHandle,
    table_slot: u32,
    staging: ID3D12Resource,
    staging_mapped: usize,
    capacity_words: usize,
    state: RowState,
}

pub(in crate::backend::dx12) struct ContextFrameTable {
    rows: Mutex<Vec<FrameTableRow>>,
}

/// A reserved row, cloned out so recording needs no lock. The row stays
/// `Reserved` until [`ContextFrameTable::record_submission`] stores
/// the submission token (or `0` on abort).
pub(in crate::backend::dx12) struct AcquiredRow {
    pub index: u32,
    pub table_slot: u32,
    pub staging: ID3D12Resource,
    pub staging_mapped: usize,
    pub device_resource: ID3D12Resource,
}

impl ContextFrameTable {
    const fn empty() -> Self {
        Self {
            rows: Mutex::new(Vec::new()),
        }
    }

    /// Slots of every retained row, for slot-usage recording.
    pub(in crate::backend::dx12) fn row_slots(&self) -> Vec<u32> {
        self.rows
            .lock_unpoisoned()
            .iter()
            .map(|row| row.table_slot)
            .collect()
    }

    /// Records the owning timeline value for `row` (`0` aborts a reservation).
    pub(in crate::backend::dx12) fn record_submission(&self, row: u32, token: u64) {
        let mut rows = self.rows.lock_unpoisoned();
        if let Some(row) = rows.get_mut(row as usize) {
            row.state = RowState::Free(token);
        }
    }
}

/// Low protocol slots stay unused.
pub(in crate::backend::dx12) fn reserve_device_bindless_slots(ld: &LogicalDevice) {
    ld.resource_registry
        .ensure_cbv_start(FRAME_TABLE_USER_SLOT_BASE);
}

/// Rows allocate lazily at first segment, sized from actual staging
/// length; context creation itself allocates no table or staging.
pub(in crate::backend::dx12) fn init_context(
    _state: &Dx12State,
    _device_handle: super::super::DeviceHandle,
    _ld: &LogicalDevice,
) -> SharedContextFrameTable {
    SharedContextFrameTable::new(ContextFrameTable::empty())
}

/// Standalone passes must not borrow a live context's rows.
pub(in crate::backend::dx12) fn ensure_legacy_frame_table(
    state: &Dx12State,
    device_handle: super::super::DeviceHandle,
) -> Result<SharedContextFrameTable> {
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let mut guard = ld.legacy_frame_table.lock_unpoisoned();
    if let Some(ft) = guard.as_ref() {
        return Ok(std::sync::Arc::clone(ft));
    }
    let ft = init_context(state, device_handle, &ld);
    *guard = Some(std::sync::Arc::clone(&ft));
    drop(guard);
    Ok(ft)
}

/// Dependencies for creating/growing a row at prologue time.
#[derive(Clone, Copy)]
pub(in crate::backend::dx12) struct RowDeps<'a> {
    pub device_handle: super::super::DeviceHandle,
    pub ld: &'a LogicalDevice,
    pub buffers: &'a SharedBufferTable,
}

/// Reserve a row holding `needed_words` at fence position `completed`.
/// Reuses a token-completed row when one fits, grows a token-completed
/// row when none fits, and otherwise allocates a new row — never
/// waits for in-flight rows. Growth re-points the row's descriptor at
/// a larger buffer, which is safe exactly because the row's token
/// completed: no in-flight submission reads that slot.
pub(in crate::backend::dx12) fn acquire_row(
    ft: &ContextFrameTable,
    deps: RowDeps<'_>,
    needed_words: usize,
    completed: u64,
) -> Result<AcquiredRow> {
    let mut rows = ft.rows.lock_unpoisoned();
    let choice = choose_row(
        rows.iter().map(|row| (row.capacity_words, row.state)),
        needed_words,
        completed,
    );
    let index = match choice {
        RowChoice::Reuse(index) => index,
        RowChoice::Grow(index) => {
            let row = rows
                .get_mut(index)
                .context("frame table row index out of range")?;
            grow_row(row, deps, row_capacity_words(needed_words))?;
            index
        }
        RowChoice::Add => {
            rows.push(create_row(deps, row_capacity_words(needed_words))?);
            rows.len() - 1
        }
    };
    let row = rows
        .get_mut(index)
        .context("frame table row index out of range")?;
    row.state = RowState::Reserved;
    let (device_table, table_slot, staging, staging_mapped) = (
        row.device_table,
        row.table_slot,
        row.staging.clone(),
        row.staging_mapped,
    );
    drop(rows);
    let buffers = deps.buffers.read_unpoisoned();
    let device_resource = buffers
        .entries
        .get(&device_table)
        .context("frame table row buffer missing from registry")?
        .resource
        .clone();
    drop(buffers);
    Ok(AcquiredRow {
        index: u32::try_from(index).context("frame table row index overflow")?,
        table_slot,
        staging,
        staging_mapped,
        device_resource,
    })
}

fn create_row(deps: RowDeps<'_>, capacity_words: usize) -> Result<FrameTableRow> {
    let bytes = (capacity_words as u64) * 4;
    let (staging, staging_mapped) = create_upload_buffer(deps.ld, bytes)?;
    let created = (|| -> Result<(BufferHandle, u32, ID3D12Resource)> {
        let resource = create_device_resource(deps.ld, bytes)?;
        let handle = deps.buffers.write_unpoisoned().alloc_handle();
        let table_slot = deps.ld.resource_registry.register_buffer_uav(handle)?;
        deps.buffers.write_unpoisoned().entries.insert(
            handle,
            BufferState {
                device_handle: deps.device_handle,
                resource: resource.clone(),
                size: bytes.max(256),
                allocation_size: bytes.max(256),
                bindless_offset: Some(table_slot),
                bindless_srv_offset: None,
                traits: BufferTraits::STORAGE,
                upload_buffer: None,
                element_stride: Some(4),
                coherent_readback: None,
                coherent_readback_mapped: None,
                cpu_writable_upload_mapped: None,
                flags: crate::types::BufferFlags::empty(),
                parent_for_view: None,
                view_byte_offset: None,
                tile_byte_size: 0,
                reserved_tiles: Vec::new(),
                texture_copy_footprint: None,
            },
        );
        Ok((handle, table_slot, resource))
    })();
    let (device_table, table_slot, resource) = match created {
        Ok(parts) => parts,
        Err(error) => {
            unsafe { staging.Unmap(0, None) };
            return Err(error);
        }
    };
    write_uav_at_slot(
        deps.ld,
        table_slot,
        &resource,
        saturating_u32(capacity_words),
    );
    Ok(FrameTableRow {
        device_table,
        table_slot,
        staging,
        staging_mapped,
        capacity_words,
        state: RowState::Free(0),
    })
}

/// Replace a token-completed row's buffers with larger ones, keeping
/// its handle and descriptor slot. On failure the row is unchanged.
fn grow_row(row: &mut FrameTableRow, deps: RowDeps<'_>, capacity_words: usize) -> Result<()> {
    let bytes = (capacity_words as u64) * 4;
    let (staging, staging_mapped) = create_upload_buffer(deps.ld, bytes)?;
    let resource = match create_device_resource(deps.ld, bytes) {
        Ok(resource) => resource,
        Err(error) => {
            unsafe { staging.Unmap(0, None) };
            return Err(error);
        }
    };
    {
        let mut buffers = deps.buffers.write_unpoisoned();
        let Some(entry) = buffers.entries.get_mut(&row.device_table) else {
            drop(buffers);
            unsafe { staging.Unmap(0, None) };
            anyhow::bail!("frame table row buffer missing from registry");
        };
        entry.resource = resource.clone();
        entry.size = bytes.max(256);
        entry.allocation_size = bytes.max(256);
    }
    let old_staging = std::mem::replace(&mut row.staging, staging);
    unsafe { old_staging.Unmap(0, None) };
    row.staging_mapped = staging_mapped;
    row.capacity_words = capacity_words;
    write_uav_at_slot(
        deps.ld,
        row.table_slot,
        &resource,
        saturating_u32(capacity_words),
    );
    Ok(())
}

fn write_uav_at_slot(
    ld: &LogicalDevice,
    bindless_slot: u32,
    resource: &ID3D12Resource,
    num_u32s: u32,
) {
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: num_u32s,
                StructureByteStride: 4,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    };
    let cpu_handle = unsafe {
        let mut h = ld.cbv_srv_uav_heap.GetCPUDescriptorHandleForHeapStart();
        h.ptr += (bindless_slot * ld.cbv_srv_uav_descriptor_size) as usize;
        h
    };
    unsafe {
        ld.device
            .CreateUnorderedAccessView(resource, None, Some(&raw const uav_desc), cpu_handle);
    }
}

/// Caller guarantees the context's GPU work has retired.
pub(in crate::backend::dx12) fn destroy_context(
    state: &Dx12State,
    device_handle: super::super::DeviceHandle,
    ft: &ContextFrameTable,
) {
    let Some(ld) = state.devices.logical.get(&device_handle) else {
        tracing::error!("frame table destroy: invalid device handle {device_handle:?}");
        return;
    };
    let fallback =
        super::super::context::reclamation_requirements_all_contexts(state, device_handle);
    destroy_context_resources(&state.resources.buffers, ld, ft, &fallback);
}

pub(in crate::backend::dx12) fn destroy_context_resources(
    buffers: &SharedBufferTable,
    ld: &LogicalDevice,
    ft: &ContextFrameTable,
    fallback: &[(super::super::ContextHandle, u64)],
) {
    let rows = std::mem::take(&mut *ft.rows.lock_unpoisoned());
    let mut buffers_write = buffers.write_unpoisoned();
    let mut handles = Vec::with_capacity(rows.len());
    for row in rows {
        unsafe { row.staging.Unmap(0, None) };
        buffers_write.entries.remove(&row.device_table);
        handles.push(row.device_table);
    }
    drop(buffers_write);
    let mut registry = ld.descriptors.lock_unpoisoned();
    for handle in handles {
        registry.reclaim_buffer_slots(handle, fallback);
    }
}

fn create_upload_buffer(ld: &LogicalDevice, bytes: u64) -> Result<(ID3D12Resource, usize)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        ld.device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut resource,
        )
    }
    .context("frame table staging CreateCommittedResource")?;
    let resource = resource.context("frame table staging null")?;
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe { resource.Map(0, Some(&raw const range), Some(&raw mut mapped)) }
        .context("frame table staging Map")?;
    let ptr = mapped.cast::<u8>();
    if ptr.is_null() {
        anyhow::bail!("frame table staging Map returned null");
    }
    Ok((resource, ptr as usize))
}

fn create_device_resource(ld: &LogicalDevice, bytes: u64) -> Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        ld.device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut resource,
        )
    }
    .context("frame table buffer CreateCommittedResource")?;
    let resource = resource.context("frame table buffer null")?;
    let name: windows::core::HSTRING = "ngpu_frame_table_row".into();
    let _ = unsafe { resource.SetName(&name) };
    Ok(resource)
}

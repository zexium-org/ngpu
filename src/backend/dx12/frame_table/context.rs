use super::super::BufferHandle;
use super::super::cast::saturating_u32;
use super::super::types::{
    BufferState, BufferTraits, Dx12State, LogicalDevice, SharedContextFrameTable,
};
use crate::frame_table::{
    FRAME_TABLE_ROWS, FRAME_TABLE_STAGING_BYTES, FRAME_TABLE_TABLE_U32S, FRAME_TABLE_USER_SLOT_BASE,
};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64};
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

/// Row reserved for CPU staging/recording until [`super::prologue::record_submission`] stores the
/// GPU timeline value (or `0` on abort).
pub(super) const ROW_IN_USE: u64 = u64::MAX;

pub(in crate::backend::dx12) struct ContextFrameTable {
    pub selector: BufferHandle,
    pub device_table: BufferHandle,
    pub selector_slot: u32,
    pub table_slot: u32,
    pub staging: ID3D12Resource,
    pub staging_mapped: usize,
    pub submission_counter: AtomicU32,
    /// Last timeline value per row (`0` = free, [`ROW_IN_USE`] = reserved);
    /// reuse waits on it (backpressure when submission outruns the ring).
    pub last_token_for_row: [AtomicU64; FRAME_TABLE_ROWS as usize],
}

impl ContextFrameTable {
    pub(super) fn row_token(&self, row: u32) -> Option<&AtomicU64> {
        self.last_token_for_row.get(usize::try_from(row).ok()?)
    }
}

/// Low protocol slots stay unused.
pub(in crate::backend::dx12) fn reserve_device_bindless_slots(ld: &LogicalDevice) {
    ld.resource_registry
        .ensure_cbv_start(FRAME_TABLE_USER_SLOT_BASE);
}

/// Per-context registry slots: contexts never share mutable descriptors, and
/// slot indices reach shaders via push constants (`_rs1`/`_rs2`).
pub(in crate::backend::dx12) fn init_context(
    state: &Dx12State,
    device_handle: super::super::DeviceHandle,
    ld: &LogicalDevice,
) -> Result<SharedContextFrameTable> {
    ld.drain_slot_reclamations(&state.contexts.fences);
    let (selector, selector_slot) = create_scattered_u32_buffer_registered(
        state,
        device_handle,
        ld,
        1,
        "ngpu_frame_table_selector",
    )?;

    let (device_table, table_slot) = create_scattered_u32_buffer_registered(
        state,
        device_handle,
        ld,
        saturating_u32(FRAME_TABLE_TABLE_U32S),
        "ngpu_frame_table_device",
    )
    .inspect_err(|_| {
        release_registered_buffers(state, ld, &[selector]);
    })?;

    let (staging, staging_mapped) = create_upload_table_buffer(ld).inspect_err(|_| {
        release_registered_buffers(state, ld, &[selector, device_table]);
    })?;

    state
        .resources
        .buffers
        .write_unpoisoned()
        .entries
        .get_mut(&selector)
        .context("Invalid frame table buffer")?
        .element_stride = Some(4);
    state
        .resources
        .buffers
        .write_unpoisoned()
        .entries
        .get_mut(&device_table)
        .context("Invalid frame table buffer")?
        .element_stride = Some(4);

    let ft = SharedContextFrameTable::new(ContextFrameTable {
        selector,
        device_table,
        selector_slot,
        table_slot,
        staging,
        staging_mapped,
        submission_counter: AtomicU32::new(0),
        last_token_for_row: std::array::from_fn(|_| AtomicU64::new(0)),
    });

    let bind_result = {
        let buffers = state.resources.buffers.read_unpoisoned();
        bind_to_bindless_heap(ld, &ft, &buffers.entries)
    };
    if let Err(e) = bind_result {
        destroy_context(state, device_handle, &ft);
        return Err(e);
    }

    Ok(ft)
}

/// Standalone passes must not borrow a live context's ring or advance its counter.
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
    let ft = init_context(state, device_handle, &ld)?;
    *guard = Some(std::sync::Arc::clone(&ft));
    drop(guard);
    Ok(ft)
}

/// Disjoint per-context heap indices make concurrent inits safe.
fn bind_to_bindless_heap(
    ld: &LogicalDevice,
    ft: &ContextFrameTable,
    buffers: &HashMap<BufferHandle, BufferState>,
) -> Result<()> {
    let selector = buffers.get(&ft.selector).context("frame table selector")?;
    let device_table = buffers
        .get(&ft.device_table)
        .context("frame table device table")?;
    write_uav_at_slot(ld, ft.selector_slot, &selector.resource, 1);
    write_uav_at_slot(
        ld,
        ft.table_slot,
        &device_table.resource,
        saturating_u32(FRAME_TABLE_TABLE_U32S),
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
    buffers: &super::super::types::SharedBufferTable,
    ld: &super::super::types::LogicalDevice,
    ft: &ContextFrameTable,
    fallback: &[(super::super::ContextHandle, u64)],
) {
    unsafe {
        ft.staging.Unmap(0, None);
    }
    let mut buffers_write = buffers.write_unpoisoned();
    buffers_write.entries.remove(&ft.selector);
    buffers_write.entries.remove(&ft.device_table);
    drop(buffers_write);
    let mut registry = ld.descriptors.lock_unpoisoned();
    registry.reclaim_buffer_slots(ft.selector, fallback);
    registry.reclaim_buffer_slots(ft.device_table, fallback);
}

fn release_registered_buffers(state: &Dx12State, ld: &LogicalDevice, handles: &[BufferHandle]) {
    let device_handle = handles.first().and_then(|handle| {
        state
            .resources
            .buffers
            .read_unpoisoned()
            .entries
            .get(handle)
            .map(|buffer| buffer.device_handle)
    });
    let fallback = device_handle.map_or_default(|device| {
        super::super::context::reclamation_requirements_all_contexts(state, device)
    });
    let mut buffers = state.resources.buffers.write_unpoisoned();
    for &handle in handles {
        buffers.entries.remove(&handle);
    }
    drop(buffers);
    let mut registry = ld.descriptors.lock_unpoisoned();
    for &handle in handles {
        registry.reclaim_buffer_slots(handle, &fallback);
    }
}

fn create_upload_table_buffer(ld: &LogicalDevice) -> Result<(ID3D12Resource, usize)> {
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
        Width: FRAME_TABLE_STAGING_BYTES.max(256),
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

fn create_scattered_u32_buffer_registered(
    state: &Dx12State,
    device_handle: super::super::DeviceHandle,
    ld: &LogicalDevice,
    num_u32s: u32,
    debug_name: &str,
) -> Result<(BufferHandle, u32)> {
    let logical_size = u64::from(num_u32s) * 4;
    let size = logical_size.max(256);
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
        Width: size,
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
    if !debug_name.is_empty() {
        let name: windows::core::HSTRING = debug_name.into();
        let _ = unsafe { resource.SetName(&name) };
    }

    let handle = state.resources.buffers.write_unpoisoned().alloc_handle();
    let bindless_slot = ld.resource_registry.register_buffer_uav(handle)?;
    state.resources.buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            resource,
            size,
            allocation_size: size,
            bindless_offset: Some(bindless_slot),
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
    Ok((handle, bindless_slot))
}

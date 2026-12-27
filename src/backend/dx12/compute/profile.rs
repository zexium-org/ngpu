use super::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_MESSAGE,
    D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_INFO,
    D3D12_MESSAGE_SEVERITY_MESSAGE, D3D12_MESSAGE_SEVERITY_WARNING, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC, GpuCommand,
    GraphCommand, ID3D12CommandQueue, ID3D12Device10, ID3D12InfoQueue, ID3D12QueryHeap,
    ID3D12Resource, Result, saturating_u32,
};
use anyhow::Context as _;
use std::fmt::Write as _;
use windows::core::Interface as _;

#[derive(Debug)]
pub(in crate::backend::dx12) struct Dx12GpuProfileResources {
    pub(in crate::backend::dx12) heap: ID3D12QueryHeap,
    pub(in crate::backend::dx12) readback: ID3D12Resource,
    pub(in crate::backend::dx12) query_count: u32,
    pub(in crate::backend::dx12) dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
}

pub(in crate::backend::dx12) fn dx12_collect_dispatch_labels(
    commands: &[GpuCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for c in commands {
        match c {
            GpuCommand::Dispatch { label, .. }
            | GpuCommand::DispatchIndirect { label, .. }
            | GpuCommand::DispatchBatch { label, .. }
            | GpuCommand::TraceRays { label, .. } => {
                labels.push(label.clone());
            }
            _ => {}
        }
    }
    let n = labels.len();
    (n, labels)
}

pub(in crate::backend::dx12) fn dx12_collect_dispatch_labels_graph(
    commands: &[GraphCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for gc in commands {
        if let GraphCommand::Compute(
            GpuCommand::Dispatch { label, .. }
            | GpuCommand::DispatchIndirect { label, .. }
            | GpuCommand::DispatchBatch { label, .. }
            | GpuCommand::TraceRays { label, .. },
        ) = gc
        {
            labels.push(label.clone());
        }
    }
    let n = labels.len();
    (n, labels)
}

pub(in crate::backend::dx12) fn dx12_try_create_gpu_profile(
    device: &ID3D12Device10,
    dispatch_count: usize,
    dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
) -> Result<Option<Dx12GpuProfileResources>> {
    if !crate::gpu_profiler::gpu_profile_enabled() {
        return Ok(None);
    }
    debug_assert_eq!(dispatch_labels.len(), dispatch_count);
    let query_count = 2u32.saturating_add(saturating_u32(dispatch_count).saturating_mul(2));

    let heap_desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        Count: query_count,
        NodeMask: 0,
    };
    let mut heap_opt: Option<ID3D12QueryHeap> = None;
    unsafe { device.CreateQueryHeap(&raw const heap_desc, &raw mut heap_opt) }
        .context("CreateQueryHeap for NGPU_GPU_PROFILE")?;
    let heap = heap_opt.context("CreateQueryHeap returned null")?;

    let data_bytes = u64::from(query_count).saturating_mul(8);
    let aligned_width = data_bytes.max(256).next_multiple_of(256);

    let buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: aligned_width,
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
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut readback_opt: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &raw const heap_props,
            D3D12_HEAP_FLAG_NONE,
            &raw const buffer_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut readback_opt,
        )
    }
    .context("CreateCommittedResource readback for NGPU_GPU_PROFILE")?;
    let readback = readback_opt.context("readback resource null")?;

    Ok(Some(Dx12GpuProfileResources {
        heap,
        readback,
        query_count,
        dispatch_labels,
    }))
}

pub(in crate::backend::dx12) fn dx12_decode_duration_ns(start: u64, end: u64, freq: u64) -> u64 {
    if freq == 0 {
        return 0;
    }
    let delta = end.wrapping_sub(start);
    u64::try_from(u128::from(delta) * 1_000_000_000 / u128::from(freq)).unwrap_or(u64::MAX)
}

pub(in crate::backend::dx12) fn dx12_readback_gpu_profile(
    command_queue: &ID3D12CommandQueue,
    fence_value: u64,
    profile: &Dx12GpuProfileResources,
) -> Result<()> {
    use crate::gpu_profiler::{self, DispatchGpuNs};

    let freq = unsafe { command_queue.GetTimestampFrequency() }.context("GetTimestampFrequency")?;

    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe {
        profile
            .readback
            .Map(0, Some(&raw const no_read), Some(&raw mut mapped))
    }
    .context("Map gpu profile readback")?;

    let vals: Vec<u64> = unsafe {
        std::slice::from_raw_parts(mapped as *const u64, profile.query_count as usize).to_vec()
    };

    unsafe {
        profile.readback.Unmap(0, None);
    }

    let mut durations = vals
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[begin, end]| dx12_decode_duration_ns(begin, end, freq));
    let cb_ns = durations.next().unwrap_or(0);
    gpu_profiler::log_cb_timing(
        "dx12",
        fence_value,
        std::time::Duration::from_nanos(cb_ns).as_secs_f64() * 1_000.0,
    );

    let n = profile.dispatch_labels.len();
    if n > 0 {
        let mut dispatches = Vec::with_capacity(n);
        for (slot_label, ns) in profile.dispatch_labels.iter().zip(durations) {
            let label = slot_label
                .clone()
                .unwrap_or_else(|| std::sync::Arc::from("dispatch"));
            dispatches.push(DispatchGpuNs { label, gpu_ns: ns });
        }
        gpu_profiler::log_dispatch_timings("dx12", fence_value, &dispatches);
    }

    Ok(())
}

/// Drains debug-layer messages; `None` without an info queue or messages.
/// Surfaces the real cause behind e.g. a `Close()` HRESULT.
pub(in crate::backend::dx12) fn drain_info_queue(device: &ID3D12Device10) -> Option<String> {
    let info_queue: ID3D12InfoQueue = device.cast().ok()?;
    let count = unsafe { info_queue.GetNumStoredMessages() };
    if count == 0 {
        return None;
    }
    let mut out = String::new();
    for i in 0..count {
        let mut len: usize = 0;
        unsafe {
            if info_queue.GetMessage(i, None, &raw mut len).is_err() {
                continue;
            }
        }
        let mut buf = vec![0u64; len.div_ceil(std::mem::size_of::<u64>())];
        let msg_ptr = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
        unsafe {
            if info_queue
                .GetMessage(i, Some(msg_ptr), &raw mut len)
                .is_err()
            {
                continue;
            }
            let msg = &*msg_ptr;
            let desc = std::slice::from_raw_parts(
                msg.pDescription,
                msg.DescriptionByteLength.saturating_sub(1),
            );
            let text = std::str::from_utf8(desc).unwrap_or("<non-utf8 description>");
            let severity = match msg.Severity {
                D3D12_MESSAGE_SEVERITY_CORRUPTION => "CORRUPTION",
                D3D12_MESSAGE_SEVERITY_ERROR => "ERROR",
                D3D12_MESSAGE_SEVERITY_WARNING => "WARNING",
                D3D12_MESSAGE_SEVERITY_INFO => "INFO",
                D3D12_MESSAGE_SEVERITY_MESSAGE => "MSG",
                _ => "?",
            };
            let _ = writeln!(out, "  [D3D12 {}] id={} {}", severity, msg.ID.0, text);
        }
    }
    unsafe { info_queue.ClearStoredMessages() };
    if out.is_empty() { None } else { Some(out) }
}

/// Break-on-error stays off so every violation up to the crash is logged.
///
/// Debug mode (debug builds, or `NGPU_DX12_DEBUG`/`NGPU_DX12_TRACE`/
/// `NGPU_DX12_RT_TRACE`) drains after command-list close, execute, and fence
/// waits. Only actual messages and a device-removed reason print, so a clean
/// debug run stays silent; the trace flags additionally report empty drains,
/// which proves the drain ran. Without this, a downstream crate's debug CI
/// (which sets none of the trace flags) showed zero-output failures with no
/// debug-layer evidence at all.
pub(in crate::backend::dx12) fn dump_info_queue(device: &ID3D12Device10, stage: &str) {
    if !super::super::is_debug_mode() {
        return;
    }
    match drain_info_queue(device) {
        Some(messages) => eprintln!("[ngpu dx12] info queue after {stage}:\n{messages}"),
        None if super::super::dx12_trace_enabled() => {
            eprintln!("[ngpu dx12] info queue after {stage}: (no messages)");
        }
        None => {}
    }
    let reason = unsafe { device.GetDeviceRemovedReason() };
    if reason.is_err() {
        eprintln!("[ngpu dx12] device removed after {stage}: {reason:?}");
    }
}

/// Barrier/dispatch stage marker for localising where recording stopped or
/// which stage a debug-layer message belongs to. Trace flags print every
/// marker; plain debug mode prints only the first
/// 256 per process so a downstream debug CI log shows
/// the opening submits without flooding on dispatch-heavy workloads.
pub(in crate::backend::dx12) fn stage_marker(message: impl FnOnce() -> String) {
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    const DEBUG_STAGE_MARKER_CAP: usize = 256;
    static MARKERS_PRINTED: AtomicUsize = AtomicUsize::new(0);
    static DEBUG_MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    if super::super::dx12_trace_enabled() {
        eprintln!("[ngpu dx12] {}", message());
        return;
    }
    if !*DEBUG_MODE.get_or_init(super::super::is_debug_mode) {
        return;
    }
    if MARKERS_PRINTED.fetch_add(1, AtomicOrdering::Relaxed) < DEBUG_STAGE_MARKER_CAP {
        eprintln!("[ngpu dx12] {}", message());
    }
}

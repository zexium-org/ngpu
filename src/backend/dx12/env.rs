/// Adapter id selecting the WARP software adapter instead of a
/// hardware adapter (DX12 only).
pub const WARP_ADAPTER_ID: u32 = u32::MAX;

pub fn env_force_warp() -> bool {
    std::env::var("NGPU_DX12_FORCE_WARP").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Always the queue-agnostic tag: queue-specific layouts are illegal as
/// `LayoutBefore` on the other queue type and fail layout tracking.
pub const fn storage_uav_layout(
    _on_direct_queue: bool,
) -> windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT {
    windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
}

pub const fn shader_resource_layout(
    _on_direct_queue: bool,
) -> windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT {
    windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
}

/// Maps legacy queue-specific tags in `last_layout` to queue-agnostic ones.
pub const fn texture_layout_for_command_list(
    stored: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT,
    _on_direct_queue: bool,
) -> windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    };
    match stored {
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS => {
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        }
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE => {
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        }
        _ => stored,
    }
}

pub(in crate::backend) fn env_allow_warp() -> bool {
    env_force_warp()
}

/// `NGPU_DX12_DISABLE_RESERVED_BUFFERS=1`: committed allocations instead of tile
/// heaps; capabilities then report `BufferResizeCost::Copy`.
pub fn env_disable_reserved_buffers() -> bool {
    std::env::var("NGPU_DX12_DISABLE_RESERVED_BUFFERS")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes"))
}

/// Catches the debug layer's SEH exception 0x87D so its message surfaces via the
/// info queue instead of terminating the process (exit 2173).
pub(in crate::backend) fn install_debug_layer_exception_handler() {
    const D3D12_DEBUG_LAYER_EXCEPTION: u32 = 0x87D;

    static HANDLER_INIT: std::sync::Once = std::sync::Once::new();
    HANDLER_INIT.call_once(|| {
        unsafe extern "system" {
            fn SetUnhandledExceptionFilter(
                filter: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
            ) -> Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>;
        }

        unsafe extern "system" fn d3d12_exception_filter(info: *mut std::ffi::c_void) -> i32 {
            #[repr(C)]
            struct ExceptionRecord {
                exception_code: u32,
                _rest: [usize; 5],
            }
            #[repr(C)]
            struct ExceptionPointers {
                exception_record: *mut ExceptionRecord,
                _context_record: *mut std::ffi::c_void,
            }
            let ptrs = info as *const ExceptionPointers;
            let code = unsafe {
                if !ptrs.is_null() && !(*ptrs).exception_record.is_null() {
                    (*(*ptrs).exception_record).exception_code
                } else {
                    0
                }
            };
            if code == D3D12_DEBUG_LAYER_EXCEPTION {
                -1
            } else {
                0
            }
        }
        unsafe {
            SetUnhandledExceptionFilter(Some(d3d12_exception_filter));
        }
    });
}

pub(in crate::backend) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

pub(in crate::backend) fn rt_trace_enabled() -> bool {
    env_flag("NGPU_DX12_RT_TRACE")
}

/// General DX12 stage tracing; the RT trace implies it.
pub(in crate::backend) fn dx12_trace_enabled() -> bool {
    env_flag("NGPU_DX12_TRACE") || rt_trace_enabled()
}

/// `NGPU_DX12_DEBUG=1`/`NGPU_DX12_TRACE=1`/`NGPU_DX12_RT_TRACE=1` override
/// `NGPU_DX12_NO_DEBUG=1`; otherwise debug builds only.
pub fn is_debug_mode() -> bool {
    if env_flag("NGPU_DX12_DEBUG") || dx12_trace_enabled() {
        return true;
    }
    !env_flag("NGPU_DX12_NO_DEBUG") && cfg!(debug_assertions)
}

pub(in crate::backend) fn gbv_enabled() -> bool {
    (env_flag("NGPU_DX12_GBV") || rt_trace_enabled()) && !env_flag("NGPU_DX12_NO_GBV")
}

/// Process-wide device create/drop counters for diagnosing concurrent
/// `D3D12CreateDevice` failures (e.g. `DXGI_ERROR_INVALID_CALL` under WARP
/// with many parallel test devices). Diagnostics only: printed in debug
/// mode, no behaviour change.
static DEVICE_CREATE_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEVICE_CREATE_SUCCESSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIVE_LOGICAL_DEVICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn device_diag_counts() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        DEVICE_CREATE_ATTEMPTS.load(Relaxed),
        DEVICE_CREATE_SUCCESSES.load(Relaxed),
        LIVE_LOGICAL_DEVICES.load(Relaxed),
    )
}

pub(in crate::backend) fn device_diag_attempt(
    adapter_id: u32,
    adapter_name: &str,
    vendor_id: u32,
    device_id: u32,
    warp: bool,
) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let attempt = DEVICE_CREATE_ATTEMPTS.fetch_add(1, Relaxed) + 1;
    if is_debug_mode() {
        let (_, successes, live) = device_diag_counts();
        eprintln!(
            "[ngpu dx12] device create attempt={attempt} thread={:?} adapter_id={adapter_id} \
             adapter={adapter_name:?} vendor=0x{vendor_id:04x} device=0x{device_id:04x} \
             warp={warp} debug={} dred={} gbv={} successes={successes} live={live}",
            std::thread::current().id(),
            is_debug_mode(),
            env_enable_dred(),
            gbv_enabled(),
        );
    }
    attempt
}

pub(in crate::backend) fn device_diag_created(attempt: u64, adapter_id: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    DEVICE_CREATE_SUCCESSES.fetch_add(1, Relaxed);
    let live = LIVE_LOGICAL_DEVICES.fetch_add(1, Relaxed) + 1;
    if is_debug_mode() {
        eprintln!(
            "[ngpu dx12] device create ok attempt={attempt} thread={:?} \
             adapter_id={adapter_id} live={live}",
            std::thread::current().id(),
        );
    }
}

pub(in crate::backend) fn device_diag_failed(attempt: u64, adapter_id: u32, error: &str) {
    if is_debug_mode() {
        let (_, successes, live) = device_diag_counts();
        eprintln!(
            "[ngpu dx12] device create FAILED attempt={attempt} thread={:?} \
             adapter_id={adapter_id} successes={successes} live={live} error={error}",
            std::thread::current().id(),
        );
    }
}

/// Called from `LogicalDevice::drop`, i.e. when the last `Arc` clone goes
/// away and the COM device is about to be released, which can happen
/// outside `DEVICE_LIFETIME_LOCK`.
pub(in crate::backend) fn device_diag_dropped(adapter_id: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let live = LIVE_LOGICAL_DEVICES.fetch_sub(1, Relaxed).saturating_sub(1);
    if is_debug_mode() {
        eprintln!(
            "[ngpu dx12] logical device dropped thread={:?} adapter_id={adapter_id} live={live}",
            std::thread::current().id(),
        );
    }
}

/// Stage marker for context/device/backend teardown, printed in debug
/// mode like the device create/drop diagnostics. A CI log that stops
/// between two markers localizes a teardown crash (e.g. the ephekta
/// DX12/WARP access violation after fire-and-forget submits) to the
/// stage that never reported completion. Diagnostics only.
pub(in crate::backend) fn teardown_diag(args: std::fmt::Arguments<'_>) {
    if is_debug_mode() {
        eprintln!(
            "[ngpu dx12] teardown {args} thread={:?}",
            std::thread::current().id(),
        );
    }
}

pub fn env_enable_dred() -> bool {
    if std::env::var("NGPU_DX12_NO_DRED").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return false;
    }
    is_debug_mode()
        || std::env::var("NGPU_DX12_DRED").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

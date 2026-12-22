//! Process-wide DXGI factory + adapter list (initialized once).
//!
//! Each [`crate::api::Runtime`] / [`super::Dx12Backend`] owns independent [`super::Dx12State`]
//! (resource tables, contexts, devices) for lock-free concurrent submit, but DXGI factory
//! creation with `DXGI_CREATE_FACTORY_DEBUG` must not run concurrently — parallel
//! `Instance::new` calls would otherwise hit `DXGI_ERROR_INVALID_CALL`.

use super::cast::saturating_u32;
use super::device;
use super::types::DxgiAdapterInfo;
use super::{
    WARP_ADAPTER_ID, env_allow_warp, env_enable_dred, env_flag, is_debug_mode, rt_trace_enabled,
};
use anyhow::{Context, Result};
use std::sync::{Arc, Once, OnceLock};
use windows::Win32::Graphics::Direct3D12::{D3D12GetDebugInterface, ID3D12Debug, ID3D12Debug1};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_DEBUG,
    DXGI_CREATE_FACTORY_FLAGS, DXGI_FEATURE_PRESENT_ALLOW_TEARING, IDXGIAdapter, IDXGIAdapter1,
    IDXGIFactory4, IDXGIFactory5,
};
use windows::core::Interface;

static DEBUG_LAYER_INIT: Once = Once::new();

pub struct Dx12ProcessShared {
    pub factory: IDXGIFactory4,
    pub allow_tearing: bool,
    pub adapters: Vec<DxgiAdapterInfo>,
}

static PROCESS: OnceLock<Result<Arc<Dx12ProcessShared>, String>> = OnceLock::new();

pub fn process_shared() -> Result<Arc<Dx12ProcessShared>> {
    PROCESS
        .get_or_init(|| {
            init_process_shared()
                .map(Arc::new)
                .map_err(|e| format!("{e:#}"))
        })
        .as_ref()
        .map(Arc::clone)
        .map_err(|e| anyhow::anyhow!("Failed to initialize DX12 process resources: {e}"))
}

/// One-time debug-layer, DRED and GBV setup (debug mode only).
fn init_debug_layer() {
    DEBUG_LAYER_INIT.call_once(|| {
        if !is_debug_mode() {
            return;
        }
        if env_enable_dred() {
            super::diagnostic::prepare_dred_env();
        }

        let mut debug_interface: Option<ID3D12Debug> = None;
        if unsafe { D3D12GetDebugInterface(&raw mut debug_interface) }.is_err() {
            return;
        }
        let Some(d) = debug_interface else {
            return;
        };
        unsafe { d.EnableDebugLayer() };
        tracing::info!("D3D12 debug layer enabled");
        if rt_trace_enabled() {
            eprintln!("[ngpu dx12 rt] debug layer enabled");
        }

        if env_enable_dred() {
            super::diagnostic::enable_dred_settings();
        }

        let enable_gbv =
            (env_flag("NGPU_DX12_GBV") || rt_trace_enabled()) && !env_flag("NGPU_DX12_NO_GBV");
        if !enable_gbv {
            return;
        }
        if let Ok(debug1) = d.cast::<ID3D12Debug1>() {
            unsafe { debug1.SetEnableGPUBasedValidation(true) };
            tracing::info!("D3D12 GPU-Based Validation (GBV) enabled");
            if rt_trace_enabled() {
                eprintln!("[ngpu dx12 rt] GPU-based validation enabled");
            }
        } else {
            tracing::warn!("ID3D12Debug1 not available — GPU-Based Validation unavailable");
        }
    });
}

/// `DXGI_FEATURE_PRESENT_ALLOW_TEARING` support of `factory`.
fn query_allow_tearing(factory: &IDXGIFactory4) -> bool {
    factory
        .cast::<IDXGIFactory5>()
        .ok()
        .and_then(|f5| {
            let mut allow: i32 = 0;
            let hr = unsafe {
                f5.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    (&raw mut allow).cast(),
                    saturating_u32(std::mem::size_of::<i32>()),
                )
            };
            hr.ok().map(|()| allow != 0)
        })
        .unwrap_or(false)
}

/// UTF-8 adapter name without the trailing NUL padding.
fn adapter_name(desc: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1) -> String {
    String::from_utf16_lossy(&desc.Description)
        .trim_end_matches('\0')
        .to_string()
}

/// Enumerate non-software adapters in DXGI order; the DXGI index is the adapter id.
fn enumerate_hardware_adapters(factory: &IDXGIFactory4) -> Vec<DxgiAdapterInfo> {
    let mut adapters = Vec::new();
    for adapter_index in 0u32.. {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(adapter_index) }) else {
            break;
        };
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if DXGI_ADAPTER_FLAG(desc.Flags.cast_signed()).contains(DXGI_ADAPTER_FLAG_SOFTWARE) {
            continue;
        }
        tracing::info!("  [{}] {}", adapter_index, adapter_name(&desc));
        let gpu = device::query_adapter_gpu_features(&adapter);
        adapters.push(DxgiAdapterInfo {
            adapter,
            desc,
            adapter_id: adapter_index,
            gpu,
        });
    }
    adapters
}

/// The WARP software adapter, or [`None`] (with a warning) when unavailable.
fn probe_warp_adapter(factory: &IDXGIFactory4) -> Option<DxgiAdapterInfo> {
    let warp: IDXGIAdapter = unsafe { factory.EnumWarpAdapter() }
        .inspect_err(|e| tracing::warn!("EnumWarpAdapter failed: {:?}", e))
        .ok()?;
    let adapter = warp
        .cast::<IDXGIAdapter1>()
        .inspect_err(|e| tracing::warn!("WARP IDXGIAdapter cast failed: {:?}", e))
        .ok()?;
    let desc = unsafe { adapter.GetDesc1() }
        .inspect_err(|e| tracing::warn!("WARP GetDesc1 failed: {:?}", e))
        .ok()?;
    tracing::info!("  [{}] {} (WARP)", WARP_ADAPTER_ID, adapter_name(&desc));
    let gpu = device::query_adapter_gpu_features(&adapter);
    Some(DxgiAdapterInfo {
        adapter,
        desc,
        adapter_id: WARP_ADAPTER_ID,
        gpu,
    })
}

fn init_process_shared() -> Result<Dx12ProcessShared> {
    init_debug_layer();

    let factory_flags = if is_debug_mode() {
        DXGI_CREATE_FACTORY_DEBUG
    } else {
        DXGI_CREATE_FACTORY_FLAGS(0)
    };
    let factory: IDXGIFactory4 =
        unsafe { CreateDXGIFactory2(factory_flags) }.context("Failed to create DXGI factory")?;

    let allow_tearing = query_allow_tearing(&factory);
    tracing::info!("DXGI tearing support: {allow_tearing}");

    let mut adapters = enumerate_hardware_adapters(&factory);
    tracing::info!("Found {} hardware DXGI adapters", adapters.len());

    if env_allow_warp() {
        adapters.extend(probe_warp_adapter(&factory));
    }
    tracing::info!(
        "Total {} DX12 adapters (including WARP if enabled)",
        adapters.len()
    );

    Ok(Dx12ProcessShared {
        factory,
        allow_tearing,
        adapters,
    })
}

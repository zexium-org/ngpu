//! Process-wide DXGI factory + adapter list (initialized once).
//!
//! Each [`crate::Runtime`] / [`super::Dx12Backend`] owns independent [`super::Dx12State`]
//! (resource tables, contexts, devices) for lock-free concurrent submit, but DXGI factory
//! creation with `DXGI_CREATE_FACTORY_DEBUG` must not run concurrently — parallel
//! `Instance::new` calls would otherwise hit `DXGI_ERROR_INVALID_CALL`.

use super::cast::saturating_u32;
use super::device;
use super::types::DxgiAdapterInfo;
use super::{WARP_ADAPTER_ID, env_allow_warp, env_enable_dred, is_debug_mode};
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

fn init_process_shared() -> Result<Dx12ProcessShared> {
    DEBUG_LAYER_INIT.call_once(|| {
        if is_debug_mode() {
            if env_enable_dred() {
                super::diagnostic::prepare_dred_env();
            }

            let mut debug_interface: Option<ID3D12Debug> = None;
            if unsafe { D3D12GetDebugInterface(&raw mut debug_interface) }.is_ok()
                && let Some(d) = debug_interface
            {
                unsafe { d.EnableDebugLayer() };
                tracing::info!("D3D12 debug layer enabled");

                if env_enable_dred() {
                    super::diagnostic::enable_dred_settings();
                }

                let enable_gbv = std::env::var("NGPU_DX12_GBV")
                    .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                if enable_gbv {
                    if let Ok(debug1) = d.cast::<ID3D12Debug1>() {
                        unsafe { debug1.SetEnableGPUBasedValidation(true) };
                        tracing::info!("D3D12 GPU-Based Validation (GBV) enabled");
                    } else {
                        tracing::warn!(
                            "ID3D12Debug1 not available — GPU-Based Validation unavailable"
                        );
                    }
                }
            }
        }
    });

    let factory_flags = if is_debug_mode() {
        DXGI_CREATE_FACTORY_DEBUG
    } else {
        DXGI_CREATE_FACTORY_FLAGS(0)
    };

    let factory: IDXGIFactory4 =
        unsafe { CreateDXGIFactory2(factory_flags) }.context("Failed to create DXGI factory")?;

    let allow_tearing = factory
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
        .unwrap_or(false);
    tracing::info!("DXGI tearing support: {allow_tearing}");

    let mut adapters = Vec::new();
    let mut adapter_index = 0u32;

    loop {
        let adapter_result: Result<IDXGIAdapter1, _> =
            unsafe { factory.EnumAdapters1(adapter_index) };
        match adapter_result {
            Ok(adapter) => {
                let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                    continue;
                };

                let flags = DXGI_ADAPTER_FLAG(desc.Flags.cast_signed());
                if !flags.contains(DXGI_ADAPTER_FLAG_SOFTWARE) {
                    let name = String::from_utf16_lossy(&desc.Description)
                        .trim_end_matches('\0')
                        .to_string();
                    tracing::info!("  [{}] {}", adapter_index, name);

                    let gpu = device::query_adapter_gpu_features(&adapter);
                    adapters.push(DxgiAdapterInfo {
                        adapter,
                        desc,
                        adapter_id: adapter_index,
                        supports_reserved_buffers: gpu.supports_reserved_buffers,
                        ray_query: gpu.ray_query,
                        ray_tracing_pipelines: gpu.ray_tracing_pipelines,
                        mesh_shaders: gpu.mesh_shaders,
                        amplification_shaders: gpu.amplification_shaders,
                        subgroup_width: gpu.subgroup_width,
                        sample_support: gpu.sample_support,
                    });
                }
                adapter_index += 1;
            }
            Err(_) => break,
        }
    }

    tracing::info!("Found {} hardware DXGI adapters", adapters.len());

    if env_allow_warp() {
        let warp_result: windows::core::Result<IDXGIAdapter> = unsafe { factory.EnumWarpAdapter() };
        match warp_result {
            Ok(warp) => match warp.cast::<IDXGIAdapter1>() {
                Ok(adapter) => match unsafe { adapter.GetDesc1() } {
                    Ok(desc) => {
                        let name = String::from_utf16_lossy(&desc.Description)
                            .trim_end_matches('\0')
                            .to_string();
                        tracing::info!("  [{}] {} (WARP)", WARP_ADAPTER_ID, name);
                        let gpu = device::query_adapter_gpu_features(&adapter);
                        adapters.push(DxgiAdapterInfo {
                            adapter,
                            desc,
                            adapter_id: WARP_ADAPTER_ID,
                            supports_reserved_buffers: gpu.supports_reserved_buffers,
                            ray_query: gpu.ray_query,
                            ray_tracing_pipelines: gpu.ray_tracing_pipelines,
                            mesh_shaders: gpu.mesh_shaders,
                            amplification_shaders: gpu.amplification_shaders,
                            subgroup_width: gpu.subgroup_width,
                            sample_support: gpu.sample_support,
                        });
                    }
                    Err(e) => tracing::warn!("WARP GetDesc1 failed: {:?}", e),
                },
                Err(e) => tracing::warn!("WARP IDXGIAdapter cast failed: {:?}", e),
            },
            Err(e) => tracing::warn!("EnumWarpAdapter failed: {:?}", e),
        }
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

//! Backend construction: platform default, `NGPU_BACKEND` override, and shared instances.

use super::backend_trait::GpuBackendMut;
#[cfg(all(feature = "dx12", target_os = "windows"))]
use super::dx12;
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
use super::metal;
#[cfg(feature = "vulkan")]
use super::vulkan;
use super::{SerialBackend, SharedBackend};
use crate::types::BackendType;
use anyhow::Result;

/// `NGPU_BACKEND=vulkan|dx12|metal` overrides; else the platform default when compiled in
/// (macOS Metal, Windows DX12, Linux Vulkan).
pub fn create_default_backend(
    validation: crate::validation_env::Validation,
) -> Result<Box<dyn GpuBackendMut>> {
    if let Ok(backend_str) = std::env::var("NGPU_BACKEND") {
        let backend_type = match backend_str.to_lowercase().as_str() {
            "vulkan" | "vk" => BackendType::Vulkan,
            "dx12" | "d3d12" | "directx" => BackendType::Dx12,
            "metal" | "mtl" => BackendType::Metal,
            other => anyhow::bail!(
                "Unknown NGPU_BACKEND value '{other}'. Valid options: vulkan, dx12, metal"
            ),
        };
        tracing::info!(
            "Using backend from NGPU_BACKEND env var: {:?}",
            backend_type
        );
        return create_backend(backend_type, validation);
    }

    #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
    {
        tracing::info!("Creating Metal backend");
        Ok(Box::new(metal::MetalBackend::with_validation(validation)?))
    }

    #[cfg(all(
        feature = "dx12",
        target_os = "windows",
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ))]
    {
        tracing::info!("Creating DX12 backend");
        Ok(Box::new(dx12::Dx12Backend::with_validation(validation)?))
    }

    #[cfg(all(
        feature = "vulkan",
        not(all(feature = "dx12", target_os = "windows")),
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ))]
    {
        tracing::info!("Creating Vulkan backend");
        Ok(Box::new(vulkan::VulkanBackend::with_validation(
            validation,
        )?))
    }

    #[cfg(not(any(
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
        all(feature = "dx12", target_os = "windows"),
        feature = "vulkan"
    )))]
    {
        anyhow::bail!("No GPU backend available — enable 'vulkan', 'dx12', or 'metal'")
    }
}

/// DX12: per-`Instance` backend state, process-wide DXGI factory/adapters. Others: fresh instance.
pub fn create_shared_backend(
    validation: crate::validation_env::Validation,
) -> Result<SharedBackend> {
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    {
        let wants_dx12 = std::env::var("NGPU_BACKEND").map_or(true, |v| {
            matches!(v.to_lowercase().as_str(), "dx12" | "d3d12" | "directx")
        });
        if wants_dx12 {
            return dx12::shared_backend(validation).map(SerialBackend::from_shared);
        }
    }

    let backend = create_default_backend(validation)?;
    Ok(SerialBackend::shared(backend))
}

pub fn create_backend(
    backend_type: BackendType,
    #[cfg_attr(
        not(any(
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        )),
        expect(
            unused_variables,
            reason = "no backend is compiled in this configuration"
        )
    )]
    validation: crate::validation_env::Validation,
) -> Result<Box<dyn GpuBackendMut>> {
    match backend_type {
        #[cfg(feature = "vulkan")]
        BackendType::Vulkan => {
            tracing::info!("Creating Vulkan backend");
            Ok(Box::new(vulkan::VulkanBackend::with_validation(
                validation,
            )?))
        }
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        BackendType::Dx12 => {
            tracing::info!("Creating DX12 backend");
            Ok(Box::new(dx12::Dx12Backend::with_validation(validation)?))
        }
        #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
        BackendType::Metal => {
            tracing::info!("Creating Metal backend");
            Ok(Box::new(metal::MetalBackend::with_validation(validation)?))
        }
        _ => anyhow::bail!("Backend {backend_type:?} not available on this platform"),
    }
}

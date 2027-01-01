//! GPU backend abstraction: the `GpuBackendMut` trait each API (Vulkan, Metal, DX12) implements.
//! Platform default backend (macOS Metal, Windows DX12, Linux Vulkan); override with
//! `NGPU_BACKEND=vulkan|dx12|metal`.

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(all(feature = "dx12", target_os = "windows"))]
pub mod dx12;

#[cfg(any(test, feature = "mock"))]
pub mod mock;

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub mod metal;

#[cfg(any(
    test,
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
#[cfg_attr(
    not(all(feature = "metal", any(target_os = "macos", target_os = "ios"))),
    expect(dead_code)
)]
mod metal_storage;

#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
#[cfg_attr(
    not(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows"))),
    expect(
        dead_code,
        reason = "Metal uses only the size classes, not the slot blocks"
    )
)]
mod slot_heaps;

pub use crate::handles::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, ContextHandle, DeviceHandle,
    PipelineHandle, RayTracingPipelineHandle, RenderTargetHandle, SamplerHandle, ShaderHandle,
    TextureHandle,
};
#[cfg(feature = "graphics")]
pub use crate::handles::{SurfaceHandle, SwapchainImageHandle};
pub use crate::runtime::{AdapterInfo, BufferHeapStats, TextureHeapStats, VideoMemoryInfo};
pub use crate::texture::TextureCopyFootprint;

/// Texture rectangle in texels plus mip level; coordinates are in that level's dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureRegion {
    pub mip_level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TextureRegion {
    pub const fn base_level(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            mip_level: 0,
            x,
            y,
            width,
            height,
        }
    }
}

/// New texture dimensions; `mip_levels` is at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureExtent {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
}

#[cfg_attr(
    all(
        not(any(test, feature = "mock")),
        not(any(
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        ))
    ),
    expect(dead_code, reason = "texture extent helpers are used by GPU backends")
)]
impl TextureExtent {
    pub const fn single_level(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            mip_levels: 1,
        }
    }

    /// # Errors
    /// Zero dimension, or `mip_levels` outside `1..=full chain`.
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.width > 0 && self.height > 0,
            "texture extent must be non-zero"
        );
        let full = crate::texture::full_mip_chain_len(self.width, self.height);
        anyhow::ensure!(
            (1..=full).contains(&self.mip_levels),
            "mip_levels {} is outside 1..={full} for {}x{}",
            self.mip_levels,
            self.width,
            self.height
        );
        Ok(())
    }

    #[cfg_attr(
        not(any(test, feature = "mock")),
        expect(dead_code, reason = "used by the mock backend")
    )]
    pub fn level_size(&self, level: u32) -> Option<(u32, u32)> {
        (level < self.mip_levels)
            .then(|| ((self.width >> level).max(1), (self.height >> level).max(1)))
    }
}

mod serial;
#[expect(
    unused_imports,
    reason = "graphics facet of GpuBackend; named for concrete-type callers, dyn callers need no import"
)]
pub use serial::GpuBackendGraphicsShared;
pub use serial::{GpuBackend, SerialBackend, SharedBackend};
pub mod shared;

#[cfg_attr(
    all(
        not(test),
        not(any(
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        ))
    ),
    expect(
        dead_code,
        reason = "submission worker is used by GPU backends and unit tests"
    )
)]
pub mod submission_worker;

#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub mod signal_fence;

pub use crate::sync::MutexExt;
#[cfg(feature = "graphics")]
use crate::types::PresentMode;
use crate::types::{
    BackendType, BufferFlags, BufferKind, SamplerDesc, TextureFlags, TextureFormat, TextureKind,
};
use anyhow::Result;
use std::sync::Arc;

mod backend_trait;
mod factory;
mod gpu_command;
mod render_command;
mod traits;
mod validation;
#[cfg(test)]
mod validation_tests;

pub use backend_trait::{DeviceCreateParams, GpuBackendMut, RetainedPressureRaw};
pub use factory::create_shared_backend;
#[expect(
    unused_imports,
    reason = "retained backend construction entry points; only create_shared_backend has a caller"
)]
pub use factory::{create_backend, create_default_backend};
pub use gpu_command::{
    AccelBuildCommand, AccelInstanceRecord, GpuAccelCreate, GpuCommand, GpuMeshPipelineDesc,
    GpuRayTracingPipelineDesc, GraphCommand,
};
#[cfg(any(
    test,
    feature = "mock",
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows")
))]
pub use render_command::DeferredHostWrite;
#[cfg(feature = "graphics")]
pub use render_command::FrameToken;
#[cfg(any(
    test,
    feature = "mock",
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use render_command::SubmitSync;
#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub use render_command::clear_depth;
pub use render_command::{
    BarrierResource, DeclaredUse, RenderCommand, ResourceBarrier, coalesce_barriers,
};
#[cfg(all(
    feature = "graphics",
    any(
        test,
        feature = "mock",
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    )
))]
pub use traits::GpuBackendPresentSplit;
#[cfg(any(test, feature = "mock"))]
pub use traits::NoOpDeferredDeletionFlush;
#[cfg_attr(
    not(any(
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    )),
    expect(
        unused_imports,
        reason = "only the DX12 and Metal backends construct it"
    )
)]
pub use traits::NoOpReclamationScope;
#[cfg(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub use traits::destroy_context_mut;
pub use traits::{
    ContextDeferredDeletionFlush, ContextDestroyHandle, ContextGpuProgress,
    ContextReclamationScope, ContextSubmitSession, TimelineBlockingWait, UnlockedComputePrepare,
    run_context_destroy,
};
#[cfg(any(
    test,
    feature = "mock",
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use traits::{GpuBackendGraphicsMut, GpuBackendSubmitSession, GpuBackendTimelineWait};
#[cfg(feature = "graphics")]
pub use traits::{PresentFinishState, PresentGpuWork};
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub use validation::validate_bindless_slot_kinds;
#[cfg(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub use validation::validate_typed_push_constants;
#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
pub use validation::with_layout_validation;
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use validation::{validate_raw_binding_strides, validate_render_pass_bind_resources};

#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "only tests call it through this path; validators call it directly"
    )
)]
pub use validation::validate_binding_strides;

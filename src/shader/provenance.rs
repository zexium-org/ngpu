use crate::runtime::Runtime;
use crate::slang::OwnedLayoutCheck;
use std::sync::Arc;

/// Marker for kernels whose dispatch boundaries are FP rounding points.
#[cfg(any(test, all(target_os = "macos", feature = "metal")))]
pub const PRECISE_MATH_DEFINE: &str = "_NGPU_PRECISE_MATH";

/// Define carrying the device subgroup width, unless the caller already set it.
pub const SUBGROUP_WIDTH_DEFINE: &str = "NGPU_SUBGROUP_WIDTH";

/// Compile inputs retained for variants; fields are `Arc`-shared.
pub struct ShaderProvenance {
    /// Author-facing Slang after optional `GpuType` preamble (before virtual-main rewrite).
    pub(crate) source: Arc<str>,
    /// Library + extra search paths recorded at construction (not re-merged on variants).
    pub(crate) search_paths: Arc<[String]>,
    pub(crate) defines: Arc<[(String, String)]>,
    pub(crate) optimization_level: crate::types::OptimizationLevel,
    pub(crate) layout_checks: Arc<[OwnedLayoutCheck]>,
}

impl ShaderProvenance {
    pub(super) const fn new(
        source: Arc<str>,
        search_paths: Arc<[String]>,
        defines: Arc<[(String, String)]>,
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Arc<[OwnedLayoutCheck]>,
    ) -> Self {
        Self {
            source,
            search_paths,
            defines,
            optimization_level,
            layout_checks,
        }
    }

    /// This module's defines with `extra_defines` merged in (matching keys are overridden).
    pub(crate) fn merged_defines(&self, extra_defines: &[(&str, &str)]) -> Vec<(String, String)> {
        let mut merged: Vec<(String, String)> = self.defines.iter().cloned().collect();
        for &(key, value) in extra_defines {
            if let Some(existing) = merged.iter_mut().find(|(k, _)| k == key) {
                existing.1 = value.to_string();
            } else {
                merged.push((key.to_string(), value.to_string()));
            }
        }
        merged
    }
}

/// `defines` plus the facts of `device` that generated kernels test at compile time, unless the caller already set them.
pub(super) fn with_device_defines(
    device: &Runtime,
    defines: Arc<[(String, String)]>,
) -> Arc<[(String, String)]> {
    let width_define = SUBGROUP_WIDTH_DEFINE;
    let Some(width) = device.capabilities().subgroup_width else {
        return defines;
    };
    if defines.iter().any(|(k, _)| k == width_define) {
        return defines;
    }
    let mut merged = defines.to_vec();
    merged.push((width_define.to_string(), width.to_string()));
    merged.into()
}

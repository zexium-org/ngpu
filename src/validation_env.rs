//! Validation settings and the environment switches that default them (`NGPU_VALIDATION`,
//! `NGPU_VALIDATE_LAYOUTS`).
//!
//! [`Validation`] is the API: an instance or backend is created with one, and every check
//! reads that value rather than the environment. `NGPU_VALIDATION` and
//! `NGPU_VALIDATE_LAYOUTS` only supply [`Validation::from_env`], the default.
//!
//! **Semantics**
//! - `NGPU_VALIDATE_LAYOUTS=1|true|yes` — unchanged; enables Rust/Slang layout and buffer
//!   stride checks (same family as before).
//! - `NGPU_VALIDATION` — list of categories (comma, semicolon, or whitespace separated,
//!   case-insensitive):
//!   - `layout` / `layouts` — layout + stride checks
//!   - `api` — graphics API validation (Vulkan validation layer + `VK_EXT_debug_utils` where
//!     built; Metal `MTL_SHADER_VALIDATION=1` when unset, process-wide from the first Metal
//!     backend; CUDA Driver diagnostics: PTX JIT logs, launch-limit checks, and a stream
//!     sync after every op with graph capture off; WebGPU/wgpu validation error scopes on
//!     shader/PSO create and bind groups). For loader-only Vulkan layers, set
//!     `VK_INSTANCE_LAYERS` / `VK_LAYER_PATH` yourself.
//!   - `timeline` — WSI timeline invariants (Vulkan surface `acquire()` post-wait checks)
//!   - `all` — layout, GPU API, and timeline
//! - `NGPU_VALIDATION=1|true|yes` (no list) — **GPU API only** (does not turn on layout checks,
//!   so hot-path layout validation stays opt-in). For everything, use **`NGPU_VALIDATION=all`**
//!   or **`NGPU_VALIDATION=layout,api`**.

use bitflags::bitflags;

bitflags! {
    /// Which of Ngpu's validation checks run.
    ///
    /// The default is [`Validation::from_env`], so `NGPU_VALIDATION` decides unless a program
    /// passes its own value to [`crate::api::Instance::with_validation`] (or a backend constructor).
    /// A backend keeps the value it was created with, and every runtime on it reports that value
    /// through [`crate::api::Runtime::validation`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Validation: u8 {
        /// Rust/Slang layout and buffer-stride checks (`layout`, or `NGPU_VALIDATE_LAYOUTS`).
        const LAYOUT = 1 << 0;
        /// Graphics API validation (`api`): the Vulkan validation layer, Metal shader validation,
        /// CUDA driver diagnostics with a stream sync after every operation and no graph capture,
        /// and WebGPU error scopes.
        const GPU_API = 1 << 1;
        /// WSI timeline invariants (`timeline`).
        const TIMELINE = 1 << 2;
        /// GPU API validation errors fail Ngpu calls and panic on backend drop
        /// (`NGPU_VALIDATION_FATAL`; `all` does not imply it).
        const FATAL = 1 << 3;
        /// Every check `NGPU_VALIDATION=all` enables. Errors stay non-fatal.
        const ALL = Self::LAYOUT.bits() | Self::GPU_API.bits() | Self::TIMELINE.bits();
    }
}

impl Validation {
    /// The checks `NGPU_VALIDATION`, `NGPU_VALIDATE_LAYOUTS` and `NGPU_VALIDATION_FATAL`
    /// request.
    #[must_use]
    pub fn from_env() -> Self {
        let mut v = std::env::var("NGPU_VALIDATION")
            .map_or_else(|_| Self::empty(), |s| parse_validation_list(&s));
        v.set(
            Self::LAYOUT,
            v.contains(Self::LAYOUT) || env_truthy("NGPU_VALIDATE_LAYOUTS"),
        );
        v.set(Self::FATAL, env_truthy("NGPU_VALIDATION_FATAL"));
        v
    }
}

impl Default for Validation {
    fn default() -> Self {
        Self::from_env()
    }
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn legacy_gpu_only_short_form(raw: &str) -> Option<bool> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    if matches!(t.to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
        Some(true)
    } else {
        None
    }
}

fn parse_validation_list(raw: &str) -> Validation {
    if legacy_gpu_only_short_form(raw) == Some(true) {
        return Validation::GPU_API;
    }
    let mut out = Validation::empty();
    let normalized = raw.replace(';', ",");
    for chunk in normalized.split(',') {
        for part in chunk.split_whitespace() {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            match p.to_ascii_lowercase().as_str() {
                "all" => out = Validation::ALL,
                "layout" | "layouts" => out.insert(Validation::LAYOUT),
                "api" => out.insert(Validation::GPU_API),
                "timeline" => out.insert(Validation::TIMELINE),
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Validation, parse_validation_list};

    #[test]
    fn parse_list_tokens() {
        let p = parse_validation_list("layout,api");
        assert!(p.contains(Validation::LAYOUT));
        assert!(p.contains(Validation::GPU_API));

        let p = parse_validation_list("layout");
        assert!(p.contains(Validation::LAYOUT));
        assert!(!p.contains(Validation::GPU_API));

        let p = parse_validation_list("all");
        assert!(p.contains(Validation::LAYOUT));
        assert!(p.contains(Validation::GPU_API));
        assert!(p.contains(Validation::TIMELINE));

        let p = parse_validation_list("api,fatal");
        assert!(p.contains(Validation::GPU_API));

        let p = parse_validation_list("timeline");
        assert!(!p.contains(Validation::LAYOUT));
        assert!(!p.contains(Validation::GPU_API));
        assert!(p.contains(Validation::TIMELINE));

        let p = parse_validation_list("api; api");
        assert!(!p.contains(Validation::LAYOUT));
        assert!(p.contains(Validation::GPU_API));
    }

    #[test]
    fn parse_legacy_truthy_is_gpu_only() {
        let p = parse_validation_list("1");
        assert!(!p.contains(Validation::LAYOUT));
        assert!(p.contains(Validation::GPU_API));

        let p = parse_validation_list("true");
        assert!(!p.contains(Validation::LAYOUT));
        assert!(p.contains(Validation::GPU_API));
    }

    #[test]
    fn parse_unknown_tokens_do_not_enable_api() {
        let p = parse_validation_list("gpu,vulkan,metal,shader,fatal");
        assert!(!p.contains(Validation::LAYOUT));
        assert!(!p.contains(Validation::GPU_API));
    }
}

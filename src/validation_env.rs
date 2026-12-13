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

/// Which of Ngpu's validation checks run.
///
/// The default is [`Validation::from_env`], so `NGPU_VALIDATION` decides unless a program
/// passes its own value to [`crate::Instance::with_validation`] (or a backend constructor).
/// A backend keeps the value it was created with, and every runtime on it reports that value
/// through [`crate::Runtime::validation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Validation {
    /// Rust/Slang layout and buffer-stride checks (`layout`, or `NGPU_VALIDATE_LAYOUTS`).
    pub layout: bool,
    /// Graphics API validation (`api`): the Vulkan validation layer, Metal shader validation,
    /// CUDA driver diagnostics with a stream sync after every operation and no graph capture,
    /// and WebGPU error scopes.
    pub gpu_api: bool,
    /// WSI timeline invariants (`timeline`).
    pub timeline: bool,
    /// GPU API validation errors fail Ngpu calls and panic on backend drop
    /// (`NGPU_VALIDATION_FATAL`; `all` does not imply it).
    pub fatal: bool,
}

impl Validation {
    /// Every check off.
    pub const NONE: Self = Self {
        layout: false,
        gpu_api: false,
        timeline: false,
        fatal: false,
    };

    /// Every check `NGPU_VALIDATION=all` enables. Errors stay non-fatal.
    pub const ALL: Self = Self {
        layout: true,
        gpu_api: true,
        timeline: true,
        fatal: false,
    };

    /// The checks `NGPU_VALIDATION`, `NGPU_VALIDATE_LAYOUTS` and `NGPU_VALIDATION_FATAL`
    /// request.
    #[must_use]
    pub fn from_env() -> Self {
        let mut v = std::env::var("NGPU_VALIDATION")
            .map(|s| parse_validation_list(&s))
            .unwrap_or(Self::NONE);
        v.layout |= env_truthy("NGPU_VALIDATE_LAYOUTS");
        v.fatal = env_truthy("NGPU_VALIDATION_FATAL");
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
        .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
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
    let mut out = Validation::NONE;
    if let Some(true) = legacy_gpu_only_short_form(raw) {
        out.gpu_api = true;
        return out;
    }
    let normalized = raw.replace(';', ",");
    for chunk in normalized.split(',') {
        for part in chunk.split_whitespace() {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            match p.to_ascii_lowercase().as_str() {
                "all" => out = Validation::ALL,
                "layout" | "layouts" => out.layout = true,
                "api" => out.gpu_api = true,
                "timeline" => out.timeline = true,
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::parse_validation_list;

    #[test]
    fn parse_list_tokens() {
        let p = parse_validation_list("layout,api");
        assert!(p.layout);
        assert!(p.gpu_api);

        let p = parse_validation_list("layout");
        assert!(p.layout);
        assert!(!p.gpu_api);

        let p = parse_validation_list("all");
        assert!(p.layout);
        assert!(p.gpu_api);
        assert!(p.timeline);

        let p = parse_validation_list("api,fatal");
        assert!(p.gpu_api);

        let p = parse_validation_list("timeline");
        assert!(!p.layout);
        assert!(!p.gpu_api);
        assert!(p.timeline);

        let p = parse_validation_list("api; api");
        assert!(!p.layout);
        assert!(p.gpu_api);
    }

    #[test]
    fn parse_legacy_truthy_is_gpu_only() {
        let p = parse_validation_list("1");
        assert!(!p.layout);
        assert!(p.gpu_api);

        let p = parse_validation_list("true");
        assert!(!p.layout);
        assert!(p.gpu_api);
    }

    #[test]
    fn parse_unknown_tokens_do_not_enable_api() {
        let p = parse_validation_list("gpu,vulkan,metal,shader,fatal");
        assert!(!p.layout);
        assert!(!p.gpu_api);
    }
}

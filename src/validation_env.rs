//! Validation settings; env switches only supply [`Validation::from_env`] defaults,
//! checks read the value.
//!
//! `NGPU_VALIDATE_LAYOUTS=1` enables layout/stride checks. `NGPU_VALIDATION` takes
//! categories (`layout`, `api`, `timeline`, `declare`, `all`); bare `1` means GPU
//! API only.

use bitflags::bitflags;

bitflags! {
    /// Which validation checks run; default [`Validation::from_env`], fixed
    /// per backend at creation.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Validation: u8 {
        /// Rust/Slang layout and buffer-stride checks (`layout`, or `NGPU_VALIDATE_LAYOUTS`).
        const LAYOUT = 1 << 0;
        /// Graphics API validation (`api`): Vulkan layer, Metal shader
        /// validation, CUDA diagnostics, WebGPU error scopes.
        const GPU_API = 1 << 1;
        /// WSI timeline invariants (`timeline`).
        const TIMELINE = 1 << 2;
        /// GPU API validation errors fail Ngpu calls and panic on backend drop (`NGPU_VALIDATION_FATAL`; `all` does not imply it).
        const FATAL = 1 << 3;
        /// Bound resources missing from a partial `declare_uses` (`declare`):
        /// barriers derive only for declared resources, so a bound-but-undeclared
        /// resource gets none. Off costs one flag check per bind/dispatch.
        const DECLARE = 1 << 4;
        /// Every check `NGPU_VALIDATION=all` enables. Errors stay non-fatal.
        const ALL = Self::LAYOUT.bits() | Self::GPU_API.bits() | Self::TIMELINE.bits()
            | Self::DECLARE.bits();
    }
}

impl Validation {
    /// Checks requested by the `NGPU_VALIDATION*` env switches.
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
                "declare" => out.insert(Validation::DECLARE),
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
        assert!(p.contains(Validation::DECLARE));

        let p = parse_validation_list("api,fatal");
        assert!(p.contains(Validation::GPU_API));

        let p = parse_validation_list("timeline");
        assert!(!p.contains(Validation::LAYOUT));
        assert!(!p.contains(Validation::GPU_API));
        assert!(p.contains(Validation::TIMELINE));

        let p = parse_validation_list("declare");
        assert!(p.contains(Validation::DECLARE));
        assert!(!p.contains(Validation::GPU_API));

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

//! Shader compilation options.

/// Slang optimization level; `None` works around driver bugs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptimizationLevel {
    /// No optimization; loads/barriers preserved.
    None,
    #[default]
    /// Balanced optimization (Slang default level).
    Default,
    /// Aggressive optimization; longer compile times.
    High,
    /// Maximum optimization; slow to compile.
    Maximal,
}

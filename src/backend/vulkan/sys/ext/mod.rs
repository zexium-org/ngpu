//! Extension command groups, each bound to the dispatch table fields it needs.

mod acceleration_structure;
mod debug_utils;
#[cfg(unix)]
mod external_memory_fd;
#[cfg(unix)]
mod external_semaphore_fd;
mod map_memory2;
mod mesh_shader;
mod ray_tracing_pipeline;

pub use acceleration_structure::AccelerationStructure;
pub use debug_utils::DebugUtils;
#[cfg(unix)]
pub use external_memory_fd::ExternalMemoryFd;
#[cfg(unix)]
pub use external_semaphore_fd::ExternalSemaphoreFd;
pub use map_memory2::MapMemory2;
pub use mesh_shader::MeshShader;
pub use ray_tracing_pipeline::{RayTracingPipeline, ShaderBindingTables};

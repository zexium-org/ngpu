//! Descriptor-keyed pipeline cache with caller-set retention.
//!
//! The cache is a standalone object like the pools:
//! `PipelineCache::new(&device, capacity)` with a nonzero
//! retention budget chosen by the caller (there is no device-owned
//! cache and no disabled-by-default state; `set_capacity(0)`
//! disables retention explicitly). Pipelines are created through
//! the device entry points with the cache as an argument, so
//! signature, capability, and caching compose orthogonally:
//! `device.create_compute_pipeline(cap, Some(&cache), desc)`.
//! Compute, render, mesh, and ray-tracing pipelines share one
//! budget and one LRU order; inserting past capacity evicts the
//! least recently used entry. Eviction only drops the cache's
//! reference: pipelines already handed out stay alive until their
//! last clone drops.
//!
//! Keys cover every descriptor field that affects the compiled
//! pipeline. `label` is excluded. A shader keys on its source plus
//! the compile inputs retained with it (defines, search paths,
//! optimization level), so two modules with equal source but
//! different defines do not collide; layout checks only validate
//! and do not affect compilation, so they stay out of the key.
//! The cached value is the erased-signature pipeline; a typed
//! request proves its signature against the retained pipeline.

use super::brand::Brand;
use super::device::Device;
use super::error::Result;
use super::pipeline::AnySignature;
#[cfg(feature = "graphics")]
use super::pipeline::{
    AmplificationOption, AnyRenderPipeline, MeshPipeline, MeshPipelineDesc, RenderPipelineDesc,
};
use super::pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
use crate::shader::ShaderModule;
use crate::sync::MutexExt;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Compile inputs of one shader module; see module docs.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ShaderKey {
    source: Box<str>,
    defines: Box<[(Box<str>, Box<str>)]>,
    search_paths: Box<[Box<str>]>,
    optimization_level: crate::types::OptimizationLevel,
}

impl ShaderKey {
    fn from_module<S>(shader: &ShaderModule<'_, S>) -> Self {
        Self {
            source: shader.source().into(),
            defines: shader
                .defines()
                .iter()
                .map(|(key, value)| (key.as_str().into(), value.as_str().into()))
                .collect(),
            search_paths: shader
                .search_paths()
                .iter()
                .map(|path| path.as_str().into())
                .collect(),
            optimization_level: shader.optimization_level(),
        }
    }
}

/// Vertex layout key; destructuring the descriptor types in the
/// constructors makes a new field a compile error instead of a
/// silent cache collision.
#[cfg(feature = "graphics")]
#[derive(Clone, PartialEq, Eq, Hash)]
struct VertexLayoutKey {
    stride: u32,
    attributes: Box<[(u32, crate::types::VertexFormat, u32)]>,
}

#[cfg(feature = "graphics")]
type DepthStencilKey = Option<(
    crate::types::DepthFormat,
    crate::types::DepthWrite,
    crate::types::CompareFunction,
)>;

#[cfg(feature = "graphics")]
const fn depth_stencil_key(
    state: &crate::types::DepthStencilState,
) -> (
    crate::types::DepthFormat,
    crate::types::DepthWrite,
    crate::types::CompareFunction,
) {
    let crate::types::DepthStencilState {
        format,
        depth_write,
        depth_compare,
    } = *state;
    (format, depth_write, depth_compare)
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum PipelineKey {
    Compute(ShaderKey),
    RayTracing {
        raygen: ShaderKey,
        miss: ShaderKey,
        closest_hit: ShaderKey,
    },
    #[cfg(feature = "graphics")]
    Render {
        vertex: ShaderKey,
        fragment: ShaderKey,
        vertex_layout: VertexLayoutKey,
        topology: crate::types::PrimitiveTopology,
        targets: Box<[crate::types::ColorTargetState]>,
        depth_stencil: DepthStencilKey,
        sample_count: crate::types::SampleCount,
    },
    #[cfg(feature = "graphics")]
    Mesh {
        mesh: ShaderKey,
        fragment: ShaderKey,
        amplification: Option<ShaderKey>,
        target_format: crate::types::RenderFormat,
        depth_stencil: DepthStencilKey,
    },
}

#[derive(Clone)]
enum CachedPipeline<'d> {
    Compute(ComputePipeline<'d, AnySignature>),
    RayTracing(RayTracingPipeline<'d, AnySignature>),
    #[cfg(feature = "graphics")]
    Render(AnyRenderPipeline<'d, AnySignature>),
    #[cfg(feature = "graphics")]
    Mesh(MeshPipeline<'d, AnySignature>),
}

struct Entry<'d> {
    pipeline: CachedPipeline<'d>,
    last_used: u64,
}

struct Inner<'d> {
    /// Retained-entry budget; 0 retains nothing.
    capacity: usize,
    entries: HashMap<PipelineKey, Entry<'d>>,
    /// Monotonic use counter; eviction takes the smallest stamp.
    tick: u64,
    hits: u64,
    misses: u64,
}

impl<'d> Inner<'d> {
    fn lookup(&mut self, key: &PipelineKey) -> Option<CachedPipeline<'d>> {
        if self.entries.contains_key(key) {
            self.hits += 1;
            self.tick += 1;
            let tick = self.tick;
            let entry = self.entries.get_mut(key)?;
            entry.last_used = tick;
            Some(entry.pipeline.clone())
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert `pipeline` under `key`, evicting LRU entries past
    /// capacity, and return the retained pipeline. If a racing
    /// creator inserted the same key first, that entry wins. With
    /// capacity 0 nothing is retained and `pipeline` itself is
    /// returned.
    fn insert(&mut self, key: PipelineKey, pipeline: CachedPipeline<'d>) -> CachedPipeline<'d> {
        self.tick += 1;
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = tick;
            return entry.pipeline.clone();
        }
        if self.capacity == 0 {
            return pipeline;
        }
        while self.entries.len() >= self.capacity {
            self.evict_lru();
        }
        let retained = pipeline.clone();
        self.entries.insert(
            key,
            Entry {
                pipeline,
                last_used: tick,
            },
        );
        retained
    }

    fn evict_lru(&mut self) {
        let lru = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key.clone());
        if let Some(lru) = lru {
            self.entries.remove(&lru);
        }
    }

    fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
        while self.entries.len() > capacity {
            self.evict_lru();
        }
    }
}

/// Cache counters and occupancy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheStats {
    /// Lookups served from a retained entry.
    pub hits: u64,
    /// Lookups that created a new pipeline.
    pub misses: u64,
    /// Entries currently retained.
    pub entries: usize,
    /// Retention budget in entries; 0 retains nothing.
    pub capacity: usize,
}

/// Descriptor-keyed pipeline cache; clones share one cache.
///
/// Created with [`Self::new`] and passed to the device pipeline
/// entry points. Creation runs outside the cache lock, so
/// concurrent creators of the same descriptor may both compile;
/// the first inserted entry wins and every caller receives that
/// same pipeline.
#[derive(Clone)]
pub struct PipelineCache<'d> {
    inner: Arc<Mutex<Inner<'d>>>,
    _brand: Brand<'d>,
}

impl<'d> PipelineCache<'d> {
    /// Create a cache on `device` retaining at most `capacity`
    /// pipelines. The budget is the caller's decision, stated at
    /// construction; there is no disabled default.
    #[must_use]
    pub fn new(device: &Device<'d>, capacity: std::num::NonZeroUsize) -> Self {
        let _ = device;
        Self {
            _brand: Brand::new(),
            inner: Arc::new(Mutex::new(Inner {
                capacity: capacity.get(),
                entries: HashMap::new(),
                tick: 0,
                hits: 0,
                misses: 0,
            })),
        }
    }

    /// Set the retention budget in entries, evicting LRU entries
    /// past it. `0` retains nothing (every lookup creates): an
    /// explicit disable, not a default.
    pub fn set_capacity(&self, capacity: usize) {
        self.inner.lock_unpoisoned().set_capacity(capacity);
    }

    #[must_use]
    /// Cache statistics snapshot.
    pub fn stats(&self) -> PipelineCacheStats {
        let inner = self.inner.lock_unpoisoned();
        PipelineCacheStats {
            hits: inner.hits,
            misses: inner.misses,
            entries: inner.entries.len(),
            capacity: inner.capacity,
        }
    }

    fn get_or_create(
        &self,
        key: PipelineKey,
        create: impl FnOnce() -> Result<CachedPipeline<'d>>,
    ) -> Result<CachedPipeline<'d>> {
        {
            let mut inner = self.inner.lock_unpoisoned();
            if let Some(pipeline) = inner.lookup(&key) {
                return Ok(pipeline);
            }
        }
        let created = create()?;
        let mut inner = self.inner.lock_unpoisoned();
        Ok(inner.insert(key, created))
    }

    pub(super) fn compute(
        &self,
        desc: &ComputePipelineDesc<'d, '_>,
        create: impl FnOnce() -> Result<ComputePipeline<'d, AnySignature>>,
    ) -> Result<ComputePipeline<'d, AnySignature>> {
        let ComputePipelineDesc { label: _, shader } = *desc;
        let key = PipelineKey::Compute(ShaderKey::from_module(shader));
        match self.get_or_create(key, || create().map(CachedPipeline::Compute))? {
            CachedPipeline::Compute(pipeline) => Ok(pipeline),
            _ => Err(crate::error::NgpuError::Validation(
                "pipeline cache compute key held another pipeline kind".to_owned(),
            )),
        }
    }

    pub(super) fn ray_tracing(
        &self,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'d, '_>,
        create: impl FnOnce() -> Result<RayTracingPipeline<'d, AnySignature>>,
    ) -> Result<RayTracingPipeline<'d, AnySignature>> {
        let key = PipelineKey::RayTracing {
            raygen: ShaderKey::from_module(desc.raygen),
            miss: ShaderKey::from_module(desc.miss),
            closest_hit: ShaderKey::from_module(desc.closest_hit),
        };
        match self.get_or_create(key, || create().map(CachedPipeline::RayTracing))? {
            CachedPipeline::RayTracing(pipeline) => Ok(pipeline),
            _ => Err(crate::error::NgpuError::Validation(
                "pipeline cache ray-tracing key held another pipeline kind".to_owned(),
            )),
        }
    }

    #[cfg(feature = "graphics")]
    pub(super) fn render<const N: usize>(
        &self,
        desc: &RenderPipelineDesc<'d, '_, N>,
        create: impl FnOnce() -> Result<AnyRenderPipeline<'d, AnySignature>>,
    ) -> Result<AnyRenderPipeline<'d, AnySignature>> {
        let RenderPipelineDesc {
            label: _,
            vertex,
            fragment,
            vertex_layout,
            topology,
            targets,
            depth_stencil,
            sample_count,
        } = desc;
        let crate::types::VertexBufferLayout { stride, attributes } = vertex_layout;
        let key = PipelineKey::Render {
            vertex: ShaderKey::from_module(vertex),
            fragment: ShaderKey::from_module(fragment),
            vertex_layout: VertexLayoutKey {
                stride: *stride,
                attributes: attributes
                    .iter()
                    .map(|attribute| {
                        let crate::types::VertexAttribute {
                            location,
                            format,
                            offset,
                        } = *attribute;
                        (location, format, offset)
                    })
                    .collect(),
            },
            topology: *topology,
            targets: targets.as_slice().into(),
            depth_stencil: depth_stencil.as_ref().map(depth_stencil_key),
            sample_count: *sample_count,
        };
        match self.get_or_create(key, || create().map(CachedPipeline::Render))? {
            CachedPipeline::Render(pipeline) => Ok(pipeline),
            _ => Err(crate::error::NgpuError::Validation(
                "pipeline cache render key held another pipeline kind".to_owned(),
            )),
        }
    }

    #[cfg(feature = "graphics")]
    pub(super) fn mesh<'a, Amp: AmplificationOption<'d, 'a>>(
        &self,
        desc: &MeshPipelineDesc<'d, 'a, Amp>,
        create: impl FnOnce() -> Result<MeshPipeline<'d, AnySignature>>,
    ) -> Result<MeshPipeline<'d, AnySignature>> {
        let key = PipelineKey::Mesh {
            mesh: ShaderKey::from_module(desc.mesh),
            fragment: ShaderKey::from_module(desc.fragment),
            amplification: desc.amplification.shader().map(ShaderKey::from_module),
            target_format: desc.target_format,
            depth_stencil: desc.depth_stencil.as_ref().map(depth_stencil_key),
        };
        match self.get_or_create(key, || create().map(CachedPipeline::Mesh))? {
            CachedPipeline::Mesh(pipeline) => Ok(pipeline),
            _ => Err(crate::error::NgpuError::Validation(
                "pipeline cache mesh key held another pipeline kind".to_owned(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::device::Device;
    use crate::api::shader::{ComputeStage, ShaderDesc, Unstaged};

    fn fixture<R>(f: impl for<'d> FnOnce(Device<'d>) -> R) -> R {
        crate::test_support::with_mock_device(|device, _queue| f(device))
    }

    fn compute_shader<'d>(
        device: &Device<'d>,
        variant: u32,
    ) -> crate::api::shader::ShaderModule<'d, crate::api::shader::ComputeStage> {
        device
            .create_shader_as::<ComputeStage>(&ShaderDesc {
                label: None,
                source: &format!(
                    "// variant {variant}\nimport ngpu_std;\n[ngpu_compute]\n\
                     [numthreads(1, 1, 1)]\nvoid cs_main(Scattered<uint> data, ThreadId id) {{}}"
                ),
                gpu_types: &[],
            })
            .unwrap()
    }

    #[test]
    fn hit_returns_same_pipeline_and_ignores_label() {
        fixture(|device| {
            let cache = PipelineCache::new(&device, std::num::NonZeroUsize::new(4).unwrap());
            let shader = compute_shader(&device, 0);
            let first = device
                .create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
                    (),
                    Some(&cache),
                    &ComputePipelineDesc {
                        label: Some("first"),
                        shader: &shader,
                    },
                )
                .unwrap();
            // A separately compiled module with equal source also hits.
            let same_source = compute_shader(&device, 0);
            let second = device
                .create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
                    (),
                    Some(&cache),
                    &ComputePipelineDesc {
                        label: Some("second"),
                        shader: &same_source,
                    },
                )
                .unwrap();
            assert_eq!(second.raw(), first.raw());
            assert_eq!(
                cache.stats(),
                PipelineCacheStats {
                    hits: 1,
                    misses: 1,
                    entries: 1,
                    capacity: 4,
                }
            );
        });
    }

    #[test]
    fn lru_eviction_drops_least_recently_used() {
        fixture(|device| {
            let cache = PipelineCache::new(&device, std::num::NonZeroUsize::new(2).unwrap());
            let shaders: Vec<_> = (0..3)
                .map(|variant| compute_shader(&device, variant))
                .collect();
            let get = |index: usize| {
                device
                    .create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
                        (),
                        Some(&cache),
                        &ComputePipelineDesc {
                            label: None,
                            shader: &shaders[index],
                        },
                    )
                    .unwrap()
                    .raw()
            };
            let a = get(0);
            let b = get(1);
            assert_eq!(get(0), a, "hit refreshes recency");
            let c = get(2);
            assert_ne!(c, a);
            assert_ne!(c, b);
            assert_eq!(cache.stats().entries, 2);
            assert_eq!(get(0), a, "recently used entry survives eviction");
            assert_ne!(get(1), b, "least recently used entry was evicted");
            let stats = cache.stats();
            assert_eq!(stats.misses, 4);
            assert_eq!(stats.hits, 2);
        });
    }

    #[test]
    fn zero_capacity_retains_nothing() {
        fixture(|device| {
            let cache = PipelineCache::new(&device, std::num::NonZeroUsize::MIN);
            cache.set_capacity(0);
            let shader = compute_shader(&device, 0);
            let desc = ComputePipelineDesc {
                label: None,
                shader: &shader,
            };
            let first = device
                .create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
                    (),
                    Some(&cache),
                    &desc,
                )
                .unwrap();
            let second = device
                .create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
                    (),
                    Some(&cache),
                    &desc,
                )
                .unwrap();
            assert_ne!(second.raw(), first.raw());
            assert_eq!(
                cache.stats(),
                PipelineCacheStats {
                    hits: 0,
                    misses: 2,
                    entries: 0,
                    capacity: 0,
                }
            );
            // Shrinking capacity evicts down to the new budget.
            cache.set_capacity(2);
            let _ = device
                .create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
                    (),
                    Some(&cache),
                    &desc,
                )
                .unwrap();
            assert_eq!(cache.stats().entries, 1);
            cache.set_capacity(0);
            assert_eq!(cache.stats().entries, 0);
        });
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn render_hit_and_descriptor_miss() {
        fixture(|device| {
            use crate::types::{
                ColorTargetState, PrimitiveTopology, RenderFormat, SampleCount, VertexBufferLayout,
            };
            let cache = PipelineCache::new(&device, std::num::NonZeroUsize::new(4).unwrap());
            let shader = device
                .create_shader_as::<Unstaged>(&ShaderDesc {
                    label: None,
                    source: crate::shaders::TRIANGLE,
                    gpu_types: &[],
                })
                .unwrap();
            let vertex = shader.stage().unwrap();
            let fragment = shader.stage().unwrap();
            let targets = [ColorTargetState {
                format: RenderFormat::Rgba8Unorm,
                ..Default::default()
            }];
            let desc = RenderPipelineDesc {
                label: None,
                vertex: &vertex,
                fragment: &fragment,
                vertex_layout: VertexBufferLayout::empty(),
                topology: PrimitiveTopology::TriangleList,
                targets,
                depth_stencil: None,
                sample_count: SampleCount::X1,
            };
            let first = device
                .create_render_pipeline::<crate::api::pipeline::AnySignature, _>(
                    Some(&cache),
                    &desc,
                )
                .unwrap();
            let second = device
                .create_render_pipeline::<crate::api::pipeline::AnySignature, _>(
                    Some(&cache),
                    &desc,
                )
                .unwrap();
            assert_eq!(second.raw(), first.raw());
            let mut other = desc.clone();
            other.topology = PrimitiveTopology::LineList;
            let third = device
                .create_render_pipeline::<crate::api::pipeline::AnySignature, _>(
                    Some(&cache),
                    &other,
                )
                .unwrap();
            assert_ne!(third.raw(), first.raw());
            let stats = cache.stats();
            assert_eq!(stats.hits, 1);
            assert_eq!(stats.misses, 2);
            assert_eq!(stats.entries, 2);
        });
    }
}

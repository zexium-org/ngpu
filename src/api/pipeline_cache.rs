//! Descriptor-keyed pipeline cache with caller-set retention.
//!
//! The cache is owned by [`super::Device`] (clones share it) and
//! retains nothing until the caller sets a capacity with
//! [`PipelineCache::set_capacity`]: the retention budget is the
//! caller's decision, not a library constant. Compute and render
//! pipelines share one budget and one LRU order; inserting past
//! capacity evicts the least recently used entry. Eviction only
//! drops the cache's reference: pipelines already handed out stay
//! alive until their last clone drops.
//!
//! Keys cover every descriptor field that affects the compiled
//! pipeline. `label` is excluded. A shader keys on its source plus
//! the compile inputs retained with it (defines, search paths,
//! optimization level), so two modules with equal source but
//! different defines do not collide; layout checks only validate
//! and do not affect compilation, so they stay out of the key.

use super::Result;
use super::brand::Brand;
use super::pipeline::{ComputePipeline, ComputePipelineDesc};
#[cfg(feature = "graphics")]
use super::pipeline::{RenderPipeline, RenderPipelineDesc};
#[cfg(feature = "graphics")]
use crate::error::NgpuError;
use crate::runtime::Runtime;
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

#[derive(Clone, PartialEq, Eq, Hash)]
enum PipelineKey {
    Compute(ShaderKey),
    #[cfg(feature = "graphics")]
    Render {
        vertex: ShaderKey,
        fragment: ShaderKey,
        vertex_layout: VertexLayoutKey,
        topology: crate::types::PrimitiveTopology,
        targets: Box<[crate::types::ColorTargetState]>,
        depth_stencil: Option<(
            crate::types::DepthFormat,
            crate::types::DepthWrite,
            crate::types::CompareFunction,
        )>,
        sample_count: crate::types::SampleCount,
    },
}

#[derive(Clone)]
enum CachedPipeline<'d> {
    Compute(ComputePipeline<'d>),
    #[cfg(feature = "graphics")]
    Render(RenderPipeline<'d>),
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
    fn lookup(&mut self, key: &PipelineKey) -> Option<&CachedPipeline<'d>> {
        if self.entries.contains_key(key) {
            self.hits += 1;
            self.tick += 1;
            let tick = self.tick;
            let entry = self.entries.get_mut(key)?;
            entry.last_used = tick;
            Some(&entry.pipeline)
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
/// Obtained from [`super::Device::pipeline_cache`]. Creation runs
/// outside the cache lock, so concurrent creators of the same
/// descriptor may both compile; the first inserted entry wins and
/// every caller receives that same pipeline.
#[derive(Clone)]
pub struct PipelineCache<'d> {
    runtime: Runtime,
    inner: Arc<Mutex<Inner<'d>>>,
    _brand: Brand<'d>,
}

impl<'d> PipelineCache<'d> {
    pub(super) fn new(runtime: Runtime) -> Self {
        Self {
            runtime,
            _brand: Brand::new(),
            inner: Arc::new(Mutex::new(Inner {
                capacity: 0,
                entries: HashMap::new(),
                tick: 0,
                hits: 0,
                misses: 0,
            })),
        }
    }

    /// Erase the device brand: retained pipelines are erased
    /// into a fresh cache; other clones of this cache keep the
    /// branded entries.
    #[must_use]
    pub fn erase(self) -> PipelineCache<'static> {
        let inner = self.inner.lock_unpoisoned();
        let entries = inner
            .entries
            .iter()
            .map(|(key, entry)| {
                let pipeline = match &entry.pipeline {
                    CachedPipeline::Compute(pipeline) => {
                        CachedPipeline::Compute(pipeline.clone().erase())
                    }
                    #[cfg(feature = "graphics")]
                    CachedPipeline::Render(pipeline) => {
                        CachedPipeline::Render(pipeline.clone().erase())
                    }
                };
                (
                    key.clone(),
                    Entry {
                        pipeline,
                        last_used: entry.last_used,
                    },
                )
            })
            .collect();
        PipelineCache {
            runtime: self.runtime.clone(),
            inner: Arc::new(Mutex::new(Inner {
                capacity: inner.capacity,
                entries,
                tick: inner.tick,
                hits: inner.hits,
                misses: inner.misses,
            })),
            _brand: Brand::new(),
        }
    }

    /// Set the retention budget in entries, evicting LRU entries
    /// past it. `0` retains nothing (every lookup creates).
    pub fn set_capacity(&self, capacity: usize) {
        self.inner.lock_unpoisoned().set_capacity(capacity);
    }

    #[must_use]
    pub fn stats(&self) -> PipelineCacheStats {
        let inner = self.inner.lock_unpoisoned();
        PipelineCacheStats {
            hits: inner.hits,
            misses: inner.misses,
            entries: inner.entries.len(),
            capacity: inner.capacity,
        }
    }

    /// Cached compute pipeline for `desc`; `label` is not part of
    /// the key, so a hit keeps the label of the creating call.
    ///
    /// # Errors
    /// Pipeline creation fails.
    pub fn get_or_create_compute(
        &self,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d>> {
        let ComputePipelineDesc { label: _, shader } = *desc;
        let key = PipelineKey::Compute(ShaderKey::from_module(shader));
        {
            let mut inner = self.inner.lock_unpoisoned();
            if let Some(CachedPipeline::Compute(pipeline)) = inner.lookup(&key) {
                return Ok(pipeline.clone());
            }
        }
        let created = ComputePipeline::create(&self.runtime, desc)?;
        let mut inner = self.inner.lock_unpoisoned();
        match inner.insert(key, CachedPipeline::Compute(created)) {
            CachedPipeline::Compute(pipeline) => Ok(pipeline),
            #[cfg(feature = "graphics")]
            CachedPipeline::Render(_) => Err(NgpuError::Validation(
                "pipeline cache compute key held a render pipeline".to_owned(),
            )),
        }
    }

    /// Cached render pipeline for `desc`; every descriptor field
    /// is part of the key.
    ///
    /// # Errors
    /// Stage linking or pipeline creation fails.
    #[cfg(feature = "graphics")]
    pub fn get_or_create_render(
        &self,
        desc: &RenderPipelineDesc<'_, 'd>,
    ) -> Result<RenderPipeline<'d>> {
        let RenderPipelineDesc {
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
            targets: (*targets).into(),
            depth_stencil: depth_stencil.as_ref().map(|state| {
                let crate::types::DepthStencilState {
                    format,
                    depth_write,
                    depth_compare,
                } = *state;
                (format, depth_write, depth_compare)
            }),
            sample_count: *sample_count,
        };
        {
            let mut inner = self.inner.lock_unpoisoned();
            if let Some(CachedPipeline::Render(pipeline)) = inner.lookup(&key) {
                return Ok(pipeline.clone());
            }
        }
        let created = RenderPipeline::create(&self.runtime, desc)?;
        let mut inner = self.inner.lock_unpoisoned();
        match inner.insert(key, CachedPipeline::Render(created)) {
            CachedPipeline::Render(pipeline) => Ok(pipeline),
            CachedPipeline::Compute(_) => Err(NgpuError::Validation(
                "pipeline cache render key held a compute pipeline".to_owned(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Device, ShaderDesc};

    fn fixture() -> Device<'static> {
        Device::new((*crate::test_support::mock_runtime()).clone())
            .expect("mock device")
            .0
    }

    fn compute_shader(
        device: &Device<'static>,
        variant: u32,
    ) -> crate::api::ShaderModule<'static, crate::api::ComputeStage> {
        device
            .create_compute_shader(&ShaderDesc {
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
        let device = fixture();
        let cache = device.pipeline_cache();
        cache.set_capacity(4);
        let shader = compute_shader(&device, 0);
        let first = cache
            .get_or_create_compute(&ComputePipelineDesc {
                label: Some("first"),
                shader: &shader,
            })
            .unwrap();
        // A separately compiled module with equal source also hits.
        let same_source = compute_shader(&device, 0);
        let second = cache
            .get_or_create_compute(&ComputePipelineDesc {
                label: Some("second"),
                shader: &same_source,
            })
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
    }

    #[test]
    fn lru_eviction_drops_least_recently_used() {
        let device = fixture();
        let cache = device.pipeline_cache();
        cache.set_capacity(2);
        let shaders: Vec<_> = (0..3)
            .map(|variant| compute_shader(&device, variant))
            .collect();
        let get = |index: usize| {
            cache
                .get_or_create_compute(&ComputePipelineDesc {
                    label: None,
                    shader: &shaders[index],
                })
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
    }

    #[test]
    fn zero_capacity_retains_nothing() {
        let device = fixture();
        let cache = device.pipeline_cache();
        let shader = compute_shader(&device, 0);
        let desc = ComputePipelineDesc {
            label: None,
            shader: &shader,
        };
        let first = cache.get_or_create_compute(&desc).unwrap();
        let second = cache.get_or_create_compute(&desc).unwrap();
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
        let _ = cache.get_or_create_compute(&desc).unwrap();
        assert_eq!(cache.stats().entries, 1);
        cache.set_capacity(0);
        assert_eq!(cache.stats().entries, 0);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn render_hit_and_descriptor_miss() {
        use crate::types::{
            ColorTargetState, PrimitiveTopology, RenderFormat, SampleCount, VertexBufferLayout,
        };
        let device = fixture();
        let cache = device.pipeline_cache();
        cache.set_capacity(4);
        let shader = device
            .create_shader(&ShaderDesc {
                label: None,
                source: crate::shaders::TRIANGLE,
                gpu_types: &[],
            })
            .unwrap();
        let vertex = shader.view().unwrap();
        let fragment = shader.view().unwrap();
        let targets = [ColorTargetState {
            format: RenderFormat::Rgba8Unorm,
            ..Default::default()
        }];
        let desc = RenderPipelineDesc {
            vertex: &vertex,
            fragment: &fragment,
            vertex_layout: VertexBufferLayout::empty(),
            topology: PrimitiveTopology::TriangleList,
            targets: &targets,
            depth_stencil: None,
            sample_count: SampleCount::X1,
        };
        let first = cache.get_or_create_render(&desc).unwrap();
        let second = cache.get_or_create_render(&desc).unwrap();
        assert_eq!(second.raw(), first.raw());
        let mut other = desc.clone();
        other.topology = PrimitiveTopology::LineList;
        let third = cache.get_or_create_render(&other).unwrap();
        assert_ne!(third.raw(), first.raw());
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.entries, 2);
    }
}

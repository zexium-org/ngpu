#[cfg(feature = "graphics")]
use super::RenderTargetHandle;
use super::{
    Access, BTreeSet, BarrierResource, BarrierViolation, BarrierViolationKind, BufferHandle,
    HashMap, Result, Stage, TextureHandle, Usage, UsageTracker,
};

/// `None` is the whole resource, `Some(mip)` one mip; whole and per-mip state cross-check,
/// so a whole-texture write blocks a single-mip read and vice versa.
pub(super) type BarrierKey = (BarrierResource, Option<u32>);

/// Usage tracker plus mip levels seen per texture (to expand whole-resource checks).
#[derive(Clone, Default)]
pub(super) struct MockBarrierState {
    pub(super) tracker: UsageTracker<BarrierKey>,
    pub(super) known_mips: HashMap<BarrierResource, BTreeSet<u32>>,
}

impl MockBarrierState {
    pub(super) fn mip_keys(&self, resource: BarrierResource) -> Vec<BarrierKey> {
        self.known_mips
            .get(&resource)
            .map_or_default(|mips| mips.iter().map(|&mip| (resource, Some(mip))).collect())
    }

    pub(super) fn register_mip(&mut self, key: BarrierKey) {
        if let (resource, Some(mip)) = key {
            self.known_mips.entry(resource).or_default().insert(mip);
        }
    }

    /// Check whole state against per-mip uses and vice versa. On violation every key still
    /// applies (the caller discards the clone when enforcing); first violation wins.
    pub(super) fn check_use(
        &mut self,
        key: BarrierKey,
        usage: Usage,
    ) -> Result<(), BarrierViolation<BarrierKey>> {
        let (resource, mip) = key;
        let mut first_err = None;
        if mip.is_some() {
            let whole = (resource, None);
            if self.tracker.needed_barrier(&whole, usage).is_some() {
                let pending = self.tracker.pending_usage(&whole);
                let kind = match pending {
                    Some(pending) if pending.writes() => BarrierViolationKind::PendingWrite,
                    Some(_) if usage.writes() => BarrierViolationKind::PendingReadBlocksWrite,
                    None if usage.writes()
                        || self.tracker.synced_usage(&whole).is_some_and(Usage::writes) =>
                    {
                        BarrierViolationKind::SyncedMismatch
                    }
                    Some(_) | None => BarrierViolationKind::LayoutMismatch,
                };
                first_err = Some(BarrierViolation {
                    resource: key,
                    kind,
                    expected: pending.or_else(|| self.tracker.synced_usage(&whole)),
                    actual: usage,
                });
            }
            self.register_mip(key);
        } else {
            for mip_key in self.mip_keys(resource) {
                if let Err(err) = self.tracker.check_use(mip_key, usage) {
                    first_err.get_or_insert(err);
                }
            }
        }
        if let Err(err) = self.tracker.check_use(key, usage) {
            first_err.get_or_insert(err);
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Barriers name the whole resource, so they advance every known mip.
    pub(super) fn check_barrier(
        &mut self,
        resource: BarrierResource,
        before: Usage,
        after: Usage,
    ) -> Result<(), BarrierViolation<BarrierKey>> {
        let mut first_err = None;
        for mip_key in self.mip_keys(resource) {
            if let Err(err) = self.tracker.check_barrier(mip_key, before, after) {
                first_err.get_or_insert(err);
            }
        }
        if let Err(err) = self.tracker.check_barrier((resource, None), before, after) {
            first_err.get_or_insert(err);
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Prior state treated as synced; this use becomes synced and pending.
    pub(super) fn record_implicit(&mut self, key: BarrierKey, usage: Usage) {
        let (resource, mip) = key;
        if mip.is_some() {
            self.register_mip(key);
        } else {
            for mip_key in self.mip_keys(resource) {
                self.tracker.record_implicit_use(&mip_key, usage);
            }
        }
        self.tracker.record_implicit_use(&key, usage);
    }

    pub(super) fn forget(&mut self, resource: BarrierResource) {
        for mip_key in self.mip_keys(resource) {
            self.tracker.forget(&mip_key);
        }
        self.tracker.forget(&(resource, None));
        self.known_mips.remove(&resource);
    }

    pub(super) fn submit_boundary(&mut self) {
        self.tracker.submit_boundary();
    }

    /// With `enforce` false, violations absorb as implicit uses so re-enabling starts current.
    pub(super) fn apply(&mut self, events: &[BarrierEvent], enforce: bool) -> Result<()> {
        for event in events {
            let outcome = match *event {
                BarrierEvent::FeedbackLoop(resource) => {
                    if enforce {
                        anyhow::bail!(
                            "render pass declares a sampled/storage use of its own attachment {resource:?} (feedback loop)"
                        );
                    }
                    continue;
                }
                BarrierEvent::Use(key, usage) => self.check_use(key, usage),
                BarrierEvent::ImplicitUse(key, usage) => {
                    self.record_implicit(key, usage);
                    Ok(())
                }
                BarrierEvent::Barrier {
                    resource,
                    before,
                    after,
                } => self.check_barrier(resource, before, after),
            };
            if let Err(violation) = outcome {
                if enforce {
                    return Err(anyhow::anyhow!("{violation}"));
                }
                if let BarrierEvent::Use(key, usage) = *event {
                    self.record_implicit(key, usage);
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum BarrierEvent {
    Use(BarrierKey, Usage),
    ImplicitUse(BarrierKey, Usage),
    Barrier {
        resource: BarrierResource,
        before: Usage,
        after: Usage,
    },
    FeedbackLoop(BarrierResource),
}

/// Reverse-maps bound indices for barrier inference; samplers/accels omitted, unknown ignored.
#[derive(Debug, Clone, Copy)]
pub(super) enum BindlessRef {
    Buffer(BufferHandle),
    TextureStorage(TextureHandle, u32),
    TextureSampled(TextureHandle),
}

/// Snapshot under a brief read lock so the stream walk holds no locks.
pub(super) struct BarrierSnapshot {
    pub(super) bindless: HashMap<u32, BindlessRef>,
    #[cfg(feature = "graphics")]
    pub(super) render_targets: HashMap<RenderTargetHandle, (Vec<TextureHandle>, bool)>,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "graphics"),
    expect(dead_code, reason = "fragment/mesh stages need render commands")
)]
pub(super) enum UseStage {
    Compute,
    Fragment,
    Mesh,
    RayTracing,
}

impl UseStage {
    pub(super) const fn stage(self) -> Stage {
        match self {
            Self::Compute => Stage::COMPUTE,
            Self::Fragment => Stage::FRAGMENT,
            Self::Mesh => Stage::MESH,
            Self::RayTracing => Stage::RAY_TRACING,
        }
    }

    /// The mock cannot tell read from write for bindless resources, so assume write.
    pub(super) fn storage_write(self) -> Usage {
        match self {
            Self::Compute => Usage::COMPUTE_STORAGE_WRITE,
            Self::Fragment => Usage::FRAGMENT_STORAGE_WRITE,
            Self::Mesh | Self::RayTracing => Usage {
                access: Access::READ | Access::WRITE | Access::STORAGE,
                stage: self.stage(),
            },
        }
    }

    pub(super) fn sampled_read(self) -> Usage {
        match self {
            Self::Compute => Usage::COMPUTE_SAMPLED_READ,
            Self::Fragment => Usage::FRAGMENT_SAMPLED_READ,
            Self::Mesh | Self::RayTracing => Usage {
                access: Access::READ | Access::SAMPLED,
                stage: self.stage(),
            },
        }
    }

    pub(super) fn uniform_read(self) -> Usage {
        Usage {
            access: Access::READ | Access::UNIFORM,
            stage: self.stage(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "graphics"),
    expect(
        dead_code,
        reason = "uniform bindings are only typed in render commands"
    )
)]
pub(super) enum BoundRef {
    Buffer(BufferHandle),
    BufferUniform(BufferHandle),
    TextureStorage(TextureHandle, u32),
    TextureSampled(TextureHandle),
}

impl BoundRef {
    pub(super) const fn from_bindless(bindless: BindlessRef) -> Self {
        match bindless {
            BindlessRef::Buffer(buffer) => Self::Buffer(buffer),
            BindlessRef::TextureStorage(texture, mip) => Self::TextureStorage(texture, mip),
            BindlessRef::TextureSampled(texture) => Self::TextureSampled(texture),
        }
    }

    pub(super) const fn key(self) -> BarrierKey {
        match self {
            Self::Buffer(buffer) | Self::BufferUniform(buffer) => {
                (BarrierResource::Buffer(buffer), None)
            }
            Self::TextureStorage(texture, mip) => (BarrierResource::Texture(texture), Some(mip)),
            Self::TextureSampled(texture) => (BarrierResource::Texture(texture), None),
        }
    }

    pub(super) fn usage(self, stage: UseStage) -> Usage {
        match self {
            Self::Buffer(_) | Self::TextureStorage(..) => stage.storage_write(),
            Self::BufferUniform(_) => stage.uniform_read(),
            Self::TextureSampled(_) => stage.sampled_read(),
        }
    }
}

/// One dispatch binding a texture both ways is one use, not a hazard against itself.
pub(super) fn merge_uses(uses: Vec<(BarrierKey, Usage)>) -> Vec<(BarrierKey, Usage)> {
    let mut merged: Vec<(BarrierKey, Usage)> = Vec::with_capacity(uses.len());
    for (key, usage) in uses {
        if let Some((_, held)) = merged.iter_mut().find(|(held, _)| *held == key) {
            *held = held.union(usage);
        } else {
            merged.push((key, usage));
        }
    }
    merged
}

/// Derive barrier events from a command stream:
/// - `DeclaredUses` is authoritative for the next dispatch/trace or render segment; bindless
///   inference for it is skipped, and segment declarations check before attachment writes.
/// - Copies/clears/batched writes are implicit-sync uses, mirroring the queue tracker.
/// - `DispatchIndirect` reads its argument buffer. Render attachments are implicit writes;
///   declaring a sampled/storage use of the segment's own attachment is a feedback loop.
/// - Bindless indices reverse-map via the snapshot; buffers are conservative storage writes,
///   unknown indices ignored.
#[cfg_attr(
    not(feature = "graphics"),
    expect(dead_code, reason = "vertex/index state needs render commands")
)]
pub(super) struct BarrierStreamBuilder {
    pub(super) snapshot: BarrierSnapshot,
    pub(super) events: Vec<BarrierEvent>,
    pub(super) bindings: Vec<BoundRef>,
    pub(super) declared_for_next_dispatch: bool,
    /// Segment declared its uses: draw bound-resource inference is skipped.
    pub(super) declared_for_draws: bool,
    /// From the latest marker, for the feedback-loop check; cleared by any other command.
    pub(super) last_declared: Vec<(BarrierResource, Usage)>,
    pub(super) vertex_buffers: Vec<Option<BufferHandle>>,
    pub(super) index_buffer: Option<BufferHandle>,
}

//! Texture pool: exact-key reuse plus size-class reuse.
//!
//! Reuse happens only after every recording referencing the texture is submitted or
//! dropped and the GPU finished that submission. Retained memory is
//! capped by a caller-specified [`RetainedBudget`] (bytes and/or
//! count); eviction is least-recently-released first, idle entries
//! before in-flight ones, settling by submission epoch.

use super::{Device, Queue, Result, RetainedBudget, Texture, TextureDesc};
use crate::error::NgpuError;
use crate::signal::{OversubscribedReason, Signal, push_sync_signal};
use crate::sync::MutexExt;
use crate::texture_pool::{PoolError, PoolKey, TexturePoolCore};
use crate::use_stamp::UseStamp;
use std::sync::{Arc, Mutex};

impl TryFrom<&TextureDesc<'_>> for PoolKey {
    type Error = NgpuError;

    /// Key on every descriptor field except `label`; destructuring makes new fields a
    /// compile error.
    ///
    /// Validate before estimating bytes, so an excessive `mip_levels` cannot make the
    /// estimate loop per level.
    fn try_from(desc: &TextureDesc<'_>) -> Result<Self> {
        let TextureDesc {
            label: _,
            extent,
            kind,
            flags,
            mip_levels,
        } = *desc;
        let (width, height) = (extent.width().get(), extent.height().get());
        let full_chain = crate::texture::full_mip_chain_len(width, height);
        let resolved_mips = match mip_levels {
            crate::types::MipLevels::Full => full_chain,
            crate::types::MipLevels::Count(count) => count.get(),
        };
        if resolved_mips > full_chain {
            return Err(NgpuError::Validation(format!(
                "mip_levels {resolved_mips} exceeds the full chain of {full_chain} for {width}x{height}"
            )));
        }
        Ok(Self::new(
            (width, height, resolved_mips),
            kind.format(),
            kind.kind(),
            flags,
        ))
    }
}

type SharedCore<'d> = Arc<Mutex<TexturePoolCore<Texture<'d>>>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexturePoolStats {
    /// Estimated bytes checked out.
    pub live_bytes: u64,
    /// Estimated bytes pooled, awaiting or ready for reuse.
    pub pooled_bytes: u64,
    /// Textures checked out.
    pub live_count: usize,
    /// Textures pooled, awaiting or ready for reuse.
    pub pooled_count: usize,
}

/// Texture pool; pair with exactly one [`Queue`] (completion depends on its order).
pub struct TexturePool<'d> {
    device: Device<'d>,
    queue: Queue<'d>,
    core: SharedCore<'d>,
}

impl<'d> TexturePool<'d> {
    /// Create a pool capping checked-out plus retained bytes at `budget_bytes`.
    #[must_use]
    pub fn new(device: &Device<'d>, queue: &Queue<'d>, budget_bytes: u64) -> Self {
        Self::with_budget(
            device,
            queue,
            RetainedBudget {
                max_bytes: Some(budget_bytes),
                max_count: None,
            },
        )
    }

    /// Create a pool with an explicit retained-memory budget:
    /// checked-out plus pooled textures stay within `max_bytes`
    /// and `max_count` (`None` leaves that dimension uncapped).
    #[must_use]
    pub fn with_budget(device: &Device<'d>, queue: &Queue<'d>, budget: RetainedBudget) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            core: Arc::new(Mutex::new(TexturePoolCore::with_limits(
                budget.max_bytes.unwrap_or(u64::MAX),
                budget.max_count,
            ))),
        }
    }

    /// Check out a reusable texture matching `desc` exactly, or create one.
    ///
    /// Reused contents are undefined and `label` stays as created. Tracker
    /// state survives checkout so barriers derive from the previous use; it
    /// is forgotten only when eviction actually destroys the texture.
    ///
    /// # Errors
    /// Descriptor invalid, checked-out bytes alone exceed the budget, or creation fails.
    pub fn acquire(&self, desc: &TextureDesc<'_>) -> Result<PooledTexture<'d>> {
        let key = PoolKey::try_from(desc)?;
        let completed = self.queue.context().gpu_progress();
        let hit = self.core.lock_unpoisoned().take(&key, completed);
        if let Some(entry) = hit {
            return Ok(self.checkout(key, entry.item, entry.bytes, entry.stamp));
        }
        let bytes = key.estimated_bytes();
        let evicted = self
            .core
            .lock_unpoisoned()
            .reserve(bytes, completed)
            .map_err(exhausted)?;
        drop(evicted);
        let stamp = UseStamp::new();
        match Texture::create_stamped(self.device.runtime(), desc, Arc::clone(&stamp)) {
            Ok(texture) => Ok(self.checkout(key, texture, bytes, stamp)),
            Err(error) => {
                self.core.lock_unpoisoned().cancel(bytes);
                Err(error)
            }
        }
    }

    /// Check out a texture at least as large as `desc` (same format,
    /// kind, and flags; extent and mip count at least the requested
    /// ones), reusing the smallest sufficient pooled texture.
    ///
    /// On a miss the created texture's extent is rounded up to the
    /// next power of two per axis (its size class), so a later
    /// request that only changed size within the class reuses it
    /// instead of recreating. The actual extent is
    /// `texture().width()`/`height()` and may exceed the request;
    /// contents are undefined.
    ///
    /// # Errors
    /// Descriptor invalid, budget exceeded, or creation fails.
    pub fn acquire_at_least(&self, desc: &TextureDesc<'_>) -> Result<PooledTexture<'d>> {
        let requested = PoolKey::try_from(desc)?;
        let completed = self.queue.context().gpu_progress();
        let hit = self.core.lock_unpoisoned().take_best(completed, |key| {
            key.format() == requested.format()
                && key.kind() == requested.kind()
                && key.flags() == requested.flags()
                && key.width() >= requested.width()
                && key.height() >= requested.height()
                && key.mip_levels() >= requested.mip_levels()
        });
        if let Some((key, entry)) = hit {
            return Ok(self.checkout(key, entry.item, entry.bytes, entry.stamp));
        }
        let class = |size: u32| size.checked_next_power_of_two().unwrap_or(size);
        let (width, height) = (class(requested.width()), class(requested.height()));
        let nonzero =
            |size: u32| std::num::NonZeroU32::new(size).unwrap_or(std::num::NonZeroU32::MIN);
        let rounded = TextureDesc {
            label: desc.label,
            extent: crate::types::Extent2D::new(nonzero(width), nonzero(height)),
            kind: desc.kind,
            flags: desc.flags,
            mip_levels: crate::types::MipLevels::Count(nonzero(requested.mip_levels())),
        };
        let key = PoolKey::try_from(&rounded)?;
        let bytes = key.estimated_bytes();
        let evicted = self
            .core
            .lock_unpoisoned()
            .reserve(bytes, completed)
            .map_err(exhausted)?;
        drop(evicted);
        let stamp = UseStamp::new();
        match Texture::create_stamped(self.device.runtime(), &rounded, Arc::clone(&stamp)) {
            Ok(texture) => Ok(self.checkout(key, texture, bytes, stamp)),
            Err(error) => {
                self.core.lock_unpoisoned().cancel(bytes);
                Err(error)
            }
        }
    }

    #[must_use]
    pub fn stats(&self) -> TexturePoolStats {
        let core = self.core.lock_unpoisoned();
        TexturePoolStats {
            live_bytes: core.live_bytes(),
            pooled_bytes: core.pooled_bytes(),
            live_count: core.live_count(),
            pooled_count: core.pooled_count(),
        }
    }

    fn checkout(
        &self,
        key: PoolKey,
        texture: Texture<'d>,
        bytes: u64,
        stamp: Arc<UseStamp>,
    ) -> PooledTexture<'d> {
        PooledTexture {
            texture,
            key,
            bytes,
            stamp,
            core: Arc::clone(&self.core),
        }
    }
}

fn exhausted(error: PoolError) -> NgpuError {
    let PoolError::Exhausted { requested, budget } = error;
    push_sync_signal(Signal::Oversubscribed {
        reason: OversubscribedReason::TextureHeap,
        size_hint: requested,
    });
    NgpuError::Validation(format!(
        "texture pool exhausted: {requested} bytes requested, budget {budget} bytes"
    ))
}

/// Checked-out texture; returns to the pool on drop.
///
/// Reuse waits for submissions using it to complete. Do not clone out [`Self::texture`]
/// references: after reuse the contents serve another purpose.
#[must_use = "bind the texture to a variable; dropping it returns it to the pool"]
pub struct PooledTexture<'d> {
    texture: Texture<'d>,
    key: PoolKey,
    bytes: u64,
    stamp: Arc<UseStamp>,
    core: SharedCore<'d>,
}

impl<'d> PooledTexture<'d> {
    #[must_use]
    pub const fn texture(&self) -> &Texture<'d> {
        &self.texture
    }
}

impl Drop for PooledTexture<'_> {
    fn drop(&mut self) {
        self.core.lock_unpoisoned().release(
            self.key,
            self.texture.clone(),
            self.bytes,
            Arc::clone(&self.stamp),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Extent2D, MipLevels, SampledFormat, TextureFlags, TextureKindDesc};

    fn fixture<R>(f: impl for<'d> FnOnce(Device<'d>, Queue<'d>) -> R) -> R {
        crate::test_support::with_mock_device(f)
    }

    fn submit_pooled<'d>(
        device: &Device<'d>,
        queue: &Queue<'d>,
        pipeline: &crate::api::ComputePipeline<'d>,
        texture: &Texture<'d>,
        usage: crate::api::TextureUse,
    ) {
        use crate::api::ResourceUse;
        let mut encoder = device.create_command_encoder(None);
        {
            let pass = encoder.begin_compute_pass(None);
            let mut pass = pass.set_pipeline(pipeline);
            pass.declare_uses(&[ResourceUse::texture(texture, usage)]);
            pass.dispatch_workgroups(
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
            );
        }
        let _ = queue.submit([encoder.finish().unwrap()]).unwrap();
    }

    fn desc(width: u32) -> TextureDesc<'static> {
        TextureDesc {
            label: Some("pooled"),
            extent: Extent2D::new(
                std::num::NonZeroU32::new(width).unwrap_or(std::num::NonZeroU32::MIN),
                crate::types::nonzero_u32::<8>(),
            ),
            kind: TextureKindDesc::Interpolated {
                format: SampledFormat::Rgba8Unorm,
            },
            flags: TextureFlags::empty(),
            mip_levels: MipLevels::ONE,
        }
    }

    #[test]
    fn dropped_texture_is_reused_for_equal_descriptor() {
        fixture(|device, queue| {
            let pool = TexturePool::new(&device, &queue, 1 << 20);
            let first = pool.acquire(&desc(8)).unwrap();
            let first_raw = first.texture().raw();
            drop(first);
            let second = pool.acquire(&desc(8)).unwrap();
            assert_eq!(second.texture().raw(), first_raw);
        });
    }

    /// Tracker state must survive checkout: write in one checkout, read in
    /// the next, and the queue must still derive the write->read barrier.
    #[test]
    fn pooled_reuse_keeps_tracker_state_for_barrier_derivation() {
        fixture(|device, queue| {
            use crate::api::{ComputePipelineDesc, ShaderDesc, TextureUse};
            let pool = TexturePool::new(&device, &queue, 1 << 20);
            let shader = device
                .create_compute_shader(&ShaderDesc {
                    label: None,
                    source: crate::shaders::GENERATE_MIPMAP,
                    gpu_types: &[],
                })
                .unwrap();
            let pipeline = device
                .create_compute_pipeline(&ComputePipelineDesc {
                    label: None,
                    shader: &shader,
                })
                .unwrap();
            let first = pool.acquire(&desc(8)).unwrap();
            let raw = first.texture().raw();
            submit_pooled(
                &device,
                &queue,
                &pipeline,
                first.texture(),
                TextureUse::COMPUTE_STORAGE_WRITE,
            );
            drop(first);
            let second = pool.acquire(&desc(8)).unwrap();
            assert_eq!(second.texture().raw(), raw);
            submit_pooled(
                &device,
                &queue,
                &pipeline,
                second.texture(),
                TextureUse::COMPUTE_SHADER_READ,
            );
        });
    }

    #[test]
    fn different_descriptor_gets_new_texture() {
        fixture(|device, queue| {
            let pool = TexturePool::new(&device, &queue, 1 << 20);
            let first = pool.acquire(&desc(8)).unwrap();
            let first_raw = first.texture().raw();
            drop(first);
            let other = pool.acquire(&desc(16)).unwrap();
            assert_ne!(other.texture().raw(), first_raw);
        });
    }

    #[test]
    fn recording_in_progress_blocks_reuse() {
        fixture(|device, queue| {
            let pool = TexturePool::new(&device, &queue, 1 << 20);
            let pooled = pool.acquire(&desc(8)).unwrap();
            let raw = pooled.texture().raw();
            let mut encoder = device.create_command_encoder(Some("pooled_use"));
            encoder.generate_mipmaps(pooled.texture());
            drop(pooled);
            let other = pool.acquire(&desc(8)).unwrap();
            assert_ne!(other.texture().raw(), raw, "unsubmitted recording holds it");
        });
    }

    #[test]
    fn oversized_mip_levels_are_rejected_before_budget_check() {
        fixture(|device, queue| {
            // Oversized mip count must surface as validation, not pool exhaustion,
            // and must return instead of looping over the estimate.
            let pool = TexturePool::new(&device, &queue, 1);
            for mip_levels in [5, u32::MAX] {
                let mut invalid = desc(8);
                invalid.mip_levels = MipLevels::Count(
                    std::num::NonZeroU32::new(mip_levels).unwrap_or(std::num::NonZeroU32::MIN),
                );
                let Err(error) = pool.acquire(&invalid) else {
                    panic!("mip_levels {mip_levels} must be rejected");
                };
                assert!(
                    matches!(&error, NgpuError::Validation(message)
                        if message.contains("exceeds the full chain of 4 for 8x8")),
                    "mip_levels {mip_levels}: {error:?}"
                );
            }
            assert_eq!(
                pool.stats(),
                TexturePoolStats {
                    live_bytes: 0,
                    pooled_bytes: 0,
                    live_count: 0,
                    pooled_count: 0
                }
            );
        });
    }

    #[test]
    fn zero_mip_levels_resolve_to_full_chain() {
        fixture(|device, queue| {
            let pool = TexturePool::new(&device, &queue, 1 << 20);
            let mut automatic = desc(8);
            automatic.mip_levels = MipLevels::Full;
            let pooled = pool.acquire(&automatic).unwrap();
            assert_eq!(pooled.texture().mip_levels(), 4);
            let raw = pooled.texture().raw();
            drop(pooled);
            // Explicit full-chain count keys identically to Full.
            let mut explicit = desc(8);
            explicit.mip_levels = MipLevels::Count(crate::types::nonzero_u32::<4>());
            let reused = pool.acquire(&explicit).unwrap();
            assert_eq!(reused.texture().raw(), raw);
        });
    }

    #[test]
    fn size_change_within_class_is_absorbed() {
        fixture(|device, queue| {
            let pool = TexturePool::new(&device, &queue, 1 << 20);
            // 12 rounds up to the 16 size class at creation.
            let first = pool.acquire_at_least(&desc(12)).unwrap();
            assert_eq!(first.texture().width(), 16);
            let raw = first.texture().raw();
            drop(first);
            // A size-only change within the class reuses, no recreation.
            let second = pool.acquire_at_least(&desc(9)).unwrap();
            assert_eq!(second.texture().raw(), raw);
            drop(second);
            // Beyond the class creates the next class.
            let third = pool.acquire_at_least(&desc(17)).unwrap();
            assert_eq!(third.texture().width(), 32);
            assert_ne!(third.texture().raw(), raw);
        });
    }

    #[test]
    fn count_budget_caps_retained_textures() {
        fixture(|device, queue| {
            let pool = TexturePool::with_budget(
                &device,
                &queue,
                RetainedBudget {
                    max_bytes: None,
                    max_count: Some(1),
                },
            );
            let held = pool.acquire(&desc(8)).unwrap();
            assert!(
                pool.acquire(&desc(16)).is_err(),
                "one live texture caps count"
            );
            drop(held);
            // Pooled entry is evicted to make room for a different size.
            let other = pool.acquire(&desc(16)).unwrap();
            assert_eq!(pool.stats().live_count, 1);
            assert_eq!(pool.stats().pooled_count, 0);
            drop(other);
            assert_eq!(pool.stats().pooled_count, 1);
        });
    }

    #[test]
    fn budget_counts_checked_out_textures() {
        fixture(|device, queue| {
            let pool = TexturePool::new(&device, &queue, 8 * 8 * 4);
            let held = pool.acquire(&desc(8)).unwrap();
            assert!(pool.acquire(&desc(8)).is_err());
            assert_eq!(pool.stats().live_bytes, 8 * 8 * 4);
            drop(held);
            assert_eq!(pool.stats().pooled_bytes, 8 * 8 * 4);
        });
    }
}

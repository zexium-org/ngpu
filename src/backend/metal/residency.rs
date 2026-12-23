//! Incrementally patched `MTLResource` residency sets: resource-table mutations
//! patch deduplicated tiers in `O(1)`; views sharing a resident `MTLBuffer` and
//! other devices' mutations emit no invalidation. Each context caches an immutable
//! snapshot locally, so steady-state submits take no shared lock.

use super::super::{AccelerationStructureHandle, BufferHandle, DeviceHandle, TextureHandle};
use super::mtl;
use super::types::{AccelState, BufferState, TextureState};
use crate::observer::{ObservableTable, RefCountedSet, Signal, Subscription, TableEvent};
use crate::sync::MutexExt;
use mtl::MTLComputeCommandEncoder as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const _: () = assert!(std::mem::size_of::<&mtl::ResourceRef>() == std::mem::size_of::<usize>());

#[inline]
fn buffer_resource_ptr(state: &BufferState) -> Option<usize> {
    if state.is_withdraw_staging {
        return None;
    }
    let buf_ref: &mtl::BufferRef = &state.buffer;
    let res_ref: &mtl::ResourceRef = mtl::as_resource(buf_ref);
    Some(std::ptr::from_ref(res_ref) as usize)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextureTier {
    ReadWrite,
    ReadOnly,
}

/// Parent plus every storage view: a mip view is its own `MTLTexture`
/// resource, and declaring only the parent leaves the view non-resident
/// for argument-buffer access (shader reads return zero, writes drop).
fn texture_entries(state: &TextureState) -> Vec<(TextureTier, usize)> {
    let tier = if state.is_storage_image {
        TextureTier::ReadWrite
    } else {
        TextureTier::ReadOnly
    };
    let ptr = |texture: &mtl::TextureRef| std::ptr::from_ref(mtl::as_resource(texture)) as usize;
    let mut entries = Vec::with_capacity(1 + state.storage_views.len());
    entries.push((tier, ptr(&state.texture)));
    entries.extend(
        state
            .storage_views
            .iter()
            .map(|view| (TextureTier::ReadWrite, ptr(view))),
    );
    entries
}

#[inline]
fn accel_resource_ptr(state: &AccelState) -> usize {
    let as_ref: &mtl::AccelerationStructureRef = &state.accel;
    let res_ref: &mtl::ResourceRef = mtl::as_resource(as_ref);
    std::ptr::from_ref(res_ref) as usize
}

#[derive(Default)]
pub struct ResidencyLists {
    rw: Box<[usize]>,
    ro: Box<[usize]>,
    accel: Box<[usize]>,
}

impl ResidencyLists {
    /// Declare resident resources on `encoder` in at most three `use_resources` calls.
    ///
    /// # Safety
    /// Caller must hold a shared `MetalState` borrow (no concurrent removal can have
    /// released a backing `MTLResource`) and `self` must be current for the device.
    #[inline]
    pub(super) unsafe fn declare_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        if !self.rw.is_empty() {
            let rw_refs = unsafe {
                std::slice::from_raw_parts(
                    self.rw.as_ptr().cast::<&mtl::ResourceRef>(),
                    self.rw.len(),
                )
            };
            unsafe {
                encoder.useResources_count_usage(
                    std::ptr::NonNull::from(rw_refs).cast(),
                    (rw_refs).len(),
                    mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write,
                );
            }
        }
        if !self.ro.is_empty() {
            let ro_refs = unsafe {
                std::slice::from_raw_parts(
                    self.ro.as_ptr().cast::<&mtl::ResourceRef>(),
                    self.ro.len(),
                )
            };
            unsafe {
                encoder.useResources_count_usage(
                    std::ptr::NonNull::from(ro_refs).cast(),
                    (ro_refs).len(),
                    mtl::MTLResourceUsage::Read,
                );
            }
        }
        if !self.accel.is_empty() {
            let accel_refs = unsafe {
                std::slice::from_raw_parts(
                    self.accel.as_ptr().cast::<&mtl::ResourceRef>(),
                    self.accel.len(),
                )
            };
            unsafe {
                encoder.useResources_count_usage(
                    std::ptr::NonNull::from(accel_refs).cast(),
                    (accel_refs).len(),
                    mtl::MTLResourceUsage::Read,
                );
            }
        }
    }
}

#[derive(Default)]
struct ResidencySets {
    rw: RefCountedSet<usize>,
    ro: RefCountedSet<usize>,
    accel: RefCountedSet<usize>,
    published: Option<Arc<ResidencyLists>>,
}

impl ResidencySets {
    fn insert_texture(&mut self, tier: TextureTier, ptr: usize) -> bool {
        match tier {
            TextureTier::ReadWrite => self.rw.insert(ptr),
            TextureTier::ReadOnly => self.ro.insert(ptr),
        }
    }

    fn remove_texture(&mut self, tier: TextureTier, ptr: usize) -> bool {
        match tier {
            TextureTier::ReadWrite => self.rw.remove(ptr),
            TextureTier::ReadOnly => self.ro.remove(ptr),
        }
    }

    fn snapshot(&mut self) -> Arc<ResidencyLists> {
        Arc::clone(self.published.get_or_insert_with(|| {
            Arc::new(ResidencyLists {
                rw: self.rw.as_slice().into(),
                ro: self.ro.as_slice().into(),
                accel: self.accel.as_slice().into(),
            })
        }))
    }
}

struct DeviceResidencyCore {
    sets: Mutex<ResidencySets>,
    changed: Signal<()>,
}

impl DeviceResidencyCore {
    fn finish_mutation(&self, mut guard: std::sync::MutexGuard<'_, ResidencySets>, changed: bool) {
        if changed {
            guard.published = None;
            drop(guard);
            self.changed.emit(&());
        }
    }

    fn on_buffer_event(&self, event: &TableEvent<'_, BufferHandle, BufferState>) {
        let mut guard = self.sets.lock_unpoisoned();
        let changed = match event {
            TableEvent::Inserted { value, .. } => {
                buffer_resource_ptr(value).is_some_and(|ptr| guard.rw.insert(ptr))
            }
            TableEvent::Removed { value, .. } => {
                buffer_resource_ptr(value).is_some_and(|ptr| guard.rw.remove(ptr))
            }
            TableEvent::Replaced { old, new, .. } => guard
                .rw
                .replace(buffer_resource_ptr(old), buffer_resource_ptr(new)),
        };
        self.finish_mutation(guard, changed);
    }

    fn on_texture_event(&self, event: &TableEvent<'_, TextureHandle, TextureState>) {
        let mut guard = self.sets.lock_unpoisoned();
        let changed = match event {
            TableEvent::Inserted { value, .. } => texture_entries(value)
                .into_iter()
                .fold(false, |c, (tier, ptr)| c | guard.insert_texture(tier, ptr)),
            TableEvent::Removed { value, .. } => texture_entries(value)
                .into_iter()
                .fold(false, |c, (tier, ptr)| c | guard.remove_texture(tier, ptr)),
            TableEvent::Replaced { old, new, .. } => {
                let mut c = texture_entries(old)
                    .into_iter()
                    .fold(false, |c, (tier, ptr)| c | guard.remove_texture(tier, ptr));
                c |= texture_entries(new)
                    .into_iter()
                    .fold(false, |c, (tier, ptr)| c | guard.insert_texture(tier, ptr));
                c
            }
        };
        self.finish_mutation(guard, changed);
    }

    fn on_accel_event(&self, event: &TableEvent<'_, AccelerationStructureHandle, AccelState>) {
        let mut guard = self.sets.lock_unpoisoned();
        let changed = match event {
            TableEvent::Inserted { value, .. } => guard.accel.insert(accel_resource_ptr(value)),
            TableEvent::Removed { value, .. } => guard.accel.remove(accel_resource_ptr(value)),
            TableEvent::Replaced { old, new, .. } => guard
                .accel
                .replace(Some(accel_resource_ptr(old)), Some(accel_resource_ptr(new))),
        };
        self.finish_mutation(guard, changed);
    }
}

pub struct DeviceResidency {
    core: Arc<DeviceResidencyCore>,
    _subscriptions: [Subscription; 3],
}

impl DeviceResidency {
    pub(super) fn connect(
        device_handle: DeviceHandle,
        buffers: &ObservableTable<BufferHandle, BufferState, DeviceHandle>,
        textures: &ObservableTable<TextureHandle, TextureState, DeviceHandle>,
        accels: &ObservableTable<AccelerationStructureHandle, AccelState, DeviceHandle>,
    ) -> Self {
        let core = Arc::new(DeviceResidencyCore {
            sets: Mutex::new(ResidencySets::default()),
            changed: Signal::new(),
        });
        let buf_sub = buffers.connect_scoped_weak(device_handle, &core, |core, event| {
            core.on_buffer_event(&event);
        });
        let tex_sub = textures.connect_scoped_weak(device_handle, &core, |core, event| {
            core.on_texture_event(&event);
        });
        let acc_sub = accels.connect_scoped_weak(device_handle, &core, |core, event| {
            core.on_accel_event(&event);
        });
        Self {
            core,
            _subscriptions: [buf_sub, tex_sub, acc_sub],
        }
    }

    /// Current lists, materialized at most once per batch of mutations.
    pub(super) fn snapshot(&self) -> Arc<ResidencyLists> {
        self.core.sets.lock_unpoisoned().snapshot()
    }

    fn changed(&self) -> &Signal<()> {
        &self.core.changed
    }
}

pub struct ContextResidencySlot {
    dirty: Arc<AtomicBool>,
    cached: Option<Arc<ResidencyLists>>,
    _subscription: Subscription,
}

impl ContextResidencySlot {
    pub(super) fn connect(device_residency: &DeviceResidency) -> Self {
        let dirty = Arc::new(AtomicBool::new(true));
        let subscription = device_residency.changed().connect_weak(&dirty, |flag, ()| {
            flag.store(true, Ordering::Release);
        });
        Self {
            dirty,
            cached: None,
            _subscription: subscription,
        }
    }

    /// Up-to-date lists without shared device locks in steady state.
    pub(super) fn resolve(&mut self, device_residency: &DeviceResidency) -> Arc<ResidencyLists> {
        if !self.dirty.swap(false, Ordering::AcqRel)
            && let Some(cached) = &self.cached
        {
            return Arc::clone(cached);
        }
        let fresh = device_residency.snapshot();
        self.cached = Some(Arc::clone(&fresh));
        fresh
    }
}

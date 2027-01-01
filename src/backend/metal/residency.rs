//! Metal residency declaration derived from what a submission binds.
//!
//! Compute encoders declare the buffers/textures named by the
//! submission's `DeclaredUses` markers, explicit barrier resources,
//! and the bindless slots each bind actually references, instead of
//! every live resource on the device: encoder cost is O(bound +
//! declared), independent of total resource count. Declared uses
//! alone are not sufficient: declaring nothing is legal
//! explicit-barrier style, and argument-buffer access without
//! `useResources` reads stale data / drops writes on paravirtual
//! devices.
//!
//! Acceleration structures are the exception: no declaration channel
//! names them (`ResourceUse` covers buffers/textures only), so the
//! device keeps an incrementally patched accel set, snapshotted once
//! per mutation batch and cached per context.

use super::super::{AccelerationStructureHandle, BarrierResource, DeclaredUse, DeviceHandle};
use super::mtl;
use super::types::{AccelState, MetalSlotKey, MetalState, ResourceRegistry};
use crate::observer::{ObservableTable, RefCountedSet, Signal, Subscription, TableEvent};
use crate::sync::MutexExt;
use mtl::MTLComputeCommandEncoder as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const _: () = assert!(std::mem::size_of::<&mtl::ResourceRef>() == std::mem::size_of::<usize>());

fn declare_ptrs(
    encoder: &mtl::ComputeCommandEncoderRef,
    ptrs: &[usize],
    usage: mtl::MTLResourceUsage,
) {
    if ptrs.is_empty() {
        return;
    }
    // SAFETY: ptrs hold live `MTLResource` pointers (caller holds the
    // shared state borrow) and `&ResourceRef` is pointer-sized.
    let refs = unsafe {
        std::slice::from_raw_parts(ptrs.as_ptr().cast::<&mtl::ResourceRef>(), ptrs.len())
    };
    unsafe {
        encoder.useResources_count_usage(std::ptr::NonNull::from(refs).cast(), refs.len(), usage);
    }
}

/// Declare `uses` on `encoder`, batched into at most two
/// `useResources` calls. Storage mip views are declared read/write
/// alongside their parent: a view is its own `MTLTexture` resource,
/// and declaring only the parent leaves view access non-resident
/// (shader reads return zero, writes drop).
pub(super) fn declare_declared_uses(
    encoder: &mtl::ComputeCommandEncoderRef,
    state: &MetalState,
    uses: &[DeclaredUse],
) {
    declare_resources(
        encoder,
        state,
        uses.iter()
            .map(|declared| (declared.resource, declared.usage.writes())),
    );
}

/// Declare the owners of bound bindless `keys`. Category fixes the
/// tier: scattered/storage-image slots are read/write, broadcast/
/// sampled read-only. Sampler/accel keys resolve to nothing here
/// (accels are declared wholesale at encoder open).
pub(super) fn declare_bound_slots(
    encoder: &mtl::ComputeCommandEncoderRef,
    state: &MetalState,
    registry: &ResourceRegistry,
    keys: &[MetalSlotKey],
) {
    if keys.is_empty() {
        return;
    }
    let owners = registry.resolve_slots(keys);
    declare_resources(
        encoder,
        state,
        keys.iter().zip(owners).filter_map(|(key, owner)| {
            owner.map(|resource| {
                let writes = matches!(
                    key,
                    MetalSlotKey::StorageBuffer(_) | MetalSlotKey::StorageImage(_)
                );
                (resource, writes)
            })
        }),
    );
}

/// Declare `(resource, writes)` pairs; see [`declare_declared_uses`].
pub(super) fn declare_resources(
    encoder: &mtl::ComputeCommandEncoderRef,
    state: &MetalState,
    uses: impl IntoIterator<Item = (BarrierResource, bool)>,
) {
    let mut rw: Vec<usize> = Vec::new();
    let mut ro: Vec<usize> = Vec::new();
    for (resource, writes) in uses {
        match resource {
            BarrierResource::Buffer(handle) => {
                let Some(buffer) = state.resources.buffers.get(&handle) else {
                    continue;
                };
                if buffer.is_withdraw_staging {
                    continue;
                }
                let ptr = std::ptr::from_ref(mtl::as_resource(&*buffer.buffer)) as usize;
                if writes {
                    rw.push(ptr);
                } else {
                    ro.push(ptr);
                }
            }
            BarrierResource::Texture(handle) => {
                let Some(texture) = state.resources.textures.get(&handle) else {
                    continue;
                };
                let ptr = std::ptr::from_ref(mtl::as_resource(&*texture.texture)) as usize;
                if writes || texture.is_storage_image {
                    rw.push(ptr);
                } else {
                    ro.push(ptr);
                }
                rw.extend(
                    texture
                        .storage_views
                        .iter()
                        .map(|view| std::ptr::from_ref(mtl::as_resource(&**view)) as usize),
                );
            }
            // Depth attachments are render-pass ordered, not sampled.
            BarrierResource::DepthAttachment(_) => {}
        }
    }
    // A resource declared both ways must be read/write; dedupe within
    // each tier and drop read-only duplicates of read/write entries.
    rw.sort_unstable();
    rw.dedup();
    ro.sort_unstable();
    ro.dedup();
    ro.retain(|ptr| rw.binary_search(ptr).is_err());
    declare_ptrs(
        encoder,
        &rw,
        mtl::MTLResourceUsage::Read | mtl::MTLResourceUsage::Write,
    );
    declare_ptrs(encoder, &ro, mtl::MTLResourceUsage::Read);
}

#[inline]
fn accel_resource_ptr(state: &AccelState) -> usize {
    let as_ref: &mtl::AccelerationStructureRef = &state.accel;
    let res_ref: &mtl::ResourceRef = mtl::as_resource(as_ref);
    std::ptr::from_ref(res_ref) as usize
}

#[derive(Default)]
pub struct ResidencyLists {
    accel: Box<[usize]>,
}

impl ResidencyLists {
    /// Declare every accel on `encoder` (see module docs for why
    /// accels have no declared-use channel).
    ///
    /// # Safety
    /// Caller must hold a shared `MetalState` borrow (no concurrent
    /// removal can have released a backing `MTLResource`) and `self`
    /// must be current for the device.
    #[inline]
    pub(super) unsafe fn declare_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        declare_ptrs(encoder, &self.accel, mtl::MTLResourceUsage::Read);
    }
}

#[derive(Default)]
struct ResidencySets {
    accel: RefCountedSet<usize>,
    published: Option<Arc<ResidencyLists>>,
}

impl ResidencySets {
    fn snapshot(&mut self) -> Arc<ResidencyLists> {
        Arc::clone(self.published.get_or_insert_with(|| {
            Arc::new(ResidencyLists {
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
    fn on_accel_event(&self, event: &TableEvent<'_, AccelerationStructureHandle, AccelState>) {
        let mut guard = self.sets.lock_unpoisoned();
        let changed = match event {
            TableEvent::Inserted { value, .. } => guard.accel.insert(accel_resource_ptr(value)),
            TableEvent::Removed { value, .. } => guard.accel.remove(accel_resource_ptr(value)),
            TableEvent::Replaced { old, new, .. } => guard
                .accel
                .replace(Some(accel_resource_ptr(old)), Some(accel_resource_ptr(new))),
        };
        if changed {
            guard.published = None;
            drop(guard);
            self.changed.emit(&());
        }
    }
}

pub struct DeviceResidency {
    core: Arc<DeviceResidencyCore>,
    _subscription: Subscription,
}

impl DeviceResidency {
    pub(super) fn connect(
        device_handle: DeviceHandle,
        accels: &ObservableTable<AccelerationStructureHandle, AccelState, DeviceHandle>,
    ) -> Self {
        let core = Arc::new(DeviceResidencyCore {
            sets: Mutex::new(ResidencySets::default()),
            changed: Signal::new(),
        });
        let subscription = accels.connect_scoped_weak(device_handle, &core, |core, event| {
            core.on_accel_event(&event);
        });
        Self {
            core,
            _subscription: subscription,
        }
    }

    /// Current accel list, materialized at most once per batch of mutations.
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

    /// Up-to-date accel list without shared device locks in steady state.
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

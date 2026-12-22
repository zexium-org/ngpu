# Optimization plan

## Q1: Remove the backend mutex

Goldy guarded the whole backend with one large mutex (`device.inner.backend.lock()`), causing contention and poisoning. With dynamic scheduling gone, the resource table (BindlessId allocation) can use atomics (an `AtomicU32` free list) and command recording can be thread-local, so parallel encoding of video tracks and UI passes waits on no CPU lock.

Measured at planning time: 522 lock sites (mostly internal `lock_unpoisoned()`, not the backend mutex itself); the `GpuBackend` trait had 98 methods, 58 `&mut self` and 40 `&self`; Vulkan was already partly internally mutable.

Design (fixed): the trait becomes `&self` + `Send + Sync`, held as `Arc<dyn GpuBackend>`. Mutable state is confined to per-resource-kind tables inside each backend:

- Handle tables: sharded slot tables (`Vec<RwLock<Slab>>`) instead of `RwLock<HashMap>`
- Per-context state: one `Mutex` per context (uncontended)
- ID allocation: the lock-free `SlotAllocator` (Phase 0, done)

Full lock-freedom is not the goal; removing the single shared lock is. Short per-table locks are acceptable.

Rules: prefer mechanical conversion (`&mut self` to `&self`, removing `lock_unpoisoned()` by regex); hand work only on state-struct redesign; one `cargo check` per phase, fixing errors in bulk; one diff per phase.

| Phase | Work | Scope | Size |
|---|---|---|---|
| 0 | Lock-free `SlotAllocator` | shared.rs | done |
| 1 | Trait to `&self` + `Arc<dyn GpuBackend>`; mock internally mutable first | mod.rs, mock.rs, runtime.rs, api/*, resource.rs | ~90 sites |
| 2 | Vulkan state split (devices/contexts/resources/descriptors/staging), sharded `ResourceRegistry` | vulkan/* | ~100 sites |
| 3 | Same split for DX12 (registry sharding already applied; RTV/DSV slots per `LogicalDevice`) | dx12/* | ~100 sites |
| 4 | Same split for Metal | metal/* | ~110 sites |
| 5 | Remaining locks in `submission_worker`, `Owned::drop`, `Instance`; concurrency tests | submission_worker.rs, context.rs, api/surface.rs | ~40 sites |

Risks: lock-order deadlocks (fix acquisition order, document it); `Owned::drop` reentrancy (route destroys through the deferred queue); poisoning (unify on `parking_lot`); Metal/DX12 unverifiable locally (type-check only). Recommended order: 1, 2, 5, 3, 4 — Vulkan alone achieves parallel encoding.

## Q2: Slim push constants

Goldy shrank push constants from 128 to 96 bytes but kept a 64-byte reservation for fusion/routing. With fusion and tensor layouts gone, push constants carry only user `BindlessId(u32)`s and parameters; most passes fit in 16-32 bytes, staying on the fastest register path (narrow Vulkan push-constant space, costly DX12 root signatures).

## Q3: Allocators tuned for video/UI

General GPU allocators (e.g. TLSF) assume unknown lifetimes; ngpu's access patterns are known:

- Frame-linear (bump) allocator: per-frame UI vertices/instances/constants reset in bulk at frame end.
- Fixed-size ring pools for video frames: per-resolution buckets (4K, 1080p) for render targets and intermediates, avoiding VRAM fragmentation.

Implemented size-class pools: shared `src/backend/slot_heaps.rs` (`ClassKey`, equal slots, `2^n` growth, empty-block release); Vulkan `vulkan/image_heap.rs` (`VkDeviceMemory` blocks); DX12 `dx12/texture_heap.rs` (`ID3D12Heap` + `CreatePlacedResource`, for `texture::create` including render-target color; MSAA color and depth stay committed); Metal `metal/texture_class_heap.rs` (per-class `MTLHeap`, falling back to primary/overflow heaps).

## Q4: Barrier batching and placement

Goldy inserted barriers automatically; ngpu transitions explicitly at record time. Batch one encoder's resource barriers into a single API call (`vkCmdPipelineBarrier2`, DX12 barriers), and keep pass-end `StoreOp::Discard` + resolve (MRT, MSAA) in tile memory instead of round-tripping VRAM.

use super::*;

const MIN_HEAP_SIZE: u64 = 64 * 1024 * 1024;

const MIN_OVERFLOW_HEAP_SIZE: u64 = 16 * 1024 * 1024;

/// Overflow cap: beyond it allocation returns `None`; caller waits or pipelines less.
const MAX_OVERFLOW_HEAPS: usize = 16;

/// Heap size cap: larger requests indicate an upstream bug (stale estimate,
/// wraparound); fail cleanly instead of OOM. Raise if a workload needs it.
pub(in crate::backend::metal) const MAX_HEAP_SIZE: u64 = 1024 * 1024 * 1024;

/// Primary heap right-sized between frames plus on-demand overflow heaps.
/// No fragmentation concern: transient allocation is monotonic within a frame.
pub struct HeapAllocator {
    device: mtl::Device,
    primary: Heap,
    overflow: Vec<Heap>,
    high_water_mark: u64,
    primary_size: u64,
    buffer_count: u32,
}

impl HeapAllocator {
    pub const fn new(device: mtl::Device, primary: Heap, primary_size: u64) -> Self {
        Self {
            device,
            primary,
            overflow: Vec::new(),
            high_water_mark: 0,
            primary_size,
            buffer_count: 0,
        }
    }

    /// Primary, then overflow, then new overflow; `None` above [`MAX_HEAP_SIZE`].
    pub fn allocate(&mut self, size: u64, options: MTLResourceOptions) -> Option<mtl::Buffer> {
        if resource_storage_mode(options) != self.primary.storageMode() {
            return None;
        }
        if size > MAX_HEAP_SIZE {
            tracing::error!(
                "Refusing buffer allocation of {}MB (cap={}MB); this usually indicates \
                 a stale bump counter or similar upstream corruption",
                size / 1024 / 1024,
                MAX_HEAP_SIZE / 1024 / 1024,
            );
            return None;
        }
        if let Some(buf) = self
            .primary
            .newBufferWithLength_options(mtl::ns_uint(size), options)
            .map(mtl::Buffer::from)
        {
            self.buffer_count += 1;
            self.update_high_water_mark();
            return Some(buf);
        }

        if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
            tracing::info!(
                target: "ngpu::diag::alloc",
                size_mb = size / (1024 * 1024),
                primary_used_mb = mtl::u64_from_ns(self.primary.usedSize()) / (1024 * 1024),
                primary_total_mb = self.primary_size / (1024 * 1024),
                overflow_count = self.overflow.len(),
                "heap.primary_full"
            );
        }

        for (idx, heap) in self.overflow.iter().rev().enumerate() {
            if let Some(buf) = heap
                .newBufferWithLength_options(mtl::ns_uint(size), options)
                .map(mtl::Buffer::from)
            {
                if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
                    tracing::info!(
                        target: "ngpu::diag::alloc",
                        size_mb = size / (1024 * 1024),
                        heap_idx = self.overflow.len() - 1 - idx,
                        overflow_count = self.overflow.len(),
                        "heap.alloc_from_overflow"
                    );
                }
                self.buffer_count += 1;
                self.update_high_water_mark();
                return Some(buf);
            }
        }

        if self.overflow.len() >= MAX_OVERFLOW_HEAPS {
            return None;
        }

        let overflow_size = (size * 2).clamp(MIN_OVERFLOW_HEAP_SIZE, MAX_HEAP_SIZE);
        let new_heap = self.create_heap(overflow_size)?;
        tracing::info!(
            target: "ngpu::diag::alloc",
            "Created overflow buffer heap (size={}MB, overflow_count={}, request_mb={}, primary_used_mb={}/{}MB, hwm_mb={})",
            overflow_size / 1024 / 1024,
            self.overflow.len() + 1,
            size / (1024 * 1024),
            mtl::u64_from_ns(self.primary.usedSize()) / (1024 * 1024),
            self.primary_size / (1024 * 1024),
            self.high_water_mark / (1024 * 1024),
        );
        let buf = new_heap
            .newBufferWithLength_options(mtl::ns_uint(size), options)
            .map(mtl::Buffer::from);
        if buf.is_some() {
            self.overflow.push(new_heap);
            self.buffer_count += 1;
            self.update_high_water_mark();
        }
        buf
    }

    pub const fn buffer_count(&self) -> u32 {
        self.buffer_count
    }

    pub const fn overflow_count(&self) -> usize {
        self.overflow.len()
    }

    /// Peak bytes since last reset.
    pub const fn high_water_mark(&self) -> u64 {
        self.high_water_mark
    }

    pub const fn primary_size(&self) -> u64 {
        self.primary_size
    }

    pub fn use_heaps_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        // Unconditional: a count gate can skip a heap whose resources were
        // allocated before a primary-heap replacement, leaving them
        // non-resident for argument-buffer access.
        encoder.useHeap(&self.primary);
        for heap in &self.overflow {
            encoder.useHeap(heap);
        }
    }

    pub fn use_heaps_for_render(
        &self,
        encoder: &mtl::RenderCommandEncoderRef,
        stages: mtl::MTLRenderStages,
    ) {
        encoder.useHeap_stages(&self.primary, stages);
        for heap in &self.overflow {
            encoder.useHeap_stages(heap, stages);
        }
    }

    /// After a frame: grow primary to 1.5x peak (pow2) if overflow was used; drop overflow.
    pub fn reset_for_frame(&mut self) {
        if !self.overflow.is_empty() {
            let recommended_max = self.device.recommendedMaxWorkingSetSize();
            let new_size = (self.high_water_mark * 3 / 2)
                .next_power_of_two()
                .max(MIN_HEAP_SIZE)
                .min(recommended_max / 2);

            if new_size > self.primary_size
                && let Some(new_primary) = self.create_heap(new_size)
            {
                tracing::info!(
                    target: "ngpu::diag::alloc",
                    "Resized primary buffer heap: {}MB -> {}MB (high_water_mark={}MB)",
                    self.primary_size / 1024 / 1024,
                    new_size / 1024 / 1024,
                    self.high_water_mark / 1024 / 1024,
                );
                self.primary = new_primary;
                self.primary_size = new_size;
            }

            let overflow_count = self.overflow.len();
            self.overflow.clear();
            if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
                tracing::info!(
                    target: "ngpu::diag::alloc",
                    overflow_cleared = overflow_count,
                    primary_size_mb = self.primary_size / (1024 * 1024),
                    "heap.reset_for_frame"
                );
            } else {
                tracing::debug!("Cleared {} overflow buffer heaps", overflow_count);
            }
        }
        self.high_water_mark = 0;
    }

    /// Drop empty overflow heaps; no GPU idle required.
    pub fn compact_overflow(&mut self) {
        let before = self.overflow.len();
        self.overflow
            .retain(|heap| mtl::u64_from_ns(heap.usedSize()) > 0);
        let dropped = before - self.overflow.len();
        if dropped > 0 {
            if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
                tracing::info!(
                    target: "ngpu::diag::alloc",
                    freed = dropped,
                    overflow_remaining = self.overflow.len(),
                    "heap.compact"
                );
            } else {
                tracing::debug!(
                    "Compacted {} empty overflow buffer heaps ({} remaining)",
                    dropped,
                    self.overflow.len()
                );
            }
        }
    }

    /// Right-size primary (grow, or shrink past 4x). Call after old buffers are
    /// freed and GPU idle, before the next large allocation.
    pub fn ensure_primary_capacity(&mut self, min_capacity: u64) {
        let min_capacity = min_capacity.min(MAX_HEAP_SIZE);
        let recommended_max = self.device.recommendedMaxWorkingSetSize();
        let target = min_capacity
            .next_power_of_two()
            .max(MIN_HEAP_SIZE)
            .min(recommended_max / 2);

        let too_small = self.primary_size < min_capacity;
        let too_large = self.primary_size > target.saturating_mul(4);

        if (too_small || too_large)
            && let Some(new_primary) = self.create_heap(target)
        {
            tracing::info!(
                target: "ngpu::diag::alloc",
                "{} primary buffer heap: {}MB -> {}MB (requested={}MB)",
                if too_small { "Grew" } else { "Shrank" },
                self.primary_size / 1024 / 1024,
                target / 1024 / 1024,
                min_capacity / 1024 / 1024,
            );
            self.primary = new_primary;
            self.primary_size = target;
        }
    }

    fn update_high_water_mark(&mut self) {
        let mut total = mtl::u64_from_ns(self.primary.usedSize());
        for heap in &self.overflow {
            total += mtl::u64_from_ns(heap.usedSize());
        }
        self.high_water_mark = self.high_water_mark.max(total);
    }

    #[cfg(test)]
    pub fn heap_storage_mode(&self) -> mtl::MTLStorageMode {
        self.primary.storageMode()
    }

    fn create_heap(&self, size: u64) -> Option<Heap> {
        new_tracked_heap(&self.device, size, self.primary.storageMode())
    }
}

/// Size-class blocks first ([`super::super::texture_class_heap`]); fallback is the
/// primary + overflow hierarchy.
pub struct TextureHeapAllocator {
    device: mtl::Device,
    classes: super::super::texture_class_heap::TextureClassHeaps,
    primary: Heap,
    overflow: Vec<Heap>,
    /// Telemetry only; not read in production.
    #[expect(dead_code)]
    primary_size: u64,
    texture_count: u32,
}

impl TextureHeapAllocator {
    pub fn new(device: mtl::Device, primary: Heap, primary_size: u64) -> Self {
        Self {
            device,
            classes: super::super::texture_class_heap::TextureClassHeaps::default(),
            primary,
            overflow: Vec::new(),
            primary_size,
            texture_count: 0,
        }
    }

    /// Class blocks, then primary/overflow; overflow creation capped.
    pub fn allocate(&mut self, descriptor: &mtl::TextureDescriptorRef) -> Option<mtl::Texture> {
        let storage = self.primary.storageMode();
        if descriptor.storageMode() != storage {
            return None;
        }
        if let Some(tex) = self.classes.allocate(&self.device, descriptor, storage) {
            self.texture_count += 1;
            return Some(tex);
        }
        if let Some(tex) = self
            .primary
            .newTextureWithDescriptor(descriptor)
            .map(mtl::Texture::from)
        {
            self.texture_count += 1;
            return Some(tex);
        }

        for heap in self.overflow.iter().rev() {
            if let Some(tex) = heap
                .newTextureWithDescriptor(descriptor)
                .map(mtl::Texture::from)
            {
                self.texture_count += 1;
                return Some(tex);
            }
        }

        if self.overflow.len() >= MAX_OVERFLOW_HEAPS {
            return None;
        }

        let alloc_size = mtl::u64_from_ns(
            self.device
                .heapTextureSizeAndAlignWithDescriptor(descriptor)
                .size,
        );
        if alloc_size > MAX_HEAP_SIZE {
            return None;
        }
        let overflow_size = alloc_size
            .saturating_mul(2)
            .clamp(MIN_OVERFLOW_HEAP_SIZE, MAX_HEAP_SIZE)
            .max(alloc_size);
        let new_heap = self.create_heap(overflow_size)?;
        tracing::info!(
            target: "ngpu::diag::alloc",
            "Created overflow texture heap (size={}MB, overflow_count={})",
            overflow_size / 1024 / 1024,
            self.overflow.len() + 1
        );
        let tex = new_heap
            .newTextureWithDescriptor(descriptor)
            .map(mtl::Texture::from);
        if tex.is_some() {
            self.overflow.push(new_heap);
            self.texture_count += 1;
        }
        tex
    }

    /// Drop empty overflow/class heaps after GPU retirement.
    pub fn compact_overflow(&mut self) {
        let before = self.overflow.len();
        self.overflow
            .retain(|heap| mtl::u64_from_ns(heap.usedSize()) > 0);
        let dropped = before - self.overflow.len() + self.classes.compact();
        if dropped > 0 {
            tracing::debug!(
                "Compacted {} empty overflow texture heaps ({} remaining)",
                dropped,
                self.overflow.len()
            );
        }
    }

    pub const fn texture_count(&self) -> u32 {
        self.texture_count
    }

    pub const fn overflow_count(&self) -> usize {
        self.overflow.len()
    }

    pub fn use_heaps_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        encoder.useHeap(&self.primary);
        for heap in self.overflow.iter().chain(self.classes.heaps()) {
            encoder.useHeap(heap);
        }
    }

    pub fn use_heaps_for_render(
        &self,
        encoder: &mtl::RenderCommandEncoderRef,
        stages: mtl::MTLRenderStages,
    ) {
        encoder.useHeap_stages(&self.primary, stages);
        for heap in self.overflow.iter().chain(self.classes.heaps()) {
            encoder.useHeap_stages(heap, stages);
        }
    }

    #[cfg(test)]
    pub fn heap_storage_mode(&self) -> mtl::MTLStorageMode {
        self.primary.storageMode()
    }

    fn create_heap(&self, size: u64) -> Option<Heap> {
        new_tracked_heap(&self.device, size, self.primary.storageMode())
    }
}

const fn resource_storage_mode(options: MTLResourceOptions) -> mtl::MTLStorageMode {
    let bits =
        (options.bits() & mtl::MTLResourceStorageModeMask) >> mtl::MTLResourceStorageModeShift;
    if bits == mtl::MTLStorageMode::Managed.0 {
        mtl::MTLStorageMode::Managed
    } else if bits == mtl::MTLStorageMode::Private.0 {
        mtl::MTLStorageMode::Private
    } else if bits == mtl::MTLStorageMode::Memoryless.0 {
        mtl::MTLStorageMode::Memoryless
    } else {
        mtl::MTLStorageMode::Shared
    }
}

/// Tracked heap; Shared on Apple-family, Private otherwise (never Managed).
pub(in crate::backend::metal) fn new_tracked_heap(
    device: &mtl::Device,
    size: u64,
    storage: mtl::MTLStorageMode,
) -> Option<Heap> {
    let desc = mtl::MTLHeapDescriptor::new();
    desc.setSize(mtl::ns_uint(size));
    desc.setStorageMode(storage);
    desc.setCpuCacheMode(mtl::MTLCPUCacheMode::DefaultCache);
    desc.setType(mtl::MTLHeapType::Automatic);
    desc.setHazardTrackingMode(mtl::MTLHazardTrackingMode::Tracked);
    let heap = device.newHeapWithDescriptor(&desc).map(mtl::Heap::from);
    if heap.is_none() {
        tracing::warn!(size, ?storage, "newHeapWithDescriptor returned nil");
    }
    heap
}

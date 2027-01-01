use super::*;

/// Preferred overflow heap size for one request: twice the request
/// (so the next same-size allocation fits), never wrapping. A
/// request too large to double gets an exact-size heap attempt; the
/// driver decides whether either can be created.
const fn overflow_heap_size(requested: u64) -> u64 {
    match requested.checked_mul(2) {
        Some(doubled) => doubled,
        None => requested,
    }
}

/// Create an overflow heap for `requested` bytes, falling back from the
/// preferred size to the exact request when the driver refuses the
/// larger heap. Returns the heap and the size it was created with.
fn create_overflow_heap(
    device: &mtl::Device,
    storage: mtl::MTLStorageMode,
    requested: u64,
) -> Option<(Heap, u64)> {
    let preferred = overflow_heap_size(requested);
    if let Some(heap) = new_tracked_heap(device, preferred, storage) {
        return Some((heap, preferred));
    }
    if preferred > requested {
        return new_tracked_heap(device, requested, storage).map(|heap| (heap, requested));
    }
    None
}

/// Primary heap right-sized between frames plus on-demand overflow heaps.
/// No fragmentation concern: transient allocation is monotonic within a frame.
pub struct HeapAllocator {
    device: mtl::Device,
    storage: mtl::MTLStorageMode,
    /// Created lazily at the first allocation, sized from that
    /// request; no heap bytes are retained before first use.
    primary: Option<Heap>,
    overflow: Vec<Heap>,
    high_water_mark: u64,
    primary_size: u64,
    buffer_count: u32,
}

impl HeapAllocator {
    pub const fn new(device: mtl::Device, storage: mtl::MTLStorageMode) -> Self {
        Self {
            device,
            storage,
            primary: None,
            overflow: Vec::new(),
            high_water_mark: 0,
            primary_size: 0,
            buffer_count: 0,
        }
    }

    /// Primary, then overflow, then new overflow. No size or heap-count
    /// cap: whether a heap can be created is the driver's decision.
    pub fn allocate(&mut self, size: u64, options: MTLResourceOptions) -> Option<mtl::Buffer> {
        if resource_storage_mode(options) != self.storage {
            return None;
        }
        if self.primary.is_none() {
            let (heap, heap_size) = create_overflow_heap(&self.device, self.storage, size)?;
            self.primary = Some(heap);
            self.primary_size = heap_size;
        }
        if let Some(buf) = self.primary.as_ref().and_then(|primary| {
            primary
                .newBufferWithLength_options(mtl::ns_uint(size), options)
                .map(mtl::Buffer::from)
        }) {
            self.buffer_count += 1;
            self.update_high_water_mark();
            return Some(buf);
        }

        if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
            tracing::info!(
                target: "ngpu::diag::alloc",
                size_mb = size / (1024 * 1024),
                primary_used_mb = self.primary_used_bytes() / (1024 * 1024),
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

        let (new_heap, overflow_size) = create_overflow_heap(&self.device, self.storage, size)?;
        tracing::info!(
            target: "ngpu::diag::alloc",
            "Created overflow buffer heap (size={}MB, overflow_count={}, request_mb={}, primary_used_mb={}/{}MB, hwm_mb={})",
            overflow_size / 1024 / 1024,
            self.overflow.len() + 1,
            size / (1024 * 1024),
            self.primary_used_bytes() / (1024 * 1024),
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
        if let Some(primary) = &self.primary {
            encoder.useHeap(primary);
        }
        for heap in &self.overflow {
            encoder.useHeap(heap);
        }
    }

    pub fn use_heaps_for_render(
        &self,
        encoder: &mtl::RenderCommandEncoderRef,
        stages: mtl::MTLRenderStages,
    ) {
        if let Some(primary) = &self.primary {
            encoder.useHeap_stages(primary, stages);
        }
        for heap in &self.overflow {
            encoder.useHeap_stages(heap, stages);
        }
    }

    /// After a frame: grow primary to 1.5x peak (pow2) if overflow was used; drop overflow.
    pub fn reset_for_frame(&mut self) {
        if !self.overflow.is_empty() {
            let recommended_max = self.device.recommendedMaxWorkingSetSize();
            let new_size = self
                .high_water_mark
                .saturating_mul(3)
                .checked_div(2)
                .and_then(u64::checked_next_power_of_two)
                .unwrap_or(u64::MAX)
                .min(recommended_max / 2);

            if new_size > self.primary_size
                && let Some((new_primary, new_size)) =
                    create_overflow_heap(&self.device, self.storage, new_size / 2)
                        .map(|(heap, size)| (heap, size.max(new_size / 2)))
                        .filter(|(_, size)| *size > self.primary_size)
            {
                tracing::info!(
                    target: "ngpu::diag::alloc",
                    "Resized primary buffer heap: {}MB -> {}MB (high_water_mark={}MB)",
                    self.primary_size / 1024 / 1024,
                    new_size / 1024 / 1024,
                    self.high_water_mark / 1024 / 1024,
                );
                self.primary = Some(new_primary);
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
        let recommended_max = self.device.recommendedMaxWorkingSetSize();
        let target = min_capacity
            .checked_next_power_of_two()
            .unwrap_or(min_capacity)
            .min(recommended_max / 2);

        let too_small = self.primary_size < min_capacity;
        let too_large = self.primary_size > target.saturating_mul(4);

        // Preferred size first, exact request as the fallback when
        // the driver refuses the rounded-up heap.
        let created = if too_small || too_large {
            self.create_heap(target)
                .map(|heap| (heap, target))
                .or_else(|| {
                    (target != min_capacity)
                        .then(|| self.create_heap(min_capacity))
                        .flatten()
                        .map(|heap| (heap, min_capacity))
                })
        } else {
            None
        };
        if let Some((new_primary, target)) = created {
            tracing::info!(
                target: "ngpu::diag::alloc",
                "{} primary buffer heap: {}MB -> {}MB (requested={}MB)",
                if too_small { "Grew" } else { "Shrank" },
                self.primary_size / 1024 / 1024,
                target / 1024 / 1024,
                min_capacity / 1024 / 1024,
            );
            self.primary = Some(new_primary);
            self.primary_size = target;
        }
    }

    fn primary_used_bytes(&self) -> u64 {
        self.primary
            .as_ref()
            .map_or(0, |primary| mtl::u64_from_ns(primary.usedSize()))
    }

    fn update_high_water_mark(&mut self) {
        let mut total = self.primary_used_bytes();
        for heap in &self.overflow {
            total = total.saturating_add(mtl::u64_from_ns(heap.usedSize()));
        }
        self.high_water_mark = self.high_water_mark.max(total);
    }

    #[cfg(test)]
    pub fn heap_storage_mode(&self) -> mtl::MTLStorageMode {
        self.storage
    }

    fn create_heap(&self, size: u64) -> Option<Heap> {
        new_tracked_heap(&self.device, size, self.storage)
    }
}

/// Size-class blocks first ([`super::super::texture_class_heap`]); fallback is the
/// primary + overflow hierarchy.
pub struct TextureHeapAllocator {
    device: mtl::Device,
    storage: mtl::MTLStorageMode,
    classes: super::super::texture_class_heap::TextureClassHeaps,
    /// Created lazily at the first allocation that misses the size
    /// classes, sized from that request.
    primary: Option<Heap>,
    overflow: Vec<Heap>,
    /// Telemetry only; not read in production.
    #[expect(dead_code)]
    primary_size: u64,
    texture_count: u32,
}

impl TextureHeapAllocator {
    pub fn new(device: mtl::Device, storage: mtl::MTLStorageMode, retained_budget: u64) -> Self {
        Self {
            device,
            storage,
            classes: super::super::texture_class_heap::TextureClassHeaps::new(retained_budget),
            primary: None,
            overflow: Vec::new(),
            primary_size: 0,
            texture_count: 0,
        }
    }

    /// Class blocks, then primary/overflow. No size or heap-count cap:
    /// whether a heap can be created is the driver's decision.
    pub fn allocate(&mut self, descriptor: &mtl::TextureDescriptorRef) -> Option<mtl::Texture> {
        let storage = self.storage;
        if descriptor.storageMode() != storage {
            return None;
        }
        if let Some(tex) = self.classes.allocate(&self.device, descriptor, storage) {
            self.texture_count += 1;
            return Some(tex);
        }
        if self.primary.is_none() {
            let alloc_size = mtl::u64_from_ns(
                self.device
                    .heapTextureSizeAndAlignWithDescriptor(descriptor)
                    .size,
            );
            if let Some((heap, heap_size)) = create_overflow_heap(&self.device, storage, alloc_size)
            {
                self.primary = Some(heap);
                self.primary_size = heap_size;
            }
        }
        if let Some(tex) = self
            .primary
            .as_ref()
            .and_then(|primary| primary.newTextureWithDescriptor(descriptor))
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

        let alloc_size = mtl::u64_from_ns(
            self.device
                .heapTextureSizeAndAlignWithDescriptor(descriptor)
                .size,
        );
        let (new_heap, overflow_size) =
            create_overflow_heap(&self.device, self.storage, alloc_size)?;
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
        if let Some(primary) = &self.primary {
            encoder.useHeap(primary);
        }
        for heap in self.overflow.iter().chain(self.classes.heaps()) {
            encoder.useHeap(heap);
        }
    }

    pub fn use_heaps_for_render(
        &self,
        encoder: &mtl::RenderCommandEncoderRef,
        stages: mtl::MTLRenderStages,
    ) {
        if let Some(primary) = &self.primary {
            encoder.useHeap_stages(primary, stages);
        }
        for heap in self.overflow.iter().chain(self.classes.heaps()) {
            encoder.useHeap_stages(heap, stages);
        }
    }

    #[cfg(test)]
    pub fn heap_storage_mode(&self) -> mtl::MTLStorageMode {
        self.storage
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

#[cfg(test)]
mod tests {
    use super::overflow_heap_size;

    #[test]
    fn overflow_heap_size_doubles_without_wrapping() {
        assert_eq!(overflow_heap_size(1), 2);
        assert_eq!(overflow_heap_size(16 * 1024 * 1024), 32 * 1024 * 1024);
        // Above the old 1 GiB cap the preferred heap simply follows the
        // request; the driver decides whether it can be created.
        assert_eq!(
            overflow_heap_size(2 * 1024 * 1024 * 1024),
            4 * 1024 * 1024 * 1024
        );
        // Too large to double: exact size, no wrap, no panic.
        assert_eq!(overflow_heap_size(u64::MAX / 2 + 1), u64::MAX / 2 + 1);
        assert_eq!(overflow_heap_size(u64::MAX), u64::MAX);
    }
}

use super::super::super::DeviceHandle;
use super::super::mtl;
use super::super::types::{
    ARGUMENT_BUFFER_SIZE, DeletionQueue, DescriptorRegistry, HeapAllocator, LogicalDevice,
    MetalState, ResourceRegistry, TextureHeapAllocator,
};
use super::query::device_facts;
use crate::backend::metal_storage::{HeapStorage, TextureStorage};
use anyhow::{Context, Result};
use mtl::{MTLArgumentEncoder as _, MTLDevice as _};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

/// TODO(#heap-config): tune from `MTLDevice.recommendedMaxWorkingSetSize`;
/// see `MAX_HEAP_SIZE` in types.rs for the upper bound.
const INITIAL_HEAP_SIZE: u64 = 64 * 1024 * 1024;
use mtl::{MTLResourceOptions, MTLStorageMode};

/// Device of the enumerated adapter `adapter_id`, else the n-th system device, else the default.
fn select_device(state: &MetalState, adapter_id: u32) -> Result<mtl::Device> {
    state
        .adapters
        .iter()
        .find(|a| a.adapter_id == adapter_id)
        .map(|a| a.device.clone())
        .or_else(|| mtl::MTLCopyAllDevices().iter().nth(adapter_id as usize))
        .or_else(|| mtl::MTLCreateSystemDefaultDevice())
        .context("No Metal device available")
}

fn supported_facts(
    device: &mtl::Device,
) -> Result<crate::backend::metal_storage::MetalDeviceFacts> {
    let facts = device_facts(device);
    if let Some(reason) = facts.floor_rejection() {
        anyhow::bail!(
            "{reason} ({}; {facts:?}). \
             Intel and AMD Mac support is best-effort and untested on hardware.",
            device.name(),
        );
    }
    Ok(facts)
}

/// The Shared buffer is CPU staging only. Host encodes into it are not
/// ordered before later dispatches (stale GPU reads, same hazard as
/// `buffer::write`), so the GPU always reads a Private snapshot that
/// `stage_bindless_uploads` blit-copies in command-buffer order.
fn create_argument_buffers(device: &mtl::Device) -> Result<(mtl::Buffer, mtl::Buffer)> {
    let argument_buffer = device
        .newBufferWithLength_options(mtl::ns_uint(ARGUMENT_BUFFER_SIZE), mtl::staging_options())
        .map(mtl::Buffer::from)
        .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
    let argument_device = device
        .newBufferWithLength_options(
            mtl::ns_uint(ARGUMENT_BUFFER_SIZE),
            MTLResourceOptions::StorageModePrivate,
        )
        .map(mtl::Buffer::from)
        .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
    tracing::info!("Created argument buffer");
    Ok((argument_buffer, argument_device))
}

pub(in crate::backend::metal) fn create(
    state: &mut MetalState,
    adapter_id: u32,
) -> Result<DeviceHandle> {
    let device = select_device(state, adapter_id)?;

    let command_queue = device
        .newCommandQueue()
        .ok_or_else(|| anyhow::anyhow!("newCommandQueue returned nil"))?;

    let facts = supported_facts(&device)?;

    let features = facts.memory_features();
    let memory = features.plan();
    tracing::info!(
        name = %device.name().to_string(),
        family = features.family_summary(),
        unified = features.has_unified_memory,
        apple_family = features.apple_family,
        mac2 = features.mac2_family,
        heap = ?memory.heap,
        host_buffers = ?memory.host_visible_buffer,
        textures = ?memory.texture,
        traits = ?facts.traits,
        "Metal storage plan"
    );

    let (argument_buffer, argument_device) = create_argument_buffers(&device)?;

    let heap_size = INITIAL_HEAP_SIZE;
    crate::backend::metal_storage::debug_refuse_shared_resource(
        memory.discrete,
        matches!(memory.heap, HeapStorage::Shared),
        "MTLHeap",
    );
    let (heap_allocator, texture_heap) = create_heaps(&device, heap_size, memory.heap)?;

    let (argument_encoder, texture_encoder, storage_image_encoder, sampler_encoder, accel_encoder) =
        create_argument_encoders(&device)?;

    let frame_table = super::super::frame_table::MetalFrameTable::init(
        device.as_ref(),
        argument_buffer.as_ref(),
        argument_encoder.as_ref(),
    )?;

    let handle = state.devices.next_handle;
    state.devices.next_handle += 1;

    tracing::info!(
        "Created Metal device {} for adapter {} ({})",
        handle,
        adapter_id,
        device.name().to_string(),
    );

    let resource_registry = Arc::new(ResourceRegistry::new());
    let ld = Arc::new(LogicalDevice {
        device,
        command_queue,
        memory,
        heap_allocator: Mutex::new(heap_allocator),
        texture_heap: Mutex::new(texture_heap),
        argument_buffer,
        argument_device,
        argument_encoder: mtl::SyncArgumentEncoder::new(argument_encoder),
        texture_encoder: mtl::SyncArgumentEncoder::new(texture_encoder),
        storage_image_encoder: mtl::SyncArgumentEncoder::new(storage_image_encoder),
        sampler_encoder: mtl::SyncArgumentEncoder::new(sampler_encoder),
        accel_encoder: accel_encoder.map(mtl::SyncArgumentEncoder::new),
        frame_table: Mutex::new(frame_table),
        descriptors: Arc::new(Mutex::new(DescriptorRegistry::new(Arc::clone(
            &resource_registry,
        )))),
        context_waiters: Mutex::new(std::collections::HashMap::new()),
        resource_registry,
        timeline_next: Arc::new(AtomicU64::new(1)),
        timeline_scheduled_max: AtomicU64::new(0),
        retired_floor: AtomicU64::new(0),
        deletion_queue: Mutex::new(DeletionQueue::new()),
        queue_lock: Arc::new(Mutex::new(())),
        commit_order_lock: Mutex::new(()),
        submission_worker: Arc::new(crate::backend::submission_worker::SubmissionWorker::new(
            crate::backend::submission_worker::SUBMISSION_QUEUE_CAPACITY,
        )?),
        residency: super::super::residency::DeviceResidency::connect(
            handle,
            &state.resources.accels,
        ),
        device_lost: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        cb_error: Mutex::new(None),
    });

    // Slot exhaustion drains retired reclamations and retries once,
    // instead of every creation draining speculatively.
    let weak_ld = Arc::downgrade(&ld);
    let reclaim_hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if let Some(ld) = weak_ld.upgrade() {
            ld.drain_slot_reclamations();
        }
    });
    ld.resource_registry.set_reclaim_hook(&reclaim_hook);
    super::super::frame_table::init_device(ld.as_ref());
    state.devices.logical.insert(handle, ld);

    Ok(handle)
}

const fn heap_mtl_storage(storage: HeapStorage) -> MTLStorageMode {
    match storage {
        HeapStorage::Shared => MTLStorageMode::Shared,
        HeapStorage::Private => MTLStorageMode::Private,
    }
}

pub(in crate::backend::metal) const fn texture_mtl_storage(
    storage: TextureStorage,
) -> MTLStorageMode {
    match storage {
        TextureStorage::Shared => MTLStorageMode::Shared,
        TextureStorage::Private => MTLStorageMode::Private,
    }
}

/// Both heaps are tracked: untracked broke frame pipelining, and its explicit
/// synchronisation costs more than implicit hazard tracking here.
fn create_heaps(
    device: &mtl::Device,
    heap_size: u64,
    storage: HeapStorage,
) -> Result<(HeapAllocator, TextureHeapAllocator)> {
    let mode = heap_mtl_storage(storage);
    tracing::info!("Creating buffer heap allocator ({:?})...", mode);
    let buffer_heap = super::super::types::new_tracked_heap(device, heap_size, mode)
        .context("failed to create the buffer heap")?;
    let heap_allocator = HeapAllocator::new(device.clone(), buffer_heap, heap_size);
    tracing::info!(
        "Created buffer heap allocator (primary={}MB)",
        heap_size / 1024 / 1024
    );

    tracing::info!("Creating texture heap ({:?})...", mode);
    let texture_heap_raw = super::super::types::new_tracked_heap(device, heap_size, mode)
        .context("failed to create the texture heap")?;
    let texture_heap = TextureHeapAllocator::new(device.clone(), texture_heap_raw, heap_size);
    tracing::info!("Created texture heap (size={}MB)", heap_size / 1024 / 1024);

    Ok((heap_allocator, texture_heap))
}

pub(in crate::backend::metal) fn create_argument_encoders(
    device: &mtl::Device,
) -> Result<(
    mtl::ArgumentEncoder,
    mtl::ArgumentEncoder,
    mtl::ArgumentEncoder,
    mtl::ArgumentEncoder,
    Option<mtl::ArgumentEncoder>,
)> {
    let buffer_arg_desc = mtl::MTLArgumentDescriptor::new();
    buffer_arg_desc.setIndex(0);
    buffer_arg_desc.setDataType(mtl::MTLDataType::Pointer);
    buffer_arg_desc.setAccess(mtl::MTLBindingAccess::ReadWrite);
    let argument_encoder = device
        .newArgumentEncoderWithArguments(&mtl::NSArray::from_retained_slice(&[buffer_arg_desc]))
        .map(mtl::ArgumentEncoder::from)
        .ok_or_else(|| anyhow::anyhow!("newArgumentEncoderWithArguments returned nil"))?;
    tracing::info!(
        "Created buffer ArgumentEncoder (encoded_length={})",
        mtl::u64_from_ns(argument_encoder.encodedLength())
    );

    let texture_arg_desc = mtl::MTLArgumentDescriptor::new();
    texture_arg_desc.setIndex(0);
    texture_arg_desc.setDataType(mtl::MTLDataType::Texture);
    texture_arg_desc.setTextureType(mtl::MTLTextureType::Type2D);
    texture_arg_desc.setAccess(mtl::MTLBindingAccess::ReadOnly);
    let texture_encoder = device
        .newArgumentEncoderWithArguments(&mtl::NSArray::from_retained_slice(&[texture_arg_desc]))
        .map(mtl::ArgumentEncoder::from)
        .ok_or_else(|| anyhow::anyhow!("newArgumentEncoderWithArguments returned nil"))?;
    tracing::info!(
        "Created texture ArgumentEncoder (encoded_length={})",
        mtl::u64_from_ns(texture_encoder.encodedLength())
    );

    let storage_image_arg_desc = mtl::MTLArgumentDescriptor::new();
    storage_image_arg_desc.setIndex(0);
    storage_image_arg_desc.setDataType(mtl::MTLDataType::Texture);
    storage_image_arg_desc.setTextureType(mtl::MTLTextureType::Type2D);
    storage_image_arg_desc.setAccess(mtl::MTLBindingAccess::ReadWrite);
    let storage_image_encoder = device
        .newArgumentEncoderWithArguments(&mtl::NSArray::from_retained_slice(&[
            storage_image_arg_desc,
        ]))
        .map(mtl::ArgumentEncoder::from)
        .ok_or_else(|| anyhow::anyhow!("newArgumentEncoderWithArguments returned nil"))?;
    tracing::info!(
        "Created storage image ArgumentEncoder (encoded_length={})",
        mtl::u64_from_ns(storage_image_encoder.encodedLength())
    );

    let sampler_arg_desc = mtl::MTLArgumentDescriptor::new();
    sampler_arg_desc.setIndex(0);
    sampler_arg_desc.setDataType(mtl::MTLDataType::Sampler);
    sampler_arg_desc.setAccess(mtl::MTLBindingAccess::ReadOnly);
    let sampler_encoder = device
        .newArgumentEncoderWithArguments(&mtl::NSArray::from_retained_slice(&[sampler_arg_desc]))
        .map(mtl::ArgumentEncoder::from)
        .ok_or_else(|| anyhow::anyhow!("newArgumentEncoderWithArguments returned nil"))?;
    let sampler_stride = mtl::u64_from_ns(sampler_encoder.encodedLength());
    tracing::info!(
        "Created sampler ArgumentEncoder (encoded_length={})",
        sampler_stride
    );
    require_encoder_stride("buffer", mtl::u64_from_ns(argument_encoder.encodedLength()))?;
    require_encoder_stride("texture", mtl::u64_from_ns(texture_encoder.encodedLength()))?;
    require_encoder_stride(
        "storage image",
        mtl::u64_from_ns(storage_image_encoder.encodedLength()),
    )?;
    require_encoder_stride("sampler", sampler_stride)?;

    let accel_encoder = if device.supportsRaytracing() {
        let accel_arg_desc = mtl::MTLArgumentDescriptor::new();
        accel_arg_desc.setIndex(0);
        accel_arg_desc.setDataType(mtl::MTLDataType::InstanceAccelerationStructure);
        accel_arg_desc.setAccess(mtl::MTLBindingAccess::ReadOnly);
        let accel_encoder = device
            .newArgumentEncoderWithArguments(&mtl::NSArray::from_retained_slice(&[accel_arg_desc]))
            .map(mtl::ArgumentEncoder::from)
            .ok_or_else(|| anyhow::anyhow!("newArgumentEncoderWithArguments returned nil"))?;
        require_encoder_stride(
            "acceleration structure",
            mtl::u64_from_ns(accel_encoder.encodedLength()),
        )?;
        tracing::info!(
            "Created accel ArgumentEncoder (encoded_length={})",
            mtl::u64_from_ns(accel_encoder.encodedLength())
        );
        Some(accel_encoder)
    } else {
        tracing::info!("Skipping accel ArgumentEncoder (device has no ray tracing)");
        None
    };

    Ok((
        argument_encoder,
        texture_encoder,
        storage_image_encoder,
        sampler_encoder,
        accel_encoder,
    ))
}

fn require_encoder_stride(name: &str, encoded_length: u64) -> Result<()> {
    anyhow::ensure!(
        encoded_length == 8,
        "Metal {name} argument encoder reported encoded_length={encoded_length}, expected 8. \
         ARGUMENT_BUFFER_SIZE assumes an 8-byte stride (macOS 13+ C-layout argument buffers)."
    );
    Ok(())
}

//! Buffer management logic.

use super::sparse;
use super::types::{self, BufferState, BufferStateFlags, SharedBufferTable};
use super::utils::{find_memory_type, with_buffer_sharing};
use super::{BufferHandle, DeviceHandle};
use crate::backend::BufferKind;
use crate::backend::vulkan::sys;
use crate::handle_map::HandleMapExt;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::BufferFlags;
use anyhow::{Context, Result};

use std::collections::HashMap;

fn apply_accel_input_usage(vk_usage: &mut sys::BufferUsage, flags: BufferFlags) {
    if flags.contains(BufferFlags::ACCEL_INPUT) {
        *vk_usage |= sys::BufferUsage::SHADER_DEVICE_ADDRESS
            | sys::BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
}

fn allocate_buffer_memory(
    logical_device: &types::LogicalDevice,
    mem_requirements: sys::VkMemoryRequirements,
    memory_type: u32,
    device_address: bool,
) -> Result<sys::DeviceMemory> {
    let mut bda = sys::vk_struct!(sys::VkMemoryAllocateFlagsInfo {
        flags: sys::MemoryAllocate::DEVICE_ADDRESS.bits()
    });
    let alloc_info = sys::chain!(sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_requirements.size,
        memoryTypeIndex: memory_type
    }));
    let alloc_info = if device_address {
        alloc_info.push(&mut bda)
    } else {
        alloc_info
    };
    Ok(unsafe { logical_device.device.allocate_memory(&alloc_info) }?)
}

/// Submit a one-shot vkCmdCopyBuffer between two buffers and wait for completion.
fn submit_copy(
    device: &types::LogicalDevice,
    src: sys::Buffer,
    dst: sys::Buffer,
    src_offset: u64,
    dst_offset: u64,
    size: u64,
) -> Result<()> {
    let cmd = device.acquire_device_cmd_buffer()?;
    let cmd_buffers = [cmd];

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });

    let region = sys::vk_plain!(sys::VkBufferCopy {
        srcOffset: src_offset,
        dstOffset: dst_offset,
        size: size
    });

    unsafe {
        device.device.begin_command_buffer(cmd, &begin_info)?;
        device
            .device
            .cmd_copy_buffer(cmd, src, dst, std::slice::from_ref(&region));

        let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
            srcStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
            srcAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits(),
            dstStageMask: (sys::PipelineStageFlags2::COMPUTE_SHADER
                | sys::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT)
                .bits(),
            dstAccessMask: (sys::AccessFlags2::SHADER_READ
                | sys::AccessFlags2::SHADER_WRITE
                | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ)
                .bits()
        });
        let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
            memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
            pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
        });
        device.device.cmd_pipeline_barrier2(cmd, &dep_info)?;

        device.device.end_command_buffer(cmd)?;

        let submit_info = sys::vk_struct!(sys::VkSubmitInfo {
            commandBufferCount: sys::slice_len(&cmd_buffers),
            pCommandBuffers: sys::slice_ptr(&cmd_buffers).cast()
        });
        device.synchronized_queue_submit(&[submit_info], sys::Fence::NULL)?;
        device.synchronized_queue_wait_idle()?;
        device.recycle_device_cmd_buffer(cmd);
    }

    Ok(())
}

/// `BufferKind` と論理サイズから Vulkan 使用フラグと storage 判定を導出する。
fn usage_for_kind(
    access: BufferKind,
    logical_size: u64,
    flags: BufferFlags,
) -> (sys::BufferUsage, bool) {
    let mut usage = sys::BufferUsage::TRANSFER_SRC | sys::BufferUsage::TRANSFER_DST;
    let is_storage = match access {
        BufferKind::Scattered => {
            usage |= sys::BufferUsage::STORAGE_BUFFER
                | sys::BufferUsage::VERTEX_BUFFER
                | sys::BufferUsage::INDEX_BUFFER;
            if logical_size >= 12 {
                usage |= sys::BufferUsage::INDIRECT_BUFFER;
            }
            true
        }
        BufferKind::Broadcast => {
            usage |= sys::BufferUsage::UNIFORM_BUFFER;
            false
        }
    };
    apply_accel_input_usage(&mut usage, flags);
    (usage, is_storage)
}

/// CPU アクセスフラグと buffer 種別の組み合わせを検証する。
fn validate_cpu_flags(flags: BufferFlags, is_storage: bool) -> Result<()> {
    let readable = flags.contains(BufferFlags::CPU_READABLE);
    let writable = flags.contains(BufferFlags::CPU_WRITABLE);
    if readable && !is_storage {
        anyhow::bail!(
            "BufferFlags::CPU_READABLE is only valid for BufferKind::Scattered (storage) buffers"
        );
    }
    if writable && !is_storage {
        anyhow::bail!(
            "BufferFlags::CPU_WRITABLE is only valid for BufferKind::Scattered (storage) buffers"
        );
    }
    if writable && (readable || flags.contains(BufferFlags::GPU_ONLY)) {
        anyhow::bail!("BufferFlags::CPU_WRITABLE cannot be combined with CPU_READABLE or GPU_ONLY");
    }
    Ok(())
}

/// bindless ディスクリプタセットへ buffer を書き込む。
fn write_bindless_buffer(
    ld: &types::LogicalDevice,
    descriptor_set: sys::DescriptorSet,
    buffer: sys::Buffer,
    index: u32,
    is_storage: bool,
    logical_size: u64,
) {
    let info = sys::vk_plain!(sys::VkDescriptorBufferInfo {
        buffer: buffer.raw(),
        offset: 0,
        range: descriptor_range(ld, is_storage, logical_size)
    });
    let (binding, descriptor_type) = if is_storage {
        (
            types::bindless_bindings::STORAGE_BUFFERS,
            sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
        )
    } else {
        (
            types::bindless_bindings::UNIFORM_BUFFERS,
            sys::VkDescriptorType::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        )
    };
    let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
        dstSet: descriptor_set.raw(),
        dstBinding: binding,
        dstArrayElement: index,
        descriptorType: descriptor_type,
        descriptorCount: sys::slice_len(std::slice::from_ref(&info)),
        pBufferInfo: sys::slice_ptr(std::slice::from_ref(&info))
    });
    unsafe {
        ld.device
            .update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// `VkBuffer` を生成し、要件に合うメモリを確保して束縛する。
/// 失敗時は `Oversubscribed` シグナルを発行する（メモリ確保失敗のみ）。
fn create_bound_buffer(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    allocation_size: u64,
    usage: sys::BufferUsage,
    is_storage: bool,
    cpu_accessible: bool,
    accel_input: bool,
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let qf = ld.concurrent_queue_families();
    let buffer_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: allocation_size,
            usage: usage.bits()
        }),
        qf.as_ref(),
    );
    let buffer =
        unsafe { ld.device.create_buffer(&buffer_info) }.context("Failed to create buffer")?;
    let mem_requirements = unsafe { ld.device.get_buffer_memory_requirements(buffer) };

    let desired_flags = if is_storage && !cpu_accessible {
        sys::MemoryProperty::DEVICE_LOCAL
    } else {
        sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT
    };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_requirements.memoryTypeBits,
        desired_flags,
    )
    .context("Failed to find suitable memory type")?;
    let memory = allocate_buffer_memory(ld, mem_requirements, memory_type, accel_input)
        .inspect_err(|_e| {
            crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                reason: crate::signal::OversubscribedReason::BufferHeap,
                size_hint: mem_requirements.size,
            });
        })
        .context("Failed to allocate buffer memory")?;
    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
        .context("Failed to bind buffer memory")?;
    Ok((buffer, memory))
}

/// Create a buffer with the given size and access pattern.
#[expect(clippy::too_many_arguments)]
pub(super) fn create(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    instance: &sys::Instance,
    device_handle: DeviceHandle,
    logical_size: u64,
    allocation_size: u64,
    access: BufferKind,
    element_stride: Option<u32>,
    flags: BufferFlags,
) -> Result<BufferHandle> {
    assert!(logical_size <= allocation_size);
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let (vk_usage, is_storage) = usage_for_kind(access, logical_size, flags);
    let cpu_readable = flags.contains(BufferFlags::CPU_READABLE);
    let cpu_writable = flags.contains(BufferFlags::CPU_WRITABLE);
    validate_cpu_flags(flags, is_storage)?;

    let bindless_descriptor_set = logical_device.bindless_descriptor_set;

    let (buffer, memory) = create_bound_buffer(
        instance,
        logical_device,
        allocation_size,
        vk_usage,
        is_storage,
        cpu_readable || cpu_writable,
        flags.contains(BufferFlags::ACCEL_INPUT),
    )?;

    let (staging_buffer, staging_memory) = (None, None);

    let host_mapped: Option<usize> = if (cpu_readable || cpu_writable) && is_storage {
        let device = devices
            .get(&device_handle)
            .context("Buffer's device is invalid for host map")?;
        let ptr = unsafe { device.map_memory2(memory, 0, allocation_size) }
            .context("Failed to map CPU_READABLE buffer memory")?;
        let p = ptr.cast::<u8>();
        if p.is_null() {
            anyhow::bail!("map_memory2 returned null for CPU_READABLE buffer");
        }
        Some(p as usize)
    } else {
        None
    };

    let handle = buffers.write_unpoisoned().alloc_handle();

    let bindless_index = {
        let logical_device = devices.require(&device_handle)?;
        let index = logical_device
            .descriptors
            .lock_unpoisoned()
            .resource_registry
            .register_buffer(handle, is_storage);

        if let Some(descriptor_set) = bindless_descriptor_set {
            write_bindless_buffer(
                logical_device,
                descriptor_set,
                buffer,
                index,
                is_storage,
                logical_size,
            );
            tracing::trace!(
                "Registered buffer {} at bindless index {} (storage={})",
                handle,
                index,
                is_storage
            );
        }

        Some(index)
    };

    buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            buffer,
            memory,
            size: logical_size,
            allocation_size,
            bindless_index,
            state: BufferStateFlags::owned(is_storage),
            element_stride,
            staging_buffer,
            staging_memory,
            host_mapped,
            flags,
            sparse_block_size: 0,
            sparse_pages: Vec::new(),
            texture_copy_footprint: None,
        },
    );

    Ok(handle)
}

/// Destroy a buffer, queueing both the Vk resources and the bindless descriptor
/// index for deferred deletion after in-flight GPU work completes.
/// For views, only the descriptor index is deferred — the underlying VkBuffer/memory
/// belongs to the parent and is not freed.
pub(super) fn destroy(state: &super::types::VulkanState, buffer_handle: BufferHandle) {
    let buffer = {
        let mut buffers = state.buffers.write_unpoisoned();
        buffers.entries.remove(&buffer_handle)
    };
    let Some(buffer) = buffer else {
        return;
    };
    if let Some(device) = state.devices.get(&buffer.device_handle) {
        let ctx_h = super::context::destroy_attribution_context(state, buffer.device_handle);
        let base = super::context::reclamation_requirements(state, buffer.device_handle, ctx_h);
        let requirements = {
            let registry = device.descriptors.lock_unpoisoned();
            registry.bindless_retirement_requirements_for_buffer(buffer_handle, base)
        };

        if buffer.state.contains(BufferStateFlags::VIEW) {
            let deletion = types::PendingDeletion::BufferView { buffer_handle };
            queue_pending_deletion(device, requirements, deletion);
            return;
        }

        if buffer
            .state
            .contains(BufferStateFlags::TRANSIENT_HEAP_SUBALLOC)
        {
            device
                .descriptors
                .lock_unpoisoned()
                .reclaim_buffer_slots(buffer_handle);
            unsafe {
                device.device.destroy_buffer(buffer.buffer);
            }
            return;
        }
        if buffer.host_mapped.is_some()
            && !buffer.state.contains(BufferStateFlags::SPARSE)
            && let Err(e) = unsafe { device.unmap_memory2(buffer.memory) }
        {
            tracing::warn!(
                ?e,
                "unmap_memory2 failed for CPU_READABLE buffer on destroy"
            );
        }
        let sparse_teardown = if buffer.state.contains(BufferStateFlags::SPARSE) {
            Some(types::SparseBufferTeardown {
                allocation_size: buffer.allocation_size,
                block_size: buffer.sparse_block_size,
                binds: sparse::collect_sparse_binds_for_teardown(
                    buffer.sparse_block_size,
                    &buffer.sparse_pages,
                ),
            })
        } else {
            None
        };
        let deletion = types::PendingDeletion::Buffer {
            buffer_handle,
            buffer: buffer.buffer,
            memory: if buffer.state.contains(BufferStateFlags::SPARSE) {
                sys::DeviceMemory::NULL
            } else {
                buffer.memory
            },
            staging_buffer: buffer.staging_buffer,
            staging_memory: buffer.staging_memory,
            sparse_teardown,
        };
        queue_pending_deletion(device, requirements, deletion);
    }
}

/// Queue bindless-tracked buffer/view teardown on the device-level requirement-gated queue.
fn queue_pending_deletion(
    device: &types::SharedLogicalDevice,
    requirements: Vec<(super::ContextHandle, u64)>,
    deletion: types::PendingDeletion,
) {
    device
        .deletion_queue
        .lock_unpoisoned()
        .queue(requirements, deletion);
}

/// The range of a descriptor over `bytes` of a buffer. A storage descriptor stops at
/// the device's storage binding range; the rest of a larger buffer binds through windows.
fn descriptor_range(device: &types::LogicalDevice, is_storage: bool, bytes: u64) -> u64 {
    let bytes = bytes.max(1);
    if is_storage {
        bytes.min(
            device
                .storage_binding_range
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    } else {
        bytes
    }
}

/// Lazily create the `HOST_VISIBLE` staging buffer for a `DEVICE_LOCAL` storage buffer.
pub(super) fn ensure_staging(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
) -> Result<()> {
    let (size, device_handle, needs_staging) = buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .map(|buffer| {
            let needs = buffer.state.contains(BufferStateFlags::STORAGE)
                && buffer.staging_buffer.is_none()
                && !buffer.flags.contains(BufferFlags::CPU_READABLE);
            (buffer.size, buffer.device_handle, needs)
        })
        .context("Invalid buffer handle")?;
    if !needs_staging {
        return Ok(());
    }

    let device = devices
        .get(&device_handle)
        .context("Buffer's device is invalid")?;

    let staging_usage = sys::BufferUsage::TRANSFER_SRC | sys::BufferUsage::TRANSFER_DST;
    let qf = device.concurrent_queue_families();
    let staging_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: staging_usage.bits()
        }),
        qf.as_ref(),
    );

    let stg_buf = unsafe { device.device.create_buffer(&staging_info) }
        .context("Failed to create staging buffer")?;

    let stg_reqs = unsafe { device.device.get_buffer_memory_requirements(stg_buf) };

    let stg_mem_type = find_memory_type(
        instance,
        device.physical_device,
        stg_reqs.memoryTypeBits,
        sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
    )
    .context("Failed to find HOST_VISIBLE memory type for staging buffer")?;

    let stg_alloc = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: stg_reqs.size,
        memoryTypeIndex: stg_mem_type
    });

    let stg_mem = unsafe { device.device.allocate_memory(&stg_alloc) }
        .context("Failed to allocate staging buffer memory")?;

    unsafe { device.device.bind_buffer_memory(stg_buf, stg_mem, 0) }
        .context("Failed to bind staging buffer memory")?;

    let mut buffers_write = buffers.write_unpoisoned();
    let buf = buffers_write.entries.require_mut(&buffer_handle)?;
    buf.staging_buffer = Some(stg_buf);
    buf.staging_memory = Some(stg_mem);
    drop(buffers_write);
    Ok(())
}

/// View tightly packed bytes in a CPU-writable storage buffer's host mapping.
pub(super) fn cpu_writable_flat_slice(
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
    offset: u64,
    len: usize,
) -> Result<&[u8]> {
    let (host_mapped, size, flags) = buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .map(|buffer| (buffer.host_mapped, buffer.size, buffer.flags))
        .context("cpu_writable_flat_slice: invalid buffer handle")?;
    if !flags.contains(BufferFlags::CPU_WRITABLE) {
        anyhow::bail!("cpu_writable_flat_slice: buffer is not CPU_WRITABLE");
    }
    if offset + len as u64 > size {
        anyhow::bail!("cpu_writable_flat_slice: slice exceeds buffer bounds");
    }
    let host_mapped = host_mapped.context("cpu_writable_flat_slice: missing host mapping")?;
    Ok(unsafe {
        std::slice::from_raw_parts(
            (host_mapped as *const u8).add(usize::try_from(offset)?),
            len,
        )
    })
}

/// Write data to a buffer at the specified offset.
///
/// For `DEVICE_LOCAL` storage buffers, lazily creates a staging buffer then
/// copies via GPU. For `HOST_VISIBLE` uniform buffers, maps directly.
pub(super) fn write(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }

    let (size, host_mapped) = buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .map(|buffer| (buffer.size, buffer.host_mapped))
        .context("Invalid buffer handle")?;
    if offset + data.len() as u64 > size {
        anyhow::bail!("Write would exceed buffer bounds");
    }
    if let Some(base) = host_mapped {
        let p = base as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                p.add(usize::try_from(offset)?),
                data.len(),
            );
        }
        return Ok(());
    }
    ensure_staging(instance, devices, buffers, buffer_handle)?;

    let buffers_guard = buffers.read_unpoisoned();
    let buffer = buffers_guard
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;

    let device = devices
        .get(&buffer.device_handle)
        .context("Buffer's device is invalid")?;

    if let (Some(stg_buf), Some(stg_mem)) = (buffer.staging_buffer, buffer.staging_memory) {
        unsafe {
            let ptr = device
                .map_memory2(stg_mem, offset, data.len() as u64)
                .context("Failed to map staging buffer")?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            device
                .unmap_memory2(stg_mem)
                .context("Failed to unmap staging buffer")?;
        }

        submit_copy(
            device,
            stg_buf,
            buffer.buffer,
            offset,
            offset,
            data.len() as u64,
        )?;
    } else {
        unsafe {
            let ptr = device
                .map_memory2(buffer.memory, offset, data.len() as u64)
                .context("Failed to map buffer memory")?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            device
                .unmap_memory2(buffer.memory)
                .context("Failed to unmap buffer memory")?;
        }
    }

    drop(buffers_guard);
    Ok(())
}

/// Get the bindless descriptor index for a buffer, if any.
pub(super) fn bindless_index(
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
) -> Option<u32> {
    buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .and_then(|b| b.bindless_index)
}

/// Allocate a persistently mapped host-visible staging buffer for withdraw staging.
pub(super) fn alloc_readback_buffer(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    device_handle: DeviceHandle,
    size: u64,
) -> Result<BufferHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let qf = logical_device.concurrent_queue_families();
    let buffer_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: sys::BufferUsage::TRANSFER_DST.bits()
        }),
        qf.as_ref(),
    );
    let buffer = unsafe { logical_device.device.create_buffer(&buffer_info) }
        .context("Failed to create readback buffer")?;
    let mem_requirements = unsafe { logical_device.device.get_buffer_memory_requirements(buffer) };
    let desired_flags = sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT;
    let memory_type = find_memory_type(
        instance,
        logical_device.physical_device,
        mem_requirements.memoryTypeBits,
        desired_flags,
    )
    .context("Failed to find readback memory type")?;
    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_requirements.size,
        memoryTypeIndex: memory_type
    });
    let memory = unsafe { logical_device.device.allocate_memory(&alloc_info) }
        .context("Failed to allocate readback buffer memory")?;
    unsafe { logical_device.device.bind_buffer_memory(buffer, memory, 0) }
        .context("Failed to bind readback buffer memory")?;
    let ptr = unsafe { logical_device.map_memory2(memory, 0, size) }
        .context("Failed to map withdraw staging buffer")?;
    let host_mapped = Some(ptr as usize);

    let handle = buffers.write_unpoisoned().alloc_handle();
    buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            buffer,
            memory,
            size,
            allocation_size: size,
            bindless_index: None,
            state: BufferStateFlags::WITHDRAW_STAGING,
            element_stride: None,
            staging_buffer: None,
            staging_memory: None,
            host_mapped,
            flags: BufferFlags::empty(),
            sparse_block_size: 0,
            sparse_pages: Vec::new(),
            texture_copy_footprint: None,
        },
    );
    Ok(handle)
}

pub(super) fn query_texture_copy_footprint(
    width: u32,
    height: u32,
    format: crate::types::TextureFormat,
) -> crate::backend::TextureCopyFootprint {
    let row_pitch = width.saturating_mul(format.bytes_per_pixel());
    let logical_bytes = u64::from(row_pitch) * u64::from(height);
    crate::backend::TextureCopyFootprint {
        width,
        height,
        format,
        logical_bytes,
        staging_bytes: logical_bytes,
        row_pitch,
        footprint_offset: 0,
        mip_level: 0,
    }
}

pub(super) fn alloc_texture_readback_staging(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    device_handle: DeviceHandle,
    layout: crate::backend::TextureCopyFootprint,
) -> Result<BufferHandle> {
    let handle = alloc_readback_buffer(
        instance,
        devices,
        buffers,
        device_handle,
        layout.staging_bytes,
    )?;
    if let Some(buf) = buffers.write_unpoisoned().entries.get_mut(&handle) {
        buf.texture_copy_footprint = Some(layout);
    }
    Ok(handle)
}

pub(super) fn read_texture_readback_staging(
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
    layout: crate::backend::TextureCopyFootprint,
    output: &mut [u8],
) -> Result<()> {
    if output.len() as u64 != layout.logical_bytes {
        anyhow::bail!("read_texture_readback_staging size mismatch");
    }
    let buffers_guard = buffers.read_unpoisoned();
    let buffer = buffers_guard
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;
    if !buffer.state.contains(BufferStateFlags::WITHDRAW_STAGING) {
        anyhow::bail!("read_texture_readback_staging requires a withdraw staging buffer");
    }
    let base = buffer
        .host_mapped
        .context("texture withdraw staging buffer not mapped")?;
    let row_bytes = layout.tight_row_bytes() as usize;
    let pitch = layout.row_pitch as usize;
    let p = base as *const u8;
    for row in 0..layout.height as usize {
        let src_offset = usize::try_from(layout.footprint_offset)? + row * pitch;
        let dst_offset = row * row_bytes;
        unsafe {
            std::ptr::copy_nonoverlapping(
                p.add(src_offset),
                output.as_mut_ptr().add(dst_offset),
                row_bytes,
            );
        }
    }
    drop(buffers_guard);
    Ok(())
}

/// Read bytes from a withdraw staging staging buffer.
pub(super) fn read_readback_buffer(
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
    output: &mut [u8],
) -> Result<()> {
    let buffers_guard = buffers.read_unpoisoned();
    let buffer = buffers_guard
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;
    if !buffer.state.contains(BufferStateFlags::WITHDRAW_STAGING) {
        anyhow::bail!("read_readback_buffer requires a withdraw staging buffer");
    }
    let base = buffer
        .host_mapped
        .context("withdraw staging buffer not mapped")?;
    if output.len() as u64 > buffer.size {
        anyhow::bail!("read_readback_buffer would exceed buffer bounds");
    }
    unsafe {
        std::ptr::copy_nonoverlapping(base as *const u8, output.as_mut_ptr(), output.len());
    }
    drop(buffers_guard);
    Ok(())
}

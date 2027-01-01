//! Handle vocabulary over `objc2-metal`: `Foo` owned/retained, `FooRef` borrowed.

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::Mutex;

pub use objc2_foundation::{NSArray, NSRange, NSString, NSUInteger, NSURL};
pub use objc2_metal::*;

pub type AccelerationStructure = Shared<ProtocolObject<dyn MTLAccelerationStructure>>;
pub type AccelerationStructureCommandEncoderRef =
    ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>;
pub type AccelerationStructureDescriptor = Retained<MTLAccelerationStructureDescriptor>;
pub type AccelerationStructureGeometryDescriptor =
    Retained<MTLAccelerationStructureGeometryDescriptor>;
pub type AccelerationStructureRef = ProtocolObject<dyn MTLAccelerationStructure>;
pub type ArgumentEncoder = Exclusive<ProtocolObject<dyn MTLArgumentEncoder>>;
pub type ArgumentEncoderRef = ProtocolObject<dyn MTLArgumentEncoder>;
pub type BlitCommandEncoderRef = ProtocolObject<dyn MTLBlitCommandEncoder>;
pub type Buffer = Shared<ProtocolObject<dyn MTLBuffer>>;
pub type BufferRef = ProtocolObject<dyn MTLBuffer>;
pub type CommandBuffer = Exclusive<ProtocolObject<dyn MTLCommandBuffer>>;
pub type CommandBufferRef = ProtocolObject<dyn MTLCommandBuffer>;
pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
pub type CommandQueueRef = ProtocolObject<dyn MTLCommandQueue>;
pub type CompileOptions = Retained<MTLCompileOptions>;
pub type BlitCommandEncoder = Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>;
pub type ComputeCommandEncoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
pub type ComputeCommandEncoderRef = ProtocolObject<dyn MTLComputeCommandEncoder>;
pub type ComputePassDescriptor = Retained<MTLComputePassDescriptor>;
pub type ComputePassDescriptorRef = MTLComputePassDescriptor;
pub type ComputePipelineState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type CounterSampleBuffer = Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>;
pub type CounterSampleBufferRef = ProtocolObject<dyn MTLCounterSampleBuffer>;
pub type DepthStencilState = Retained<ProtocolObject<dyn MTLDepthStencilState>>;
pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type DeviceRef = ProtocolObject<dyn MTLDevice>;
pub type DrawableRef = ProtocolObject<dyn MTLDrawable>;
pub type Function = Retained<ProtocolObject<dyn MTLFunction>>;
pub type Heap = Shared<ProtocolObject<dyn MTLHeap>>;
pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
pub type PrimitiveAccelerationStructureDescriptor =
    Retained<MTLPrimitiveAccelerationStructureDescriptor>;
pub type RenderCommandEncoderRef = ProtocolObject<dyn MTLRenderCommandEncoder>;
pub type RenderPassDescriptor = Retained<MTLRenderPassDescriptor>;
pub type RenderPipelineColorAttachmentDescriptorArrayRef =
    MTLRenderPipelineColorAttachmentDescriptorArray;
pub type RenderPipelineState = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
pub type ResourceRef = ProtocolObject<dyn MTLResource>;
pub type SamplerState = Retained<ProtocolObject<dyn MTLSamplerState>>;
pub type SamplerStateRef = ProtocolObject<dyn MTLSamplerState>;
pub type SharedEvent = Retained<ProtocolObject<dyn MTLSharedEvent>>;
pub type Texture = Shared<ProtocolObject<dyn MTLTexture>>;
pub type TextureDescriptorRef = MTLTextureDescriptor;
pub type TextureRef = ProtocolObject<dyn MTLTexture>;
pub type VertexDescriptor = Retained<MTLVertexDescriptor>;

mod sealed {
    use super::{
        MTLAccelerationStructure, MTLArgumentEncoder, MTLBuffer, MTLCommandBuffer, MTLHeap,
        MTLTexture, ProtocolObject,
    };

    pub trait Sealed {}

    impl Sealed for ProtocolObject<dyn MTLBuffer> {}
    impl Sealed for ProtocolObject<dyn MTLTexture> {}
    impl Sealed for ProtocolObject<dyn MTLAccelerationStructure> {}
    impl Sealed for ProtocolObject<dyn MTLHeap> {}
    impl Sealed for ProtocolObject<dyn MTLCommandBuffer> {}
    impl Sealed for ProtocolObject<dyn MTLArgumentEncoder> {}
}

/// Handles shareable concurrently through [`Shared`].
///
/// # Safety
/// Concurrent shared access to the handle itself must be sound; contents still
/// need Metal's normal ordering. Sealed: new kinds need an audit here.
pub unsafe trait ThreadSafeResource: Message + sealed::Sealed {}

unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLBuffer> {}
unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLTexture> {}
unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLAccelerationStructure> {}
unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLHeap> {}

/// Handles movable between threads, used by one at a time.
///
/// # Safety
/// Retain/release/drop on another thread must be tolerated absent concurrent
/// use. Sealed so [`Exclusive`] cannot wrap arbitrary Objective-C objects.
pub unsafe trait ExclusiveResource: Message + sealed::Sealed {}

unsafe impl ExclusiveResource for ProtocolObject<dyn MTLCommandBuffer> {}
unsafe impl ExclusiveResource for ProtocolObject<dyn MTLArgumentEncoder> {}

/// Owns exactly one retain count: taken from a `Retained<P>` with suppressed
/// `Drop`, released once in [`Drop`]; [`Clone`] retains separately. Phantom
/// fields mirror `Retained<P>` (drop check, `!UnwindSafe`). `!Sync`; wrappers
/// add `Sync` only where justified.
struct Owned<P: Message> {
    ptr: NonNull<P>,
    _item: PhantomData<P>,
    _not_unwind_safe: PhantomData<&'static mut ()>,
}

unsafe impl<P: Message> Send for Owned<P> {}

impl<P: Message> Owned<P> {
    fn new(retained: Retained<P>) -> Self {
        let ptr = NonNull::from(&*retained);
        std::mem::forget(retained);
        Self {
            ptr,
            _item: PhantomData,
            _not_unwind_safe: PhantomData,
        }
    }

    const fn get(&self) -> &P {
        unsafe { self.ptr.as_ref() }
    }
}

impl<P: Message> Clone for Owned<P> {
    fn clone(&self) -> Self {
        Self::new(self.get().retain())
    }
}

impl<P: Message> Drop for Owned<P> {
    fn drop(&mut self) {
        drop(unsafe { Retained::from_raw(self.ptr.as_ptr()) });
    }
}

/// `Send + Sync` retained handle; one retain count, `Clone` adds one.
/// Restricted to sealed [`ThreadSafeResource`] implementors.
pub struct Shared<P: ThreadSafeResource>(Owned<P>);

unsafe impl<P: ThreadSafeResource> Sync for Shared<P> {}

impl<P: ThreadSafeResource> From<Retained<P>> for Shared<P> {
    fn from(inner: Retained<P>) -> Self {
        Self(Owned::new(inner))
    }
}

impl<P: ThreadSafeResource> Deref for Shared<P> {
    type Target = P;

    fn deref(&self) -> &P {
        self.0.get()
    }
}

impl<P: ThreadSafeResource> Shared<P> {
    /// Extra retain as `Retained<P>` for interop; otherwise clone `Shared`.
    pub fn retained(&self) -> Retained<P> {
        self.0.get().retain()
    }
}

impl<P: ThreadSafeResource> Clone for Shared<P> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// `Send`-only retained handle, never shared (`MTLCommandBuffer`,
/// `MTLArgumentEncoder`). Not `Clone`, and [`Deref`] exposes only `&P`, so
/// `Retained`'s `Clone` is unreachable; cross-thread encoder access goes
/// through [`SyncArgumentEncoder`].
pub struct Exclusive<P: ExclusiveResource>(Owned<P>);

impl<P: ExclusiveResource> From<Retained<P>> for Exclusive<P> {
    fn from(inner: Retained<P>) -> Self {
        Self(Owned::new(inner))
    }
}

impl<P: ExclusiveResource> Deref for Exclusive<P> {
    type Target = P;

    fn deref(&self) -> &P {
        self.0.get()
    }
}

impl CommandBuffer {
    /// Wait-only alias: status/wait only, no encode/present/commit. Sole alias allowed.
    pub fn wait_handle(&self) -> CommandBufferWait {
        CommandBufferWait(self.0.clone())
    }
}

/// Wait-only `MTLCommandBuffer` alias; cannot become a [`CommandBuffer`] again.
pub struct CommandBufferWait(Owned<ProtocolObject<dyn MTLCommandBuffer>>);

impl CommandBufferWait {
    pub fn status(&self) -> MTLCommandBufferStatus {
        self.0.get().status()
    }

    /// Read-only view for status/error inspection after waiting.
    pub fn buffer_ref(&self) -> &CommandBufferRef {
        self.0.get()
    }

    pub fn wait_until_completed(&self) {
        self.0.get().waitUntilCompleted();
    }
}

impl Clone for CommandBufferWait {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// Encoder reachable only through its lock: each method locks, encodes once,
/// returns plain data; the encoder never escapes the mutex.
pub struct SyncArgumentEncoder(Mutex<ArgumentEncoder>);

impl SyncArgumentEncoder {
    pub fn new(encoder: ArgumentEncoder) -> Self {
        Self(Mutex::new(encoder))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ArgumentEncoder> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn encoded_length(&self) -> NSUInteger {
        self.lock().encodedLength()
    }

    pub fn encode_buffer(&self, argument_buffer: &BufferRef, offset: u64, buffer: &BufferRef) {
        let encoder = self.lock();
        unsafe {
            encoder.setArgumentBuffer_offset(Some(argument_buffer), ns_uint(offset));
            encoder.setBuffer_offset_atIndex(Some(buffer), 0, 0);
        }
    }

    pub fn encode_texture(&self, argument_buffer: &BufferRef, offset: u64, texture: &TextureRef) {
        let encoder = self.lock();
        unsafe {
            encoder.setArgumentBuffer_offset(Some(argument_buffer), ns_uint(offset));
            encoder.setTexture_atIndex(Some(texture), 0);
        }
    }

    pub fn encode_sampler(
        &self,
        argument_buffer: &BufferRef,
        offset: u64,
        sampler: &SamplerStateRef,
    ) {
        let encoder = self.lock();
        unsafe {
            encoder.setArgumentBuffer_offset(Some(argument_buffer), ns_uint(offset));
            encoder.setSamplerState_atIndex(Some(sampler), 0);
        }
    }

    pub fn encode_acceleration_structure(
        &self,
        argument_buffer: &BufferRef,
        offset: u64,
        accel: &AccelerationStructureRef,
    ) {
        let encoder = self.lock();
        unsafe {
            encoder.setArgumentBuffer_offset(Some(argument_buffer), ns_uint(offset));
            encoder.setAccelerationStructure_atIndex(Some(accel), 0);
        }
    }
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    const fn send<T: Send>() {}
    send_sync::<Buffer>();
    send_sync::<Texture>();
    send_sync::<AccelerationStructure>();
    send_sync::<Heap>();
    send::<CommandBuffer>();
    send::<ArgumentEncoder>();
    send::<CommandBufferWait>();
    send_sync::<SyncArgumentEncoder>();
};

const _: () = assert!(
    size_of::<NSUInteger>() == size_of::<u64>(),
    "Metal host code assumes a 64-bit NSUInteger"
);

/// Host integer to `NSUInteger`; negative/oversized saturates to
/// `NSUInteger::MAX`, which Metal validation rejects instead of wrapping.
/// CPU-written staging read back by a blit: Managed on macOS so
/// `didModifyRange` can publish host writes (a persistent Shared buffer's
/// host writes are not ordered before GPU reads; stale slot encodes and
/// frame-table rows were observed on the paravirtual device). Shared
/// elsewhere, where Managed does not exist.
pub const fn staging_options() -> MTLResourceOptions {
    #[cfg(target_os = "macos")]
    {
        MTLResourceOptions::StorageModeManaged
    }
    #[cfg(not(target_os = "macos"))]
    {
        MTLResourceOptions::StorageModeShared
    }
}

/// Publish host writes to a [`staging_options`] buffer before the command
/// buffer that reads it is committed.
pub fn flush_staging(buffer: &BufferRef, length: u64) {
    flush_staging_range(buffer, 0, length);
}

/// Publish host writes to a byte range of a [`staging_options`] buffer.
pub fn flush_staging_range(buffer: &BufferRef, offset: u64, length: u64) {
    #[cfg(target_os = "macos")]
    buffer.didModifyRange(NSRange::new(ns_uint(offset), ns_uint(length)));
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (buffer, offset, length);
    }
}

pub fn ns_uint<T: TryInto<NSUInteger>>(value: T) -> NSUInteger {
    value.try_into().unwrap_or(NSUInteger::MAX)
}

/// Upcast to `MTLResource`, borrowing `object`.
pub fn as_resource<T: AsRef<ResourceRef> + ?Sized>(object: &T) -> &ResourceRef {
    object.as_ref()
}

pub fn u64_from_ns(value: NSUInteger) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

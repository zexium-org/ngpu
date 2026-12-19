//! Handle vocabulary over `objc2-metal`.
//!
//! `Foo` is an owned, retained handle; `FooRef` is the borrowed form. Protocol handles wrap
//! `ProtocolObject<dyn MTLFoo>`; class handles wrap the `MTLFoo` class. Constructors and
//! methods use the `objc2-metal` API directly.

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
    use super::*;

    pub trait Sealed {}

    impl Sealed for ProtocolObject<dyn MTLBuffer> {}
    impl Sealed for ProtocolObject<dyn MTLTexture> {}
    impl Sealed for ProtocolObject<dyn MTLAccelerationStructure> {}
    impl Sealed for ProtocolObject<dyn MTLHeap> {}
    impl Sealed for ProtocolObject<dyn MTLCommandBuffer> {}
    impl Sealed for ProtocolObject<dyn MTLArgumentEncoder> {}
}

/// Protocol objects whose handles may be shared concurrently through [`Shared`].
///
/// # Safety
///
/// Implementors must be Metal resource handles for which concurrent shared access
/// to the handle itself is sound. This does not synchronize the resource contents:
/// CPU/GPU and GPU/GPU accesses still require Metal's normal ordering. The trait is
/// sealed so new resource kinds need an explicit audit here.
pub unsafe trait ThreadSafeResource: Message + sealed::Sealed {}

// SAFETY: `MTLBuffer` is a resource handle; retaining/releasing and encoding
// references to it may happen from multiple threads. Buffer contents are not
// synchronized by this claim and remain governed by Metal hazard ordering.
unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLBuffer> {}
// SAFETY: `MTLTexture` is a resource handle; retaining/releasing and encoding
// references to it may happen from multiple threads. Texture contents are not
// synchronized by this claim and remain governed by Metal hazard ordering.
unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLTexture> {}
// SAFETY: `MTLAccelerationStructure` is a resource handle; retaining/releasing
// and encoding references to it may happen from multiple threads. Its contents
// are not synchronized by this claim and remain governed by Metal hazard ordering.
unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLAccelerationStructure> {}
// SAFETY: `MTLHeap` is a resource handle; retaining/releasing it and querying
// its identity from multiple threads is sound. Heap allocation policy and the
// contents of resources allocated from it are synchronized by callers/backends,
// not by this claim.
unsafe impl ThreadSafeResource for ProtocolObject<dyn MTLHeap> {}

/// Protocol objects that may move between threads but must be used by one at a time.
///
/// # Safety
///
/// Implementors must tolerate being retained/released and dropped on a different
/// thread from the one that last used them, provided no concurrent use occurs.
/// The trait is sealed so [`Exclusive`] cannot be instantiated for arbitrary
/// Objective-C objects.
pub unsafe trait ExclusiveResource: Message + sealed::Sealed {}

// SAFETY: A command buffer may be encoded/committed on one thread and released
// on another after ownership transfer. Concurrent encoding/commit is prevented
// by `Exclusive` being `!Sync` and not `Clone`; wait-only aliases are separate.
unsafe impl ExclusiveResource for ProtocolObject<dyn MTLCommandBuffer> {}
// SAFETY: An argument encoder may move between threads and be released after
// ownership transfer. Concurrent encoding is prevented by `Exclusive` being
// `!Sync` and not `Clone`; shared access goes through `SyncArgumentEncoder`.
unsafe impl ExclusiveResource for ProtocolObject<dyn MTLArgumentEncoder> {}

/// Owned retain count of an Objective-C object, stored as the object pointer.
///
/// Invariants:
/// - `ptr` was obtained from a `Retained<P>` whose `Drop` was suppressed in
///   [`Owned::new`]; this value therefore owns exactly one retain count.
/// - The count is released exactly once, in [`Drop`]; [`Clone`] takes a separate
///   count through `Message::retain`.
/// - The phantom fields mirror `Retained<P>`: `PhantomData<P>` for drop checking
///   and `PhantomData<&'static mut ()>` to remain `!UnwindSafe`.
/// - `Owned<P>` is `!Sync`; wrappers add `Sync` only where justified.
struct Owned<P: Message> {
    ptr: NonNull<P>,
    _item: PhantomData<P>,
    _not_unwind_safe: PhantomData<&'static mut ()>,
}

// SAFETY: `Owned` is private and only instantiated through the sealed
// `Shared`/`Exclusive`/`CommandBufferWait` wrappers below. Objective-C
// retain/release is atomic, and each wrapper's trait bound records why moving
// the owning handle to another thread is sound. `Owned` remains `!Sync`, so
// this does not permit concurrent use through shared references.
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

    fn get(&self) -> &P {
        // SAFETY: `ptr` is non-null and this value owns a retain count, so the
        // object is alive for the duration of `&self`.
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
        // SAFETY: `ptr` owns exactly one retain count, released here once.
        drop(unsafe { Retained::from_raw(self.ptr.as_ptr()) });
    }
}

/// Retained Metal resource handle that is `Send + Sync`.
///
/// Lifetime: owns one retain count, released on drop; `Clone` adds one. The
/// retained object outlives every borrow obtained through [`Deref`].
/// Thread safety: restricted to sealed [`ThreadSafeResource`] implementors.
/// `Send` follows from [`Owned`]; `Sync` is declared below.
pub struct Shared<P: ThreadSafeResource>(Owned<P>);

// SAFETY: The sealed `ThreadSafeResource` bound is the audit point for
// concurrent shared access to the handle. Resource contents remain subject to
// Metal synchronization rules, as documented on the trait.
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
    /// Take an additional retain count as a plain `Retained` handle.
    ///
    /// For interop APIs that require `Retained<P>` (for example building an
    /// `NSArray`); ordinary sharing should clone `Shared` itself.
    pub fn retained(&self) -> Retained<P> {
        self.0.get().retain()
    }
}

impl<P: ThreadSafeResource> Clone for Shared<P> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// Retained Metal object that may move between threads but is never shared.
///
/// Used only for the sealed [`ExclusiveResource`] types `MTLCommandBuffer` and
/// `MTLArgumentEncoder`, which must be used by one thread at a time.
/// Lifetime: owns one retain count, released on drop.
/// Thread safety: `Send` only, inherited from [`Owned`]. `Owned` is `!Sync`, so
/// `&Exclusive<P>` cannot cross threads. It is deliberately not `Clone`, and
/// [`Deref`] exposes only `&P`, not `&Retained<P>`, so the `Clone` impl of
/// `Retained` is not reachable through the wrapper. Cross-thread argument-encoder access goes
/// through [`SyncArgumentEncoder`], which does not expose the encoder at all.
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
    /// Retain a wait-only alias for in-flight tracking.
    ///
    /// The alias can observe status and wait for completion, but cannot encode,
    /// add handlers, present, or commit. This is the only intentional alias of
    /// an [`Exclusive`] command buffer.
    pub fn wait_handle(&self) -> CommandBufferWait {
        CommandBufferWait(self.0.clone())
    }
}

/// Wait-only retained alias of an `MTLCommandBuffer`.
///
/// This intentionally may coexist with the encoding/committing owner, so its
/// API is limited to `status` and `waitUntilCompleted`, the operations used for
/// in-flight retirement and blocking waits. It does not dereference to the
/// protocol object and cannot be turned back into a [`CommandBuffer`].
pub struct CommandBufferWait(Owned<ProtocolObject<dyn MTLCommandBuffer>>);

impl CommandBufferWait {
    pub fn status(&self) -> MTLCommandBufferStatus {
        self.0.get().status()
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

/// Argument encoder reachable from several threads only through its lock.
///
/// The encoder itself is never exposed: each method locks, performs one complete
/// encode operation, and returns only plain data. In particular, callers cannot
/// clone or retain the encoder out of the mutex, and setting the argument buffer
/// cannot be interleaved with another thread's encode.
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
        // SAFETY: The caller supplies the argument buffer/offset pair for this
        // encoder, as at the previous direct call sites; the lock is held for
        // both setter calls.
        unsafe {
            encoder.setArgumentBuffer_offset(Some(argument_buffer), ns_uint(offset));
            encoder.setBuffer_offset_atIndex(Some(buffer), 0, 0);
        }
    }

    pub fn encode_texture(&self, argument_buffer: &BufferRef, offset: u64, texture: &TextureRef) {
        let encoder = self.lock();
        // SAFETY: The caller supplies the argument buffer/offset pair for this
        // encoder, as at the previous direct call sites; the lock is held for
        // both setter calls.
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
        // SAFETY: The caller supplies the argument buffer/offset pair for this
        // encoder, as at the previous direct call sites; the lock is held for
        // both setter calls.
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
        // SAFETY: The caller supplies the argument buffer/offset pair for this
        // encoder, as at the previous direct call sites; the lock is held for
        // both setter calls.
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

/// Converts a host integer to `NSUInteger`.
///
/// Lossless for every unsigned source type on supported targets (`NSUInteger` is 64-bit,
/// asserted above). A negative or oversized value saturates to `NSUInteger::MAX`, which Metal
/// API validation rejects instead of wrapping to a small valid value.
pub fn ns_uint<T: TryInto<NSUInteger>>(value: T) -> NSUInteger {
    value.try_into().unwrap_or(NSUInteger::MAX)
}

/// Upcasts a Metal resource protocol object (buffer, texture, acceleration structure) to
/// `MTLResource`; borrows `object`, so the result lives as long as the input.
pub fn as_resource<T: AsRef<ResourceRef> + ?Sized>(object: &T) -> &ResourceRef {
    object.as_ref()
}

/// Widens `NSUInteger` to `u64`; lossless by the 64-bit assertion above.
pub fn u64_from_ns(value: NSUInteger) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

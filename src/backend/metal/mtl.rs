//! Handle vocabulary over `objc2-metal`.
//!
//! `Foo` is an owned, retained handle; `FooRef` is the borrowed form. Protocol handles wrap
//! `ProtocolObject<dyn MTLFoo>`; class handles wrap the `MTLFoo` class. Constructors and
//! methods use the `objc2-metal` API directly.

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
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
/// Argument encoder reachable from several threads only through its lock.
pub type SyncArgumentEncoder = Mutex<ArgumentEncoder>;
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
pub type SharedEvent = Retained<ProtocolObject<dyn MTLSharedEvent>>;
pub type Texture = Shared<ProtocolObject<dyn MTLTexture>>;
pub type TextureDescriptorRef = MTLTextureDescriptor;
pub type TextureRef = ProtocolObject<dyn MTLTexture>;
pub type VertexDescriptor = Retained<MTLVertexDescriptor>;

/// Protocol objects with a documented thread-safety argument for [`Shared`].
///
/// Each `impl` states why concurrent shared access to the object is sound.
pub trait ThreadSafeResource: Message {}

impl ThreadSafeResource for ProtocolObject<dyn MTLBuffer> {}
impl ThreadSafeResource for ProtocolObject<dyn MTLTexture> {}
impl ThreadSafeResource for ProtocolObject<dyn MTLAccelerationStructure> {}
impl ThreadSafeResource for ProtocolObject<dyn MTLHeap> {}

/// Owned retain count of an Objective-C object, stored as the object pointer.
///
/// The pointer representation (`NonNull<P>` is `Copy`) is what lets the `Send` claim below
/// state its single exception at one site instead of through a `Retained<P>` field, which is
/// `Send` only for `P: Send + Sync`.
///
/// Invariants:
/// - `ptr` was obtained from a `Retained<P>` whose `Drop` was suppressed in [`Owned::new`];
///   this value therefore owns exactly one retain count.
/// - The count is released exactly once, in [`Drop`]; [`Clone`] takes a separate count.
/// - `Owned<P>` is `!Sync` (`NonNull`); wrappers add `Sync` only where it is justified.
struct Owned<P: Message> {
    ptr: NonNull<P>,
}

unsafe impl<P: Message> Send for Owned<P> {}

impl<P: Message> Owned<P> {
    fn new(retained: Retained<P>) -> Self {
        let ptr = NonNull::from(&*retained);
        std::mem::forget(retained);
        Self { ptr }
    }

    const fn as_retained(&self) -> &Retained<P> {
        unsafe { &*(&raw const self.ptr).cast::<Retained<P>>() }
    }
}

impl<P: Message> Clone for Owned<P> {
    fn clone(&self) -> Self {
        Self::new(self.as_retained().clone())
    }
}

impl<P: Message> Drop for Owned<P> {
    fn drop(&mut self) {
        drop(unsafe { Retained::from_raw(self.ptr.as_ptr()) });
    }
}

/// Retained Metal resource handle that is `Send + Sync`.
///
/// Lifetime: owns one retain count, released on drop; `Clone` adds one. The retained object
/// outlives every borrow obtained through [`Deref`].
/// Thread safety: restricted to [`ThreadSafeResource`] implementors, each justified there.
/// `Send` follows from [`Owned`]; `Sync` is declared below.
pub struct Shared<P: ThreadSafeResource>(Owned<P>);

unsafe impl<P: ThreadSafeResource> Sync for Shared<P> {}

impl<P: ThreadSafeResource> From<Retained<P>> for Shared<P> {
    fn from(inner: Retained<P>) -> Self {
        Self(Owned::new(inner))
    }
}

impl<P: ThreadSafeResource> Deref for Shared<P> {
    type Target = Retained<P>;
    fn deref(&self) -> &Retained<P> {
        self.0.as_retained()
    }
}

impl<P: ThreadSafeResource> Clone for Shared<P> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// Retained Metal object that may move between threads but is never shared.
///
/// Used for `MTLCommandBuffer` and `MTLArgumentEncoder`, which Apple documents as
/// not thread-safe: one thread may use the object at a time.
/// Lifetime: owns one retain count, released on drop.
/// Thread safety: `Send` only, inherited from [`Owned`]. `Owned` is `!Sync`, so
/// `&Exclusive<P>` cannot cross threads. Cross-thread sharing requires a
/// `Mutex` (see [`SyncArgumentEncoder`]), which serializes all access.
pub struct Exclusive<P: Message>(Owned<P>);

impl<P: Message> From<Retained<P>> for Exclusive<P> {
    fn from(inner: Retained<P>) -> Self {
        Self(Owned::new(inner))
    }
}

impl<P: Message> Deref for Exclusive<P> {
    type Target = Retained<P>;
    fn deref(&self) -> &Retained<P> {
        self.0.as_retained()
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

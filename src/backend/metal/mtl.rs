//! Handle vocabulary over `objc2-metal`.
//!
//! `Foo` is an owned, retained handle; `FooRef` is the borrowed form. Protocol handles wrap
//! `ProtocolObject<dyn MTLFoo>`; class handles wrap the `MTLFoo` class. Constructors and
//! methods use the `objc2-metal` API directly.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::Message;
use std::ops::Deref;
use std::sync::Mutex;

pub use objc2_foundation::{NSArray, NSRange, NSString, NSUInteger};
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
pub type RenderPassDescriptorRef = MTLRenderPassDescriptor;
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

// SAFETY (all four impls): Apple documents `MTLResource` family objects as usable from any
// thread; retain/release is atomic, and the object's identity and immutable properties
// (size, format, storage mode) are readable concurrently. CPU/GPU access to the *contents*
// is synchronized by the timeline (`TimelineValue`) and is not a memory-safety property of
// the object handle.
impl ThreadSafeResource for ProtocolObject<dyn MTLBuffer> {}
impl ThreadSafeResource for ProtocolObject<dyn MTLTexture> {}
impl ThreadSafeResource for ProtocolObject<dyn MTLAccelerationStructure> {}
// SAFETY: heap queries (`usedSize`, `storageMode`, `useHeap` operands) are read-only. Heap
// allocation (`newBuffer`/`newTexture`) is reachable only through the `&mut self` allocators
// in `types.rs`, so Rust borrowing excludes concurrent allocation.
impl ThreadSafeResource for ProtocolObject<dyn MTLHeap> {}

/// Retained Metal resource handle that is `Send + Sync`.
///
/// Lifetime: owns one retain count, released on drop; `Clone` adds one. The retained object
/// outlives every borrow obtained through [`Deref`].
/// Thread safety: restricted to [`ThreadSafeResource`] implementors, each justified there.
pub struct Shared<P: ThreadSafeResource>(Retained<P>);

// SAFETY: `P: ThreadSafeResource` guarantees shared and cross-thread access is sound.
unsafe impl<P: ThreadSafeResource> Send for Shared<P> {}
// SAFETY: see `Send`.
unsafe impl<P: ThreadSafeResource> Sync for Shared<P> {}

impl<P: ThreadSafeResource> From<Retained<P>> for Shared<P> {
    fn from(inner: Retained<P>) -> Self {
        Self(inner)
    }
}

impl<P: ThreadSafeResource> Deref for Shared<P> {
    type Target = Retained<P>;
    fn deref(&self) -> &Retained<P> {
        &self.0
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
/// Thread safety: `Send` only. The inner `Retained<P>` is `!Sync` because `P` is not
/// `Sync`, so `&Exclusive<P>` cannot cross threads. Cross-thread sharing requires a
/// `Mutex` (see [`SyncArgumentEncoder`]), which serializes all access.
pub struct Exclusive<P: Message>(Retained<P>);

// SAFETY: ownership transfer between threads is sound for Metal objects (the object is not
// thread-affine) and `!Sync` excludes concurrent access through shared references.
unsafe impl<P: Message> Send for Exclusive<P> {}

impl<P: Message> From<Retained<P>> for Exclusive<P> {
    fn from(inner: Retained<P>) -> Self {
        Self(inner)
    }
}

impl<P: Message> Deref for Exclusive<P> {
    type Target = Retained<P>;
    fn deref(&self) -> &Retained<P> {
        &self.0
    }
}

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

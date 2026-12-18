//! Handle vocabulary over `objc2-metal`.
//!
//! `Foo` is an owned, retained handle; `FooRef` is the borrowed form. Protocol handles wrap
//! `ProtocolObject<dyn MTLFoo>`; class handles wrap the `MTLFoo` class. Constructors and
//! methods use the `objc2-metal` API directly.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;

pub use objc2_foundation::{NSArray, NSRange, NSUInteger};
pub use objc2_metal::*;

pub type AccelerationStructure = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
pub type AccelerationStructureCommandEncoderRef =
    ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>;
pub type AccelerationStructureDescriptor = Retained<MTLAccelerationStructureDescriptor>;
pub type AccelerationStructureGeometryDescriptor =
    Retained<MTLAccelerationStructureGeometryDescriptor>;
pub type AccelerationStructureRef = ProtocolObject<dyn MTLAccelerationStructure>;
pub type ArgumentEncoder = Retained<ProtocolObject<dyn MTLArgumentEncoder>>;
pub type ArgumentEncoderRef = ProtocolObject<dyn MTLArgumentEncoder>;
pub type BlitCommandEncoderRef = ProtocolObject<dyn MTLBlitCommandEncoder>;
pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type BufferRef = ProtocolObject<dyn MTLBuffer>;
pub type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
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
pub type Heap = Retained<ProtocolObject<dyn MTLHeap>>;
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
pub type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
pub type TextureDescriptorRef = MTLTextureDescriptor;
pub type TextureRef = ProtocolObject<dyn MTLTexture>;
pub type VertexDescriptor = Retained<MTLVertexDescriptor>;

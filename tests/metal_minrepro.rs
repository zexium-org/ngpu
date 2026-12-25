//! Diagnosis only: raw Metal argument-buffer storage-texture writes,
//! with no ngpu code in the path.
//!
//! The ngpu mipmap stages vary between runs on the hosted macOS
//! paravirtual device (writes land in one run, read back zero or stale
//! heap bytes in the next) after residency, snapshot, staging, fence,
//! and heap-declaration fixes. This test discriminates the remaining
//! suspects: if a variant fails here, the failure reproduces without
//! ngpu; if every variant passes repeatedly, the defect is in how
//! ngpu drives Metal, not in the device.
//!
//! Round 1 failed every variant 0/32, including direct binding,
//! which contradicts ngpu writes landing in some runs. Round 2 adds
//! controls that isolate each leg: CPU upload then blit readback
//! (no shader), a buffer-writing kernel (no texture), CPU upload
//! then shader readback, and storage write then shader readback
//! (no blit). A failing control names the broken leg instead of
//! blaming storage writes.

#[cfg(target_os = "macos")]
mod macos {
    use std::fmt::Write as _;

    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::{NSArray, NSString};
    use objc2_metal::{
        MTLArgumentBuffersTier, MTLArgumentEncoder, MTLBindingAccess, MTLBlitCommandEncoder,
        MTLBlitOption, MTLBuffer, MTLCPUCacheMode, MTLCommandBuffer, MTLCommandEncoder,
        MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
        MTLComputePipelineState, MTLDataType, MTLDevice, MTLGPUFamily, MTLHazardTrackingMode,
        MTLHeap, MTLHeapDescriptor, MTLHeapType, MTLLibrary, MTLOrigin, MTLPipelineOption,
        MTLPixelFormat, MTLReadWriteTextureTier, MTLRegion, MTLResource, MTLResourceOptions,
        MTLResourceUsage, MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
        MTLTextureType, MTLTextureUsage,
    };

    type Device = Retained<ProtocolObject<dyn MTLDevice>>;
    type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
    type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
    type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
    type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
    type Heap = Retained<ProtocolObject<dyn MTLHeap>>;
    type ArgumentEncoder = Retained<ProtocolObject<dyn MTLArgumentEncoder>>;

    const SIZE: usize = 8;
    const SLOTS: usize = 32;
    const ITERATIONS: usize = 32;
    const EXPECTED: [u8; 4] = [64, 128, 191, 255];

    const MSL: &str = r"
#include <metal_stdlib>
using namespace metal;
struct Args { texture2d<float, access::read_write> tex; };
struct ArrayArgs { texture2d<float, access::read_write> tex[32]; };
kernel void write_direct(texture2d<float, access::write> tex [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    tex.write(float4(0.25, 0.5, 0.75, 1.0), gid);
}
kernel void write_arg(constant Args& args [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    args.tex.write(float4(0.25, 0.5, 0.75, 1.0), gid);
}
kernel void write_arg_array(constant ArrayArgs& args [[buffer(0)]],
                            constant uint& idx [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    args.tex[idx].write(float4(0.25, 0.5, 0.75, 1.0), gid);
}
kernel void write_buffer(device uint* out [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    out[gid.y * 8 + gid.x] = 0xffbf8040u;
}
kernel void read_tex(texture2d<float, access::read> tex [[texture(0)]],
                     device uint* out [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
    float4 c = tex.read(gid);
    uint r = uint(round(c.r * 255.0));
    uint g = uint(round(c.g * 255.0));
    uint b = uint(round(c.b * 255.0));
    uint a = uint(round(c.a * 255.0));
    out[gid.y * 8 + gid.x] = r | (g << 8) | (b << 16) | (a << 24);
}
";

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Direct,
        Arg,
        ArgArray,
    }

    #[derive(Clone, Copy)]
    enum Placement {
        DeviceShared,
        DevicePrivate,
        HeapShared,
        HeapPrivate,
    }

    struct Context {
        device: Device,
        queue: Queue,
        direct: Pipeline,
        arg: Pipeline,
        arg_array: Pipeline,
        write_buffer: Pipeline,
        read_tex: Pipeline,
        encoder: ArgumentEncoder,
        argument_buffer: Buffer,
        readback: Buffer,
        heap_shared: Heap,
        heap_private: Heap,
    }

    fn pipeline(
        device: &Device,
        library: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
    ) -> Result<Pipeline, String> {
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| format!("newFunctionWithName({name}) returned nil"))?;
        let desc = MTLComputePipelineDescriptor::new();
        desc.setComputeFunction(Some(&function));
        device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|error| format!("pipeline {name}: {error}"))
    }

    fn heap(device: &Device, storage: MTLStorageMode) -> Result<Heap, String> {
        let desc = MTLHeapDescriptor::new();
        desc.setSize(1024 * 1024);
        desc.setStorageMode(storage);
        desc.setCpuCacheMode(MTLCPUCacheMode::DefaultCache);
        desc.setType(MTLHeapType::Automatic);
        desc.setHazardTrackingMode(MTLHazardTrackingMode::Tracked);
        device
            .newHeapWithDescriptor(&desc)
            .ok_or_else(|| "newHeapWithDescriptor returned nil".to_owned())
    }

    fn context() -> Result<Context, String> {
        let device = objc2_metal::MTLCreateSystemDefaultDevice()
            .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_owned())?;
        println!(
            "minrepro device: name={} unified={} rw_tier2={} argbuf_tier2={} apple1={} apple6={} mac2={} metal3={}",
            device.name(),
            device.hasUnifiedMemory(),
            device.readWriteTextureSupport() == MTLReadWriteTextureTier::Tier2,
            device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2,
            device.supportsFamily(MTLGPUFamily::Apple1),
            device.supportsFamily(MTLGPUFamily::Apple6),
            device.supportsFamily(MTLGPUFamily::Mac2),
            device.supportsFamily(MTLGPUFamily::Metal3),
        );
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| "newCommandQueue returned nil".to_owned())?;
        let options = MTLCompileOptions::new();
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(MSL), Some(&options))
            .map_err(|error| format!("newLibraryWithSource: {error}"))?;

        let arg_desc = objc2_metal::MTLArgumentDescriptor::new();
        arg_desc.setIndex(0);
        arg_desc.setDataType(MTLDataType::Texture);
        arg_desc.setTextureType(MTLTextureType::Type2D);
        arg_desc.setAccess(MTLBindingAccess::ReadWrite);
        arg_desc.setArrayLength(SLOTS);
        let encoder = device
            .newArgumentEncoderWithArguments(&NSArray::from_retained_slice(&[arg_desc]))
            .ok_or_else(|| "newArgumentEncoderWithArguments returned nil".to_owned())?;
        let argument_buffer = device
            .newBufferWithLength_options(
                encoder.encodedLength(),
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| "argument buffer allocation returned nil".to_owned())?;
        let readback = device
            .newBufferWithLength_options(
                SIZE * SIZE * EXPECTED.len(),
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| "readback buffer allocation returned nil".to_owned())?;

        Ok(Context {
            direct: pipeline(&device, &library, "write_direct")?,
            arg: pipeline(&device, &library, "write_arg")?,
            arg_array: pipeline(&device, &library, "write_arg_array")?,
            write_buffer: pipeline(&device, &library, "write_buffer")?,
            read_tex: pipeline(&device, &library, "read_tex")?,
            heap_shared: heap(&device, MTLStorageMode::Shared)?,
            heap_private: heap(&device, MTLStorageMode::Private)?,
            device,
            queue,
            encoder,
            argument_buffer,
            readback,
        })
    }

    fn texture(ctx: &Context, placement: Placement) -> Result<Texture, String> {
        let storage = match placement {
            Placement::DeviceShared | Placement::HeapShared => MTLStorageMode::Shared,
            Placement::DevicePrivate | Placement::HeapPrivate => MTLStorageMode::Private,
        };
        let desc = MTLTextureDescriptor::new();
        desc.setTextureType(MTLTextureType::Type2D);
        // SAFETY: plain descriptor field writes before allocation.
        unsafe {
            desc.setWidth(SIZE);
            desc.setHeight(SIZE);
        }
        desc.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        desc.setStorageMode(storage);
        let texture = match placement {
            Placement::DeviceShared | Placement::DevicePrivate => {
                ctx.device.newTextureWithDescriptor(&desc)
            }
            Placement::HeapShared => ctx.heap_shared.newTextureWithDescriptor(&desc),
            Placement::HeapPrivate => ctx.heap_private.newTextureWithDescriptor(&desc),
        };
        texture.ok_or_else(|| "newTextureWithDescriptor returned nil".to_owned())
    }

    fn as_resource(texture: &Texture) -> &ProtocolObject<dyn MTLResource> {
        // SAFETY: MTLTexture refines MTLResource; same object pointer.
        unsafe { &*std::ptr::from_ref(&**texture).cast::<ProtocolObject<dyn MTLResource>>() }
    }

    type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

    fn zero_readback(ctx: &Context) {
        // Zero the readback so a dropped write cannot pass on stale bytes.
        // SAFETY: shared buffer of SIZE*SIZE*4 bytes.
        unsafe {
            std::ptr::write_bytes(
                ctx.readback.contents().cast::<u8>().as_ptr(),
                0,
                SIZE * SIZE * 4,
            );
        }
    }

    fn command_buffer(ctx: &Context) -> Result<CommandBuffer, String> {
        ctx.queue
            .commandBuffer()
            .ok_or_else(|| "commandBuffer returned nil".to_owned())
    }

    fn finish(ctx: &Context, command_buffer: &CommandBuffer) -> Result<[u8; 4], String> {
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        if let Some(error) = command_buffer.error() {
            return Err(format!("command buffer error: {error}"));
        }
        check_readback(ctx)
    }

    fn dispatch_grid(compute: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        compute.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: SIZE,
                height: SIZE,
                depth: 1,
            },
        );
    }

    fn blit_readback(
        ctx: &Context,
        command_buffer: &CommandBuffer,
        tex: &Texture,
    ) -> Result<(), String> {
        let blit = command_buffer
            .blitCommandEncoder()
            .ok_or_else(|| "blitCommandEncoder returned nil".to_owned())?;
        // SAFETY: 8x8 RGBA8 into an equally sized shared buffer.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                tex,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: SIZE, height: SIZE, depth: 1 },
                &ctx.readback,
                0,
                SIZE * EXPECTED.len(),
                SIZE * SIZE * EXPECTED.len(),
                MTLBlitOption::empty(),
            );
        }
        blit.endEncoding();
        Ok(())
    }

    fn cpu_upload(tex: &Texture) {
        let pixels = [EXPECTED; SIZE * SIZE];
        // SAFETY: shared 8x8 RGBA8 texture, equally sized source.
        unsafe {
            tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: SIZE,
                        height: SIZE,
                        depth: 1,
                    },
                },
                0,
                std::ptr::NonNull::from(&pixels).cast(),
                SIZE * EXPECTED.len(),
            );
        }
    }

    /// Control: no shader at all. Failure means texture allocation,
    /// CPU upload, blit readback, or CPU visibility is broken.
    fn control_cpu_upload_blit(ctx: &Context) -> Result<[u8; 4], String> {
        let tex = texture(ctx, Placement::DeviceShared)?;
        cpu_upload(&tex);
        zero_readback(ctx);
        let command_buffer = command_buffer(ctx)?;
        blit_readback(ctx, &command_buffer, &tex)?;
        finish(ctx, &command_buffer)
    }

    /// Control: compute dispatch writing a buffer, no texture.
    /// Failure means dispatch or buffer visibility is broken.
    fn control_buffer_write(ctx: &Context) -> Result<[u8; 4], String> {
        zero_readback(ctx);
        let command_buffer = command_buffer(ctx)?;
        let compute = command_buffer
            .computeCommandEncoder()
            .ok_or_else(|| "computeCommandEncoder returned nil".to_owned())?;
        compute.setComputePipelineState(&ctx.write_buffer);
        // SAFETY: buffer(0) in write_buffer.
        unsafe { compute.setBuffer_offset_atIndex(Some(&ctx.readback), 0, 0) };
        dispatch_grid(&compute);
        compute.endEncoding();
        finish(ctx, &command_buffer)
    }

    /// Control: shader reads the texture into a buffer, no blit.
    /// With `upload_first` the texels come from the CPU, isolating
    /// shader texture reads; without it they come from a direct
    /// storage write in the same command buffer, isolating whether
    /// the write lands when blit readback is removed.
    fn control_shader_readback(ctx: &Context, upload_first: bool) -> Result<[u8; 4], String> {
        let tex = texture(ctx, Placement::DeviceShared)?;
        if upload_first {
            cpu_upload(&tex);
        }
        zero_readback(ctx);
        let command_buffer = command_buffer(ctx)?;
        if !upload_first {
            let compute = command_buffer
                .computeCommandEncoder()
                .ok_or_else(|| "computeCommandEncoder returned nil".to_owned())?;
            compute.useResource_usage(
                as_resource(&tex),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
            compute.setComputePipelineState(&ctx.direct);
            // SAFETY: texture(0) in write_direct.
            unsafe { compute.setTexture_atIndex(Some(&tex), 0) };
            dispatch_grid(&compute);
            compute.endEncoding();
        }
        let compute = command_buffer
            .computeCommandEncoder()
            .ok_or_else(|| "computeCommandEncoder returned nil".to_owned())?;
        compute.useResource_usage(as_resource(&tex), MTLResourceUsage::Read);
        compute.setComputePipelineState(&ctx.read_tex);
        // SAFETY: texture(0)/buffer(0) in read_tex.
        unsafe {
            compute.setTexture_atIndex(Some(&tex), 0);
            compute.setBuffer_offset_atIndex(Some(&ctx.readback), 0, 0);
        }
        dispatch_grid(&compute);
        compute.endEncoding();
        finish(ctx, &command_buffer)
    }

    fn run_once(
        ctx: &Context,
        mode: Mode,
        placement: Placement,
        slot: usize,
    ) -> Result<[u8; 4], String> {
        let tex = texture(ctx, placement)?;
        if mode != Mode::Direct {
            // SAFETY: slot < SLOTS; argument buffer sized by encodedLength.
            unsafe {
                ctx.encoder
                    .setArgumentBuffer_offset(Some(&ctx.argument_buffer), 0);
                ctx.encoder.setTexture_atIndex(Some(&tex), slot);
            }
        }
        zero_readback(ctx);
        let command_buffer = command_buffer(ctx)?;
        let compute = command_buffer
            .computeCommandEncoder()
            .ok_or_else(|| "computeCommandEncoder returned nil".to_owned())?;
        match placement {
            Placement::HeapShared => compute.useHeap(&ctx.heap_shared),
            Placement::HeapPrivate => compute.useHeap(&ctx.heap_private),
            Placement::DeviceShared | Placement::DevicePrivate => {}
        }
        compute.useResource_usage(
            as_resource(&tex),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
        let state = match mode {
            Mode::Direct => &ctx.direct,
            Mode::Arg => &ctx.arg,
            Mode::ArgArray => &ctx.arg_array,
        };
        compute.setComputePipelineState(state);
        match mode {
            Mode::Direct => {
                // SAFETY: texture(0) in write_direct.
                unsafe { compute.setTexture_atIndex(Some(&tex), 0) };
            }
            Mode::Arg => {
                // SAFETY: buffer(0) in write_arg.
                unsafe { compute.setBuffer_offset_atIndex(Some(&ctx.argument_buffer), 0, 0) };
            }
            Mode::ArgArray => {
                let idx = u32::try_from(slot).unwrap_or(0);
                // SAFETY: buffer(0)/buffer(1) in write_arg_array.
                unsafe {
                    compute.setBuffer_offset_atIndex(Some(&ctx.argument_buffer), 0, 0);
                    compute.setBytes_length_atIndex(
                        std::ptr::NonNull::from(&idx).cast(),
                        std::mem::size_of::<u32>(),
                        1,
                    );
                }
            }
        }
        dispatch_grid(&compute);
        compute.endEncoding();
        blit_readback(ctx, &command_buffer, &tex)?;
        finish(ctx, &command_buffer)
    }

    fn check_readback(ctx: &Context) -> Result<[u8; 4], String> {
        // SAFETY: shared readback buffer, GPU work completed above.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                ctx.readback.contents().cast::<u8>().as_ptr(),
                SIZE * SIZE * 4,
            )
        };
        let mut first = [0_u8; 4];
        for (dst, src) in first.iter_mut().zip(bytes.iter()) {
            *dst = *src;
        }
        let all_match = bytes.as_chunks::<4>().0.iter().all(|texel| {
            texel
                .iter()
                .zip(EXPECTED.iter())
                .all(|(got, want)| i32::from(*got).abs_diff(i32::from(*want)) <= 1)
        });
        if all_match {
            Ok(first)
        } else {
            Err(format!("texel0={first:?}"))
        }
    }

    fn tally(
        summary: &mut String,
        name: &str,
        mut run: impl FnMut(usize) -> Result<[u8; 4], String>,
    ) -> usize {
        let mut passed = 0_usize;
        let mut first_failure = String::new();
        for iteration in 0..ITERATIONS {
            match run(iteration) {
                Ok(_) => passed += 1,
                Err(detail) => {
                    if first_failure.is_empty() {
                        first_failure = format!("iter {iteration}: {detail}");
                    }
                }
            }
        }
        let _ = writeln!(
            summary,
            "{name}: {passed}/{ITERATIONS} passed; {first_failure}"
        );
        ITERATIONS - passed
    }

    #[test]
    fn raw_metal_argument_buffer_storage_write() -> Result<(), String> {
        let ctx = context()?;
        let mut summary = String::new();
        let mut failures = 0_usize;
        failures += tally(&mut summary, "control/cpu-upload-blit", |_| {
            control_cpu_upload_blit(&ctx)
        });
        failures += tally(&mut summary, "control/buffer-write", |_| {
            control_buffer_write(&ctx)
        });
        failures += tally(&mut summary, "control/cpu-upload-shader-read", |_| {
            control_shader_readback(&ctx, true)
        });
        failures += tally(&mut summary, "control/storage-write-shader-read", |_| {
            control_shader_readback(&ctx, false)
        });
        let variants: [(&str, Mode, Placement); 8] = [
            (
                "direct/device-shared",
                Mode::Direct,
                Placement::DeviceShared,
            ),
            (
                "direct/device-private",
                Mode::Direct,
                Placement::DevicePrivate,
            ),
            ("arg/device-shared", Mode::Arg, Placement::DeviceShared),
            (
                "arg-array/device-shared",
                Mode::ArgArray,
                Placement::DeviceShared,
            ),
            (
                "arg-array/device-private",
                Mode::ArgArray,
                Placement::DevicePrivate,
            ),
            (
                "arg-array/heap-shared",
                Mode::ArgArray,
                Placement::HeapShared,
            ),
            (
                "arg-array/heap-private",
                Mode::ArgArray,
                Placement::HeapPrivate,
            ),
            ("direct/heap-shared", Mode::Direct, Placement::HeapShared),
        ];
        for (name, mode, placement) in variants {
            failures += tally(&mut summary, name, |iteration| {
                let slot = if mode == Mode::ArgArray {
                    iteration % SLOTS
                } else {
                    0
                };
                run_once(&ctx, mode, placement, slot)
            });
        }
        println!("minrepro summary:\n{summary}");
        if failures == 0 {
            Ok(())
        } else {
            Err(format!(
                "raw Metal minrepro failed {failures} times without ngpu:\n{summary}"
            ))
        }
    }
}

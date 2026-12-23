# Ngpu shader library

Slang sources for Vulkan, DX12, and Metal. The `ngpu_std` module is pre-registered when a `Runtime` is created; shaders just `import ngpu_std;`. Its API is experimental and unstable. Custom libraries register via `register_library` (see `src/shader.rs`).

Compilation targets: SPIR-V (Vulkan), DXIL (DX12), MSL (Metal). Backend defines are passed as session-level macros, so they are visible inside imported modules (unlike `#define`s in source, which Slang isolates per module; macros do not export from modules — use functions):

| Define | Backend | For |
| --- | --- | --- |
| `__METAL__` | Metal | ParameterBlock argument buffers |
| `__SPIRV__` | Vulkan | push constants, descriptor arrays |
| `__DX12__` | DX12 | root constants, `ResourceDescriptorHeap` |

## Module contents

| File | Contents |
| --- | --- |
| `ngpu_std.slang` | Module entry point |
| `ngpu_std/math.slang` | `PI`, `TAU`, `hash()`, `hash2()`, `center_uv()`, `scale_uv()`, `to_polar()`, `smootherstep()`, exact-arithmetic and sigmoid/tanh helpers |
| `ngpu_std/color.slang` | `rainbow()`, `palette()`, `heat()`, `hsv_to_rgb()`, `luminance()`, `gamma_correct()`, manual YCbCr conversion (`ngpu_sample_nv12/yuv420p/p010()`, `ngpu_yuv_*_to_linear()`) |
| `ngpu_std/vertex.slang` | Fullscreen/colored vertex formats and shaders (below) |
| `ngpu_std/types.slang` | `DispatchShape`, `Particle2D`, `Particle3D`, `FrameUniforms`, `Transform2D` |
| `ngpu_std/primitives.slang` | Procedural geometry: `quad_local()`, `quad_uv()`, `quad_position()`, `quad_position_rotated()`, `billboard_position()`, `fullscreen_position()`, `fullscreen_uv()`, line helpers |
| `ngpu_std/interlocked.slang` | `Interlocked<T>` atomics |
| `ngpu_std/descriptor_handle.slang` | `getDescriptorFromHandle` override routing to ngpu's Vulkan layout |
| `ngpu_std/bindless_resources.slang` | Metal Tier 2 `ParameterBlock` for bindless resources |
| `ngpu_std/access.slang` | Resource aliases (`Scattered<T>`, `BufRO<T>`, `Interpolated<T>`, `DirectSpatial<T>`, `ByteAddress`, `Filter`, `Accel`) and SV types (`ThreadId`, `VertexId`, ...). A plain struct parameter is a constant-buffer broadcast. |

Vertex helpers: `vs_fullscreen_triangle(vertex_id)` (vertex-less fullscreen, preferred), `vs_fullscreen` (quad, legacy), `vs_colored`/`fs_colored`, `vs_fullscreen_time`. Generate geometry from `SV_VertexID`/`SV_InstanceID` and read instance data from buffers instead of vertex buffers where possible; compute and graphics shaders share buffers by bindless index.

## Bindless entry points

Preferred form is the virtual-main system: `[ngpu_compute]` (likewise vertex/fragment) generates the real entry point, resolving resource handles and SV types. Plain structs broadcast as constant buffers; plain scalars are resource bindings too. Rust binds resources in declaration order.

```slang
import ngpu_std;

struct TimeUniforms { float time; };
struct Particle { float2 pos; float2 vel; };

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(TimeUniforms params, Scattered<Particle> particles, ThreadId id) {
    Particle p = particles[id.x];
    p.pos += p.vel * params.time;
    particles[id.x] = p;
}
```

`uniform` entry-point parameters map to push constants / resource bindings on SPIR-V (std430, offset 0), root constants at `b0, space0` on DX12, and an `EntryPointParams` struct at `[[buffer(1)]]` on Metal. No manual `[[vk::push_constant]]` is needed.

Direct `DescriptorHandle<T>` also works on SPIR-V and DX12 (Metal uses `ngpu_broadcast` instead):

```slang
uniform ConstantBuffer<TimeUniforms>.Handle uniforms;
float t = (*uniforms).time;
```

On Vulkan, `ngpu_std/descriptor_handle.slang` overrides `getDescriptorFromHandle<T>` because Slang's default bindings do not match ngpu's layout, which is organized by access pattern:

| Binding | Access | Slang types |
| --- | --- | --- |
| 0 | Scattered (any thread/address) | `RWStructuredBuffer<T>`, `StructuredBuffer<T>` |
| 1 | Broadcast (same address, cache-optimized) | `ConstantBuffer<T>` |
| 2 | Interpolated (hardware filtering) | `Texture2D<T>` with sampler |
| 3 | Direct spatial (2D/3D, read/write) | `RWTexture2D<T>` |
| 4 | Filter config | `SamplerState` |

The override declares `__DynamicResource<T>` arrays at these bindings and routes by `T.kind` and `T.descriptorAccess`. DX12 uses Slang's default `ResourceDescriptorHeap`.

DX12 caveat: use named indices, not arrays, in cbuffers holding buffer indices; array access fails on some configurations.

## Metal

Supported path: Apple silicon, macOS 13+ (Metal 3, Argument Buffers Tier 2, read-write texture tier 2). Intel/AMD Macs are unsupported and untested; a best-effort placement exists for other Metal 3 GPUs, and Polaris / pre-macOS 13 are below the floor.

Metal uses a `ParameterBlock`, not push constants. Its compiler rejects integer-to-pointer and pointer-to-integer `as_type<>` casts (pointer-to-pointer and value-to-value reinterprets are allowed), and Slang's `DescriptorHandle<T>` / `reinterpret<ConstantBuffer<T>>()` generate the rejected forms. So `NgpuBindlessResources` stores raw `uint*` pointers (written by `ArgumentEncoder.setBuffer()`), and access functions dereference first, then `reinterpret<T>` the data:

```slang
public T ngpu_broadcast<T>(uint slot) {
    uint* basePtr = gNgpu.uniformBuffers[slot];
    __target_switch {
    case metal:
        return reinterpret<T>(*basePtr);  // data, not the pointer
    default:
        T* ptr = (T*)basePtr;
        return *ptr;
    }
}
```

`ngpu_scattered<T>()` returns `reinterpret<RWStructuredBuffer<T>>(basePtr)`; Slang handles buffer types specially there, avoiding the integer casts.

## Shader files

Example and test shaders in this directory (`triangle.slang`, `game_of_life*.slang`, `particle_*.slang`, `depth_test.slang`, `vertex_color_2d.slang`, `test_*.slang`) plus `generate_mipmap.slang` (internal 2x2 box filter). Library registration writes `ngpu_std` sources to a temp directory for the Slang compiler to resolve imports, cleaned up when the `Runtime` drops.

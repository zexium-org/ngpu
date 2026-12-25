# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> Note: ngpu was derived from Goldy. Older entries below are inherited upstream
> history and may describe APIs, backends, bindings, or environment variables
> that ngpu has removed or renamed. Treat the current README and source as the
> authority for supported functionality.

## [Unreleased]

### Added

- **DX12 device-create diagnostics.** Debug mode now prints a `[ngpu dx12] device create` line per attempt (attempt number, thread, adapter id/name/vendor/device, WARP, debug/DRED/GBV state, prior successes and live logical-device count), the HRESULT on failure, and a line when a `LogicalDevice` is actually dropped (last `Arc`, possibly outside the device-lifetime lock). This discriminates concurrent-WARP-device exhaustion from teardown races when `D3D12CreateDevice` fails with `DXGI_ERROR_INVALID_CALL` under parallel downstream tests. Diagnostics only; no behaviour change.

- **DX12 debug diagnostics without trace flags.** Debug mode (debug builds, or `NGPU_DX12_DEBUG=1`) now drains the D3D12 info queue after command-list close, `ExecuteCommandLists`, and fence/timeline waits, printing actual debug-layer messages and any device-removed reason; previously the drain ran only under `NGPU_DX12_RT_TRACE=1`, so downstream debug CI showed zero-output failures with no debug-layer evidence. Barrier/dispatch/execute stage markers print under the new `NGPU_DX12_TRACE=1` (which also enables the debug layer, as `NGPU_DX12_RT_TRACE=1` does) and, capped at 256 per process, in plain debug mode. Diagnostics only; no behaviour change outside debug mode.

- **User-word overflow is a validation error.** Entry scalar parameters and `set_bindings`/`set_push_constants` words are limited to the 8 push-constant user words (`_uw0.._uw7`); more previously generated wrappers referencing nonexistent `_uw8+` (Slang undefined-identifier errors) or silently dropped excess words at dispatch. Both now fail explicitly, naming the entry or call and the count; move excess parameters into a broadcast struct.

- **P010 external import.** `TextureFormat::{R16Unorm, Rg16Unorm}` (all backends) and true 16-bit plane views for imported P010: Vulkan `VK_FORMAT_G16_B16R16_2PLANE_420_UNORM` dma-buf, DX12 `DXGI_FORMAT_P010` plane SRVs, Metal `R16Unorm`/`RG16Unorm` IOSurface planes. `PlanarVideoFrame::from_external` now yields those views (uploaded P010 keeps the packed-byte layout); sample them with the new `ngpu_sample_p010_unorm` helper. DX12 import rejects a shared resource whose format does not match the descriptor planes, Vulkan rejects zero `row_pitch` and acquires ownership before registering planes, and Metal destroys already-registered planes when a later plane fails, so a failed import leaks no textures or bindless slots.

- **Declare-miss validation (`NGPU_VALIDATION=declare`, included in `all`).** A dispatch/trace/draw that declares some but not all bound resources (latest `set_bindings`, plus vertex/index/indirect buffers; render passes check the pass union) is a validation error at `finish`, since barriers derive only for declared resources. Declaring nothing stays legal (explicit-barrier style). Off, it costs one flag test per bind/dispatch and tracks nothing.

- **YCbCr conversion capability and manual shader fallback.** `RuntimeFeatures::YCBCR_SAMPLER` reports hardware sampler conversion; it is clear on every backend today (Vulkan conversion needs an immutable sampler over a multiplanar view, which the separate bindless texture/sampler heaps cannot express, and DX12/Metal have no sampler-level equivalent). `api::video::YcbcrConversion::{from_features, for_device}` selects the path, currently always `ManualShader`. The manual helpers (`ngpu_sample_nv12/yuv420p/p010`, `ngpu_yuv_bt601/bt709/bt2020_pq/bt2020_hlg_*_to_linear`, limited and full range) now live in the registered `ngpu_std/color` module; they previously sat in the unregistered duplicate `shaders/ngpu_std__color.slang`, now removed. BT.601 output is in BT.601 primaries (the old orphan file claimed BT.709 primaries).

- **`CommandEncoder::clear_buffer`.** Native zero fill (`vkCmdFillBuffer`, Metal blit fill, DX12 zero-buffer copy / host memset) with offset and optional size; tracked as a copy write, so declared uses derive the following barrier. Offset and size must be multiples of 4.

- **External texture import (S6).** `Device::import_texture`, `PlanarVideoFrame::from_external`, `ExternalHandle::{DmaBuf, Win32Shared, IoSurface}`, `ExternalTextureDesc`, `ExternalFence` (`ExternalTextureDesc::acquire`, waited on the host at import), and `RuntimeFeatures::EXTERNAL_TEXTURE` (now `u16`). Implemented on mock, Vulkan (dma-buf incl. disjoint multi-fd, acquire/release barriers with `VK_QUEUE_FAMILY_EXTERNAL`, opaque-fd timeline semaphore), DX12 (`OpenSharedHandle` resource and fence), and Metal (`IOSurface` planes, `MTLSharedEvent`). ngpu duplicates fds; the caller keeps the originals.
- **MSAA (S5).** `RenderTargetDesc::sample_count` and `RenderPipelineDesc::sample_count` (`SampleCount::{X1, X2, X4, X8}`), automatic resolve into `RenderTarget::texture(i)` at pass end, and `RuntimeCapabilities::supported_sample_counts(format)`. Both descriptors need the new field (`SampleCount::X1` keeps previous behavior).
- **Mip levels (S4).** `TextureDesc::mip_levels` (0 = full chain), `TextureDataLayout::mip_level`, `Texture::mip_levels` / `mip_extent`, `Texture::bindless_id(access, mip_level)` (one UAV slot per level, one SRV for all levels), `CommandEncoder::generate_mipmaps` (Slang compute, 2x2 box filter), and `ReadbackRing::for_mip`. All backends support multiple levels; bindless slots track one sampled slot plus one storage slot per level. DX12 and Metal release the secondary sampled slot of `DirectInterpolated` textures on destroy, and DX12 includes every slot in retirement requirements.
- **Multiple render targets (S3).** `RenderTargetDesc::color_formats` (1 to 8), `RenderPassDesc::colors: &[ColorAttachment { target, index, load, store }]`, `RenderPipelineDesc::targets: &[ColorTargetState { format, blend, write_mask }]`, `ColorWrites`, `StoreOp`, `LoadOp<T>`, and `RenderTarget::texture(index)`, exposing a color attachment as a sampled bindless texture without a copy.

### Changed

- `Texture::bindless_id` takes a `mip_level` argument. `TextureDesc` and `TextureDataLayout` gain `mip_levels` / `mip_level` (use `1` / `0` for previous behavior).
- `TargetLoad` is replaced by `LoadOp<Color>`. `RenderTargetDesc::format`, `RenderPipelineDesc::target_format`, and `RenderPipelineDesc::blend` are removed. `copy_render_target_to_texture` copies color attachment 0.
- Mesh pipelines keep a single color target.
- The Vulkan backend uses `vulkane::raw` (pinned `=0.53`) through an internal facade instead of `ash`; the `vulkan` feature no longer depends on `ash`. Public API unchanged.

### Removed

- **Legacy duplicate public API.** The crate root no longer exposes implementation modules or duplicate pipeline/context types; `ngpu::api` is the sole public API (specialized functionality under `ngpu::api::{readback, video, slang, shader_cache, shaders, instrumentation, tracy}`, macros at the crate root). Mesh pipelines use `Device::create_mesh_pipeline` and `RenderPass::set_mesh_pipeline` / `draw_mesh_tasks`; context diagnostics and signal polling live on `Queue`.
- **CPU dispatch and CPU backend.** `Scheme::cpu_node`, `SchemeCpuNodeBuilder`, `NodeKind::CpuDispatch`, `goldy::cpu_dispatch`, `goldy::cpu_shaders`, `BackendType::Cpu` (`GOLDY_BACKEND=cpu`), `ShaderTarget::HostCallable`, and `Validation::host_access` are gone.

### Fixed

- **sRGB storage textures are a validation error.** `Device::create_texture` (and the texture pool) now reject an sRGB format (`Rgba8UnormSrgb`/`Bgra8UnormSrgb`) combined with a storage kind (`Direct`/`DirectInterpolated`) on every backend, before any native call. sRGB formats have no typed UAV/storage view: on DX12 the typed `R8G8B8A8_UNORM_SRGB` UAV was a debug-layer error (id 342) that removed the device (id 232), after which every later `D3D12CreateDevice` in the process failed with `0x887A0001` (ephekta's invalid-target test on WARP). Use the non-sRGB UNORM format for storage and convert in the shader, or `Interpolated` for sampled sRGB. The surface compute-scratch texture is created inside the backends and exposed as a borrowed `Direct` texture, so surface frames are unaffected.

- **Metal bindless argument buffer is a Private snapshot on every device.** Slot encodes and frame-table rows were host-written into the single Shared argument buffer/table that the GPU read directly on Apple-family placement; host writes are not ordered before later dispatches (the same stale-read hazard `buffer::write` blit-copies around), and the mipmap stage results varied run to run on the Apple Paravirtual device (sampled/storage reads and writes landing or zeroing inconsistently, even with tests serialized and each dispatch waited). The Shared buffers are now CPU staging only: `stage_bindless_uploads` blit-copies them into Private GPU buffers in command-buffer order on every placement, as the discrete path already did. That alone did not cure the variance (F/G/K landing, the rest zero), so residency declaration order was fixed next: compute encoders now resolve the residency lists at encoder-open time instead of declaring a snapshot taken once per submission (recording can create/destroy resources and reuse slots after that snapshot), and the GPU argument buffer, frame table, and selector are all declared with `useResources` on compute and render encoders (previously only the table, read-only), so hazard tracking orders the snapshot blit writes before dispatch reads. Hosted macOS CI is the judge: stable all-landing stages confirm it, continued variance refutes it and moves suspicion below residency declaration.

- **Bindless SRV/UAV access mismatch is a validation error.** `BindlessId` now carries its descriptor access, and `set_bindings` (compute, ray-tracing, render) validates it against the shader parameter type unconditionally: `Scattered<T>`/`DirectSpatial<T>` need a Write/ReadWrite (UAV) id, `BufRO<T>`/`Interpolated<T>`/broadcast/sampler/accel a Read (SRV/CBV) id. Previously only the category was checked, so a Read id bound to a `Scattered<T>` parameter silently read zeros on DX12/WARP (ephekta's composite params, instances, quads, lights, and post params all read zero while lavapipe passed); the DX12 slot-kind check that knew this ran only under layout validation.

- **Declared first write derives the initial-state barrier.** An untracked resource (fresh, or forgotten after a host write) got no derived barrier, so a declared write ran in the initial state: DX12 storage buffers rest in COMMON, where UAV writes are invalid and WARP drops them silently (ephekta's readback staging and geometry scratch buffers read back all-zero on WARP while lavapipe passed), and Vulkan images rest in UNDEFINED. `needed_barrier` now returns a `PRESENT_READ`-before barrier for untracked writes; reads still derive none (COMMON promotes to shader-resource/copy reads, and a host write's post-copy barrier already made it visible). DX12 maps the initial side to `SYNC_ALL`/`ACCESS_COMMON` for buffers (`SYNC_NONE` must pair with `NO_ACCESS`; the first version paired it with `COMMON` and panicked on WARP).

- **Metal mip storage views are declared resident.** Each mip level's storage slot encodes a texture view, which is its own `MTLTexture` resource; residency, render-pass declaration, and compute memory barriers named only the parent texture, leaving the views non-resident for argument-buffer access (shader reads returned zero and writes were dropped, so `generate_mipmaps` produced zero levels on Metal). All three now include every storage view.

- **DX12 direct-queue submits retire recorded resources on the submission fence.** Acceleration-structure builds and `DispatchRays` route to the DIRECT queue, whose finish path dropped pending deletions (the TLAS instance-descriptor upload buffer), staging-belt finishes, and GPU-profile resources immediately after `ExecuteCommandLists` instead of deferring them to the fence as the compute route does, freeing the instance buffer while the TLAS build could still read it. `NGPU_DX12_RT_TRACE=1` now also logs the submit route, every acceleration-structure barrier (VA, sync, access), TLAS instance/BLAS addresses, and deletion-drain timing.

- **Windows DXIL compilation no longer needs a Windows SDK DXC on `PATH`.** `build.rs` fetches the latest DXC release alongside Slang and embeds `dxcompiler.dll`/`dxil.dll` next to the Slang libraries; previously DXIL compilation failed with `error[E52002]: pass-through compiler not found` outside ngpu's own CI, which added the SDK to `PATH`. The extracted-library cache sentinel now covers the embedded file set, so existing caches re-extract once.

- **`Scheme::compiles_pending` follows the fusion phases with work outstanding.** A never-submitted scheme is not pending, and recording before the first submit leaves it so. After a submit, fusion is unplanned until the next submit plans, then compiling until compiles land and a later submit promotes them; only those two phases report pending. A structural change returns to settling, not pending until the following submit survives. Submits never wait on background compiles, and phases are per scheme.
- **A fused sequential reduction shared by every element is computed once per workgroup** when fusion may reassociate: threads split the extent, combine partials in shared memory, and broadcast. Exact fusion still reduces sequentially per thread. Successive shared reductions fence the scratch between broadcast and next partial; reached barriers are what the fusion cost model prices. On lavapipe the norm-plus-product kernel is still about 1.5x the unfused dispatches (follow-up).

### Added

- **Surface format, alpha mode, capabilities, typed acquire errors** — `SurfaceConfig::format_preference` and `alpha_mode`, `Surface::capabilities`, `SurfaceFrame::suboptimal`. `Surface::begin_frame` reports `NgpuError::Surface(SurfaceError)` (`Outdated`, `Lost`, `Timeout`, `Occluded`); zero-area `resize` returns `Occluded`. `GpuBackend::create_surface` takes `&SurfaceConfig`.
- **Buffers past one storage binding** — `RuntimeCapabilities::storage_binding_range` reports bytes per storage binding (Vulkan `maxStorageBufferRange`, 128 MiB on lavapipe; unbounded elsewhere); `Runtime::storage_binding_range` is the value in use, lowerable via `RuntimeDescriptor::storage_binding_range`. A larger buffer's descriptor covers its first range; the rest binds through windows starting half a range apart. A tensor view binds its starting window with offsets counted from there, so views up to half the range bind everywhere; wider views past their window are a record error naming the range. Matrix products bind operands the same way, splitting dense products into per-window row runs. Fused kernels bind the buffer's own descriptor, so views past the first window run as recorded.
- **BF16 products fuse** — storage accesses name their encoding: one f32 per word, or two BF16 halves (even element low). BF16 matrix-vector, its indexed form, and untransposed BF16 matrix products lift as contractions over the encoded weight and fuse like f32; each read widens to f32, preserving recorded bits. Mixed f32/BF16 buffers bind once as words, f32 reads reinterpreting a word. Outputs are f32; a buffer stored and read as halves in one kernel is not fused. The interpreter and cost model account for widening and halved bytes.
- **`max_reduce_into` / `min_reduce_into`** — `_into` forms of the max/min reductions, with or without the reduced axis. Identity entries (e.g. `-1e30` for max beside zero weights) let fixed-width reductions cover partly filled axes.
- **Bounded stores** — `TensorRecorder::store_at` stores one value per row at `position` in a history's last axis, nothing past the last slot: the non-wrapping counterpart of `cyclic_store_at`. Fusion composes it; a past-end position rewrites a slot with its contents, preserving bits. Positions are below 2^31, as for cyclic stores.
- **Integer casts fuse as the value they read** — `cast_into` of one `u32`/`i32` into f32 reads the value at kernel run time, so position-derived numbers fuse and one kernel serves every position. `u32` values are below 2^31.
- **Described dispatches** — `TensorRecorder::describe(node, exact, f)` states an authored dispatch as the tensor operations `f` records, without recording them. Fusion composes the node as those operations, all or none; elsewhere the authored kernel runs. Buffers only the description writes are not stored by a fused region. Inexact descriptions (`exact = false`) join regions only under `ArithmeticPolicy::Relaxed` or reassociating contractions. The scheme binds every buffer the description binds: dropping description-only scratch makes the next submit return `GoldyError::StaleResource`, and a fused node does not bind scratch its kernel never touches. Losing the description (`set_node_pipeline`, changed `set_node_dispatch`) stops binding that scratch.
- **Cyclic stores and window dots** — `TensorRecorder::cyclic_store_at` stores at `position % width`; `cyclic_window_dot_at` computes the causal row dot over a history already holding the current value; `cyclic_dot_at` is both in order. Histories may have several row axes and any strides.
- **`min_scalar_into` / `max_scalar_into`** — `_into` forms of the scalar bounds.
- **Cyclic row dots** — `TensorRecorder::cyclic_dot_at` records a position-addressed history update and causal dot as generic tensor algebra; fusion can absorb update, dot, and neighboring elementwise ops.
- **`tanh` and `sigmoid`** — unary tensor ops (plus `_into` forms) and `goldy::gpu::tanh` / `goldy::gpu::sigmoid` intrinsics. For `|x| < 0.5` both use the odd Taylor series through `x^11`; `tanh` is +/-1 in f32 for `|x| >= 10` (softcaps 25 and 30 included) and skips `exp` there; `sigmoid` evaluates `exp` only on non-positive arguments. They fuse like `exp`. `goldy_shader_ir::algebra::UnaryOp` and `goldy::kernel::ir::BuiltinFn` gain `Tanh` and `Sigmoid` (exhaustive matches need new arms); generated Slang calls `goldy_tanh` / `goldy_sigmoid` in `goldy_exp`.
- **`goldy::Validation`** — per-instance checks (`layout`, `gpu_api`, `timeline`, `scheme`, `host_access`, `fatal`) via `Instance::with_validation(v)`, reported by `Runtime::validation()`. `Instance::new()` uses `Validation::from_env()`, so `GOLDY_VALIDATION`, `GOLDY_VALIDATE_LAYOUTS`, and `GOLDY_VALIDATION_FATAL` only set the default.
- **Deposit `<<`** — `(&deposit << &data)?` tenders a per-submission memory-exchange occurrence (`Shl` on `&DepositTransaction`, offset 0); `write` / `write_data` remain for offsets and partial fills. Mirrored in Python, C++, C#, and ffi-client.
- **Host claims** — `(&mut submission >> &parcel).take::<T>()` (`PendingHostRead` / `HostView`) realizes a public CPU read after the submission gate. Host-coherent media map in place; others copy through a context staging pool. `BufferFlags::CPU_READABLE` is a placement hint backends may honor with a mapped pointer (`RuntimeCapabilities::has_zero_copy_storage_readback`).
- **Dense tensor layer** (`tensor` feature, default-on, independent of `graphics`) — shapes, dtypes (`F32`/`U32`/`I32`), checked views, broadcasting, and a `TensorRecorder` recording tensor algebra into the Scheme. Semantic MatMul stays the native GEMM/GEMV path; other ops are portable `#[goldy::compute]` kernels. Not an ML framework. C / C++ / Python / ffi-client expose acquire, add, matmul, and fill; NumPy conversion copies through memory exchanges.
- **Semantic MatMul** — `scheme.matmul(label, MatMulDesc)` records a backend-neutral GEMM/GEMV node: CUDA uses cuBLAS GEMM and single-pass `gemv_f32` GEMV, Metal uses MPS, other backends portable stdlib kernels. `GOLDY_MATMUL=library|fallback` forces the path. Realization happens on first submit and is retained.
- **Retained kernel definitions** — `#[goldy::compute]` kernels keep their structured `ShaderKernel` beside the canonical Slang (`KernelDef::definition` after `prepare`, `<kernel>::definition()` without a device). `goldy::kernel::ir` splits lowering into `lower_body` and `assemble_virtual_entry`; `ShaderKernel::rename_symbols` / `namespaced` give collision-free names. Groundwork for fusion.
- **Explicit kernel fusion** — generated kernels gain `invoke(args..)` returning an `Invocation`; `FusedKernel::prepare` composes invocations into one pipeline and `FusedKernel::record` records one dispatch node. Intermediates are still stored and results match the unfused sequence byte for byte. Stages must share workgroup size and grid, and shared written parcels must be accessed at the thread's own index, else `FusionError::Rejected` (`FusionRejection`). Tensor-bound kernels are not yet fusable. `goldy::kernel::ir::compose` exposes device-free composition.
- **Fused specialization** — a fused dispatch is one specialization site: stable scalars bake in, and a changed baked scalar demotes to the universal fused pipeline, never the constituents. `FusedKernel::id` is a stable `KernelId` from constituent ids, the argument map, and workgroup size; equal ids share variants within a scheme. `FusedKernel::scalar_slot(stage, formal)` and `FusedDefinition::scalar_origins` map fused slots to constituent scalars. `RecordedDispatch::node` returns the recorded `NodeId`.
- **Value forwarding** — a fused dispatch keeps a parcel element crossing stages at the thread's own index in a register; consumers read the producer's value and every store still lands. On for every fused definition (`FusedDefinition::forwarded`); `FusedKernel::prepare_conservative` / `FusedDefinition::conservative` keep every load.
- **Automatic fusion of retained schemes** (off by default; `Scheme::set_automatic_fusion(true)` per scheme, `GOLDY_FUSION=1` otherwise) — fuses each maximal run of adjacent generated-kernel dispatches that admission accepts. The plan derives once the structure survives a submit; fused pipelines compile on worker threads while recorded dispatches keep running, then switch in one structural re-record. The recorded graph is never rewritten; recording, `include`, or re-pipelining/re-gridding a constituent returns to it. Regions re-promote from the fused-pipeline cache; a failed compile leaves its region unfused. `set_node_param` reaches the fused dispatch. `Scheme::fusion_report` lists regions and rejected runs; `ReplayStats` counts `fusion_promotions`, `fusion_fallbacks`, `fusion_compile_failures`; `test_support` gains `FusionCompileFault`. Semantic regions round each operation's product before another reads it (`goldy_exact_mul`) and divide means through `goldy_exact_div`, so devices cannot contract across stored boundaries or fold constant divisors into reciprocal multiplies.
- **`Scheme::compiles_pending`** — whether a later submit may change what the scheme runs with nothing else changing (a variant/fused kernel compiling or unswapped, or a submitted scheme's fusion plan unmade). Never-submitted schemes are not pending. Submits never wait; submit back to back until it returns `false` for the steady state.
- **Scheme-local temporaries** — `Scheme::temporary_buffer::<T>(len)` declares a `Temporary` existing only within one submission, bound like a buffer. Structural submits place temporaries on transient-pool buffers; same-shape, non-overlapping lifetimes share one. A temporary only one fused region binds lives in registers with no storage (`FusedDefinition::elided`, `FusionRegion::elided`). `FUSION_ABI_VERSION` is 3.

### Removed

- **Breaking (source):** `Scheme::keep_alive`. A scheme binds parcels but does not own their lifetimes; dropping a bound buffer makes the next submit return `GoldyError::StaleResource`. Scheme-only scratch belongs to the recording code: acquire it once (`Runtime::acquire_buffer`, `Tensor::zeros`), hold it beside the schemes, write with `_into` forms, bind inside `Scheme::group` / `include`.
- **Breaking:** `goldy::layout_validation_enabled()` (read `Runtime::validation().layout`) and `test_support::HostAccessOverride` (use `Instance::with_validation(Validation { host_access: true, .. })`).
- **Breaking:** `WithdrawTransaction`, `WithdrawClaim`, `WithdrawBytes`, `MemoryExchange::bind_withdraw` / `bind_withdraw_texture`, task-graph `WithdrawRead`, and matching C / C++ / Python / .NET / ffi-client symbols. Host reads use host claims.
- Deprecated `Instance::create_runtime` / `create_runtime_for_adapter`, `Runtime::flush_texture_uploads`, `Scheme::lease_*` / `lease_handle` / `lease_buffer_handle`, `Texture::write` / `write_region`, and the `goldy_scheme_lease_render_target` forwarders. Mint leases from `Context`, construct runtimes via `request_adapter` then `request_runtime`, upload textures via `MemoryExchange::bind_deposit` or `Runtime::acquire_texture(..., init)`.

### Changed

- **Push ABI 6** (breaking) — native push/root constants shrink from 96 to 44 bytes (8 user words + 3 frame-table routing words). The 13 tensor launch words and `_ngpu_tensor_meta` are removed, with `CudaLaunchArgKind::LaunchWord`, `LAUNCH_WORD_BASE`, `MAX_LAUNCH_WORDS`, and `split_bind_words`. `PushLayout::reserved` is now `PushLayout::routing`; `DISPATCH_BATCH_STRIDE` is 56.
- **No waiting on background compiles** (breaking, test support) — `test_support::wait_for_specialization_compiles` and `wait_for_fusion_compiles` are removed; submit back to back until `Scheme::compiles_pending` is `false`.
- **Generated-kernel push ABI 5** (breaking) — push/root constants shrink from 128 to 96 bytes, removing the obsolete 32-byte bindless-index region (resources resolve through the frame table). User words at bytes 0-31, routing/launch at 32-95; `KERNEL_ABI_VERSION` is 5.
- **Exact fusion where compilers contract** (breaking) — `RuntimeCapabilities::fp_contraction` reports how far each device's compilers contract (`FpContraction::Never`, `Expression`, `Unmarked`, `Anywhere`). Under `MatchRecorded`, automatic fusion declines exposed arithmetic (unrounded products added, exact descriptions adding products, floats carried between stages where unmarked ops contract, regions with no guarantee), reported as `FusionRejection::Contraction { stage }`; `Relaxed` still fuses. Source-breaking: `RuntimeCapabilities` gains `fp_contraction`, `goldy_shader_ir::algebra::Target` gains `contraction`, `FusionRejection` and `LowerError` gain `Contraction` and are `#[non_exhaustive]`. `algebra::contracted_output`, `Term::adds_unrounded_product`, and `FusedDefinition::carried_float` report the patterns.
- **Cyclic entry points validate before recording** — `cyclic_dot_at` checks every view (including `state`/`out` writeable) before recording the store, and errors name the view at fault (`src`, `out`, `weight`, `state`, `position`).
- `goldy_shader_ir::algebra::IndexSource` literals now specify `add` and `modulus` (`0` and `None` preserve previous behavior).
- **Generated-kernel arithmetic is explicit** — `Scheme::set_arithmetic_policy` selects `ArithmeticPolicy::MatchRecorded` (default) or `Relaxed`, choosing separately cached variants of recorded kernels, stdlib matrix kernels, and fused replacements. On Metal, `MatchRecorded` uses safe arithmetic transformations with fast math functions; `Relaxed` permits fast arithmetic within kernels and across removed boundaries. Authored shaders are unchanged. Metal materializes only the initially selected variant. `prepare_kernel_for_policy`, `prepare_for_policy`, and `TensorKernels::new_for_policy` select the initial variant; `FusionArithmetic` and former Scheme method names remain deprecated aliases.
- **`matmul_indexed_batch_into` reads strided F32 slabs** — an F32 weight needs only packed rows, so a narrowed row run of a `[slabs, n, k]` tensor is a weight without a copy. BF16 weights stay contiguous.
- **Less host work per retained resubmit** — cross-submit planning reads parcel sync state under its lock instead of cloning ledger snapshots, the Vulkan bindless slot table uses Fx hashing with inline per-context entries, and resubmit finds its retained command buffer by key. Plans unchanged; Inkling Mini submitting-thread CPU on lavapipe drops from about 3.4 to 2.5 ms per token.
- **Vulkan device creation** requests surface extensions, `VK_KHR_swapchain`, `fragmentStoresAndAtomics`, `shaderDrawParameters`, `shaderFloat16`, `shaderInt8`, `shaderInt16`, and `shaderInt64` only when advertised. A graphics queue family is still required.
- Compute partition split — `RuntimeDescriptor::compute_partition_split` selects the policy; unset keeps the backend default (`None` on Metal, CUDA, WebGPU; `BarrierCost` on Vulkan, DX12, CPU). `GOLDY_PARTITION_SPLIT=none|barrier|overlap|overlap:<head>,<growth>` overrides when it parses; unrecognized values are logged and ignored. Fixed at runtime creation.
- **Metal commits large compute partitions in chunks** — `RuntimeCapabilities::compute_partition_split` (a `ComputePartitionSplit`) replaces `split_compute_partitions_on_barrier_cost`. `EncodeOverlap` commits pure-compute partitions in command buffers of 8, 16, 32, ... schedule nodes, boundaries depending only on schedule shape. Vulkan/DX12 keep `BarrierCost`; CUDA and WebGPU keep one partition. Upload fusion folds only upload-only partitions into the next compute partition.
- **Less host time per Metal submit and wait** — commits with no host wait/write run on the submitting thread when the worker is idle. Predicted-length host waits sleep, then poll the timeline event with `wfe` (completion observed about 50 us after finish vs 100 us for `waitUntilCompleted` on M1), falling back to `waitUntilCompleted`. Dispatch labels become debug groups only under GPU capture or `GOLDY_METAL_DEBUG_GROUPS=1`. Encoding no longer clones partition commands; `useResources` lists each `MTLBuffer` once without withdraw staging; retained graphs keep slot sets; cross-submit sync reads only touched stamps; host claims read into the returned view. A 15M llama decode step on M1 drops from 1.80 to 1.65 ms.
- **CUDA compiles compute pipelines off the backend lock** — Slang lowering, PTX compile, and module load run before `ComputePipeline::new` takes the mutex, as on Vulkan and DX12, so worker-thread compiles no longer stall submits.
- The child `Scheme::group` records onto reports its parent's `automatic_fusion`, so recorders see `set_automatic_fusion`, not only `GOLDY_FUSION`.
- CUDA GPU API validation no longer sets `CUDA_LAUNCH_BLOCKING=1` process-wide; a validated backend skips graph capture and synchronizes per op itself. A user-set `CUDA_LAUNCH_BLOCKING` still disables capture.
- **Breaking:** `TensorContext` is now `TensorKernels` (C `GoldyTensorKernels` / `goldy_tensor_kernels_*`, C++ / Python / ffi-client likewise): prepared portable tensor pipelines for a runtime, not a `Context`.
- **Breaking:** GPU-to-host reads are host claims via `(&mut submission >> &parcel).take::<T>()`, not an exchange; `MemoryExchange` is deposit-only. `BufferFlags::CPU_READABLE` is a placement hint with identical staged semantics without it. C ABI: `goldy_scheme_submission_take` / `take_texture` to `GoldyHostView`; C++ `SchemeSubmission::take`, Python `SchemeSubmission.take` / `>>`, .NET `SchemeSubmission.Take`, ffi-client `SchemeSubmission::take`.
- **CUDA host-claim readback** — withdraw staging is cacheable pinned host memory filled by one context-stream DtoH; `take()` no longer drains device-wide or copies twice.
- **Contiguous tensor indexing** — `GoldyTensorLayout` gains a `flags` word; packed views set `FLAG_CONTIGUOUS` and `goldy_tensor_offset` returns `offset + i` without per-axis div/mod.
- **Rank-specialized tensor indexing** — rank 1/2/3 shape contracts index through rank-specific helpers (rank 1 is `offset + i * stride`, no contiguity test). CUDA Ammon RMSNorm falls from 2.75 to 2.24 us.
- **Tensor layouts as launch facts** — element offsets travel as launch words (routing/launch portion of `PushLayout`, trailing argument on CUDA; first 13 tensors) and shape facts bake through the specializer, so nodes warm at first submit and promoted variants load no `GoldyTensorLayout`; offset-only differences share a variant. Portable kernels are ordinary `#[tensor]` kernels over views; the private `TensorOpMeta` parcel is gone. Identical in-flight warms share one compile. `KERNEL_ABI_VERSION` is 4. CUDA Ammon RMSNorm 2.24 to 1.70 us, residual add 1.50 to 0.86 us; stories15M decode about 1,990 to 2,160 tokens/s; warmup 0.42 to 1.45 s as variants compile at first submit.
- **Specialization stability is per node and event-driven** — scalar words unchanged since a node's first submit bake at that submit with no streak; changed words must hold for the warm/promote thresholds, counting submits regardless of scheme cleanliness. The predictor steps only newly declared, changed, compiling, or threshold-reaching sites. A word changing every frame costs one compile, dropped on first change. Promotions land as compiles do, possibly re-recording over two or three submits.
- **Breaking:** `KernelDef` gains a `definition` field and no longer implements `Eq` (`PartialEq` remains). Hand-authored and parsed Slang set it to `None`.
- **Breaking:** `ReplayStats` gains `fusion_promotions`, `fusion_fallbacks`, and `fusion_compile_failures`; `FusedDefinition` gains `forwarded`. `FUSION_ABI_VERSION` is 2.

### Fixed

- **A compile that panics no longer leaves its scheme pending** — panicked specialization/fusion workers now record a failed compile: the variant counts toward pinning, the region stays unfused.
- **Specialized variants are not lost to the cache** — compiles hand variants to the sites holding them instead of filing into the 16-entry cache first, so eviction order no longer changes how many submits settling takes; sites join any held compile of the same variant, finished or not.
- **Exact fusion keeps functions apart** — semantic regions under `MatchRecorded` now round `exp`/`log`/`sqrt`/`sin`/`cos` results (`Region::round_results`, lowering to `goldy_exact_sqrt` / `_exp` / `_log` / `_sin` / `_cos`), so devices cannot simplify e.g. `log(exp(x))` to `x`. `BuiltinFn` gains `ExactSqrt`, `ExactExp`, `ExactLog`, `ExactSin`, `ExactCos`. `Relaxed` unchanged. Byte equivalence does not cover zero sign or NaN bits, which Vulkan leaves open.
- **Validation accepts reads behind decidable guards** — constant guards decide their branch and other guards narrow covered reads through the compared affine expression, so concatenations like `i < 2 ? a[2i] : b[i - 2]` validate and fuse.
- **Vulkan storage descriptors stay within `maxStorageBufferRange`** — descriptors stop at the range and the rest binds through windows, fixing a `VUID-VkWriteDescriptorSet-descriptorType-00333` violation.
- **A runtime that compiled a fused kernel drops** — fused-kernel and stdlib MatMul pipeline caches moved from the runtime (whose cached pipelines held it alive forever) to its contexts, dropping with the last one; live contexts still share compiles.
- **Parallel C++ example builds no longer race on runtime libraries** — one `goldy_examples_runtime` target copies `goldy_ffi` and Slang libraries once, before examples link.
- **A gathered product past the slabs keeps its epilogue** — the zero now replaces each reduction reading through the out-of-range index, and the epilogue computed from it is stored, as unfused. Reads through such an index outside reductions decline the region.
- **A BF16 matrix-vector product holds only what its caller binds** — it binds the weight instead of the `TensorKernels` unit index vector in the unread slot, so dropping `TensorKernels` before replay no longer returns `GoldyError::StaleResource`.
- **BF16 products read views at any offset** — weight, `x`, `out`, and index view offsets are honored (weights may start in either half of a word; `x`/`out` must be contiguous, strided refused). Buffer-range/temporary BF16 operands count offsets in BF16 elements. Block-scaled GEMV refuses views starting past element 0. Stdlib matmuls that cannot form launch words fail at record time.
- **Fusion promotes on the same frame whether the compile cache is warm or cold** — the planning submit never promotes; promotion happens on the first later submit with all regions compiled, whichever scheme compiled them.
- **Submits no longer scan every stamp for a narrowed view** — stamp lookup scans only stamps on the same buffer, indexed on first miss. Sync plan unchanged.
- **Non-finite generated constants under relaxed arithmetic** — infinity and NaN emit through IEEE-754 bit patterns and `asfloat`, not division by zero.
- **`i32::MIN` in generated kernels** — emitted as `(-2147483647 - 1)`, not `-2147483648`.
- **Specialized semantic regions match their unfused dispatches** — regions round every sum, difference, product, quotient, and reciprocal an operation ends in (`goldy_exact_add` / `goldy_exact_sub` join `goldy_exact_mul` / `goldy_exact_div`; `BuiltinFn` gains `ExactAdd` and `ExactSub`); `Region::round_products` is deprecated for `Region::round_results`. Metal compiles structured generated kernels and exact fused variants with safe arithmetic transformations and fast math functions; authored shaders stay fully fast; `Relaxed` selects fast variants of both.
- **Gathered reads at another batch position** — lowering declines the region (`LowerError::GatheredRead`) instead of reading the wrong slabs.
- **Two gathered contractions in one fused part** — clamped index parameter names now carry the parameter, so generated Slang compiles.
- **`GOLDY_GPU_PROFILE` with batched dispatches** — a `DispatchBatch` takes one timestamp query pair on Vulkan and DX12 (previously overflowing the pool / shifting labels). The `chrome` export appends events instead of rewriting the file per event.
- **Topology re-records between schemes sharing a tensor** — registration folds a scheme's access per parcel, so schemes sharing a buffer through several views no longer dirty each other every submit.
- **Intel Mac Metal heaps** — device creation no longer aborts with `Shared storage mode disallowed`: Shared heaps/textures require an Apple-family GPU. Other Metal 3 GPUs are best-effort and untested (Private heaps/textures, device-local unflagged parcels, standalone Shared CPU-visible buffers; `GOLDY_METAL_PLACEMENT=discrete` forces that path). Floor: Metal 3, macOS 13, Argument Buffers Tier 2, read-write texture tier 2; outside it, an error. Apple silicon unchanged unless overridden.
- **Background compiles at exit** — dropping a `Scheme` joins its specialization and fusion compile threads instead of detaching them into Slang static destructors.
- **CUDA strided GEMV** — native `n = 1` MatMul passes `ldb` / `ldc` as cuBLAS `incx` / `incy` instead of assuming unit strides.
- **Odd-length deposits** — staging backing rounds up to whole words, avoiding DX12's structured-stride assertion.
- **Teardown after a backend panic** — buffer, pipeline, shader, surface, host-sink, context, and runtime teardown skip backend cleanup when the backend lock is poisoned, instead of panicking during unwind and aborting.

## [0.3.0] - 2026-09-19

### Changed

- **Breaking: `Runtime` replaces public `Device` and `RetainedPool`.** Construction is `Instance` to `Adapter::request_runtime(&RuntimeDescriptor)` to `Runtime::create_context()`. Retained parcels are acquired on `Runtime` (`acquire_buffer`, `acquire_texture`, `acquire_record`); `Context` remains a submission timeline exposing `runtime()`. C ABI uses `GoldyRuntime` / `goldy_runtime_*`; Python, C++, .NET, and `goldy-ffi-client` follow. No aliases or shims; backend `DeviceHandle` types stay private.
- **Examples present through Goldy types** — windowed examples bind `SurfaceExchange` and consume `Transaction` claims (or `MemoryExchange::bind_withdraw` under `GOLDY_EXAMPLE_CAPTURE`) instead of a shared `FrameSink` helper. Book-clip file I/O remains `CaptureDump` in `examples/common.rs`.
- **Leases are minted by the lessor.** `Lease<T>` is self-describing (`Arc` to backing and context), like `PresentLease`; mint with `Context::lease_texture` / `lease_buffer` / `lease_render_target`. Schemes intern a clone on first use so the backing outlives IR handles. Pool return happens when the last clone drops, epoch-gated by `parcel.last_referenced()`. A lease may be bound by several schemes on one context. FFI adds `goldy_context_lease_render_target`.

### Added

- **Static shader validation** (`GOLDY_SHADER_VALIDATION`) — opt-in checks over Slang's front-end IR at compile time, separate from and not implied by `GOLDY_VALIDATION=all` (a second compile plus whole-program analysis, reporting "not proven"). Value grammar: `all`, a check name (`bounds`), `-name` to exclude. Reader pieces (RIFF/fossil container, instruction tree, linking, debug info, CFG/dominators) live in `goldy::slang::ir`; checks are rules under `goldy::slang::shader_validation`. Entry points: `SlangCompiler::validate_shader(.., ShaderChecks)` to `ShaderValidationReport`, and `shader_validation::validate` for external `.slang-module` bytes.
- **Bounds check** (`GOLDY_SHADER_VALIDATION=bounds`) — interval analysis reporting every dynamic index into a fixed-length array/vector/matrix it cannot prove in `0 <= index < length`, with source location, entry-point call path, and what the index depends on. Interprocedural across helpers, generics, interface dispatch, `out`/`inout`, and imported modules; understands dominating guards, clamps, workgroup scans, padded-dispatch early-outs, and counted loops; flags eager `select(cond, arr[i], x)`. Runs regardless of target and optimization level; warnings only, never fails a compile. Report: `BoundsReport` (`ShaderValidationReport::bounds`); see `docs/src/design/shader-bounds-analysis.md`.
- **Examples in the book** — every `[[example]]` target has an mdBook page with description, run command, controls, a recording, and full Rust/Slang source inlined via mdBook includes. The gallery is the index; phantom entries (`headless_triangle`, `scheme_screenshot`) are gone.
- **`scripts/record_example_captures.sh`** — builds examples, runs each headlessly (`GOLDY_EXAMPLE_CAPTURE` packed RGBA), stitches frames with ffmpeg into `docs/src/assets/examples/*.webm`. Defaults to Vulkan; no Xvfb/x11grab.
- **Yielding scripts** — a `[goldy_compute]` shader may suspend a lane with `$yield(continuation, payload, state)` and resume in `[goldy_resume]` with a host/GPU handler's result. Payloads declare `[goldy_petition(Result = BufRO<E>)]`; continuations receive a `Resolved<E>` window into a runtime-owned arena (`is_null()` on rejection). `ComputePipeline::new` compiles continuations with the prologue; `SchemeNodeBuilder::yield_point(name, YieldPoint)` binds handlers (`YieldPoint::cpu` closure over `Petition` + `Promised<E>`, or `YieldPoint::node` dispatch); `Backpressure::{Stall, Drop}` picks overflow policy; `Scheme::yield_stats(node)` reports counters. One host-driven node runs yield/service/resume rounds as sub-schemes on the same context with double-buffered mailboxes.
- **`Interlocked*` on the CPU backend** — `goldy_exp`'s `InterlockedAdd` / `Or` / `Xor` / `Min` / `Max` / `Exchange` compile for the host-callable target as plain read-modify-write (lanes run serially).
- **Params-only scheme dirtiness** — `Scheme::set_node_pipeline`, `set_node_dispatch`, and `set_node_param` mark params-dirty instead of structurally dirty; the next submit re-records only partitions whose baked payload changed. The schedule cache keys on bindings; command lists key on a separate emission fingerprint. Structural mutations still drop all retained command lists.
- **`NodeId`** — finalizing a dispatch returns the node's identity, taken by `set_node_pipeline`, `set_node_dispatch`, and `set_node_param` instead of a raw index. Ids carry their scheme (foreign ids are rejected) and stay valid for the scheme's life.
- **`ReplayStats::clean_submits`** — submissions finding the scheme clean, reflecting scheme state on every backend (unlike `resubmit_hits`).
- **`ShaderModule::variant`** — retained source, search paths, and defines; `variant(extra_defines)` merges/overrides defines and allocates a new backend handle. Post-virtual-main source caches once per module (`OnceLock`).
- **Bakeable scalar params** — generated wrappers read each scalar `with_param` slot through a macro (`_GOLDY_SPEC_<ENTRY>_UW<slot>`) defaulting to the backend's read expression; defining it to a `u32` literal bakes the value with no source or layout change, so baked pipelines swap onto recorded nodes. Baking must not change binding layout (WebGPU drops bindings a baked variant stops reading). The primitive behind specialization prediction.
- **Shader specialization prediction** — retained schemes specialize their compute dispatches: per-site predictors count clean submits per scalar slot; after 2, a baked variant compiles on a worker thread; after 10 it binds as a params-only re-record. `set_node_param` on a baked slot restores the caller's pipeline in the same call. Invalidating slots need longer streaks; three failed compiles pin a site to its universal pipeline. Variants live in a bounded per-scheme LRU. Output is byte-identical; visible via `ReplayStats::specialization_warms` / `specialization_promotions` / `specialization_demotions` (new fields) and `Scheme::node_is_specialized`. On by default; `GOLDY_SPECIALIZATION=0` disables (`test_support::SpecializationOverride` pins tests). WebGPU and CPU decline via `GpuBackend::compute_pipeline_layout_follows_signature`.
- **Shader provenance** — `ShaderModule` keeps compile inputs in a shared `ShaderProvenance` with a process-unique id; every `ComputePipeline` carries an `Arc` to it, so variants compile after the caller drops the module. `ShaderModule::variant` wraps it.
- **Unlocked compute Slang compile** — `ComputePipeline::new` runs Slang outside `device.inner.backend.lock()` on Vulkan and DX12, seeding the stage cache before PSO create. Mock/CPU/Metal/WebGPU/CUDA keep in-lock compile until they implement `seed_compute_stage`.
- **`MeshPipeline` / `dispatch_mesh`** — mesh (+ optional amplification) pipelines on Vulkan (`VK_EXT_mesh_shader`), DX12 (mesh tier 1), and Metal (`MTLMeshRenderPipelineDescriptor` / `drawMeshThreadgroups`), recorded with `SchemeRenderPassBuilder::set_mesh_pipeline` and `dispatch_mesh`. Skip when `RuntimeCapabilities::mesh_shaders` is false; WebGPU/CUDA not wired.
- **`RuntimeCapabilities` RT / mesh bits** — `ray_query`, `ray_tracing_pipelines`, `mesh_shaders`, and `amplification_shaders` report adapter hardware. Slang plumbing accepts RT and mesh stages; reflection maps `RaytracingAccelerationStructure` to `ResourceKind::AccelerationStructure`.
- **`RayTracingPipeline` / `Scheme::trace_rays`** — one raygen, miss, and triangle closest-hit group with a backend-owned shader-binding table; Vulkan `vkCmdTraceRaysKHR`, DX12 `DispatchRays` (DIRECT queue). Skip when `RuntimeCapabilities::ray_tracing_pipelines` is false. Metal exposes `ray_query` only.
- **Graph validation (`GoldyError::Validation`)** — `Scheme::submit` always checks dependency cycles, mesh vs vertex command mix-ups, BLAS/TLAS misuse, and `BufferFlags::ACCEL_INPUT` on BLAS geometry, with `hint:` text. `GOLDY_VALIDATION=scheme` (alias `graph`) also requires Accel builds in the same scheme before RayQuery / TraceRays.
- **CPU dispatches in `Scheme`** — `Scheme::cpu_node(label)` records a serial host function whose parameters are its virtual main: one `&[T]` / `&mut [T]` (`T: bytemuck::Pod`) per bound parcel, then `u32` / `i32` / `f32` / `bool` scalars. Bindings stage through readback/upload copies (`Overwrite` skips the download, arriving zeroed), keeping device-resident allocation. A CPU dispatch is a full pipeline drain and never retains. New `goldy::cpu_dispatch` (`CpuArg`, `CpuMain`), `SchemeCpuNodeBuilder`, `NodeKind::CpuDispatch`. Textures not yet accepted.
- **`GOLDY_VALIDATION=host_access`** — page-protects CPU-backend parcel storage (page-aligned unshared mapping plus guard page); stray host pointers fault outside legal windows. Included in `all`.
- **`GOLDY_VALIDATION_FATAL=1`** — Vulkan Khronos ERROR messages fail Goldy `Result` calls and panic on backend drop, independent of `GOLDY_VALIDATION`. Lavapipe CI sets both (with `VK_LAYER_PATH`); Metal/DX12 jobs do not set it.

### Changed

- **Docs: what baking compiles** — the specialization design note states predicted variants are a full Slang + driver recompile, that Slang's default opt level leaves dead SPIR-V blocks the driver DCEs, and when that matters.

### Fixed

- **Slang diagnostics pointed one or two lines early in virtual-main shaders** — stripped `[goldy_*]` / `[numthreads]` / `[outputtopology]` spans now keep their newlines, preserving `#line 1` alignment.
- **`mandelbrot` ignored the run limit** — it now polls when a run limit is set instead of idling in `ControlFlow::Wait` past `GOLDY_EXAMPLE_TIMEOUT` / `EXAMPLE_TIMEOUT`.
- WebGPU bind-group cache keys include the exclusive pipeline identity, so structurally identical layouts from different PSOs are not reused.
- Tight (`src_row_pitch == 0`) `copy_buffer_to_texture_parcel` resubmits are not asserted as retention hits on WebGPU; they are standalone partitions.
- Game of Life render shader no longer uses `fwidth` (Slang's Metal fragment target rejects derivative builtins), restoring screenshot tests and the Python headless example.
- Python Game of Life examples pass `VertexBufferLayout.empty()` for the `VertexId` fullscreen pass, avoiding Khronos `VUID-vkCmdDraw-None-04007` under `GOLDY_VALIDATION_FATAL=1`.
- **Rust compute kernels (issue #78, initial design)** — `#[goldy::compute]` lowers a restricted GPU dialect to canonical `[goldy_compute]` Slang plus `KernelDef` / `KernelParam` ABI metadata (`goldy_shader_ir`); `Kernel::prepare` and typed `record(...).over_1d` / `.groups`.
- **CPU host-callable shaders (issue #292, initial debug path)** — `ShaderTarget::HostCallable` compiles Slang compute kernels via `getEntryPointHostCallable` on host buffers (`goldy::cpu_shaders`). Opt-in, not a production backend.
- **CPU compute backend (`GOLDY_BACKEND=cpu`)** — compute-only device JIT-ing `[goldy_compute]` kernels on host parcels; textures, samplers, and vertex/fragment shaders rejected. Never a platform default.
- Shared `KernelAbi` bridge for virtual-main: `try_kernel_def_from_source` and `emit_wrapper_from_kernel_def` share frame-table wrappers between Rust and raw Slang paths.
- `goldy_buf_len` helper for portable buffer `.len()` lowering on SPIR-V/DX12.
- Docs: Rust Compute Kernels; `GOLDY_DUMP_RUST_KERNELS` dump env var.
- CUDA+DX12 present scratch is a depth-3 ring independent of the DXGI image, with separate ready (CUDA-produced) and recycle (DX12-produced) fences, so compute N+1 does not wait present-copy N.

## [0.2.0] - 2026-07-23

Fondaco Machine rewrite. **Breaking** relative to 0.1.0: the imperative command-encoder API is gone; schemes, parcels, and exchanges are the public programming model.

### Added

- **Scheme-first API** — retained dependency graphs with ownership-derived ordering
- **Exchanges** — `SurfaceExchange` (present), `MemoryExchange` (withdraw/deposit)
- **Parcels** — stable handles for buffers, textures, and related GPU data
- **Contexts, retained/transient pools, VRAM allocator** — shared device-scoped pools
- **Compute-to-surface** — compute shaders write swapchain drawables directly
- **Growable buffers** — `Buffer::resize_to` with stable handles
- **Virtual entry points** — `[goldy_compute]`, `[goldy_vertex]`, `[goldy_fragment]` with `goldy_exp`
- **Metal backend** (macOS) — native Metal Tier 2+, not MoltenVK
- **DX12 Enhanced Barriers** baseline; Vulkan raised to **1.4+**
- **Language bindings** — Python (PyPI), .NET (NuGet), C++ (FFI)
- **21 Rust examples** — triangle through multi-window and headless workflows
- **`goldy_derive`** — `LayoutCheckable`, `StructuredBufferElement`

### Changed

- Submission settlement uses claim/`consume`/`discard` and `wait_until_settled`
- Imperative CPU readback paths replaced by `MemoryExchange` withdraw/deposit
- Slang compiler remains embedded at build time (override with `GOLDY_SLANG_PATH`)

### Experimental

- CUDA and WebGPU backends (feature-gated prototypes; not production-ready)

### Platforms

- Windows x86_64 (DX12 default, Vulkan optional)
- Linux x86_64 (Vulkan; Wayland surfaces)
- macOS aarch64 (Metal)

### Packaging

- crates.io packages exclude binding trees (`python/`, `ffi/`, `dotnet/`, `cpp/`, ...)
- Publish order: `goldy_shader_ir`, then `goldy_derive`, then `goldy`

## [0.1.0] - 2026-01-11

Initial release of Goldy, a modern GPU library for Rust.

### Added

- **Vulkan 1.3+ backend** — dynamic rendering and related modern features
- **DX12 backend** (Windows)
- **Slang shader compilation** — compile Slang to SPIR-V at runtime
- **Shader library system** — reusable modules with `import` support
- **Built-in `goldy_exp` library** — experimental shader utilities
- **Surface rendering** — window/swapchain via `raw-window-handle`
- **Render targets** — off-screen rendering with CPU readback
- **Compute pipelines**
- **Bind groups** — descriptor-set abstraction for uniforms and textures
- **18 examples** — triangle through compute particles and Game of Life

### Platforms

- Windows x86_64 (Vulkan, DX12)
- Linux x86_64 (Vulkan)
- macOS aarch64 (Vulkan via MoltenVK)

### Dependencies

- Slang compiler (auto-downloaded during build, or via Vulkan SDK)
- Vulkan 1.3+ capable GPU (2018+ recommended)

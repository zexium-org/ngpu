# Vendored Slang binaries

Cached [Slang](https://github.com/shader-slang/slang) compiler binaries.

```
slang/
├── manifest.json      # platform, repository, asset, and file patterns
├── bin/{platform}/    # downloaded libraries (gitignored cache)
├── include/slang.h    # unused; local reference for the FFI implementation
├── download.sh
└── README.md
```

## Latest-release fetching

No Slang version or SHA-256 is pinned. Every `cargo build` runs `build.rs`, which queries the latest GitHub release (`shader-slang/slang`, or `zeozeozeo/slang-android` for Android), selects the exact platform asset, and verifies the archive against the GitHub API SHA-256 digest. A verified cache in `bin/{platform}/` (or `OUT_DIR` for read-only checkouts) matching the latest tag/digest, with every library matching its download-time hash, is not redownloaded; a newer release or a missing/tampered library triggers a fresh verified download.

On Windows, `build.rs` also fetches the latest [DXC](https://github.com/microsoft/DirectXShaderCompiler) release and embeds `dxcompiler.dll`/`dxil.dll` next to the Slang libraries. Slang loads DXC by name as its DXIL pass-through compiler, so without this, DXIL compilation fails with `error[E52002]: pass-through compiler not found` on machines whose `PATH` has no Windows SDK DXC. When supplying Slang yourself (`NGPU_SLANG_PATH` or DLLs next to the executable), place `dxcompiler.dll` and `dxil.dll` in the same directory.

If the GitHub API is unreachable, a previously verified cache is used with a warning. With no verified cache, missing, incomplete, unsupported, or mismatched binaries fail the build. Set `GITHUB_TOKEN` or `GH_TOKEN` to avoid unauthenticated rate limits. To intentionally embed no compiler:

```bash
NGPU_ALLOW_MISSING_SLANG=1 cargo build
```

`./download.sh` prefetches the latest binaries for every platform (e.g. for release artifacts); it takes no version argument and verifies each archive the same way.

Tracking latest is intentional: an upstream release can change behavior or break compatibility without a change here; reproducibility is traded for always using the newest Slang.

## Runtime loading

Search order in `src/slang/loader.rs`:

1. `NGPU_SLANG_PATH` if set
2. Slang DLLs next to the running executable
3. Cache directory, extracted from bytes embedded at compile time

## License

Slang is Apache 2.0 with the LLVM exception: https://github.com/shader-slang/slang/blob/master/LICENSE

# Vendored Slang Binaries

This directory contains vendored [Slang](https://github.com/shader-slang/slang) shader compiler binaries.

## Structure

```
slang/
├── manifest.json      # Version and file list (source of truth)
├── bin/
│   ├── windows-x86_64/
│   │   └── slang-compiler.dll, slang.dll, slang-rt.dll, ...
│   ├── linux-x86_64/
│   │   └── libslang-compiler.so, libslang.so, ...
│   ├── macos-aarch64/
│   │   └── libslang-compiler.dylib, libslang.dylib, ...
│   └── ...
├── include/
│   └── slang.h
├── download.sh
└── README.md
```

## Who runs `download.sh`?

**Application developers do not.** `cargo build` runs ngpu's `build.rs`, which
downloads the pinned Slang version into `bin/{platform}/` when missing (or into
`OUT_DIR` for a read-only checkout), verifies the archive and every required
library against the SHA-256 hashes in `manifest.json`, then embeds those bytes
into the ngpu library. Missing, incomplete, unsupported, or mismatched
binaries fail the build instead of silently embedding an empty module.

For a build that intentionally embeds no Slang compiler, opt out explicitly:

```bash
NGPU_ALLOW_MISSING_SLANG=1 cargo build
```

Run `download.sh` when **bumping the pinned Slang version** or preparing **release
artifacts** that copy DLLs next to shipped binaries:

```bash
./download.sh              # version and hashes from manifest.json
./download.sh 2026.13      # explicit version; must match manifest.json
```

When bumping Slang, update `version`, every `archive_sha256`, and every
`file_sha256` in `manifest.json` together. File hashes are for the
dereferenced library bytes embedded by `build.rs`.

## How is slang.h used

It is actually unused. It is just a local reference for the ffi implementation.

## Runtime loading

At runtime ngpu loads Slang dynamically (search order in `src/slang/loader.rs`):

1. `NGPU_SLANG_PATH` if set
2. Slang DLLs next to the running executable
3. Cache directory — extracted from bytes embedded at compile time

## Version

Current pinned version: **2026.13**

## License

Slang is licensed under Apache 2.0 with LLVM exception.
See https://github.com/shader-slang/slang/blob/master/LICENSE


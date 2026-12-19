# Vendored Slang Binaries

This directory contains cached [Slang](https://github.com/shader-slang/slang) shader compiler binaries.

## Structure

```
slang/
├── manifest.json      # Platform, repository, asset, and file patterns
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

## Latest-release fetching

No Slang version or SHA-256 is pinned in this repository.

Every `cargo build` runs ngpu's `build.rs`, which queries the latest GitHub
release for the target platform (`shader-slang/slang`, or
`zeozeozeo/slang-android` for Android), selects the exact platform asset, and
verifies the downloaded archive against the SHA-256 digest returned by the
GitHub Releases API. If the verified cache in `bin/{platform}/` (or `OUT_DIR`
for a read-only checkout) already matches the latest tag and digest and every
cached library still matches the hash recorded when it was downloaded, the
archive is not downloaded again. A newer release, or a missing/tampered cached
library, triggers a fresh verified download.

If the GitHub API cannot be reached, a previously verified cache is used with
a warning. With no verified cache, missing, incomplete, unsupported, or
mismatched binaries fail the build instead of silently embedding an empty
module.

Set `GITHUB_TOKEN` or `GH_TOKEN` to avoid unauthenticated GitHub API rate
limits. For a build that intentionally embeds no Slang compiler, opt out
explicitly:

```bash
NGPU_ALLOW_MISSING_SLANG=1 cargo build
```

Run `download.sh` to prefetch the latest binaries for every platform, for
example when preparing release artifacts that copy DLLs next to shipped
binaries:

```bash
./download.sh
```

`download.sh` takes no version argument; it always fetches the latest release
and verifies each archive against the GitHub API digest.

Because builds always track the latest Slang release, an upstream release can
change compiler behavior or break compatibility without a change in this
repository. That is intentional; reproducibility is traded for always using
the newest Slang.

## How is slang.h used

It is actually unused. It is just a local reference for the ffi implementation.

## Runtime loading

At runtime ngpu loads Slang dynamically (search order in `src/slang/loader.rs`):

1. `NGPU_SLANG_PATH` if set
2. Slang DLLs next to the running executable
3. Cache directory — extracted from bytes embedded at compile time

## License

Slang is licensed under Apache 2.0 with LLVM exception.
See https://github.com/shader-slang/slang/blob/master/LICENSE

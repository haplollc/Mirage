# Contributing to Mirage

## Source layout

```
Mirage/
├── Package.swift                 ← SPM manifest
├── Frameworks/sdcpp.xcframework  ← prebuilt binary (gitignored, built by Scripts/)
├── Scripts/
│   └── build-xcframework.sh      ← cmake + ninja → libmirage-sdcpp.a → xcframework
├── Sources/
│   ├── CMirage/
│   │   ├── include/
│   │   │   ├── MirageC.h      ← public C header Swift imports
│   │   │   └── module.modulemap
│   │   ├── sd/
│   │   │   └── MirageC.cpp    ← C wrapper that calls sd.cpp internals
│   │   └── vendor/
│   │       └── sd-cpp/           ← git submodule, stable-diffusion.cpp pinned
│   └── Mirage/
│       └── Mirage.swift       ← public Swift API (Engine actor + types)
├── Tests/MirageTests/         ← XCTest suites (smoke + heavy)
├── Examples/                     ← single-file SwiftUI reference app
└── Resources/                    ← README hero images + sample outputs
```

## Building locally

You need cmake + ninja + Xcode 15+ + an Apple Silicon Mac.

```bash
git submodule update --init --recursive
./Scripts/build-xcframework.sh macos   # ~2 min, builds the macOS arm64 slice
swift build
swift test --filter MirageSmokeTests
```

For iOS device + simulator slices (slower, ~5-10 min total):

```bash
./Scripts/build-xcframework.sh ios
```

For the full XCFramework that ships in releases:

```bash
./Scripts/build-xcframework.sh         # all platforms
```

## Tests

**Smoke tests** (`MirageSmokeTests`) — fast (<10 s), always run. They check:
- The native lib loads and reports a sane version string
- Bad model paths raise `MirageError.modelLoadFailed` with a useful message

**Heavy integration tests** (`MirageHeavyIntegrationTests`) — slow, env-gated. Set `MIRAGE_TEST_MODELS_DIR` to a folder containing:

```
diffusion.gguf           (or z-image-turbo-Q3_K_M.gguf)
vae.safetensors          (or ae.safetensors)
text-encoder.gguf        (or Qwen3-4B-Instruct-2507-Q4_K_M.gguf)
```

then run:

```bash
MIRAGE_TEST_MODELS_DIR=~/Downloads/kiln-models \
    swift test --filter MirageHeavyIntegrationTests
```

Set `MIRAGE_TEST_OUTPUT` to save the tiny test image for inspection. To test projection callback isolation, ownership and cleanup with a synthetic sampler and no weights, run the standalone harness from this package.

```bash
./Scripts/test-preview.sh
MIRAGE_SANITIZER=thread ./Scripts/test-preview.sh
```

The harness uses the same C++ wrapper as the app. It interleaves 600 plain, successful and failed requests on six threads. It checks the callback context, invalid frames and clearing the global callback on every exit. It does not evaluate model output.

## Releasing

1. Bump `mirage_version()` in `Sources/CMirage/sd/MirageC.cpp`, the version test and the matching `sdcpp-X.Y.Z` tag in `Scripts/fetch-xcframework.sh`. Keep the exported symbol list in sync with the header.
2. Run `./Scripts/build-xcframework.sh all` for Apple Silicon, iOS devices and the iOS simulator. Run `swift test` and the native harness.
3. Check `ThirdPartyNotices.txt` against the pinned dependencies. Use `./Scripts/package-xcframework.sh` to check exports, reject local build paths and bundle the notices. Inspect the archive and pin its SHA-256 as `expected` in the fetch script before committing.
4. If publishing binaries, attach `sdcpp.xcframework.zip` to the matching tag. The package uses a local binary target. The fetch script compares GitHub’s digest and the downloaded file against the pin. It checks the notices, header and exported functions before replacing the current framework. When that release is unavailable, it builds the pinned sources.

## Updating stable-diffusion.cpp

```bash
cd Sources/CMirage/vendor/sd-cpp
git fetch origin
git checkout <new-commit-sha>
cd ../../../..
./Scripts/build-xcframework.sh
swift test --filter MirageHeavyIntegrationTests
```

If `MirageC.cpp` doesn't compile, sd.cpp's public C ABI changed — check `vendor/sd-cpp/include/stable-diffusion.h` and update the wrapper. Keep the public `MirageC.h` ABI stable across these bumps.

## Memory profiling on iPhone

Use Xcode Instruments → Allocations + Metal Frame Capture. The hot spots:

- **Model load** — diffusion + text encoder + VAE all hit GPU memory simultaneously. Tuning `keep_clip_on_cpu`, `keep_vae_on_cpu`, and `offload_params_to_cpu` in `MirageC.cpp::mirage_ctx_create` is how we shrink the GPU residency.
- **Sampling** — activations grow with image resolution. 1024² uses ~3-4× the GPU memory of 512².
- **VAE decode** — final spike at the end. Tile the decode if you're already at the memory ceiling.

## Filing issues / PRs

PRs welcome. Especially:
- Adding LoRA / textual inversion to the Swift API (sd.cpp already supports them)
- ControlNet
- Upscaler integration
- More model bundles on HaploApps' HF org

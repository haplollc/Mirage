# Mirage
Swift actors for on-device images, video and speech on iOS and Apple silicon Macs, backed by stable-diffusion.cpp, qwentts.cpp and Metal.

<table>
<tr>
<td align="center">
  <img src="https://raw.githubusercontent.com/haplollc/Mirage/main/Resources/sample-apple.png" width="220" alt="red apple, 256² Z-Image-Turbo, 4 steps, 28s" /><br/>
  <sub><i>"a single red apple on a white background"</i><br/>256² · 4 steps · <b>28s</b> · M-series Mac · Z-Image-Turbo Q3_K_M</sub>
</td>
<td align="center">
  <img src="https://raw.githubusercontent.com/haplollc/Mirage/main/Resources/sample-puppy.png" width="220" alt="golden retriever puppy in wildflowers, 1024² Z-Image-Turbo, 9 steps, 7.5min" /><br/>
  <sub><i>"a photorealistic golden retriever puppy in a sunlit field of wildflowers"</i><br/>1024² · 9 steps · <b>7.5min</b> · M-series Mac · Z-Image-Turbo Q3_K_M</sub>
</td>
</tr>
</table>

<p align="center">
[![Swift](https://img.shields.io/badge/Swift-5.9+-orange.svg)](https://swift.org)
[![Platforms](https://img.shields.io/badge/platforms-iOS%2017+%20|%20macOS%2014+-blue.svg)](https://swift.org)
[![SPM](https://img.shields.io/badge/SPM-compatible-brightgreen.svg)](https://swift.org/package-manager/)
  [![GitHub stars](https://img.shields.io/github/stars/haplollc/Mirage?style=flat)](https://github.com/haplollc/Mirage/stargazers)
  [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
</p>

<p align="center">
  <a href="https://buymeacoffee.com/jcbuilds"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" width="200"></a>
  <br>
  <sub>If Mirage is useful to you, a coffee keeps it going.</sub>
</p>

[Install](#install) · [Generate an image](#quick-start) · [Profile a model](#reproduce-a-profile) · [Tests](#tests)

Mirage can use GGUF diffusion models on Apple silicon without converting each one to Core ML. The package also exposes streaming text-to-speech with Qwen3-TTS. Load the models you need and release them when idle. The host app manages downloads, memory budgets, output review and any audio session.

## Supported model families

The shipped framework includes arm64 slices for iOS 17, the iOS simulator and macOS 14. Support in upstream sd.cpp does not guarantee a complete mobile bundle. Model families use different encoders and schedules. Test the exact weights, memory budget and device before exposing a model.

| Bundle | Inputs | Sampling |
|---|---|---|
| [Z-Image Turbo](https://huggingface.co/jc-builds/Z-Image-Turbo-iOS) | Qwen3 in `textEncoder`, Flux VAE, optional `taef1` | Euler, 8 steps, CFG 1 |
| [ERNIE Image Turbo](https://huggingface.co/jc-builds/ERNIE-Image-Turbo-iOS) | Ministral in `textEncoder`, ERNIE's own VAE | Euler, 8 steps, CFG 1 |
| [Chroma1-HD](https://huggingface.co/jc-builds/Chroma1-HD-iOS) | T5-XXL in `t5Encoder`, Flux VAE | Start with 28 steps and CFG 4 on Mac |

Review every component's terms separately. Individual bundle cards identify non-commercial terms for some FLUX VAEs. Weights are downloaded separately.

## Install

Clone as a local Swift package with recursive submodules. Run `./Scripts/fetch-xcframework.sh` before adding `.package(path: "Packages/Mirage")` to your project. The helper accepts a matching release with a GitHub asset digest, matching headers and the full native ABI. If there is no such release it builds the pinned source with Xcode, CMake and Ninja. The framework is ignored by Git.

## Quick start

```swift
import Mirage
import Foundation
import CoreGraphics

func generate(in directory: URL, prompt: String) async throws -> CGImage {
    let models = ModelFiles(
        diffusionModel: directory.appendingPathComponent("z-image-turbo-Q3_K_M.gguf"),
        vae: directory.appendingPathComponent("ae.safetensors"),
        textEncoder: directory.appendingPathComponent("Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        taeDecoder: directory.appendingPathComponent("taef1.safetensors")
    )
    let engine = try await Task.detached { try Engine(models: models) }.value
    try Task.checkCancellation()
    return try await engine.generate(.init(prompt: prompt, width: 512, height: 512, steps: 8))
}
```

Reuse a loaded engine across short consecutive requests. `Task.cancel()` signals image and video sampling and requests a stop before the next speech decode step. Wait for the operation to return before loading another multi-GB engine. The loader and individual compute kernels may finish their current work first. Native image and video pixel buffers are owned by the returned CGImages and survive engine release.

For progressive images, use the overload below on an engine whose model supports color projection.

```swift
let finalImage = try await engine.generate(request, previewEvery: 2) { step, image in
    // Send this approximate frame to a bounded processing queue.
    // Apply your output policy before displaying or storing it.
}
```

The callback borrows the sampling thread. Return promptly and never wait for a second render in it. The image owns a copy of its small pixel buffer. The final output still comes from the decoder. Some models have no projection. Keep a progress indicator available. Native preview registration is scoped to one call because the underlying sampler uses a process-wide callback. The original overload has no projection cost.

To keep the final VAE and use a compatible tiny decoder only for selected previews, set `models.previewDecoder` to its local URL before creating the engine. If you set `taeDecoder`, that choice also applies to the final image. Use `selectPreview` to choose before allocating intermediate pixels.

```swift
let image = try await engine.generate(request, previewEvery: 2, selectPreview: { step, ready in
    if step == 2 { return .projection }
    if step == 4 && ready { return .decode }
    return .skip
}) { step, preview in
    // Check the image before presenting it. Stop work when the view disappears.
}
```

The selector also runs on the sampling thread. Use bounded checks of visibility, thermal conditions and available memory. A missing tiny decoder skips a requested detail pass. The final VAE still runs normally. A hidden view can return `.skip` to avoid copying the latent tensor. Run `Scripts/test-preview.sh` with the default sanitizers and again with `MIRAGE_SANITIZER=thread` to check callback isolation.

See [the SwiftUI example](Examples/MirageExampleApp.swift). Use `MIRAGE_DEBUG_LOG=1` only with synthetic inputs in development. Native logs can include prompts and local paths.

## Running on iPhone

Physical devices have a process budget that can change at runtime. Validate on hardware with the same signing capabilities as the app. Large models may benefit from these entitlements on eligible devices.

```xml
<key>com.apple.developer.kernel.increased-memory-limit</key>
<true/>
<key>com.apple.developer.kernel.extended-virtual-addressing</key>
<true/>
```

### Metal compatibility

Set these compatibility flags before either ggml copy initializes. They avoid tensor and fused-kernel problems seen with some devices and mmap-backed weights.

```swift
@main
struct MyApp: App {
    init() {
        setenv("GGML_METAL_TENSOR_DISABLE", "1", 1)
        setenv("GGML_METAL_FUSION_DISABLE",  "1", 1)
    }
    // …
}
```

### Memory preflight

Use [os_proc_available_memory](https://developer.apple.com/documentation/os/os_proc_available_memory) on iOS before acquiring weights and check again before a large decode. Account for activations and output size, especially when chaining video. Treat the result as an estimate.

### Native symbols

Keep the partial link with `ld -r -exported_symbols_list` in `Scripts/build-xcframework.sh`. It hides the private ggml symbols so the host app can link another ggml revision through llama.cpp. This avoids mixing kernels and buffer layouts across the two runtimes.

The speech and diffusion implementations also use different classes named `BPETokenizer`. Weak C++ symbols can merge before hiding. All speech translation units compile with the same private tokenizer name. The build checks the vendor definition lists before linking. Removing this isolation can crash `qt_free` when a voice is released, even after successful generation.

### Memory tuning

The simulator uses CPU for diffusion, speech and upscaling because large tensor uploads can trap in the simulator Metal driver. On Apple silicon Macs and physical iOS devices the default backend assigns the text encoder, VAE and ControlNet to CPU. Diffusion uses Metal. Model parameters are mmap-backed, with `all=cpu,te=disk` on iOS and `cpu` on Mac. Both flash attention and direct convolutions are enabled. `Engine(models:decodeOnMetal: true)` moves decoding onto the default Metal backend. Reserve enough room for the target canvas using [recommendedMaxWorkingSetSize](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize). For quick previews, supply `taeDecoder` to use the smaller decoder. It trades fine texture detail for speed.

### Embedded Metal library

`GGML_METAL_EMBED_LIBRARY=ON` is forced in the build script so the `.metal` source is embedded as `.incbin` bytes inside `libmirage-sdcpp.a` and JIT-compiled on first use. The alternative (default) ships a precompiled `default.metallib` as a bundle resource and scans `Bundle.main` for it at runtime - which would either grab the wrong consumer's metallib (see symbol-collision above) or fail outright when the host app doesn't ship `default.metallib` at all.

### Progress callback

The native callback is process-wide. Serialize callers, hop to the main actor before updating UI, and filter out loading events.

```swift
Mirage.setProgressCallback { step, total, elapsed in
    guard total == 8, (1...8).contains(step) else { return }
    print("Step", step, "of", total, "seconds", elapsed)
}
defer { Mirage.setProgressCallback(nil) }
```

## Reproduce a profile

With the Z-Image bundle installed, run the following on an Apple silicon Mac. Each invocation renders the same synthetic still life with seed 493 and writes a new PNG. Set `FULL_VAE=1` to omit the tiny decoder. Add `METAL_VAE=1` to move decoding to Metal.

```bash
MIRAGE_TEST_MODELS_DIR=/path/to/bundle MIRAGE_TEST_OUTPUT=/tmp/eight.png \
  EDGE=512 STEPS=8 ./Scripts/profile-image.sh
```

On a 24 GB M2 the eight-step 512×512 generation took 82.8 s after load and the nine-step comparison took 98.7 s. Both used the tiny decoder. Load, thermal state and contention affect results. Separate full-decoder trials at this size took about 18–27 s on the CPU and 6 s with Metal for the final decode. These are engineering observations on one Mac. Benchmark on the intended device.

## Streaming speech

Initialize `SpeechEngine` with the matching talker and codec GGUFs. Select a voice from `speakers`. Call `try await engine.synthesize(text, speaker: voice) { samples in … }`. The closure receives mono Float PCM at 24 kHz on a native worker. Enqueue it on a bounded player and return promptly. Returning `false` stops that request. Calling `cancel()` on the owning Swift task also reaches the native decode loop. A later utterance can use the same engine.

The actors serialize calls per engine. Keep only one large model active at a time on memory-constrained devices. A short utterance on a 24 GB M2 showed process footprints of about 2.40 GB for the 0.6B Q8 custom voice and 3.47 GB for the 1.7B version, each including the 12 Hz Q8 codec and the test harness. Measure longer segments on target hardware before choosing a memory threshold.

## Getting the XCFramework

Run `./Scripts/fetch-xcframework.sh` to fetch the matching archive and check the release digest, headers and exports. If the archive is unavailable, the script builds the pinned sources. To build directly from source, run the appropriate build command. Use `MIRAGE_JOBS` to control Ninja parallelism.

```bash
git submodule update --init --recursive
./Scripts/build-xcframework.sh        # all platforms (~5-10 min)
./Scripts/build-xcframework.sh macos  # macOS arm64 only (fastest, ~2 min)
./Scripts/build-xcframework.sh ios    # iOS device + simulator
```

Then `swift build` / `swift test` work normally.

---

## Tests

```bash
# Fast smoke (always run, < 10s)
swift test --filter MirageSmokeTests

# Heavy integration (requires a folder with model files)
MIRAGE_TEST_MODELS_DIR=$HOME/Downloads/mirage-models \
    swift test --filter MirageHeavyIntegrationTests

# Synthesize, cancel, reuse and release a custom voice without playback
MIRAGE_TEST_SPEECH_DIR=/path/to/speech \
    MIRAGE_TEST_TALKER=qwen-talker-0.6b-customvoice-Q8_0.gguf \
    swift test --filter MirageSpeechTests
```

The integration tests skip without local weights. The speech test expects `qwen-tokenizer-12hz-Q8_0.gguf` next to the talker. Repeat with the 1.7B talker to exercise both sizes. The image tests check signal, dimensions, repeatability, cancellation and CPU/Metal decoder selection.

## Limitations

- The native bridge supports ESRGAN upscaling, image and video generation, and Qwen3 speech. LoRA, textual inversion and ControlNet controls are outside the current Swift API.
- Test physical memory, heat, background transitions and audio interruptions on hardware. Simulator speed is not representative.
- The loader accepts local paths. Hosts need to validate artifact identity and integrity before passing them in.

---

## Built by

[Haplo](https://haploapp.com) - on-device AI for iOS. The same engine powers Haplo's in-app image generation.

If Mirage shows up in your app, [tell us about it](https://twitter.com/jc_builds).

---

## Credits

- [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) - the engine doing all the actual work
- [`qwentts.cpp`](https://github.com/ServeurpersoCom/qwentts.cpp) for speech synthesis
- [`ggml`](https://github.com/ggml-org/ggml) - the tensor library underneath
- Apple's Metal team - for `ggml-metal` working at all on a phone
---

## More from Haplo

More open source from [Haplo](https://github.com/haplollc), built by the same solo developer:

- [ThinkingOrbs](https://github.com/haplollc/ThinkingOrbs): dotted, honestly-3D loading indicators for AI and agent interfaces in SwiftUI. Nine hand-tuned designs, two tuned sizes.
- [Minted](https://github.com/haplollc/Minted): turn any SVG into a physically-lit 3D gold medallion for SwiftUI.
- [Vesalius](https://github.com/haplollc/Vesalius): a map of your codebase for Claude Code, an on-device code graph with an MCP server, a CLI, a Mac app and a VS Code extension.
- [MuscleMapKit](https://github.com/haplollc/MuscleMapKit): interactive 3D muscle map for iOS. Shade muscles by how hard they were worked, spin the body, tap a group.
- [ProcessingField](https://github.com/haplollc/ProcessingField): a SwiftUI progress field, a grid of marks whose sizes describe one soft shape that drifts, folds and breathes while your app is busy.
- [Gepetto](https://github.com/haplollc/Gepetto): a browser agent for iOS and macOS that a person can take over at any time. Real WKWebView, small on-device models, a native SwiftUI panel.
- [ClayGlobe](https://github.com/haplollc/ClayGlobe): a claymorphic 3D globe for SwiftUI that plants a waving flag on every country you visit.
- [SiriGlass](https://github.com/haplollc/SiriGlass): the Siri drop from iOS 27, for SwiftUI. Liquid Glass that pours out of the Dynamic Island and lights up with your voice.
- [Scrubbers](https://github.com/haplollc/Scrubbers): twelve sliders you will want to touch, for SwiftUI. One view, one enum.
- [KoiPond](https://github.com/haplollc/KoiPond): a living koi pond for SwiftUI. Koi glide over any view, lily pads drift on top, and a Metal shader ripples and refracts it all.

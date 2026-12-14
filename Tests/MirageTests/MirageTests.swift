//
//  MirageTests.swift
//  Two test tiers:
//    - Fast (always run): verify the package compiles, native lib loads,
//      version string is well-formed, error reporting works for bad inputs.
//    - Heavy (gated on `MIRAGE_TEST_MODELS_DIR` env var): actually load
//      multi-GB weights + generate an image. Skip by default so CI
//      doesn't need to ship 6+ GB through every PR.
//
//  Heavy-test usage:
//      MIRAGE_TEST_MODELS_DIR=/path/to/dir \
//          swift test --filter MirageHeavyIntegrationTests
//  The directory must contain:
//      diffusion.gguf          (any sd.cpp-compatible diffusion model)
//      vae.safetensors         (optional)
//      text-encoder.gguf       (optional)
//

import XCTest
import CoreGraphics
import CMirage
@testable import Mirage

// MARK: - Fast smoke tests

final class MirageSmokeTests: XCTestCase {

    func testNativeVersionStringIsWellFormed() {
        let v = Mirage.nativeVersion
        XCTAssertEqual(v, "0.4.2", "Rebuild the native engine with Scripts/build-xcframework.sh")
        // Expect MAJOR.MINOR.PATCH.
        XCTAssertEqual(v.split(separator: ".").count, 3, "version not in semver shape: \(v)")
    }

    func testPreviewCopiesBorrowedPixelsAndRejectsBrokenFrames() throws {
        final class Results: @unchecked Sendable {
            var frames: [(Int, CGImage)] = []
        }
        let results = Results()
        let receiver = MiragePreviewReceiver(interval: 0) { step, image in results.frames.append((step, image)) }
        XCTAssertEqual(receiver.interval, 1)
        var samples: [UInt8] = [101, 56, 41, 98, 5, 34]
        samples.withUnsafeBufferPointer { bytes in
            for (w, h, c) in [(Int32(2), Int32(1), Int32(3)), (-1, 1, 3), (1, 0, 3), (1, 2, 9), (513, 1, 3)] {
                receiver.receive(step: 3, pixels: bytes.baseAddress, width: w, height: h, channels: c)
            }
            receiver.receive(step: 0, pixels: bytes.baseAddress, width: 2, height: 1, channels: 3)
            receiver.receive(step: 8, pixels: nil, width: 1, height: 1, channels: 3)
        }
        samples[0] = 0
        XCTAssertEqual(results.frames.count, 1)
        let pair = try XCTUnwrap(results.frames.first)
        XCTAssertEqual(pair.0, 3)
        XCTAssertEqual(pair.1.width, 2)
        let owned = try XCTUnwrap(pair.1.dataProvider?.data)
        XCTAssertEqual(CFDataGetBytePtr(owned)[0], 101)
        XCTAssertNil(mirage_generate_with_preview(nil, nil, 1, nil, nil))
    }

    func testAdaptivePreviewRequiresATinyDecoderAndSafeFrameBounds() throws {
        final class Results: @unchecked Sendable { var widths: [Int] = [] }
        let results = Results()
        let receiver = MiragePreviewReceiver(interval: 2, select: { step, tiny in
            step == 2 ? .projection : step == 4 ? .decode : .skip
        }) { _, image in results.widths.append(image.width) }
        XCTAssertEqual(receiver.choice(step: 0, tiny: true), .skip)
        XCTAssertEqual(receiver.choice(step: 2, tiny: false), .projection)
        XCTAssertEqual(receiver.choice(step: 4, tiny: false), .skip)
        XCTAssertEqual(receiver.choice(step: 4, tiny: true), .decode)
        XCTAssertEqual(receiver.choice(step: 8, tiny: true), .skip)
        let pixels = [UInt8](repeating: 72, count: 3 * 1024)
        pixels.withUnsafeBufferPointer { bytes in
            receiver.receive(step: 4, pixels: bytes.baseAddress, width: 1024, height: 1, channels: 3)
            receiver.receive(step: 4, pixels: bytes.baseAddress, width: 1025, height: 1, channels: 3)
        }
        XCTAssertEqual(results.widths, [1024])
        XCTAssertNil(mirage_generate_with_adaptive_preview(nil, nil, 2, nil, nil, nil))
        XCTAssertNil(mirage_ctx_create_with_previews(nil, false, true))
    }

    func testRejectUnrepresentableAndNonfiniteInputs() throws {
        XCTAssertEqual(GenerationRequest(prompt: "Test").steps, 8)
        XCTAssertNoThrow(try GenerationRequest(prompt: "Test", customSigmas: [1, 0.9, 0]).validate())
        XCTAssertThrowsError(try GenerationRequest(prompt: "Test", width: Int.max).validate())
        XCTAssertThrowsError(try GenerationRequest(prompt: "Test", steps: Int.min).validate())
        XCTAssertThrowsError(try GenerationRequest(prompt: "Test", cfgScale: .nan).validate())
        XCTAssertThrowsError(try GenerationRequest(prompt: "Test", flowShift: .infinity).validate())
        XCTAssertThrowsError(try GenerationRequest(prompt: "Test\0hidden").validate())
        for values: [Float] in [[], [1], [1, 0.5], [1, 0.5, 0.8, 0], [.infinity, 0], [.nan, 0]] {
            XCTAssertThrowsError(try GenerationRequest(prompt: "Test", customSigmas: values).validate())
        }
        XCTAssertNoThrow(try VideoGenerationRequest(prompt: "Test").validate())
        XCTAssertThrowsError(try VideoGenerationRequest(prompt: "Test", frames: 14).validate())
        XCTAssertThrowsError(try VideoGenerationRequest(prompt: "Test", frames: Int.max).validate())
        XCTAssertThrowsError(try VideoGenerationRequest(prompt: "Test", vaeTileSize: Int.max).validate())
        XCTAssertThrowsError(try VideoGenerationRequest(prompt: "Test", width: 4096, height: 4096, frames: 257).validate())
    }

    func testImagesOutliveNativeFrameSetAndFreeUnclaimedFrames() throws {
        let images: [CGImage] = try {
            let set = try XCTUnwrap(calloc(1, MemoryLayout<mirage_frame_set>.stride))
                .bindMemory(to: mirage_frame_set.self, capacity: 1)
            let frames = try XCTUnwrap(calloc(3, MemoryLayout<mirage_image>.stride))
                .bindMemory(to: mirage_image.self, capacity: 3)
            set.pointee = mirage_frame_set(count: 3, frames: frames)
            defer { mirage_free_frames(set) }
            var taken: [CGImage] = []
            for i in 0..<3 {
                let channels = i + 3
                let pixels = try XCTUnwrap(malloc(channels * 4)).bindMemory(to: UInt8.self, capacity: channels * 4)
                memset(pixels, Int32(i + 1), channels * 4)
                frames[i] = mirage_image(width: 2, height: 2, channels: Int32(channels), pixels: pixels)
                if i == 2 {
                    XCTAssertNil(Engine.makeCGImage(taking: &frames[i]))
                    XCTAssertNotNil(frames[i].pixels)
                } else {
                    taken.append(try XCTUnwrap(Engine.makeCGImage(taking: &frames[i])))
                    XCTAssertNil(frames[i].pixels)
                    XCTAssertNil(Engine.makeCGImage(taking: &frames[i]))
                }
            }
            return taken
        }()
        for (i, image) in images.enumerated() {
            let bytes = try XCTUnwrap(image.dataProvider?.data) as Data
            XCTAssertEqual(bytes, Data(repeating: UInt8(i + 1), count: (i + 3) * 4))
            XCTAssertNotNil(image.pngData())
        }
    }

    func testCancelQueuedGenerationDoesNotEnterNativeCode() throws {
        let signal = SamplingCancellation()
        signal.cancel()
        let unused = try XCTUnwrap(OpaquePointer(bitPattern: 1))
        XCTAssertThrowsError(try signal.perform(on: unused) { XCTFail("Should not start") }) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testLoadingMissingModelReportsError() async {
        let bogus = URL(fileURLWithPath: "/this/path/does/not/exist/diffusion.gguf")
        do {
            _ = try Engine(models: ModelFiles(diffusionModel: bogus))
            XCTFail("expected modelLoadFailed for non-existent path")
        } catch let MirageError.modelLoadFailed(reason) {
            XCTAssertFalse(reason.isEmpty, "error message should explain failure")
        } catch {
            XCTFail("got unexpected error type: \(error)")
        }
    }
}

// MARK: - Heavy integration tests (env-gated)

final class MirageHeavyIntegrationTests: XCTestCase {

    /// Resolved at runtime via `MIRAGE_TEST_MODELS_DIR`. If unset, every
    /// test in this class throws `XCTSkip`.
    private func resolveModelsDir() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["MIRAGE_TEST_MODELS_DIR"] else {
            throw XCTSkip("Set MIRAGE_TEST_MODELS_DIR to a folder containing model files.")
        }
        return URL(fileURLWithPath: path)
    }

    private func resolveModels() throws -> ModelFiles {
        let dir = try resolveModelsDir()
        let fm = FileManager.default

        func find(_ candidates: [String]) -> URL? {
            for name in candidates {
                let u = dir.appendingPathComponent(name)
                if fm.fileExists(atPath: u.path) { return u }
            }
            return nil
        }

        guard let diffusion = find(["diffusion.gguf", "z-image-turbo-Q3_K_M.gguf"]) else {
            throw XCTSkip("Diffusion model not found in \(dir.path)")
        }
        let vae = find(["vae.safetensors", "ae.safetensors"])
        let llm = find([
            "text-encoder.gguf",
            "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        ])
        return ModelFiles(diffusionModel: diffusion, vae: vae, textEncoder: llm,
                          taeDecoder: find(["taef1.safetensors"]))
    }

    /// Loads the engine. Pure load test — no generation. Catches model
    /// path / quantization issues early without paying for sampling.
    func testEngineLoads() async throws {
        let models = try resolveModels()
        let engine = try Engine(models: models)
        _ = engine
    }

    /// End-to-end smoke: tiny 256×256 generation at fewer steps. Useful as
    /// a "doesn't crash + returns an image of the right shape" check that
    /// still completes in under a minute on Apple Silicon.
    func testTinyGeneration() async throws {
        let models = try resolveModels()
        let engine = try Engine(models: models)
        let request = GenerationRequest(
            prompt: "a single red apple on a white background, photorealistic",
            width: 256, height: 256,
            steps: 4,
            cfgScale: 1.0,
            seed: 42
        )
        let img = try await engine.generate(request)
        XCTAssertEqual(img.width, 256)
        XCTAssertEqual(img.height, 256)

        let data = try XCTUnwrap(img.pngData())
        XCTAssertGreaterThan(data.count, 1_000)
        if let path = ProcessInfo.processInfo.environment["MIRAGE_TEST_OUTPUT"] {
            try data.write(to: URL(fileURLWithPath: path), options: .atomic)
        }
    }

    func testFullDecoderWithMetal() async throws {
        var models = try resolveModels()
        models.taeDecoder = nil
        let engine = try Engine(models: models, decodeOnMetal: true)
        let image = try await engine.generate(.init(prompt: "A green leaf", width: 256, height: 256, steps: 2, seed: 74))
        XCTAssertEqual(image.width, 256)
        XCTAssertGreaterThan(try XCTUnwrap(image.pngData()).count, 1_000)
    }

    func testCancellationAndNextGeneration() async throws {
        let engine = try Engine(models: resolveModels())
        let firstStep = expectation(description: "denoising started")
        firstStep.assertForOverFulfill = false
        Mirage.setProgressCallback { step, total, _ in
            if step == 1 && total == 12 { firstStep.fulfill() }
        }
        defer { Mirage.setProgressCallback(nil) }
        let task = Task {
            try await engine.generate(GenerationRequest(prompt: "A blue circle", width: 256, height: 256,
                                                        steps: 12, seed: 124))
        }
        await fulfillment(of: [firstStep], timeout: 240)
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Stopped request unexpectedly completed")
        } catch is CancellationError { }
        Mirage.setProgressCallback(nil)
        let image = try await engine.generate(GenerationRequest(prompt: "A red circle", width: 256, height: 256,
                                                               steps: 2, seed: 125))
        XCTAssertEqual(image.width, 256)
        XCTAssertNotNil(image.pngData())
    }

    /// Metal kernels can differ at the last few bits. Check pixel differences
    /// as well as shape and PNG payload size.
    func testFixedSeedIsDeterministic() async throws {
        let models = try resolveModels()
        let engine = try Engine(models: models)
        let req = GenerationRequest(
            prompt: "a single blue circle, flat color, centered",
            width: 256, height: 256,
            steps: 4,
            cfgScale: 1.0,
            seed: 12345
        )
        let a = try await engine.generate(req)
        let projected = expectation(description: "received a sampler preview")
        projected.assertForOverFulfill = false
        let b = try await engine.generate(req, previewEvery: 1) { step, frame in
            XCTAssertTrue((1...4).contains(step))
            XCTAssertTrue((1...256).contains(frame.width) && (1...256).contains(frame.height))
            projected.fulfill()
        }
        await fulfillment(of: [projected], timeout: 1)
        XCTAssertEqual(a.width, b.width)
        XCTAssertEqual(a.height, b.height)
        // We don't assert byte-identical because GPU non-determinism is
        // a real thing — but the dimensions and a rough sanity check on
        // payload size are within scope.
        let lhs = try XCTUnwrap(a.dataProvider?.data) as Data
        let rhs = try XCTUnwrap(b.dataProvider?.data) as Data
        XCTAssertEqual(lhs.count, rhs.count)
        let difference = zip(lhs, rhs).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }
        XCTAssertLessThan(Double(difference) / Double(lhs.count), 12)
        let aBytes = a.pngData()?.count ?? 0
        let bBytes = b.pngData()?.count ?? 0
        XCTAssertGreaterThan(aBytes, 1000, "image looks suspiciously small")
        XCTAssertEqual(aBytes, bBytes, accuracy: aBytes / 5,
                       "PNG byte-size diverged > 20% — sampler likely non-deterministic")
    }
}

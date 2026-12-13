import CoreGraphics
import Foundation
import CMirage

/// An active engine is isolated to its actor. Only the native atomic stop signal
/// can run outside that actor. A late cancellation must never reach another run.
final class SamplingCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var active: OpaquePointer?
    private var cancelled = false

    func perform<Result>(on context: OpaquePointer, _ generate: () throws -> Result) throws -> Result {
        try lock.withLock {
            guard !cancelled else { throw CancellationError() }
            active = context
        }
        defer { lock.withLock { active = nil } }
        try Task.checkCancellation()
        let result = try generate()
        try Task.checkCancellation()
        return result
    }

    func cancel() {
        lock.withLock {
            cancelled = true
            if let active { mirage_ctx_cancel(active) }
        }
    }
}

private func checkInputs(width: Int, height: Int, alignment: Int, steps: Int, guidance: Float, shift: Float?,
                         prompt: String, negative: String?) throws {
    guard (64...4096).contains(width), (64...4096).contains(height),
          width.isMultiple(of: alignment), height.isMultiple(of: alignment) else {
        throw MirageError.generationFailed("Choose dimensions from 64 to 4096 in multiples of \(alignment).")
    }
    guard (1...1000).contains(steps), guidance.isFinite, guidance > 0, guidance <= 100,
          shift.map({ $0.isFinite && $0 > 0 && $0 <= 100 }) ?? true else {
        throw MirageError.generationFailed("Invalid sampler settings.")
    }
    for string in [prompt, negative ?? ""] {
        guard string.utf8.count <= 65_536, !string.utf8.contains(0) else {
            throw MirageError.generationFailed("The prompt is too long or includes a null character.")
        }
    }
}

extension GenerationRequest {
    func validate() throws {
        try checkInputs(width: width, height: height, alignment: 8, steps: steps, guidance: cfgScale,
                        shift: flowShift, prompt: prompt, negative: negativePrompt)
        if let sigmas = customSigmas {
            guard (2...1001).contains(sigmas.count), sigmas.last == 0, sigmas.allSatisfy(\.isFinite),
                  zip(sigmas, sigmas.dropFirst()).allSatisfy({ $0 > $1 }) else {
                throw MirageError.generationFailed("Noise levels must strictly decrease to zero.")
            }
        }
    }
}

extension VideoGenerationRequest {
    func validate() throws {
        try checkInputs(width: width, height: height, alignment: 16, steps: steps, guidance: cfgScale,
                        shift: flowShift, prompt: prompt, negative: negativePrompt)
        guard (1...257).contains(frames), frames % 4 == 1,
              width * height * frames <= 256 * 1024 * 1024, (0...256).contains(vaeTileSize) else {
            throw MirageError.generationFailed("Invalid frame count, video size or tile size.")
        }
        if let initImage, !(1...8192).contains(initImage.width) || !(1...8192).contains(initImage.height) {
            throw MirageError.generationFailed("Start frame must be at most 8192 pixels per side.")
        }
    }
}

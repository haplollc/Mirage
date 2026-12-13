import CoreGraphics
import Foundation

/// Local profile with a fixed prompt. Never reads user documents or contacts.
@main
struct Profile {
    static func main() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MIRAGE_TEST_MODELS_DIR"], let output = env["MIRAGE_TEST_OUTPUT"] else {
            print("Set MIRAGE_TEST_MODELS_DIR and MIRAGE_TEST_OUTPUT.")
            return
        }
        let dir = URL(fileURLWithPath: path)
        let files = ModelFiles(
            diffusionModel: dir.appendingPathComponent("z-image-turbo-Q3_K_M.gguf"),
            vae: dir.appendingPathComponent("ae.safetensors"),
            textEncoder: dir.appendingPathComponent("Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
            taeDecoder: env["FULL_VAE"] == "1" ? nil : dir.appendingPathComponent("taef1.safetensors")
        )
        let edge = Int(env["EDGE"] ?? "") ?? 512
        let steps = Int(env["STEPS"] ?? "") ?? 8
        let start = ProcessInfo.processInfo.systemUptime
        let engine = try Engine(models: files, decodeOnMetal: env["METAL_VAE"] == "1")
        let loaded = ProcessInfo.processInfo.systemUptime
        print(String(format: "loaded %.3f", loaded - start))
        Mirage.setProgressCallback { index, total, _ in
            guard index > 0, total == steps else { return }
            print(String(format: "step %d %.3f", index, ProcessInfo.processInfo.systemUptime - loaded))
        }
        defer { Mirage.setProgressCallback(nil) }
        let image = try await engine.generate(.init(
            prompt: "A small red enamel teapot beside three yellow lemons on a sunny blue wooden table, still life photograph.",
            width: edge, height: edge, steps: steps, seed: 493
        ))
        print(String(format: "finished %.3f", ProcessInfo.processInfo.systemUptime - loaded))
        guard let png = image.pngData() else { throw MirageError.cgImageCreationFailed }
        try png.write(to: URL(fileURLWithPath: output), options: .atomic)
    }
}

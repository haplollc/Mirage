//
//  MirageExampleApp.swift
//
//  Single-file SwiftUI example showing how to wire Mirage into a real
//  app. Tested on iOS 17+ and macOS 14+.
//
//  Setup:
//    1. Put your downloaded model files in the app's documents directory
//       (or anywhere you can construct a URL to). For Z-Image-Turbo:
//
//         documents/
//           z-image-turbo-Q3_K_M.gguf            (3.9 GB)
//           Qwen3-4B-Instruct-2507-Q4_K_M.gguf   (2.3 GB)
//           ae.safetensors                       (320 MB)
//
//       Download the bundle from huggingface.co/jc-builds/Z-Image-Turbo-iOS
//       once and copy it into the documents dir on first launch.
//
//    2. Drop this file into a fresh Xcode SwiftUI app with `Mirage`
//       added as a Swift package dependency.
//

import SwiftUI
import Mirage

@main
struct MirageExampleApp: App {
    init() {
        setenv("GGML_METAL_TENSOR_DISABLE", "1", 1)
        setenv("GGML_METAL_FUSION_DISABLE", "1", 1)
    }

    var body: some Scene {
        WindowGroup {
            GenerateView()
        }
    }
}

// MARK: - Generate screen

struct GenerateView: View {
    @State private var prompt: String = "a corgi in a spacesuit on the surface of Mars, photorealistic"
    @State private var image: CGImage?
    @State private var status: String = "Ready."
    @State private var work: Task<Void, Never>?
    @State private var engine: Engine?

    var body: some View {
        VStack(spacing: 16) {
            // Preview
            Group {
                if let cg = image {
                    Image(decorative: cg, scale: 1)
                        .resizable()
                        .scaledToFit()
                        .cornerRadius(12)
                } else {
                    RoundedRectangle(cornerRadius: 12)
                        .fill(.quaternary)
                        .overlay(Text(status).foregroundStyle(.secondary))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            // Prompt + generate
            TextField("Prompt", text: $prompt, axis: .vertical)
                .lineLimit(3...6)
                .textFieldStyle(.roundedBorder)

            if let work {
                Button("Stop") { work.cancel() }
                    .buttonStyle(.bordered)
            } else {
                Button("Generate", action: generate)
                    .buttonStyle(.borderedProminent)
                    .disabled(engine == nil || prompt.isEmpty)
            }
            if image != nil { Text(status).font(.caption) }
        }
        .padding()
        .onDisappear { work?.cancel() }
        .task {
            await loadEngineIfNeeded()
        }
    }

    // MARK: Engine lifecycle

    /// Load the engine ONCE per app launch — multi-GB I/O + GPU upload.
    /// Subsequent generations reuse the same `Engine` actor.
    private func loadEngineIfNeeded() async {
        guard engine == nil else { return }
        status = "Loading model… (multi-GB, ~10-30 s first time)"
        do {
            let docs = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: false)
            let models = ModelFiles(
                diffusionModel: docs.appendingPathComponent("z-image-turbo-Q3_K_M.gguf"),
                vae: docs.appendingPathComponent("ae.safetensors"),
                textEncoder: docs.appendingPathComponent("Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
            )
            let loaded = try await Task.detached { try Engine(models: models) }.value
            try Task.checkCancellation()
            engine = loaded
            status = "Engine ready. Tap Generate."
        } catch {
            status = "Failed to load engine: \(error)"
        }
    }

    // MARK: Generation

    private func generate() {
        guard let engine else {
            status = "Engine not ready."
            return
        }
        let promptCopy = prompt
        status = "Generating…"

        work = Task {
            defer { work = nil }
            do {
                let cg = try await engine.generate(.init(
                    prompt: promptCopy,
                    width: 512,
                    height: 512,
                    steps: 8,
                    cfgScale: 1.0
                ))
                image = cg
                status = "Done."
            } catch is CancellationError {
                status = "Stopped."
            } catch {
                status = "\(error)"
            }
        }
    }
}

#Preview {
    GenerateView()
}

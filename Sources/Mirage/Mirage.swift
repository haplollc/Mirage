//
//  Mirage.swift
//  Swift facade over the C ABI exposed by `CMirage`.
//
//  Public surface intentionally kept small. The `Engine` actor owns the
//  C++ context for its lifetime, so loading the (multi-GB) weights happens
//  exactly once per `Engine` instance. Generation calls are serialized
//  via the actor isolation — necessary because stable-diffusion.cpp is
//  not safe to drive from multiple threads concurrently against the same
//  context.
//

import Foundation
import CoreGraphics
import ImageIO
import CMirage

// MARK: - Top-level namespace

/// Mirage: a multi-model, on-device diffusion image generator for
/// iOS and macOS. Backed by `stable-diffusion.cpp` + ggml-metal.
public enum Mirage {

    /// The engine version reported by the embedded native library.
    public static var nativeVersion: String {
        String(cString: mirage_version())
    }

    /// Install a global progress callback fired once per denoising step.
    /// `step` is 1-indexed, `total` is the configured `steps`, `elapsed` is
    /// seconds since the previous step (the first call also includes any
    /// per-graph warm-up time). Invoked on the engine's worker thread —
    /// hop to your UI actor before touching view state. Pass `nil` to clear.
    public static func setProgressCallback(_ cb: (@Sendable (_ step: Int, _ total: Int, _ elapsed: TimeInterval) -> Void)?) {
        progressLock.lock()
        defer { progressLock.unlock() }
        progressClosure = cb

        if cb != nil {
            mirage_set_progress_callback({ step, total, time, _ in
                progressLock.lock()
                let c = progressClosure
                progressLock.unlock()
                c?(Int(step), Int(total), TimeInterval(time))
            }, nil)
        } else {
            mirage_set_progress_callback(nil, nil)
        }
    }
}

// Closure storage for the global progress callback. Protected by `progressLock`
// because sd.cpp invokes the C trampoline from its sampler thread while UI code
// updates the closure from the main actor.
nonisolated(unsafe) private var progressClosure: (@Sendable (Int, Int, TimeInterval) -> Void)?
private let progressLock = NSLock()

// MARK: - Model

/// File locations for one image or video bundle. Supply only the
/// components used by this architecture.
///
/// Reference: see [stable-diffusion.cpp docs/z_image.md](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/z_image.md)
/// for which files go where for each supported model family.
public struct ModelFiles: Sendable {
    /// Diffusion transformer weights, usually `.gguf` or `.safetensors`.
    public var diffusionModel: URL
    /// VAE encoder/decoder weights, e.g. FLUX's `ae.safetensors`.
    public var vae: URL?
    /// LLM-style text encoder weights, e.g. `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`
    /// for Z-Image. sd.cpp binds this to its `llm` tensor prefix.
    public var textEncoder: URL?
    /// T5-family text encoder weights, e.g. `umt5-xxl-encoder-Q4_K_M.gguf` for
    /// Wan video (or T5-XXL for SD3/Flux). Distinct from `textEncoder` because
    /// sd.cpp binds T5 weights to a different tensor prefix than LLM encoders.
    public var t5Encoder: URL?
    /// Optional tiny autoencoder (TAESD/TAEHV — e.g. `taew2_2.safetensors`
    /// for Wan 2.2). When set, sd.cpp decodes latents through it instead of
    /// the full VAE: a ~23 MB file replacing 1.4 GB, and seconds of decode
    /// instead of minutes, at the cost of softer texture.
    public var taeDecoder: URL?
    /// For a full-quality render, a compatible tiny decoder can run
    /// selected previews without ever replacing the final VAE.
    public var previewDecoder: URL?
    /// Optional external `tokenizer.json`, for text encoders whose GGUF
    /// vocabulary differs from the one the model expects (Ming-Image's
    /// Ling-mini-2.0, MOSS-Image's Qwen3.5). Nil uses the encoder's own.
    public var tokenizer: URL?

    public init(diffusionModel: URL, vae: URL? = nil, textEncoder: URL? = nil,
                t5Encoder: URL? = nil, taeDecoder: URL? = nil, tokenizer: URL? = nil) {
        self.diffusionModel = diffusionModel
        self.vae = vae
        self.textEncoder = textEncoder
        self.t5Encoder = t5Encoder
        self.taeDecoder = taeDecoder
        self.tokenizer = tokenizer
    }
}

// MARK: - Generation request

/// Inputs to one image-generation call. Field defaults are tuned for
/// Z-Image-Turbo; tweak `cfgScale` and `steps` for other model families.
public struct GenerationRequest: Sendable {
    /// User-facing prompt. UTF-8.
    public var prompt: String
    /// Optional negative prompt. Empty when nil.
    public var negativePrompt: String?
    /// Output width in pixels. Must be a multiple of 8.
    public var width: Int = 1024
    /// Output height in pixels. Must be a multiple of 8.
    public var height: Int = 1024
    /// Sampling steps. Turbo models: 8-9. Full models: 20-50.
    public var steps: Int = 8
    /// Classifier-free guidance scale. Turbo models distill CFG into the
    /// weights and use 1.0; full SDXL etc. use 5-9.
    public var cfgScale: Float = 1.0
    /// RNG seed. Pass nil for a random seed.
    public var seed: Int64? = nil
    /// Fixed noise schedule for distilled models that ship one (Iris-3B
    /// Turbo: 1, 0.938, 0.833, 0.625, 0). `steps + 1` values ending in 0;
    /// overrides `steps`. Nil uses the model's default scheduler.
    public var customSigmas: [Float]? = nil
    /// Flow-matching shift override. Nil keeps the model default.
    public var flowShift: Float? = nil

    public init(
        prompt: String,
        negativePrompt: String? = nil,
        width: Int = 1024,
        height: Int = 1024,
        steps: Int = 8,
        cfgScale: Float = 1.0,
        seed: Int64? = nil,
        customSigmas: [Float]? = nil,
        flowShift: Float? = nil
    ) {
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.width = width
        self.height = height
        self.steps = steps
        self.cfgScale = cfgScale
        self.seed = seed
        self.customSigmas = customSigmas
        self.flowShift = flowShift
    }
}

// MARK: - Video generation request

/// Inputs to one video-generation call. Defaults follow the upstream Wan 2.2
/// TI2V 5B recipe (euler / cfg 6.0 / flow-shift 3.0).
public struct VideoGenerationRequest: Sendable {
    /// User-facing prompt. UTF-8.
    public var prompt: String
    /// Optional negative prompt. Wan responds strongly to its upstream
    /// default negative prompt — pass it through unless the caller overrides.
    public var negativePrompt: String?
    /// Frame width in pixels. Multiple of 16 (Wan's VAE compresses 16×).
    public var width: Int = 480
    /// Frame height in pixels. Multiple of 16.
    public var height: Int = 320
    /// Frame count. Wan requires `4n + 1` (13, 17, 21, …, 33).
    public var frames: Int = 13
    /// Sampling steps. Wan 2.2 5B: 15-25.
    public var steps: Int = 20
    /// Classifier-free guidance scale. Wan 2.2 TI2V 5B: 6.0.
    public var cfgScale: Float = 6.0
    /// Flow-matching shift. Wan: 3.0.
    public var flowShift: Float = 3.0
    /// RNG seed. Pass nil for a random seed.
    public var seed: Int64? = nil
    /// Optional still image to animate (image-to-video). Nil = text-to-video.
    public var initImage: CGImage? = nil
    /// Tile the VAE decode to cap peak memory. Costs a little speed;
    /// recommended anywhere memory is tight (i.e. every iPhone).
    public var vaeTiling: Bool = true
    /// Latent-space tile edge when `vaeTiling` is on. 0 keeps the engine
    /// default (32). Smaller tiles cut the decode's peak allocation —
    /// needed on iPhone, where the default-tile decode buffer exceeds the
    /// per-app memory ceiling at Wan's native resolutions.
    public var vaeTileSize: Int = 0

    public init(
        prompt: String,
        negativePrompt: String? = nil,
        width: Int = 480,
        height: Int = 320,
        frames: Int = 13,
        steps: Int = 20,
        cfgScale: Float = 6.0,
        flowShift: Float = 3.0,
        seed: Int64? = nil,
        initImage: CGImage? = nil,
        vaeTiling: Bool = true,
        vaeTileSize: Int = 0
    ) {
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.width = width
        self.height = height
        self.frames = frames
        self.steps = steps
        self.cfgScale = cfgScale
        self.flowShift = flowShift
        self.seed = seed
        self.initImage = initImage
        self.vaeTiling = vaeTiling
        self.vaeTileSize = vaeTileSize
    }
}

/// One generated clip: ordered RGB frames plus their geometry. Feed the
/// frames to `AVAssetWriter` (or any encoder) to produce a movie file.
public struct GeneratedVideo: Sendable {
    public let width: Int
    public let height: Int
    public let frames: [CGImage]

    public init(width: Int, height: Int, frames: [CGImage]) {
        self.width = width
        self.height = height
        self.frames = frames
    }
}

// MARK: - Errors

public enum MirageError: Error, CustomStringConvertible, Sendable {
    /// `mirage_ctx_create` returned NULL. The associated string is the
    /// last-error text from the native side.
    case modelLoadFailed(String)
    /// `mirage_generate` returned NULL.
    case generationFailed(String)
    /// The native-side image was unrecognisable (wrong channel count, zero
    /// dims, etc.).
    case invalidNativeImage(String)
    /// `CGImage` construction from the pixel buffer failed.
    case cgImageCreationFailed
    /// The loaded model cannot generate video (image-only checkpoint).
    case videoUnsupported

    public var description: String {
        switch self {
        case .modelLoadFailed(let s):     return "Mirage: model load failed — \(s)"
        case .generationFailed(let s):    return "Mirage: generation failed — \(s)"
        case .invalidNativeImage(let s):  return "Mirage: native image invalid — \(s)"
        case .cgImageCreationFailed:      return "Mirage: failed to build CGImage from pixel buffer"
        case .videoUnsupported:           return "Mirage: loaded model does not support video generation"
        }
    }
}

// MARK: - Engine

/// A per-step decision on the sampling thread. A detailed request is
/// possible only when a compatible tiny decoder is already loaded.
public enum PreviewPass: Int32, Sendable {
    case skip = 0
    case projection = 1
    case decode = 2
}

/// The renderer lends a tiny buffer for one synchronous callback. Always
/// copy it before returning. Do not wrap those bytes in makeCGImage(taking:),
/// which is for full output buffers whose ownership passes to Swift.
final class MiragePreviewReceiver: Sendable {
    let interval: Int32
    let handler: @Sendable (Int, CGImage) -> Void

    let select: (@Sendable (Int, Bool) -> PreviewPass)?

    init(interval: Int, select: (@Sendable (Int, Bool) -> PreviewPass)? = nil,
         handler: @escaping @Sendable (Int, CGImage) -> Void) {
        self.select = select
        self.interval = Int32(clamping: max(interval, 1))
        self.handler = handler
    }

    func choice(step: Int32, tiny: Bool) -> PreviewPass {
        guard step > 0, !Task.isCancelled else { return .skip }
        let value = select?(Int(step), tiny) ?? .projection
        return value == .decode && !tiny ? .skip : value
    }

    func receive(step: Int32, pixels: UnsafePointer<UInt8>?, width: Int32, height: Int32, channels: Int32) {
        let limit: Int32 = select == nil ? 512 : 1024
        guard step > 0, (1...limit).contains(width), (1...limit).contains(height),
              channels == 3 || channels == 4, let pixels, !Task.isCancelled else { return }
        let row = Int(width * channels)
        let alpha = channels == 4 ? CGImageAlphaInfo.last : CGImageAlphaInfo.none
        guard let data = CFDataCreate(kCFAllocatorDefault, pixels, row * Int(height)),
              let provider = CGDataProvider(data: data),
              let image = CGImage(width: Int(width), height: Int(height), bitsPerComponent: 8,
                  bitsPerPixel: Int(channels) * 8, bytesPerRow: row, space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue), provider: provider,
                  decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return }
        handler(Int(step), image)
    }
}

/// Owns the loaded model weights for the lifetime of the actor. Create one
/// engine per model you want to generate against; loading weights is
/// expensive (multi-GB read + GPU upload). Generation calls are serialized
/// by the actor — the underlying C++ context is not thread-safe.
public actor Engine {

    /// Raw pointer to the C++ engine context. Lifetime is the actor's; freed
    /// in `deinit`. Held as `OpaquePointer` because Swift imports the
    /// `mirage_ctx*` typedef that way.
    private let ctx: OpaquePointer

    /// Load a model into a new engine context. Throws if the native side
    /// fails to load the weights (bad path, incompatible quantization, …).
    /// Enable Metal decoding only if the host has checked its working set.
    /// The text encoder stays on CPU. Choose the policy once per context.
    public init(models: ModelFiles, decodeOnMetal: Bool = false) throws {
        try Task.checkCancellation()
        // Convert URLs → C strings. Hold onto the Swift String copies until
        // after the call so the C strings remain valid.
        let diffusion = models.diffusionModel.path
        let vae = models.vae?.path
        let llm = models.textEncoder?.path
        let t5 = models.t5Encoder?.path
        let previewOnly = models.taeDecoder == nil && models.previewDecoder != nil
        let tae = (models.taeDecoder ?? models.previewDecoder)?.path
        let tokenizer = models.tokenizer?.path

        func withOptionalCString<T>(_ s: String?, _ body: (UnsafePointer<CChar>?) -> T) -> T {
            if let s = s { return s.withCString { body($0) } }
            return body(nil)
        }

        let result: OpaquePointer? = diffusion.withCString { dPtr in
            withOptionalCString(vae) { vPtr in
                withOptionalCString(llm) { lPtr in
                    withOptionalCString(t5) { tPtr in
                        withOptionalCString(tae) { taePtr in
                            withOptionalCString(tokenizer) { tokPtr in
                                var paths = mirage_model_paths(
                                    diffusion_model_path: dPtr,
                                    vae_path: vPtr,
                                    llm_path: lPtr,
                                    t5xxl_path: tPtr,
                                    taesd_path: taePtr,
                                    tokenizer_path: tokPtr
                                )
                                return withUnsafePointer(to: &paths) { pp -> OpaquePointer? in
                                    mirage_ctx_create_with_previews(pp, decodeOnMetal, previewOnly)
                                }
                            }
                        }
                    }
                }
            }
        }

        if Task.isCancelled {
            if let result { mirage_ctx_free(result) }
            throw CancellationError()
        }
        guard let ctx = result else {
            throw MirageError.modelLoadFailed(Self.lastNativeError())
        }
        self.ctx = ctx
    }

    deinit {
        mirage_ctx_free(ctx)
    }

    /// The returned image owns the decoded pixels independently of this engine.
    public func generate(_ request: GenerationRequest) async throws -> CGImage {
        try await generate(request, previewEvery: 1, preview: nil)
    }

    /// Delivers small, approximate denoised color projections, if the model
    /// supports them. The callback executes on the sampling thread and must
    /// return promptly. A host must apply its own output policy to previews.
    public func generate(_ request: GenerationRequest, previewEvery interval: Int,
                         preview: (@Sendable (Int, CGImage) -> Void)?) async throws -> CGImage {
        try await generate(request, previewEvery: interval, selectPreview: nil, preview: preview)
    }

    /// Decide before an intermediate is allocated. The selector is passed
    /// the actual step and decoder readiness. Do not block or start work
    /// on this callback. Preview data is independent from final output.
    public func generate(_ request: GenerationRequest, previewEvery interval: Int,
                         selectPreview: (@Sendable (Int, Bool) -> PreviewPass)?,
                         preview: (@Sendable (Int, CGImage) -> Void)?) async throws -> CGImage {
        let receiver = preview.map { MiragePreviewReceiver(interval: interval, select: selectPreview, handler: $0) }
        try request.validate()
        let signal = SamplingCancellation()
        return try await withTaskCancellationHandler {
            try signal.perform(on: ctx) { try generateImage(request, receiver: receiver) }
        } onCancel: {
            signal.cancel()
        }
    }

    private func generateImage(_ request: GenerationRequest, receiver: MiragePreviewReceiver?) throws -> CGImage {
        let promptHolder = request.prompt
        let negHolder = request.negativePrompt ?? ""

        let sigmas = request.customSigmas ?? []
        let imgPtr: UnsafeMutablePointer<mirage_image>? = promptHolder.withCString { pPtr in
            negHolder.withCString { nPtr in
                sigmas.withUnsafeBufferPointer { sigmaBuf in
                    var params = mirage_gen_params(
                        prompt: pPtr,
                        negative_prompt: request.negativePrompt == nil ? nil : nPtr,
                        width: Int32(request.width),
                        height: Int32(request.height),
                        steps: Int32(request.steps),
                        cfg_scale: request.cfgScale,
                        seed: request.seed ?? -1,
                        batch_size: 1,
                        custom_sigmas: sigmas.isEmpty ? nil : sigmaBuf.baseAddress,
                        custom_sigmas_count: Int32(sigmas.count),
                        flow_shift: request.flowShift ?? 0
                    )
                    return withUnsafePointer(to: &params) { pp in
                        guard let receiver else { return mirage_generate(self.ctx, pp) }
                        return withExtendedLifetime(receiver) {
                            mirage_generate_with_adaptive_preview(self.ctx, pp, receiver.interval,
                                { step, tiny, userData in
                                    guard let userData else { return 0 }
                                    let target = Unmanaged<MiragePreviewReceiver>.fromOpaque(userData).takeUnretainedValue()
                                    return target.choice(step: step, tiny: tiny).rawValue
                                }, { step, pixels, width, height, channels, userData in
                                    guard let userData else { return }
                                    let target = Unmanaged<MiragePreviewReceiver>.fromOpaque(userData).takeUnretainedValue()
                                    target.receive(step: step, pixels: pixels, width: width, height: height, channels: channels)
                                }, Unmanaged.passUnretained(receiver).toOpaque())
                        }
                    }
                }
            }
        }

        guard let imgPtr else {
            try Task.checkCancellation()
            throw MirageError.generationFailed(Self.lastNativeError())
        }
        defer { mirage_free_image(imgPtr) }

        try Task.checkCancellation()
        guard let cg = Self.makeCGImage(taking: &imgPtr.pointee) else {
            throw MirageError.cgImageCreationFailed
        }
        return cg
    }

    /// True if the loaded checkpoint can generate video (Wan / SVD family).
    public var supportsVideo: Bool {
        mirage_supports_video(ctx)
    }

    /// Each frame owns its native allocation and can be released independently.
    public func generateVideo(_ request: VideoGenerationRequest) async throws -> GeneratedVideo {
        try request.validate()
        let signal = SamplingCancellation()
        return try await withTaskCancellationHandler {
            try signal.perform(on: ctx) { try generateFrames(request) }
        } onCancel: {
            signal.cancel()
        }
    }

    private func generateFrames(_ request: VideoGenerationRequest) throws -> GeneratedVideo {
        guard mirage_supports_video(ctx) else {
            throw MirageError.videoUnsupported
        }

        let promptHolder = request.prompt
        let negHolder = request.negativePrompt ?? ""

        // Flatten the optional init image to a tightly-packed RGB8 buffer.
        var initPixels: [UInt8]? = nil
        var initW: Int32 = 0
        var initH: Int32 = 0
        if let cg = request.initImage {
            guard let rgb = Self.makeRGB8(from: cg) else { throw MirageError.cgImageCreationFailed }
            initPixels = rgb
            initW = Int32(cg.width)
            initH = Int32(cg.height)
        }

        try Task.checkCancellation()
        let context = self.ctx
        let videoPtr: UnsafeMutablePointer<mirage_frame_set>? = promptHolder.withCString { pPtr in
            negHolder.withCString { nPtr -> UnsafeMutablePointer<mirage_frame_set>? in
                func run(_ ip: UnsafePointer<UInt8>?) -> UnsafeMutablePointer<mirage_frame_set>? {
                    var params = mirage_video_params(
                        prompt: pPtr,
                        negative_prompt: request.negativePrompt == nil ? nil : nPtr,
                        width: Int32(request.width),
                        height: Int32(request.height),
                        frames: Int32(request.frames),
                        steps: Int32(request.steps),
                        cfg_scale: request.cfgScale,
                        flow_shift: request.flowShift,
                        seed: request.seed ?? -1,
                        init_image_pixels: ip,
                        init_image_width: initW,
                        init_image_height: initH,
                        vae_tiling: request.vaeTiling,
                        vae_tile_size: Int32(request.vaeTileSize)
                    )
                    return withUnsafePointer(to: &params) { pp in
                        mirage_generate_frames(context, pp)
                    }
                }
                if let initPixels {
                    return initPixels.withUnsafeBufferPointer { run($0.baseAddress) }
                }
                return run(nil)
            }
        }

        guard let videoPtr else {
            try Task.checkCancellation()
            throw MirageError.generationFailed(Self.lastNativeError())
        }
        defer { mirage_free_frames(videoPtr) }
        try Task.checkCancellation()
        let v = videoPtr.pointee
        guard (1...257).contains(v.count), let items = v.frames else {
            throw MirageError.invalidNativeImage("Missing video frames.")
        }
        var frames: [CGImage] = []
        frames.reserveCapacity(Int(v.count))
        for i in 0..<Int(v.count) {
            try Task.checkCancellation()
            guard let cg = Self.makeCGImage(taking: &items[i]) else {
                throw MirageError.cgImageCreationFailed
            }
            frames.append(cg)
        }
        return GeneratedVideo(width: frames[0].width, height: frames[0].height, frames: frames)
    }

    // MARK: Private

    private static func lastNativeError() -> String {
        guard let cstr = mirage_last_error() else { return "(no error message)" }
        let s = String(cString: cstr)
        return s.isEmpty ? "(no error message)" : s
    }

    /// Render any CGImage into a tightly-packed RGB8 buffer (no alpha, no
    /// row padding) — the layout sd.cpp expects for init images.
    private static func makeRGB8(from cg: CGImage) -> [UInt8]? {
        let w = cg.width, h = cg.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ok: Bool = rgba.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(
                data: buf.baseAddress, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3 + 0] = rgba[i * 4 + 0]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return rgb
    }

    /// The provider releases malloc storage. On failure the descriptor retains
    /// any unclaimed pointer so its normal C destructor can still free it.
    static func makeCGImage(taking img: inout mirage_image) -> CGImage? {
        let w = Int(img.width), h = Int(img.height), c = Int(img.channels)
        guard (1...16384).contains(w), (1...16384).contains(h), c == 3 || c == 4,
              let pixels = img.pixels else { return nil }
        let bytesPerRow = w * c
        guard let provider = CGDataProvider(dataInfo: nil, data: pixels, size: bytesPerRow * h,
                                           releaseData: { _, base, _ in
            free(UnsafeMutableRawPointer(mutating: base))
        }) else { return nil }
        img.pixels = nil

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo: CGBitmapInfo = c == 4
            ? CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
            : CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)

        return CGImage(
            width: w,
            height: h,
            bitsPerComponent: 8,
            bitsPerPixel: c * 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }
}

// MARK: - CGImage helpers

public extension CGImage {
    /// Encode to PNG `Data`. Convenience for callers that just want bytes
    /// to write to disk.
    func pngData() -> Data? {
        guard let cf = CFDataCreateMutable(nil, 0) else { return nil }
        guard let dest = CGImageDestinationCreateWithData(cf, "public.png" as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, self, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return cf as Data
    }
}

// MARK: - Upscaler

/// ESRGAN-family super-resolution, wrapping the native `mirage_upscaler`.
/// Used as the optional second pass after video/image generation: frames
/// come out of the diffusion pipeline at the model's native resolution and
/// this inflates them 2-4x with learned detail.
///
/// Thread-safety mirrors `Engine`: create/use/free from any single thread
/// or actor; calls are internally synchronous.
public final class Upscaler {

    private let handle: OpaquePointer

    /// The model's native scale factor (4 for RealESRGAN_x4plus).
    public var nativeFactor: Int { 4 }

    /// Loads an ESRGAN-class model (.pth / .safetensors).
    /// - Parameter tileSize: caps peak memory during the conv pass;
    ///   0 uses the library default. Use ~128-256 on iPhone.
    public init(modelURL: URL, tileSize: Int = 0) throws {
        guard (0...4096).contains(tileSize) else { throw MirageError.modelLoadFailed("Invalid tile size.") }
        let up: OpaquePointer? = modelURL.path.withCString { cPath in
            mirage_upscaler_create(cPath, Int32(tileSize))
        }
        guard let up else {
            throw MirageError.modelLoadFailed(Self.lastError())
        }
        handle = up
    }

    deinit {
        mirage_upscaler_free(handle)
    }

    /// Upscales one frame by `factor`. The ESRGAN always renders at its
    /// native factor (4x for RealESRGAN_x4plus); smaller requested factors
    /// are produced by downscaling that output — supersampling,
    /// which reads cleaner than a native low-factor model would.
    public func upscale(_ image: CGImage, factor: Int = 2) throws -> CGImage {
        try Task.checkCancellation()
        let w = image.width, h = image.height
        guard (1...4096).contains(w), (1...4096).contains(h), (1...nativeFactor).contains(factor) else {
            throw MirageError.generationFailed("Unsupported input size or scale factor.")
        }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(
                data: buf.baseAddress, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return false }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { throw MirageError.cgImageCreationFailed }

        guard let out = rgba.withUnsafeBufferPointer({ buf in
            mirage_upscale(handle, buf.baseAddress, Int32(w), Int32(h), Int32(factor))
        }) else {
            throw MirageError.generationFailed(Self.lastError())
        }
        defer { mirage_free_image(out) }

        try Task.checkCancellation()
        guard let cg = Engine.makeCGImage(taking: &out.pointee) else {
            throw MirageError.cgImageCreationFailed
        }
        // Downscale native-factor output to the requested size when needed.
        let targetW = image.width * factor
        let targetH = image.height * factor
        if cg.width != targetW || cg.height != targetH,
           let scaled = Self.resized(cg, width: targetW, height: targetH) {
            return scaled
        }
        return cg
    }

    private static func resized(_ cg: CGImage, width: Int, height: Int) -> CGImage? {
        guard let ctx = CGContext(
            data: nil, width: width, height: height,
            bitsPerComponent: 8, bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
        return ctx.makeImage()
    }

    // MARK: Private

    private static func lastError() -> String {
        guard let cstr = mirage_last_error() else { return "(no error message)" }
        let s = String(cString: cstr)
        return s.isEmpty ? "(no error message)" : s
    }

}

// MARK: - Speech synthesis

/// The qwentts worker is not a Swift task. Keep a request-local flag so
/// cancellation can reach it before the first chunk or between chunks.
final class SpeechRelay: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    private let onChunk: @Sendable ([Float]) -> Bool

    init(_ onChunk: @escaping @Sendable ([Float]) -> Bool) { self.onChunk = onChunk }
    var isStopped: Bool { lock.withLock { stopped } }
    func stop() { lock.withLock { stopped = true } }

    func deliver(_ samples: UnsafePointer<Float>, count: Int) -> Bool {
        guard !isStopped else { return false }
        // The consumer may request cancellation from inside the callback.
        guard onChunk(Array(UnsafeBufferPointer(start: samples, count: count))) else {
            stop()
            return false
        }
        return !isStopped
    }
}

/// Qwen3-TTS (qwentts.cpp) on Mirage's ggml: text in, 24 kHz mono float PCM
/// out, streamed chunk by chunk so playback can start after the first
/// ~80 ms frame instead of waiting for the whole utterance.
///
/// Load once per talker; the weights stay resident until the engine is
/// released. Calls are serialized by the actor.
public actor SpeechEngine {

    /// Sample rate of every chunk `synthesize` emits.
    public static let sampleRate = Int(mirage_tts_sample_rate())

    private let handle: OpaquePointer

    /// Named voices of a custom-voice talker ("ryan", "vivian", …). Empty
    /// for base talkers, which speak in a default voice.
    public nonisolated let speakers: [String]
    /// Languages the talker accepts ("english", "chinese", …).
    public nonisolated let languages: [String]

    /// Load a talker GGUF (`qwen-talker-*.gguf`) with the shared codec GGUF
    /// (`qwen-tokenizer-12hz-*.gguf`).
    public init(talker: URL, codec: URL) throws {
        let created: OpaquePointer? = talker.path.withCString { t in
            codec.path.withCString { c in mirage_tts_create(t, c) }
        }
        guard let created else {
            throw MirageError.modelLoadFailed(String(cString: mirage_tts_last_error()))
        }
        handle = created
        speakers = (0..<mirage_tts_speaker_count(created)).compactMap { i in
            mirage_tts_speaker_name(created, i).map { String(cString: $0) }
        }
        languages = (0..<mirage_tts_language_count(created)).compactMap { i in
            mirage_tts_language_name(created, i).map { String(cString: $0) }
        }
    }

    deinit {
        mirage_tts_free(handle)
    }

    /// Speak `text`, handing each decoded chunk of samples to `onChunk` as it
    /// is produced. `onChunk` runs on the engine's worker thread, so it must
    /// only enqueue the samples; return false from it to stop early. Throws
    /// when synthesis fails or is stopped.
    public func synthesize(
        _ text: String,
        speaker: String? = nil,
        language: String? = nil,
        instruct: String? = nil,
        seed: Int64? = nil,
        onChunk: @escaping @Sendable ([Float]) -> Bool
    ) async throws {
        let relay = SpeechRelay(onChunk)
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            try stream(text, speaker: speaker, language: language, instruct: instruct, seed: seed, relay: relay)
        } onCancel: {
            relay.stop()
        }
    }

    private func stream(_ text: String, speaker: String?, language: String?, instruct: String?,
                        seed: Int64?, relay: SpeechRelay) throws {
        // The native call joins its worker before returning. Hold a strong
        // reference until the final callback has completed.
        let token = Unmanaged.passRetained(relay)
        defer { token.release() }

        func withOptionalCString<T>(_ s: String?, _ body: (UnsafePointer<CChar>?) -> T) -> T {
            if let s { return s.withCString { body($0) } }
            return body(nil)
        }

        let ok: Bool = text.withCString { textPtr in
            withOptionalCString(language) { langPtr in
                withOptionalCString(speaker) { speakerPtr in
                    withOptionalCString(instruct) { instructPtr in
                        var params = mirage_tts_params(
                            text: textPtr,
                            language: langPtr,
                            speaker: speakerPtr,
                            instruct: instructPtr,
                            seed: seed ?? -1
                        )
                        return mirage_tts_synthesize_with_cancel(handle, &params, { samples, count, user in
                            guard let samples, let user, count > 0 else { return false }
                            return Unmanaged<SpeechRelay>.fromOpaque(user).takeUnretainedValue()
                                .deliver(samples, count: Int(count))
                        }, { user in
                            guard let user else { return true }
                            return Unmanaged<SpeechRelay>.fromOpaque(user).takeUnretainedValue().isStopped
                        }, token.toOpaque())
                    }
                }
            }
        }
        try Task.checkCancellation()
        if !ok {
            throw MirageError.generationFailed(String(cString: mirage_tts_last_error()))
        }
    }
}

//
//  MirageC.h
//  C bridge between Swift and stable-diffusion.cpp.
//
//  This is the only header the Swift side imports. Hides every sd.cpp /
//  ggml type behind opaque pointers + C-friendly POD structs so the Swift
//  module map stays small and stable across upstream churn.
//

#ifndef MIRAGE_C_H
#define MIRAGE_C_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// MARK: - Engine handle

typedef struct mirage_ctx mirage_ctx;

// MARK: - Model paths

/// Paths for an image or video bundle. All UTF-8 nul-terminated
/// C strings. Pass NULL for fields that don't apply (e.g. some models bundle
/// the text encoder; in that case leave `llm_path` NULL).
typedef struct {
    const char* diffusion_model_path;   ///< The .gguf or .safetensors diffusion transformer weights.
    const char* vae_path;               ///< VAE encoder/decoder weights (often Flux's ae.safetensors).
    const char* llm_path;               ///< LLM-style text encoder GGUF (Qwen3-4B for Z-Image, …).
    const char* t5xxl_path;             ///< T5-family text encoder GGUF (umt5-xxl for Wan video, T5 for SD3/Flux).
                                        ///< Distinct from `llm_path`: sd.cpp binds them to different tensor prefixes.
    const char* taesd_path;             ///< Optional tiny autoencoder (TAESD/TAEHV, e.g. taew2_2 for Wan 2.2).
                                        ///< When set it replaces the full VAE for decode — ~60× smaller file,
                                        ///< seconds instead of minutes, softer texture.
    const char* tokenizer_path;         ///< Optional external tokenizer.json for text encoders whose GGUF
                                        ///< vocabulary differs from the one sd.cpp embeds (Ming-Image's Ling,
                                        ///< MOSS-Image's Qwen3.5). NULL = the encoder's own tokenizer.
} mirage_model_paths;

// MARK: - Generation parameters

typedef struct {
    const char* prompt;                 ///< User prompt, UTF-8.
    const char* negative_prompt;        ///< Optional negative prompt. NULL = none.
    int32_t width;                      ///< Output width in pixels (must be a multiple of 8). Default 1024.
    int32_t height;                     ///< Output height in pixels (must be a multiple of 8). Default 1024.
    int32_t steps;                      ///< Number of sampling steps. Z-Image-Turbo: 8-9.
    float   cfg_scale;                  ///< Classifier-free guidance scale. Turbo models use 1.0.
    int64_t seed;                       ///< RNG seed. -1 picks a random one.
    int32_t batch_size;                 ///< Number of images per call. Default 1.
    const float* custom_sigmas;         ///< Optional fixed noise schedule, steps + 1 values ending in 0
                                        ///< (distilled models that ship their own, e.g. Iris-3B Turbo).
                                        ///< NULL = the model's default scheduler. Borrowed for the call.
    int32_t custom_sigmas_count;
    float   flow_shift;                 ///< Flow-matching shift override. <= 0 keeps the model default.
} mirage_gen_params;

/// One generated image as a tightly-packed RGBA8 buffer the Swift side can
/// hand to CGImage / UIImage without further allocation.
typedef struct {
    int32_t  width;
    int32_t  height;
    int32_t  channels;                  ///< 3 (RGB) or 4 (RGBA).
    uint8_t* pixels;                    ///< Owned by Mirage; freed by `mirage_free_image`.
} mirage_image;

// MARK: - Video generation

/// Inputs to one video-generation call (Wan-family models). `init_image_*`
/// enables image-to-video: pass a tightly-packed RGB8 buffer to animate a
/// still; leave `init_image_pixels` NULL for pure text-to-video.
typedef struct {
    const char* prompt;                 ///< User prompt, UTF-8.
    const char* negative_prompt;        ///< Optional negative prompt. NULL = none.
    int32_t width;                      ///< Frame width in pixels (multiple of 16 for Wan's VAE).
    int32_t height;                     ///< Frame height in pixels (multiple of 16).
    int32_t frames;                     ///< Frame count. Wan requires 4n+1 (13, 17, …, 33).
    int32_t steps;                      ///< Sampling steps. Wan 2.2 5B: 15-25.
    float   cfg_scale;                  ///< CFG scale. Wan 2.2 TI2V 5B: 6.0.
    float   flow_shift;                 ///< Flow-matching shift. Wan: 3.0. <= 0 keeps sd.cpp's default.
    int64_t seed;                       ///< RNG seed. -1 picks a random one.
    const uint8_t* init_image_pixels;   ///< Optional RGB8 init image for image-to-video. NULL = text-to-video.
    int32_t init_image_width;
    int32_t init_image_height;
    bool    vae_tiling;                 ///< Tile the VAE decode to cap peak memory (recommended on iPhone).
    int32_t vae_tile_size;              ///< Latent-space tile edge when tiling (0 = engine default, 32).
                                        ///< Smaller tiles trade decode speed for a lower peak allocation:
                                        ///< 480x832x13 measured ~12.7 GB at default tiles on CPU.
} mirage_video_params;

/// A generated clip as `frame_count` tightly-packed RGB8 frames laid out
/// back-to-back in one buffer (`frame_count * width * height * channels`
/// bytes). Encode to a movie container on the Swift side (AVAssetWriter).
typedef struct {
    int32_t  width;
    int32_t  height;
    int32_t  channels;                  ///< 3 (RGB) for video decode.
    int32_t  frame_count;
    uint8_t* pixels;                    ///< Owned by Mirage; freed by `mirage_free_video`.
} mirage_video;

/// Per-frame ownership avoids allocating a second packed copy. A caller
/// may adopt an individual malloc allocation by setting its pixels to NULL
/// and freeing it when finished. Release the rest with mirage_free_frames.
typedef struct {
    int32_t count;
    mirage_image* frames;
} mirage_frame_set;

mirage_frame_set* mirage_generate_frames(mirage_ctx* ctx, const mirage_video_params* params);
void mirage_free_frames(mirage_frame_set* frames);

/// True if the loaded model can run `mirage_generate_video` (Wan / SVD
/// family). Image-only models return false.
bool mirage_supports_video(mirage_ctx* ctx);

/// Run the video sampler and return a heap-allocated `mirage_video*`.
/// NULL on failure (see `mirage_last_error`). Caller frees with
/// `mirage_free_video`. Progress callbacks fire once per denoising step.
mirage_video* mirage_generate_video(mirage_ctx* ctx, const mirage_video_params* params);

/// Release a clip returned by `mirage_generate_video`.
void mirage_free_video(mirage_video* video);

// MARK: - Lifecycle

/// Load the given model files into a new engine context. Returns NULL on
/// failure (and writes a human-readable reason to `mirage_last_error`).
mirage_ctx* mirage_ctx_create(const mirage_model_paths* paths);

/// Optional Metal VAE placement. Use only with adequate GPU headroom. The
/// original entry point retains the CPU decoder for existing clients.
mirage_ctx* mirage_ctx_create_with_decoder(const mirage_model_paths* paths, bool metal_decoder);

/// When preview_only is true, use the tiny decoder only during sampling
/// and retain the caller's full VAE for the final output.
mirage_ctx* mirage_ctx_create_with_previews(const mirage_model_paths* paths, bool metal_decoder, bool preview_only);

/// Tear down an engine context and release its weights.
void mirage_ctx_free(mirage_ctx* ctx);

/// Thread-safe stop request for a running sampler. Caller owns the context
/// until this returns. Image and video sampling observe it between steps.
void mirage_ctx_cancel(mirage_ctx* ctx);

// MARK: - Generation

/// Run the diffusion sampler against `params` and return a heap-allocated
/// `mirage_image*`. NULL on failure. Caller frees with `mirage_free_image`.
mirage_image* mirage_generate(mirage_ctx* ctx, const mirage_gen_params* params);

/// A small, approximate RGB(A) projection of one denoising step. Borrowed
/// memory is valid only until this synchronous callback returns. Do not
/// re-enter generation from the callback. Unsupported models may skip it.
typedef void (*mirage_preview_cb)(int32_t step, const uint8_t* pixels,
                                  int32_t width, int32_t height, int32_t channels,
                                  void* user_data);

/// Preview registration lasts only for this image call. A null callback
/// disables projections and has the same behavior as mirage_generate.
mirage_image* mirage_generate_with_preview(mirage_ctx* ctx, const mirage_gen_params* params,
                                          int32_t interval, mirage_preview_cb preview,
                                          void* user_data);

/// A synchronous choice before any per-frame allocation. Return 0 to skip,
/// 1 to project, or 2 for a detailed decode only if tiny_ready is true.
/// No selector or frame callback outlives the generate call.
typedef int32_t (*mirage_preview_selector)(int32_t step, bool tiny_ready, void* user_data);
mirage_image* mirage_generate_with_adaptive_preview(mirage_ctx* ctx, const mirage_gen_params* params,
                                                   int32_t interval, mirage_preview_selector select_preview,
                                                   mirage_preview_cb preview, void* user_data);

/// Release an image returned by `mirage_generate`.
void mirage_free_image(mirage_image* img);

// MARK: - Upscaling (ESRGAN)

/// Opaque handle to a loaded ESRGAN-family upscaler.
typedef struct mirage_upscaler mirage_upscaler;

/// Load an ESRGAN upscaler from `esrgan_path` (RealESRGAN-class
/// .safetensors/.pth). `tile_size` bounds peak memory during the conv
/// pass; 0 uses the library default. NULL on failure (see
/// `mirage_last_error`).
mirage_upscaler* mirage_upscaler_create(const char* esrgan_path, int32_t tile_size);

/// Release an upscaler created by `mirage_upscaler_create`.
void mirage_upscaler_free(mirage_upscaler* up);

/// Upscale one tightly-packed RGBA8 image by `factor` (2 or 4; values
/// beyond the model's native factor are clamped by the library). Returns
/// a `mirage_image*` the caller frees with `mirage_free_image`. NULL on
/// failure.
mirage_image* mirage_upscale(mirage_upscaler* up,
                             const uint8_t* rgba,
                             int32_t width,
                             int32_t height,
                             int32_t factor);

// MARK: - Speech synthesis (Qwen3-TTS)

/// Opaque handle to a loaded Qwen3-TTS model pair (qwentts.cpp).
typedef struct mirage_tts mirage_tts;

/// Load a Qwen3-TTS talker GGUF (`qwen-talker-*.gguf`) and the shared 12 Hz
/// codec GGUF (`qwen-tokenizer-12hz-*.gguf`). NULL on failure (see
/// `mirage_tts_last_error`). Free with `mirage_tts_free`.
mirage_tts* mirage_tts_create(const char* talker_path, const char* codec_path);

/// Release a model pair created by `mirage_tts_create`.
void mirage_tts_free(mirage_tts* tts);

/// Named speakers of a custom-voice talker (e.g. "ryan", "vivian"). Zero for
/// base talkers. Names are owned by the engine and live as long as it does.
int32_t mirage_tts_speaker_count(mirage_tts* tts);
const char* mirage_tts_speaker_name(mirage_tts* tts, int32_t index);

/// Languages the talker accepts ("english", "chinese", …).
int32_t mirage_tts_language_count(mirage_tts* tts);
const char* mirage_tts_language_name(mirage_tts* tts, int32_t index);

/// Output rate of every synthesized chunk: mono float PCM at 24 kHz.
int32_t mirage_tts_sample_rate(void);

typedef struct {
    const char* text;                   ///< Text to speak, UTF-8. Required.
    const char* language;               ///< Language name, or NULL to let the model infer it.
    const char* speaker;                ///< Named speaker for custom-voice talkers. NULL for base.
    const char* instruct;               ///< Optional style instruction ("speak softly"). NULL = none.
    int64_t seed;                       ///< RNG seed. -1 picks a random one.
} mirage_tts_params;

/// Called with each decoded chunk of audio as it streams out (first chunk
/// after one 80 ms frame). Runs on the engine's worker thread; `samples` is
/// valid only during the call. Return false to stop synthesis early.
typedef bool (*mirage_tts_chunk_cb)(const float* samples, int32_t count, void* user_data);

/// Synthesize `params->text`, streaming audio through `on_chunk`. Blocks
/// until the utterance ends or the callback stops it. Returns false on
/// failure or early stop (see `mirage_tts_last_error`).
bool mirage_tts_synthesize(mirage_tts* tts,
                           const mirage_tts_params* params,
                           mirage_tts_chunk_cb on_chunk,
                           void* user_data);

/// Same streaming contract with an optional per-request stop signal.
/// The worker polls should_cancel(user_data) before each decode step.
typedef bool (*mirage_tts_cancel_cb)(void* user_data);
bool mirage_tts_synthesize_with_cancel(mirage_tts* tts,
                                       const mirage_tts_params* params,
                                       mirage_tts_chunk_cb on_chunk,
                                       mirage_tts_cancel_cb should_cancel,
                                       void* user_data);

/// Human-readable description of the last speech failure on this thread.
const char* mirage_tts_last_error(void);

// MARK: - Diagnostics

/// Human-readable description of the last failure on this thread. Empty
/// string if no error has been recorded. Lifetime: until the next Mirage call
/// on this thread.
const char* mirage_last_error(void);

/// Engine version, in the format "MAJOR.MINOR.PATCH" — bumped on breaking
/// changes to the C ABI above.
const char* mirage_version(void);

// MARK: - Progress callback

/// Called by the sampler once per denoising step. `step` is 1-indexed (1..steps),
/// `total` is the configured `steps`, `time_s` is the elapsed seconds since the
/// previous step (the first call reports cumulative warm-up + step 1 time).
/// Fires on the engine's worker thread — bounce to your UI actor before
/// touching any view state.
typedef void (*mirage_progress_cb)(int32_t step, int32_t total, float time_s, void* user_data);

/// Install a global progress callback. Pass NULL to clear. `user_data` is
/// forwarded verbatim to each call. Safe to set before `mirage_ctx_create`.
void mirage_set_progress_callback(mirage_progress_cb cb, void* user_data);

#ifdef __cplusplus
}
#endif

#endif // MIRAGE_C_H

//
//  MirageC.cpp
//  Thin wrapper around stable-diffusion.cpp's C++ API, exposed via the
//  C ABI declared in MirageC.h.
//
//  Memory ownership rules:
//    - `mirage_ctx` is heap-allocated; freed by `mirage_ctx_free`.
//    - `mirage_image` and its `pixels` buffer are heap-allocated; freed by
//      `mirage_free_image`.
//    - Strings inside `mirage_model_paths` / `mirage_gen_params` are borrowed
//      from the caller and must outlive the call (they're not retained).
//

#include "MirageC.h"
#include <TargetConditionals.h>

// stable-diffusion.cpp pulls in <stable-diffusion.h> which declares the
// `sd_ctx_t` opaque type and the `new_sd_ctx`, `txt2img`, etc. entry points.
#include "stable-diffusion.h"
#include "ggml.h"

#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <mutex>
#include <shared_mutex>

// MARK: - Thread-local error buffer

namespace {

thread_local std::string g_last_error;

void set_last_error(const char* msg) {
    g_last_error = msg ? msg : "";
}

} // namespace

// MARK: - Engine context

struct mirage_ctx {
    sd_ctx_t* sd = nullptr;
};

namespace {

// Native logs may include prompts and local paths. Do not mirror them
// into the device log unless a developer has explicitly requested a trace.
bool native_logging_enabled() {
    static const bool enabled = []() {
        const char *value = std::getenv("MIRAGE_DEBUG_LOG");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

void mirage_sd_log_cb(enum sd_log_level_t level, const char* text, void* /*data*/) {
    if (!text || !native_logging_enabled()) return;
    const char* tag = "info";
    switch (level) {
        case SD_LOG_ERROR: tag = "ERR "; break;
        case SD_LOG_WARN:  tag = "WARN"; break;
        case SD_LOG_INFO:  tag = "info"; break;
        case SD_LOG_DEBUG: tag = "dbg "; break;
        case SD_LOG_VERBOSE: tag = "verb"; break;
    }
    fprintf(stderr, "[mirage sd %s] %s%s", tag, text,
            (text[0] && text[strlen(text)-1] == '\n') ? "" : "\n");
    fflush(stderr);
}

void mirage_ggml_log_cb(enum ggml_log_level level, const char* text, void* /*data*/) {
    if (!text || !native_logging_enabled()) return;
    const char* tag = "info";
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: tag = "ERR "; break;
        case GGML_LOG_LEVEL_WARN:  tag = "WARN"; break;
        case GGML_LOG_LEVEL_INFO:  tag = "info"; break;
        case GGML_LOG_LEVEL_DEBUG: tag = "dbg "; break;
        default: break;
    }
    fprintf(stderr, "[mirage ggml %s] %s%s", tag, text,
            (text[0] && text[strlen(text)-1] == '\n') ? "" : "\n");
    fflush(stderr);
}

std::once_flag g_native_setup;
void mirage_sd_progress_trampoline(int step, int steps, float time_s, void*);

void release_outputs(sd_image_t* result, int count) {
    if (!result) return;
    for (int i = 0; i < count; ++i) std::free(result[i].data);
    std::free(result);
}

bool valid_frame(const sd_image_t& frame) {
    return frame.data && frame.width > 0 && frame.width <= 16384 &&
           frame.height > 0 && frame.height <= 16384 &&
           (frame.channel == 3 || frame.channel == 4);
}

} // namespace

extern "C" mirage_ctx* mirage_ctx_create(const mirage_model_paths* paths) {
    return mirage_ctx_create_with_decoder(paths, false);
}

extern "C" mirage_ctx* mirage_ctx_create_with_decoder(const mirage_model_paths* paths, bool metal_decoder) {
    return mirage_ctx_create_with_previews(paths, metal_decoder, false);
}

extern "C" mirage_ctx* mirage_ctx_create_with_previews(const mirage_model_paths* paths, bool metal_decoder,
                                                      bool preview_only) {
    if (preview_only && (!paths || !paths->vae_path || !paths->taesd_path)) {
        set_last_error("A dedicated preview decoder requires both VAE and TAE weights.");
        return nullptr;
    }
    if (!paths || !paths->diffusion_model_path) {
        set_last_error("mirage_ctx_create: diffusion_model_path is required");
        return nullptr;
    }

    std::call_once(g_native_setup, [] {
        sd_set_log_callback(mirage_sd_log_cb, nullptr);
        ggml_log_set(mirage_ggml_log_cb, nullptr);
        sd_set_progress_callback(mirage_sd_progress_trampoline, nullptr);

#if TARGET_OS_IPHONE
        // Split long iOS Metal graphs across command buffers.
        setenv("GGML_METAL_N_CB", "32", 0);
#endif
    });

    // Build a default sd_ctx_params and override only what we expose.
    sd_ctx_params_t p;
    sd_ctx_params_init(&p);
    p.diffusion_model_path = paths->diffusion_model_path;
    if (paths->vae_path) { p.vae_path = paths->vae_path; }
    if (paths->llm_path) { p.llm_path = paths->llm_path; }
    if (paths->t5xxl_path) { p.t5xxl_path = paths->t5xxl_path; }
    if (paths->taesd_path) { p.taesd_path = paths->taesd_path; }
    p.tae_preview_only = preview_only;
    if (paths->tokenizer_path) { p.tokenizer = paths->tokenizer_path; }

    // Memory model (upstream 2026-09 residency rework): module placement is
    // expressed as assignment strings instead of the old boolean knobs.
    //
    // `backend` = where each module's COMPUTE runs. Unlisted modules use the
    // default backend (Metal on Apple silicon). The text encoder and VAE run
    // on CPU — same proven split as the old keep_clip_on_cpu/keep_vae_on_cpu
    // config: TE runs once per generation (latency hidden by sampling) and
    // the tiny-TAE video decode is CPU-fast, while the GPU budget stays
    // dedicated to the diffusion model.
    //
    // `params_backend` = where module WEIGHTS live between ops. "cpu" is the
    // old offload_params_to_cpu=true: weights held in (mmap-backed) host
    // memory, streamed to Metal per-op — the stable config on iPhone's 6 GB
    // process cap. On iOS the text encoder goes one step further with
    // "te=disk": its weights stream straight from disk for the one
    // conditioning pass and are never resident during sampling. This
    // replaces the old fork-only free_cond_stage_immediately patch — and
    // unlike that patch, the engine stays reusable after conditioning.
    //
    // `enable_mmap = true`: cuts peak load memory from ~2x weights to ~1x.
    // Required on iPhone or jetsam kills the app during weight load.
    //
    // `diffusion_flash_attn` + `diffusion_conv_direct`: reduce attention +
    // conv working memory.
    p.backend = metal_decoder ? "te=cpu,controlnet=cpu" : "te=cpu,vae=cpu,controlnet=cpu";
#if TARGET_OS_IPHONE
    p.params_backend = "all=cpu,te=disk";
#else
    p.params_backend = "cpu";
#endif
    // Debug override for measuring placements without a rebuild, e.g.
    // MIRAGE_BACKEND="controlnet=cpu" runs the text encoder and VAE on Metal.
    if (const char* override_backend = getenv("MIRAGE_BACKEND")) {
        p.backend = override_backend;
    }
#if TARGET_OS_SIMULATOR
    // Simulator's shared-memory Metal backend can trap before returning
    // an allocation error. Device and Mac builds retain Metal acceleration.
    p.backend = "cpu";
#endif
    p.enable_mmap           = true;
    p.diffusion_flash_attn  = true;
    p.diffusion_conv_direct = true;

    // Log the resolved params before handing them to sd.cpp so we can verify
    // from the device console which knobs actually took effect.
    if (char* dump = native_logging_enabled() ? sd_ctx_params_to_str(&p) : nullptr) {
        fprintf(stderr, "[mirage] sd_ctx_params resolved:\n%s\n", dump);
        free(dump);
    }

    sd_ctx_t* sd = new_sd_ctx(&p);
    if (!sd) {
        set_last_error("new_sd_ctx returned NULL — model failed to load (check paths + quantization compatibility)");
        return nullptr;
    }

    auto* ctx = new mirage_ctx();
    ctx->sd = sd;
    return ctx;
}

extern "C" void mirage_ctx_free(mirage_ctx* ctx) {
    if (!ctx) return;
    if (ctx->sd) free_sd_ctx(ctx->sd);
    delete ctx;
}

extern "C" void mirage_ctx_cancel(mirage_ctx* ctx) {
    if (ctx && ctx->sd) sd_cancel_generation(ctx->sd, SD_CANCEL_ALL);
}

// MARK: - Generation

namespace {
// sd.cpp stores the preview function and user data process-wide. A render
// with a callback owns that slot until sampling returns, including on native
// failures and cancellation. Plain renders can still run concurrently.
std::shared_mutex preview_mutex;

struct ScopedPreview {
    std::shared_lock<std::shared_mutex> ordinary{preview_mutex, std::defer_lock};
    std::unique_lock<std::shared_mutex> exclusive{preview_mutex, std::defer_lock};
    mirage_preview_cb callback;
    mirage_preview_selector selector;
    void* user;
    int detailed_step = 0;
    bool within_budget = false;

    ScopedPreview(int32_t interval, mirage_preview_selector select_preview, mirage_preview_cb cb, void* data)
        : callback(cb), selector(select_preview), user(data) {
        if (!cb) {
            ordinary.lock();
            return;
        }
        exclusive.lock();
        sd_set_preview_callback(receive, PREVIEW_PROJ, interval > 0 ? interval : 1, true, false, this);
        if (selector) sd_set_preview_selector(choose);
    }

    static preview_t choose(int step, bool tiny_ready, void* context) {
        auto* slot = static_cast<ScopedPreview*>(context);
        if (!slot || !slot->selector || step <= 0) return PREVIEW_NONE;
        tiny_ready = tiny_ready && slot->within_budget;
        int mode = slot->selector(step, tiny_ready, slot->user);
        slot->detailed_step = 0;
        if (mode == 1) return PREVIEW_PROJ;
        if (mode != 2 || !tiny_ready) return PREVIEW_NONE;
        slot->detailed_step = step;
        return PREVIEW_TAE;
    }

    ~ScopedPreview() {
        if (callback) sd_set_preview_callback(nullptr, PREVIEW_NONE, 1, true, false, nullptr);
    }

    static void receive(int step, int count, sd_image_t* frames, bool noisy, void* context) {
        if (!context || noisy || step <= 0 || count != 1 || !frames || !valid_frame(frames[0])) return;
        const sd_image_t& frame = frames[0];
        auto* slot = static_cast<ScopedPreview*>(context);
        const uint32_t limit = slot->detailed_step == step ? 1024 : 512;
        if (frame.width > limit || frame.height > limit) return;
        slot->callback(step, frame.data, frame.width, frame.height, frame.channel, slot->user);
    }
};
} // namespace

extern "C" mirage_image* mirage_generate(mirage_ctx* ctx, const mirage_gen_params* params) {
    return mirage_generate_with_preview(ctx, params, 1, nullptr, nullptr);
}

extern "C" mirage_image* mirage_generate_with_preview(mirage_ctx* ctx, const mirage_gen_params* params,
                                                       int32_t interval, mirage_preview_cb preview,
                                                       void* user_data) {
    return mirage_generate_with_adaptive_preview(ctx, params, interval, nullptr, preview, user_data);
}

extern "C" mirage_image* mirage_generate_with_adaptive_preview(mirage_ctx* ctx, const mirage_gen_params* params,
                                                              int32_t interval, mirage_preview_selector select_preview,
                                                              mirage_preview_cb preview, void* user_data) {
    if (!ctx || !ctx->sd) {
        set_last_error("mirage_generate: invalid context");
        return nullptr;
    }
    if (!params || !params->prompt) {
        set_last_error("mirage_generate: prompt is required");
        return nullptr;
    }

    sd_img_gen_params_t g;
    sd_img_gen_params_init(&g);
    g.prompt = params->prompt;
    g.negative_prompt = params->negative_prompt ? params->negative_prompt : "";
    g.width = params->width  > 0 ? params->width  : 1024;
    g.height = params->height > 0 ? params->height : 1024;
    g.sample_params.sample_steps = params->steps > 0 ? params->steps : 9;
    g.sample_params.guidance.txt_cfg = params->cfg_scale > 0 ? params->cfg_scale : 1.0f;
    g.sample_params.sample_method = EULER_SAMPLE_METHOD;
    if (params->custom_sigmas && params->custom_sigmas_count > 1) {
        g.sample_params.custom_sigmas = const_cast<float*>(params->custom_sigmas);
        g.sample_params.custom_sigmas_count = params->custom_sigmas_count;
        g.sample_params.sample_steps = params->custom_sigmas_count - 1;
    }
    if (params->flow_shift > 0) {
        g.sample_params.flow_shift = params->flow_shift;
    }
    g.seed = params->seed;
    g.batch_count = params->batch_size > 0 ? params->batch_size : 1;

    sd_image_t* result = nullptr;
    int num_images = 0;
    bool ok = false;
    {
        // Guarantee the decoder budget before selecting an expensive preview.
        ScopedPreview guard(interval, select_preview, preview, user_data);
        guard.within_budget = g.width <= 1024 && g.height <= 1024 && g.batch_count == 1;
        ok = generate_image(ctx->sd, &g, &result, &num_images);
    }
    if (!ok || !result || num_images <= 0 || !valid_frame(result[0])) {
        release_outputs(result, num_images);
        set_last_error("generate_image failed");
        return nullptr;
    }

    auto* img = static_cast<mirage_image*>(std::malloc(sizeof(mirage_image)));
    if (!img) {
        release_outputs(result, num_images);
        set_last_error("mirage_generate: out of memory allocating image struct");
        return nullptr;
    }
    img->width = result[0].width;
    img->height = result[0].height;
    img->channels = result[0].channel;
    img->pixels = result[0].data;
    result[0].data = nullptr;
    release_outputs(result, num_images);
    return img;
}

extern "C" void mirage_free_image(mirage_image* img) {
    if (!img) return;
    if (img->pixels) std::free(img->pixels);
    std::free(img);
}

// MARK: - Video generation

extern "C" bool mirage_supports_video(mirage_ctx* ctx) {
    if (!ctx || !ctx->sd) return false;
    return sd_ctx_supports_video_generation(ctx->sd);
}

extern "C" mirage_frame_set* mirage_generate_frames(mirage_ctx* ctx, const mirage_video_params* params) {
    if (!ctx || !ctx->sd) {
        set_last_error("mirage_generate_video: invalid context");
        return nullptr;
    }
    if (!params || !params->prompt) {
        set_last_error("mirage_generate_video: prompt is required");
        return nullptr;
    }
    if (!sd_ctx_supports_video_generation(ctx->sd)) {
        set_last_error("mirage_generate_video: loaded model does not support video generation");
        return nullptr;
    }

    sd_vid_gen_params_t v;
    sd_vid_gen_params_init(&v);
    v.prompt          = params->prompt;
    v.negative_prompt = params->negative_prompt ? params->negative_prompt : "";
    v.width           = params->width  > 0 ? params->width  : 480;
    v.height          = params->height > 0 ? params->height : 320;
    // Wan's VAE compresses time 4x — the frame count must be 4n+1. Round
    // down to the nearest legal count rather than failing the whole run.
    int32_t frame_count = params->frames > 0 ? params->frames : 13;
    if (frame_count > 1 && (frame_count - 1) % 4 != 0) {
        frame_count = ((frame_count - 1) / 4) * 4 + 1;
    }
    v.video_frames = frame_count;
    v.sample_params.sample_steps     = params->steps > 0 ? params->steps : 20;
    v.sample_params.guidance.txt_cfg = params->cfg_scale > 0 ? params->cfg_scale : 6.0f;
    v.sample_params.sample_method    = EULER_SAMPLE_METHOD;
    if (params->flow_shift > 0) {
        v.sample_params.flow_shift = params->flow_shift;
    }
    v.seed = params->seed;

    // Optional init image → image-to-video. sd.cpp borrows the pixel
    // buffer for the duration of the call, matching our borrow contract.
    if (params->init_image_pixels &&
        params->init_image_width > 0 && params->init_image_height > 0) {
        v.init_image.width   = static_cast<uint32_t>(params->init_image_width);
        v.init_image.height  = static_cast<uint32_t>(params->init_image_height);
        v.init_image.channel = 3;
        v.init_image.data    = const_cast<uint8_t*>(params->init_image_pixels);
    }

    // Tiled VAE decode caps the largest single allocation of the whole
    // pipeline (decoding the full frame stack at once). Essential on iPhone.
    if (params->vae_tiling) {
        v.vae_tiling_params.enabled = true;
        if (params->vae_tile_size > 0) {
            // The ABI takes a latent-space edge, but sd.cpp now sizes tiles
            // in image pixels. Wan 2.2's VAE compresses 16x spatially; every
            // other video VAE we load (Wan 2.1 for LingBot) compresses 8x.
            const char* version = sd_get_model_version_name(ctx->sd);
            const int scale = (version && std::strstr(version, "Wan 2.2")) ? 16 : 8;
            v.vae_tiling_params.tile_size_w = params->vae_tile_size * scale;
            v.vae_tiling_params.tile_size_h = params->vae_tile_size * scale;
        }
    }

    int num_frames = 0;
    sd_image_t* result = nullptr;
    // audio_out=nullptr is null-guarded upstream: models with an audio
    // branch (MiniMax H3) simply skip audio decode.
    bool generated = false;
    {
        std::shared_lock<std::shared_mutex> guard(preview_mutex);
        generated = generate_video(ctx->sd, &v, &result, &num_frames, nullptr, nullptr);
    }
    if (!generated ||
        !result || num_frames <= 0) {
        release_outputs(result, num_frames);
        set_last_error("generate_video failed");
        return nullptr;
    }

    for (int i = 0; i < num_frames; ++i) {
        if (!valid_frame(result[i]) || result[i].width != result[0].width ||
            result[i].height != result[0].height || result[i].channel != result[0].channel) {
            release_outputs(result, num_frames);
            set_last_error("Video has inconsistent or missing frames");
            return nullptr;
        }
    }
    auto* frames = static_cast<mirage_frame_set*>(std::calloc(1, sizeof(mirage_frame_set)));
    if (!frames || !(frames->frames = static_cast<mirage_image*>(std::calloc(num_frames, sizeof(mirage_image))))) {
        std::free(frames);
        release_outputs(result, num_frames);
        set_last_error("Out of memory allocating frame descriptors");
        return nullptr;
    }
    frames->count = num_frames;
    for (int i = 0; i < num_frames; ++i) {
        auto& frame = frames->frames[i];
        frame.width = result[i].width;
        frame.height = result[i].height;
        frame.channels = result[i].channel;
        frame.pixels = result[i].data;
        result[i].data = nullptr;
    }
    release_outputs(result, num_frames);
    return frames;
}

extern "C" void mirage_free_frames(mirage_frame_set* frames) {
    if (!frames) return;
    for (int i = 0; i < frames->count; ++i) std::free(frames->frames[i].pixels);
    std::free(frames->frames);
    std::free(frames);
}

// Keep the packed C API for existing callers. Swift adopts individual frames.
extern "C" mirage_video* mirage_generate_video(mirage_ctx* ctx, const mirage_video_params* params) {
    auto* set = mirage_generate_frames(ctx, params);
    if (!set) return nullptr;
    auto* video = static_cast<mirage_video*>(std::malloc(sizeof(mirage_video)));
    const auto& first = set->frames[0];
    const size_t stride = static_cast<size_t>(first.width) * first.height * first.channels;
    if (!video || SIZE_MAX / stride < static_cast<size_t>(set->count) ||
        !(video->pixels = static_cast<uint8_t*>(std::malloc(stride * set->count)))) {
        std::free(video);
        mirage_free_frames(set);
        set_last_error("Out of memory allocating packed video");
        return nullptr;
    }
    video->width = first.width;
    video->height = first.height;
    video->channels = first.channels;
    video->frame_count = set->count;
    for (int i = 0; i < set->count; ++i) {
        std::memcpy(video->pixels + i * stride, set->frames[i].pixels, stride);
    }
    mirage_free_frames(set);
    return video;
}

extern "C" void mirage_free_video(mirage_video* video) {
    if (!video) return;
    if (video->pixels) std::free(video->pixels);
    std::free(video);
}

// MARK: - Diagnostics

extern "C" const char* mirage_last_error(void) {
    return g_last_error.c_str();
}

extern "C" const char* mirage_version(void) {
    return "0.4.2";
}

// MARK: - Progress callback

namespace {

std::mutex g_progress_mutex;
mirage_progress_cb g_progress_cb = nullptr;
void*              g_progress_user_data = nullptr;

void mirage_sd_progress_trampoline(int step, int steps, float time_s, void* /*data*/) {
    mirage_progress_cb callback;
    void* data;
    {
        std::lock_guard<std::mutex> lock(g_progress_mutex);
        callback = g_progress_cb;
        data = g_progress_user_data;
    }
    if (callback) callback(step, steps, time_s, data);
}

} // namespace

extern "C" void mirage_set_progress_callback(mirage_progress_cb cb, void* user_data) {
    std::lock_guard<std::mutex> lock(g_progress_mutex);
    g_progress_cb = cb;
    g_progress_user_data = user_data;
}


// MARK: - Upscaling (ESRGAN)
//
// Swift supplies RGBA8. sd.cpp accepts and returns packed RGB8.

struct mirage_upscaler {
    upscaler_ctx_t* ctx;
};

extern "C" mirage_upscaler* mirage_upscaler_create(const char* esrgan_path, int32_t tile_size) {
    if (!esrgan_path) return nullptr;
    // Default backend placement (Metal): ESRGAN weights are ~65MB — keep
    // them resident for speed. direct=false: standard conv path.
    const char* backend = TARGET_OS_SIMULATOR ? "cpu" : nullptr;
    upscaler_ctx_t* ctx = new_upscaler_ctx(esrgan_path,
                                           /*direct=*/false,
                                           /*n_threads=*/-1,
                                           tile_size,
                                           backend, backend);
    if (!ctx) {
        set_last_error("new_upscaler_ctx returned NULL — bad path or unsupported arch");
        return nullptr;
    }
    auto* up = new mirage_upscaler{ctx};
    return up;
}

extern "C" void mirage_upscaler_free(mirage_upscaler* up) {
    if (!up) return;
    if (up->ctx) free_upscaler_ctx(up->ctx);
    delete up;
}

extern "C" mirage_image* mirage_upscale(mirage_upscaler* up,
                                        const uint8_t* rgba,
                                        int32_t width,
                                        int32_t height,
                                        int32_t factor) {
    if (!up || !up->ctx || !rgba || width <= 0 || height <= 0 ||
        width > 4096 || height > 4096 || factor < 1 || factor > 4) {
        set_last_error("Invalid upscaler input or scale");
        return nullptr;
    }

    // RGBA8 → RGB8 for sd.cpp.
    const size_t n = (size_t)width * height;
    uint8_t* rgb = (uint8_t*)malloc(n * 3);
    if (!rgb) return nullptr;
    for (size_t i = 0; i < n; i++) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    sd_image_t in{ (uint32_t)width, (uint32_t)height, 3, rgb };

    sd_image_t* outs = nullptr;
    int num_out = 0;
    bool ok = upscale(up->ctx, in, (uint32_t)factor, &outs, &num_out);
    free(rgb);
    if (!ok || !outs || num_out <= 0 || !valid_frame(outs[0])) {
        release_outputs(outs, num_out);
        set_last_error("upscale failed");
        return nullptr;
    }
    auto* img = static_cast<mirage_image*>(std::malloc(sizeof(mirage_image)));
    if (!img) {
        release_outputs(outs, num_out);
        set_last_error("Could not allocate image descriptor");
        return nullptr;
    }
    img->width = outs[0].width;
    img->height = outs[0].height;
    img->channels = outs[0].channel;
    img->pixels = outs[0].data;
    outs[0].data = nullptr;
    release_outputs(outs, num_out);
    return img;
}

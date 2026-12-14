// Standalone host test. Link only the wrapper code used below against a
// synthetic sampler with the same process-global callback as sd.cpp.
#include "MirageC.cpp"
#include <cassert>
#include <thread>

namespace {
sd_preview_cb_t installed_fn = nullptr;
void* installed_data = nullptr;
int cadence = 0;
struct Receiver { int token, count; };
}

extern "C" void sd_set_preview_callback(sd_preview_cb_t fn, preview_t mode, int every,
                                         bool denoised, bool noisy, void* info) {
    if (fn) {
        assert(!installed_fn && !installed_data && info && denoised && !noisy);
        assert(mode == PREVIEW_PROJ && every >= 1);
    } else {
        assert(!info && mode == PREVIEW_NONE);
    }
    installed_fn = fn;
    installed_data = info;
    cadence = every;
}

extern "C" void sd_img_gen_params_init(sd_img_gen_params_t* p) { *p = {}; }

extern "C" bool generate_image(sd_ctx_t*, const sd_img_gen_params_t* p, sd_image_t** out, int* size) {
    if (p->seed == 0) {
        assert(!installed_fn && !installed_data);
    } else {
        assert(installed_fn && installed_data && cadence == 2);
        uint8_t pixels[] = {static_cast<uint8_t>(p->seed), 2, 3};
        sd_image_t frame{1, 1, 3, pixels};
        std::this_thread::yield();
        installed_fn(0, 1, &frame, false, installed_data);
        installed_fn(2, 1, &frame, true, installed_data);
        installed_fn(2, 0, &frame, false, installed_data);
        installed_fn(2, 2, &frame, false, installed_data);
        installed_fn(2, 1, nullptr, false, installed_data);
        installed_fn(2, 1, &frame, false, installed_data);
        frame.width = 513;
        installed_fn(4, 1, &frame, false, installed_data);
        if (p->seed % 2 == 0) return false;
    }
    *out = static_cast<sd_image_t*>(std::calloc(1, sizeof(sd_image_t)));
    **out = {1, 1, 3, static_cast<uint8_t*>(std::calloc(3, 1))};
    *size = 1;
    return true;
}

static void consume(int32_t step, const uint8_t* rgb, int32_t w, int32_t h, int32_t c, void* info) {
    auto* receiver = static_cast<Receiver*>(info);
    assert(step == 2 && w == 1 && h == 1 && c == 3);
    assert(rgb[0] == receiver->token);
    ++receiver->count;
}

static void exercise(int token) {
    // Only the fake sampler receives the context. It never dereferences it.
    mirage_ctx context{};
    context.sd = reinterpret_cast<sd_ctx_t*>(&context);
    mirage_gen_params params{};
    params.prompt = "fixture";
    params.seed = token;
    for (int i = 0; i < 100; ++i) {
        Receiver receiver{token, 0};
        auto* image = token ? mirage_generate_with_preview(&context, &params, 2, consume, &receiver)
                            : mirage_generate(&context, &params);
        assert(receiver.count == (token ? 1 : 0));
        assert((image != nullptr) == (token == 0 || token % 2 != 0));
        mirage_free_image(image);
    }
}

int main() {
    std::vector<std::thread> jobs;
    for (int token : {1, 2, 3, 4, 0, 0}) jobs.emplace_back(exercise, token);
    for (auto& job : jobs) job.join();
    assert(!installed_fn && !installed_data);
}

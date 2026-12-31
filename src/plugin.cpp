/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include <obs-module.h>

#include "inference_worker.hpp"
#include "depth_worker.hpp"
#include "fp16_convert.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("frackground", "en-US")

namespace {

constexpr const char *kFilterId = "obs_frackground_filter";
constexpr const char *kEffectFile = "frackground.effect";

struct FrameSyncEntry {
    uint64_t submit_id = 0;
    enum video_format format = VIDEO_FORMAT_NONE;
    uint32_t width = 0;
    uint32_t height = 0;
    bool flip = false;
    std::array<std::vector<uint8_t>, 3> planes;
    std::array<uint32_t, 3> row_bytes{0, 0, 0};
    std::array<uint32_t, 3> row_counts{0, 0, 0};
};

struct FrackgroundFilter {
    obs_source_t *source = nullptr;
    gs_effect_t *effect = nullptr;
    gs_texrender_t *source_render = nullptr;
    gs_texrender_t *bg_render = nullptr;
    gs_texrender_t *bg_smooth[2] = {nullptr, nullptr};
    gs_texrender_t *bg_plate[2] = {nullptr, nullptr};
    obs_weak_source_t *bg_weak_source = nullptr;
    gs_stagesurf_t *stage_surfaces[2] = {nullptr, nullptr};
    gs_texture_t *matte_texture = nullptr;
    gs_texture_t *normal_ao_texture = nullptr;
    std::unique_ptr<InferenceWorker> inference_worker;
    std::unique_ptr<DepthWorker> depth_worker;
    std::string model_path;
    std::string depth_model_path;
    ModelRuntimeConfig model_config;
    std::vector<uint8_t> matte_upload;
    std::vector<uint8_t> normal_ao_upload;
    static constexpr size_t kFramePoolSize = 4;
    std::array<FrameSyncEntry, kFramePoolSize> frame_pool;
    size_t frame_ring_head = 0;
    size_t frame_ring_count = 0;
    std::atomic<uint64_t> displayed_submit_id{0};
    std::array<float, 4> orig_light_sh{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> fg_tone_stats{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t matte_width = 0;
    uint32_t matte_height = 0;
    uint32_t normal_ao_width = 0;
    uint32_t normal_ao_height = 0;
    bool matte_is_rgba = false;
    uint32_t stage_width = 0;
    uint32_t stage_height = 0;
    uint64_t last_uploaded_matte_sequence = 0;
    uint64_t last_uploaded_depth_sequence = 0;
    int stage_index = 0;
    int bg_smooth_idx = 0;
    int bg_plate_idx = 0;
    int bg_plate_warmup = 0;
    int bg_plate_tick = 0;
    int raw_frame_grace = 0;
    int bg_resolve_cooldown = 0;
    bool stage_valid[2] = {false, false};
    bool bg_smooth_valid = false;
    bool bg_plate_valid = false;
    bool rendering_bg = false;
    bool logged_disabled_skip = false;
    float last_tick_seconds = 1.0f / 60.0f;
    float test_matte_strength = 0.0f;
    float foreground_protection = 0.75f;
    float edge_softness = 0.08f;
    float scene_match = 0.50f;
    float temporal_smoothing = 0.0f;
    bool prefer_cuda = true;
    bool debug_view = false;
    bool logged_model_ready = false;
    bool logged_first_submit = false;
    bool logged_filter_video_waiting = false;
    bool logged_first_matte = false;
    bool published_warm_status = false;
    bool logged_stage_wait = false;
    bool logged_stage_map_failed = false;
    bool logged_stage_ready = false;
    bool logged_no_source_frame = false;
    bool logged_unsupported_source_frame = false;
    bool logged_no_latest_matte = false;
    bool logged_matte_texture_failed = false;
    bool logged_filter_video_ready = false;
    bool logged_submit_dropped = false;
    int matte_upload_log_count = 0;
    int submit_log_count = 0;
    int filter_video_log_count = 0;
    int slow_streak = 0;
    int fast_streak = 0;
    bool warned_cpu = false;
    bool size_initialized = false;
    bool scaled_down = false;
    std::string last_subject;
    std::string last_quality;
    std::string device_label;
};

static const char *filter_name(void *)
{
    return obs_module_text("FrackgroundFilter");
}

static std::string module_file_string(const char *file_name)
{
    char *path = obs_module_file(file_name);
    std::string result = path ? path : "";
    bfree(path);
    return result;
}

static bool bundled_model_exists(const char *file_name)
{
    const std::string path = module_file_string(file_name);
    std::error_code ec;
    return !path.empty() && std::filesystem::is_regular_file(path, ec);
}

static std::string trim_copy(std::string value)
{
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())))
        value.erase(value.begin());
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())))
        value.pop_back();
    return value;
}

static std::string detect_nvidia_gpu_name()
{
    std::error_code ec;
    const std::filesystem::path root{"/proc/driver/nvidia/gpus"};
    if (!std::filesystem::exists(root, ec))
        return {};

    for (const auto &entry : std::filesystem::directory_iterator(root, ec)) {
        std::ifstream in(entry.path() / "information");
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("Model:", 0) != 0)
                continue;
            std::string name = trim_copy(line.substr(6));
            if (!name.empty())
                return name;
        }
    }
    return {};
}

struct GpuUtil {
    bool ok = false;
    unsigned gpu = 0;
};

static GpuUtil read_nvidia_gpu_util()
{
#if defined(__linux__) || defined(_WIN32)
    struct NvmlUtilization {
        unsigned gpu;
        unsigned memory;
    };

#if defined(_WIN32)
    static HMODULE lib = nullptr;
#else
    static void *lib = nullptr;
#endif
    static int (*nvml_init)() = nullptr;
    static int (*nvml_get_handle)(unsigned, void **) = nullptr;
    static int (*nvml_get_util)(void *, NvmlUtilization *) = nullptr;
    static bool init_failed = false;
    static GpuUtil cached;
    static std::chrono::steady_clock::time_point last{};
    static std::mutex mutex;
    std::lock_guard lock(mutex);

    const auto now = std::chrono::steady_clock::now();
    if (cached.ok && now - last < std::chrono::milliseconds(500))
        return cached;
    last = now;

    if (init_failed)
        return {};

    if (!lib) {
#if defined(_WIN32)
        lib = LoadLibraryA("nvml.dll");
        if (!lib) {
            init_failed = true;
            return {};
        }
        nvml_init = reinterpret_cast<int (*)()>(GetProcAddress(lib, "nvmlInit_v2"));
        if (!nvml_init)
            nvml_init = reinterpret_cast<int (*)()>(GetProcAddress(lib, "nvmlInit"));
        nvml_get_handle =
            reinterpret_cast<int (*)(unsigned, void **)>(GetProcAddress(lib, "nvmlDeviceGetHandleByIndex_v2"));
        if (!nvml_get_handle)
            nvml_get_handle =
                reinterpret_cast<int (*)(unsigned, void **)>(GetProcAddress(lib, "nvmlDeviceGetHandleByIndex"));
        nvml_get_util =
            reinterpret_cast<int (*)(void *, NvmlUtilization *)>(GetProcAddress(lib, "nvmlDeviceGetUtilizationRates"));
#else
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) {
            init_failed = true;
            return {};
        }
        nvml_init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
        if (!nvml_init)
            nvml_init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit"));
        nvml_get_handle = reinterpret_cast<int (*)(unsigned, void **)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        if (!nvml_get_handle)
            nvml_get_handle =
                reinterpret_cast<int (*)(unsigned, void **)>(dlsym(lib, "nvmlDeviceGetHandleByIndex"));
        nvml_get_util =
            reinterpret_cast<int (*)(void *, NvmlUtilization *)>(dlsym(lib, "nvmlDeviceGetUtilizationRates"));
#endif
        if (!nvml_init || !nvml_get_handle || !nvml_get_util || nvml_init() != 0) {
            init_failed = true;
            return {};
        }
    }

    void *device = nullptr;
    NvmlUtilization util{};
    if (nvml_get_handle(0, &device) != 0 || nvml_get_util(device, &util) != 0)
        return cached;

    cached.ok = true;
    cached.gpu = util.gpu;
    return cached;
#else
    return {};
#endif
}

static std::string short_gpu_name(const std::string &name)
{
    std::string value = name;
    const char *prefixes[] = {"NVIDIA GeForce ", "NVIDIA RTX ", "NVIDIA "};
    for (const char *prefix : prefixes) {
        const size_t n = std::strlen(prefix);
        if (value.size() > n && value.compare(0, n, prefix) == 0)
            return value.substr(n);
    }
    return value;
}

static std::string describe_compute_device(const FrackgroundFilter *filter)
{
    if (!filter->inference_worker || !filter->inference_worker->model_loaded())
        return "Starting";
    if (filter->inference_worker->using_cuda()) {
        if (filter->device_label.empty())
            return "NVIDIA GPU";
        return short_gpu_name(filter->device_label);
    }
    if (filter->inference_worker->using_gpu()) {
        const std::string provider = filter->inference_worker->active_provider();
        if (provider == "DirectML")
            return "DirectML GPU";
        if (provider == "CoreML")
            return "Apple Silicon (CoreML)";
        return provider + " GPU";
    }
    return "CPU";
}

static std::string describe_quality_tier(int width)
{
    if (width >= 1280)
        return "720p";
    if (width >= 960)
        return "540p";
    if (width >= 640)
        return "360p";
    return "288p";
}

enum class RuntimeHealth { Starting, Good, Reduced, Bad };

static RuntimeHealth runtime_health(const FrackgroundFilter *filter)
{
    if (!filter->inference_worker || !filter->inference_worker->model_loaded())
        return RuntimeHealth::Starting;
    if (!filter->inference_worker->using_gpu())
        return RuntimeHealth::Bad;
    if (filter->scaled_down)
        return RuntimeHealth::Reduced;
    return RuntimeHealth::Good;
}

static void fill_runtime_status(const FrackgroundFilter *filter, std::string &line, std::string &tip,
                                enum obs_text_info_type &info)
{
    const int ms = filter->inference_worker ? filter->inference_worker->last_inference_ms() : 0;
    const std::string device = describe_compute_device(filter);
    const std::string tier = describe_quality_tier(filter->model_config.inference_width);
    const RuntimeHealth health = runtime_health(filter);
    const GpuUtil util = (health == RuntimeHealth::Good || health == RuntimeHealth::Reduced)
                             ? read_nvidia_gpu_util()
                             : GpuUtil{};
    const std::string load = util.ok ? " · " + std::to_string(util.gpu) + "%" : "";

    if (health == RuntimeHealth::Starting) {
        line = "Starting...";
        tip = "Waiting for the model to load.";
        info = OBS_TEXT_INFO_NORMAL;
        return;
    }

    if (health == RuntimeHealth::Bad) {
        line = device + " · " + tier + " · Too slow";
        tip = "Running on CPU, so the mask cannot keep up with a live camera. "
              "Install onnxruntime-cuda and an NVIDIA GPU. An RTX 3060-class card can hold 720p realtime.";
        info = OBS_TEXT_INFO_ERROR;
        return;
    }

    if (health == RuntimeHealth::Reduced) {
        line = device + " · " + tier + " · Reduced" + load;
        std::ostringstream out;
        out << "This GPU dropped below 720p";
        if (ms > 0)
            out << " (" << ms << " ms/frame)";
        if (util.ok)
            out << ", GPU load " << util.gpu << "%";
        out << ". Expect a softer cut and more lag. RTX 3060 or better holds full 720p.";
        tip = out.str();
        info = OBS_TEXT_INFO_WARNING;
        return;
    }

    line = device + " · " + tier + " · Good" + load;
    std::ostringstream out;
    out << "Using " << device << " at full 720p quality";
    if (ms > 0)
        out << " (" << ms << " ms/frame)";
    if (util.ok)
        out << ", GPU load " << util.gpu << "%";
    out << ". This is what this version is meant to look like.";
    tip = out.str();
    info = OBS_TEXT_INFO_NORMAL;
}

static void publish_runtime_status(FrackgroundFilter *filter)
{
    if (!filter->source)
        return;

    std::string line;
    std::string tip;
    enum obs_text_info_type info = OBS_TEXT_INFO_NORMAL;
    fill_runtime_status(filter, line, tip, info);
    (void)info;

    obs_data_t *settings = obs_source_get_settings(filter->source);
    obs_data_set_string(settings, "runtime_status", line.c_str());
    obs_data_set_string(settings, "runtime_status_tip", tip.c_str());
    obs_data_release(settings);
}

static void apply_inference_size(FrackgroundFilter *filter, int width, int height, const char *reason)
{
    if (filter->model_config.inference_width == width && filter->model_config.inference_height == height)
        return;

    filter->model_config.inference_width = width;
    filter->model_config.inference_height = height;
    filter->scaled_down = width < 1280;
    blog(LOG_WARNING, "[frackground] Inference size %dx%d (%s)", width, height, reason);
    if (filter->inference_worker)
        filter->inference_worker->configure(filter->model_path, filter->prefer_cuda, filter->model_config);
    publish_runtime_status(filter);
}

static void maybe_adapt_inference_size(FrackgroundFilter *filter)
{
    if (!filter->inference_worker || !filter->inference_worker->model_loaded())
        return;

    if (!filter->inference_worker->using_gpu()) {
        if (!filter->warned_cpu) {
            filter->warned_cpu = true;
            blog(LOG_WARNING,
                 "[frackground] GPU execution provider is not active; running on CPU. Live 60fps matting will stutter.");
        }
        apply_inference_size(filter, 512, 288, "cpu fallback");
        return;
    }

    const int ms = filter->inference_worker->last_inference_ms();
    if (ms <= 0)
        return;

    if (ms > 30) {
        ++filter->slow_streak;
        filter->fast_streak = 0;
    } else if (ms <= 16 && filter->scaled_down) {
        filter->slow_streak = 0;
        ++filter->fast_streak;
    } else {
        filter->slow_streak = 0;
        filter->fast_streak = 0;
    }

    if (filter->slow_streak >= 20) {
        filter->slow_streak = 0;
        const int width = filter->model_config.inference_width;
        if (width > 960)
            apply_inference_size(filter, 960, 540, "inference too slow");
        else if (width > 640)
            apply_inference_size(filter, 640, 360, "inference too slow");
        else if (width > 512)
            apply_inference_size(filter, 512, 288, "inference too slow");
        return;
    }

    if (filter->fast_streak >= 60) {
        filter->fast_streak = 0;
        const int width = filter->model_config.inference_width;
        if (width < 640)
            apply_inference_size(filter, 640, 360, "headroom recovered");
        else if (width < 960)
            apply_inference_size(filter, 960, 540, "headroom recovered");
        else if (width < 1280)
            apply_inference_size(filter, 1280, 720, "headroom recovered");
    }
}

static void load_effect(FrackgroundFilter *filter)
{
    char *effect_path = obs_module_file(kEffectFile);
    if (!effect_path) {
        blog(LOG_ERROR, "[frackground] Failed to resolve %s", kEffectFile);
        return;
    }

    char *error_string = nullptr;
    filter->effect = gs_effect_create_from_file(effect_path, &error_string);
    if (!filter->effect) {
        blog(LOG_ERROR, "[frackground] Failed to load effect %s: %s", effect_path,
             error_string ? error_string : "unknown error");
    }

    bfree(error_string);
    bfree(effect_path);
}

static void filter_update(void *data, obs_data_t *settings)
{
    auto *filter = static_cast<FrackgroundFilter *>(data);
    filter->test_matte_strength = 0.0f;
    filter->foreground_protection = 0.0f;
    filter->edge_softness = static_cast<float>(obs_data_get_double(settings, "edge_softness"));
    filter->scene_match = std::clamp(static_cast<float>(obs_data_get_double(settings, "scene_match")), 0.0f, 1.0f);
    const std::string subject = obs_data_get_string(settings, "subject");
    const bool dog_mode = subject == "dog";
    std::string quality = obs_data_get_string(settings, "quality");
    if (quality.empty())
        quality = "high";
    const bool has_resnet50 = bundled_model_exists("rvm_resnet50_fp16.onnx");
    const bool use_resnet50 = !dog_mode && quality == "high" && has_resnet50;

    filter->model_config.model_type = dog_mode ? ModelType::MaskRcnn : ModelType::Rvm;
    filter->model_path = module_file_string(
        dog_mode ? "MaskRCNN-12-int8.onnx" : (use_resnet50 ? "rvm_resnet50_fp16.onnx" : "rvm_mobilenetv3_fp16.onnx"));
    // RVM runs on the near-full-resolution frame; its downsample_ratio keeps the
    // encoder cheap while the guided upsampler emits a full-res matte.
    filter->model_config.quality_mode = QualityMode::Quality;
    const bool gpu_listed = filter->inference_worker && filter->inference_worker->gpu_available();
    if (filter->device_label.empty() && filter->inference_worker && filter->inference_worker->cuda_available())
        filter->device_label = detect_nvidia_gpu_name();
    const bool subject_changed = filter->last_subject != subject || filter->last_quality != quality;
    if (!filter->size_initialized || subject_changed) {
        filter->model_config.inference_width = dog_mode ? 960 : (gpu_listed ? 1280 : 512);
        filter->model_config.inference_height = dog_mode ? 640 : (gpu_listed ? 720 : 288);
        filter->scaled_down = !dog_mode && !gpu_listed;
        filter->size_initialized = true;
        filter->last_subject = subject;
        filter->last_quality = quality;
        filter->slow_streak = 0;
        filter->fast_streak = 0;
    }
    // Motion-adaptive: high weight on static pixels (hair shimmer), near-zero on
    // moving pixels so head turns don't trail.
    filter->temporal_smoothing = dog_mode ? 0.02f : 0.7f;
    filter->model_config.temporal_smoothing = filter->temporal_smoothing;
    filter->model_config.maskrcnn_target_class = 17;
    filter->model_config.maskrcnn_score_threshold = 0.5f;
    filter->model_config.maskrcnn_mask_threshold = 0.35f;
    filter->model_config.maskrcnn_expand_pixels = 2;
    filter->prefer_cuda = true;
    filter->debug_view = obs_data_get_bool(settings, "debug_view");
    filter->logged_model_ready = false;
    filter->logged_first_submit = false;
    filter->logged_filter_video_waiting = false;
    filter->logged_first_matte = false;
    filter->published_warm_status = false;
    filter->logged_stage_wait = false;
    filter->logged_stage_map_failed = false;
    filter->logged_stage_ready = false;
    filter->logged_no_source_frame = false;
    filter->logged_unsupported_source_frame = false;
    filter->logged_no_latest_matte = false;
    filter->logged_matte_texture_failed = false;
    filter->logged_filter_video_ready = false;
    filter->logged_submit_dropped = false;
    filter->last_uploaded_matte_sequence = 0;
    filter->bg_plate_valid = false;
    filter->bg_plate_warmup = 0;
    filter->bg_plate_tick = 0;
    filter->frame_ring_head = 0;
    filter->frame_ring_count = 0;
    filter->displayed_submit_id.store(0, std::memory_order_release);
    filter->matte_upload_log_count = 0;
    filter->submit_log_count = 0;
    filter->filter_video_log_count = 0;

    filter->edge_softness = std::clamp(filter->edge_softness, 0.0f, 1.0f);
    filter->temporal_smoothing = std::clamp(filter->temporal_smoothing, 0.0f, 1.0f);

    const bool filter_enabled = !filter->source || obs_source_enabled(filter->source);
    if (!filter_enabled) {
        if (!filter->logged_disabled_skip) {
            blog(LOG_INFO, "[frackground] Filter disabled; skipping CUDA model load");
            filter->logged_disabled_skip = true;
        }
        if (filter->inference_worker)
            filter->inference_worker->configure({}, filter->prefer_cuda, filter->model_config);
        if (filter->depth_worker)
            filter->depth_worker->configure({}, false);
        publish_runtime_status(filter);
        return;
    }
    filter->logged_disabled_skip = false;

    if (filter->inference_worker)
        filter->inference_worker->configure(filter->model_path, filter->prefer_cuda, filter->model_config);

    filter->depth_model_path = module_file_string("dav2_small_fp16.onnx");
    if (filter->depth_worker) {
        const bool depth_enabled = !dog_mode && filter->scene_match > 0.001f && !filter->depth_model_path.empty() &&
                                   filter->inference_worker && filter->inference_worker->gpu_available();
        filter->depth_worker->configure(filter->depth_model_path, depth_enabled);
    }

    publish_runtime_status(filter);
}

static void filter_enable_callback(void *data, calldata_t *)
{
    auto *filter = static_cast<FrackgroundFilter *>(data);
    if (!filter || !filter->source)
        return;
    obs_data_t *settings = obs_source_get_settings(filter->source);
    filter_update(filter, settings);
    obs_data_release(settings);
}

static bool frame_format_supported(enum video_format format)
{
    return format == VIDEO_FORMAT_RGBA || format == VIDEO_FORMAT_BGRA || format == VIDEO_FORMAT_BGRX ||
           format == VIDEO_FORMAT_BGR3 || format == VIDEO_FORMAT_NV12 || format == VIDEO_FORMAT_I420 ||
           format == VIDEO_FORMAT_I40A || format == VIDEO_FORMAT_I422 || format == VIDEO_FORMAT_YUY2 ||
           format == VIDEO_FORMAT_UYVY || format == VIDEO_FORMAT_YVYU;
}

static bool frame_planes_available(const obs_source_frame *frame)
{
    if (!frame || !frame->data[0] || frame->linesize[0] == 0)
        return false;

    switch (frame->format) {
    case VIDEO_FORMAT_NV12:
        return frame->data[1] && frame->linesize[1] > 0;
    case VIDEO_FORMAT_I420:
    case VIDEO_FORMAT_I40A:
    case VIDEO_FORMAT_I422:
        return frame->data[1] && frame->data[2] && frame->linesize[1] > 0 && frame->linesize[2] > 0;
    default:
        return true;
    }
}

static std::pair<int, int> inference_size_for_dimensions(int source_width, int source_height,
                                                         const ModelRuntimeConfig &config)
{
    const int max_width = std::min(config.inference_width, source_width);
    const int max_height = std::min(config.inference_height, source_height);

    if (source_width <= 0 || source_height <= 0 || max_width <= 0 || max_height <= 0)
        return {0, 0};

    const float scale = std::min(static_cast<float>(max_width) / static_cast<float>(source_width),
                                 static_cast<float>(max_height) / static_cast<float>(source_height));
    int width = std::max(2, static_cast<int>(std::lround(static_cast<float>(source_width) * scale)));
    int height = std::max(2, static_cast<int>(std::lround(static_cast<float>(source_height) * scale)));

    width -= width % 2;
    height -= height % 2;
    return {std::max(width, 2), std::max(height, 2)};
}

static std::pair<int, int> inference_size_for(const obs_source_frame *frame, const ModelRuntimeConfig &config)
{
    return inference_size_for_dimensions(static_cast<int>(frame->width), static_cast<int>(frame->height), config);
}

static float rvm_downsample_ratio_for(QualityMode mode, int width, int height)
{
    const int max_dimension = std::max(width, height);
    if (max_dimension <= 512)
        return 1.0f;

    float target_dimension = 384.0f;
    switch (mode) {
    case QualityMode::Performance:
        target_dimension = 256.0f;
        break;
    case QualityMode::Quality:
        target_dimension = 512.0f;
        break;
    case QualityMode::Balanced:
    default:
        target_dimension = 384.0f;
        break;
    }

    return std::clamp(target_dimension / static_cast<float>(max_dimension), 0.125f, 1.0f);
}

static float clamp_channel(float value)
{
    return std::clamp(value, 0.0f, 1.0f);
}

static bool frame_is_bt601(const obs_source_frame *frame)
{
    // OBS stores YUV->RGB matrix rows in frame->color_matrix[16]; entry [2] is the V->R coefficient:
    // BT.601 partial ~1.596 / full ~1.402; BT.709 partial ~1.793 / full ~1.575.
    const float rv = frame->color_matrix[2];
    if (rv > 0.1f) {
        const float thresh = frame->full_range ? 1.49f : 1.69f;
        return rv < thresh;
    }
    return frame->height < 720;
}

static RawPixelFormat to_raw_pixel_format(enum video_format format)
{
    switch (format) {
    case VIDEO_FORMAT_NV12:
        return RawPixelFormat::Nv12;
    case VIDEO_FORMAT_I420:
    case VIDEO_FORMAT_I40A:
        return RawPixelFormat::I420;
    case VIDEO_FORMAT_I422:
        return RawPixelFormat::I422;
    case VIDEO_FORMAT_YUY2:
        return RawPixelFormat::Yuy2;
    case VIDEO_FORMAT_UYVY:
        return RawPixelFormat::Uyvy;
    case VIDEO_FORMAT_YVYU:
        return RawPixelFormat::Yvyu;
    case VIDEO_FORMAT_BGRA:
    case VIDEO_FORMAT_BGRX:
        return RawPixelFormat::Bgrx;
    case VIDEO_FORMAT_RGBA:
        return RawPixelFormat::Rgba;
    default:
        return RawPixelFormat::None;
    }
}

static void yuv_to_rgb(float y_value, float u_value, float v_value, bool full_range, bool bt601, float &r, float &g,
                       float &b)
{
    const float y = full_range ? y_value : std::max(0.0f, (y_value * 255.0f - 16.0f) / 219.0f);
    const float uv_scale = full_range ? 1.0f : (255.0f / 224.0f);
    const float u = (u_value - 0.5f) * uv_scale;
    const float v = (v_value - 0.5f) * uv_scale;

    if (bt601) {
        r = clamp_channel(y + 1.4020f * v);
        g = clamp_channel(y - 0.344136f * u - 0.714136f * v);
        b = clamp_channel(y + 1.7720f * u);
    } else {
        r = clamp_channel(y + 1.5748f * v);
        g = clamp_channel(y - 0.1873f * u - 0.4681f * v);
        b = clamp_channel(y + 1.8556f * u);
    }
}

static void sample_packed_rgb(const obs_source_frame *frame, int sx, int sy, float &r, float &g, float &b)
{
    const auto *pixel = frame->data[0] + static_cast<size_t>(sy) * frame->linesize[0] + static_cast<size_t>(sx) * 4;

    if (frame->format == VIDEO_FORMAT_RGBA) {
        r = static_cast<float>(pixel[0]) / 255.0f;
        g = static_cast<float>(pixel[1]) / 255.0f;
        b = static_cast<float>(pixel[2]) / 255.0f;
    } else {
        r = static_cast<float>(pixel[2]) / 255.0f;
        g = static_cast<float>(pixel[1]) / 255.0f;
        b = static_cast<float>(pixel[0]) / 255.0f;
    }
}

static void sample_packed_bgr3(const obs_source_frame *frame, int sx, int sy, float &r, float &g, float &b)
{
    const auto *pixel = frame->data[0] + static_cast<size_t>(sy) * frame->linesize[0] + static_cast<size_t>(sx) * 3;
    b = static_cast<float>(pixel[0]) / 255.0f;
    g = static_cast<float>(pixel[1]) / 255.0f;
    r = static_cast<float>(pixel[2]) / 255.0f;
}

static void sample_nv12(const obs_source_frame *frame, int sx, int sy, float &r, float &g, float &b)
{
    const auto *y_plane = frame->data[0];
    const auto *uv_plane = frame->data[1];
    const uint8_t y = y_plane[static_cast<size_t>(sy) * frame->linesize[0] + sx];
    const size_t uv_offset = static_cast<size_t>(sy / 2) * frame->linesize[1] + static_cast<size_t>(sx / 2) * 2;
    const uint8_t u = uv_plane[uv_offset];
    const uint8_t v = uv_plane[uv_offset + 1];
    yuv_to_rgb(static_cast<float>(y) / 255.0f, static_cast<float>(u) / 255.0f, static_cast<float>(v) / 255.0f,
               frame->full_range, frame_is_bt601(frame), r, g, b);
}

static void sample_i420(const obs_source_frame *frame, int sx, int sy, float &r, float &g, float &b)
{
    const uint8_t y = frame->data[0][static_cast<size_t>(sy) * frame->linesize[0] + sx];
    const uint8_t u = frame->data[1][static_cast<size_t>(sy / 2) * frame->linesize[1] + sx / 2];
    const uint8_t v = frame->data[2][static_cast<size_t>(sy / 2) * frame->linesize[2] + sx / 2];
    yuv_to_rgb(static_cast<float>(y) / 255.0f, static_cast<float>(u) / 255.0f, static_cast<float>(v) / 255.0f,
               frame->full_range, frame_is_bt601(frame), r, g, b);
}

static void sample_i422(const obs_source_frame *frame, int sx, int sy, float &r, float &g, float &b)
{
    const uint8_t y = frame->data[0][static_cast<size_t>(sy) * frame->linesize[0] + sx];
    const uint8_t u = frame->data[1][static_cast<size_t>(sy) * frame->linesize[1] + sx / 2];
    const uint8_t v = frame->data[2][static_cast<size_t>(sy) * frame->linesize[2] + sx / 2];
    yuv_to_rgb(static_cast<float>(y) / 255.0f, static_cast<float>(u) / 255.0f, static_cast<float>(v) / 255.0f,
               frame->full_range, frame_is_bt601(frame), r, g, b);
}

static void sample_packed_422(const obs_source_frame *frame, int sx, int sy, float &r, float &g, float &b)
{
    const auto *pair = frame->data[0] + static_cast<size_t>(sy) * frame->linesize[0] + static_cast<size_t>(sx / 2) * 4;
    uint8_t y = 0;
    uint8_t u = 0;
    uint8_t v = 0;

    if (frame->format == VIDEO_FORMAT_YUY2) {
        y = pair[(sx % 2) == 0 ? 0 : 2];
        u = pair[1];
        v = pair[3];
    } else if (frame->format == VIDEO_FORMAT_UYVY) {
        y = pair[(sx % 2) == 0 ? 1 : 3];
        u = pair[0];
        v = pair[2];
    } else {
        y = pair[(sx % 2) == 0 ? 0 : 2];
        v = pair[1];
        u = pair[3];
    }

    yuv_to_rgb(static_cast<float>(y) / 255.0f, static_cast<float>(u) / 255.0f, static_cast<float>(v) / 255.0f,
               frame->full_range, frame_is_bt601(frame), r, g, b);
}

static void sample_frame_rgb(const obs_source_frame *frame, int sx, int sy, float &r, float &g, float &b)
{
    switch (frame->format) {
    case VIDEO_FORMAT_RGBA:
    case VIDEO_FORMAT_BGRA:
    case VIDEO_FORMAT_BGRX:
        sample_packed_rgb(frame, sx, sy, r, g, b);
        break;
    case VIDEO_FORMAT_BGR3:
        sample_packed_bgr3(frame, sx, sy, r, g, b);
        break;
    case VIDEO_FORMAT_NV12:
        sample_nv12(frame, sx, sy, r, g, b);
        break;
    case VIDEO_FORMAT_I420:
    case VIDEO_FORMAT_I40A:
        sample_i420(frame, sx, sy, r, g, b);
        break;
    case VIDEO_FORMAT_I422:
        sample_i422(frame, sx, sy, r, g, b);
        break;
    case VIDEO_FORMAT_YUY2:
    case VIDEO_FORMAT_UYVY:
    case VIDEO_FORMAT_YVYU:
        sample_packed_422(frame, sx, sy, r, g, b);
        break;
    default:
        r = g = b = 0.0f;
        break;
    }
}

static std::vector<float> convert_frame_to_rgb_chw(const obs_source_frame *frame, int output_width, int output_height)
{
    std::vector<float> rgb(static_cast<size_t>(3 * output_width * output_height));
    const float scale_x = static_cast<float>(frame->width) / static_cast<float>(output_width);
    const float scale_y = static_cast<float>(frame->height) / static_cast<float>(output_height);
    const size_t plane_size = static_cast<size_t>(output_width * output_height);

    // Fast path for the common full-resolution packed BGR case: no scaling
    // arithmetic, no per-pixel format dispatch.
    if (frame->format == VIDEO_FORMAT_BGR3 && output_width == static_cast<int>(frame->width) &&
        output_height == static_cast<int>(frame->height)) {
        constexpr float inv255 = 1.0f / 255.0f;
        float *r_plane = rgb.data();
        float *g_plane = rgb.data() + plane_size;
        float *b_plane = rgb.data() + plane_size * 2;

        for (int y = 0; y < output_height; ++y) {
            const int sy = frame->flip ? (output_height - 1 - y) : y;
            const uint8_t *row = frame->data[0] + static_cast<size_t>(sy) * frame->linesize[0];
            const size_t dst_row = static_cast<size_t>(y) * static_cast<size_t>(output_width);

            for (int x = 0; x < output_width; ++x) {
                const uint8_t *pixel = row + static_cast<size_t>(x) * 3;
                b_plane[dst_row + x] = static_cast<float>(pixel[0]) * inv255;
                g_plane[dst_row + x] = static_cast<float>(pixel[1]) * inv255;
                r_plane[dst_row + x] = static_cast<float>(pixel[2]) * inv255;
            }
        }

        return rgb;
    }

    for (int y = 0; y < output_height; ++y) {
        int sy = std::min(static_cast<int>(std::floor((static_cast<float>(y) + 0.5f) * scale_y)),
                          static_cast<int>(frame->height) - 1);
        if (frame->flip)
            sy = static_cast<int>(frame->height) - 1 - sy;

        for (int x = 0; x < output_width; ++x) {
            const int sx = std::min(static_cast<int>(std::floor((static_cast<float>(x) + 0.5f) * scale_x)),
                                    static_cast<int>(frame->width) - 1);
            const size_t dst = static_cast<size_t>(y * output_width + x);
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;

            sample_frame_rgb(frame, sx, sy, r, g, b);
            rgb[dst] = r;
            rgb[plane_size + dst] = g;
            rgb[plane_size * 2 + dst] = b;
        }
    }

    return rgb;
}

static void convert_frame_to_rgb_u8(const obs_source_frame *frame, int out_w, int out_h, std::vector<uint8_t> &out)
{
    out.resize(static_cast<size_t>(3 * out_w * out_h));
    const float scale_x = static_cast<float>(frame->width) / static_cast<float>(out_w);
    const float scale_y = static_cast<float>(frame->height) / static_cast<float>(out_h);
    const int max_x = static_cast<int>(frame->width) - 1;
    const int max_y = static_cast<int>(frame->height) - 1;

    if (frame->format == VIDEO_FORMAT_NV12) {
        const uint8_t *y_plane = frame->data[0];
        const uint8_t *uv_plane = frame->data[1];
        const size_t y_ls = frame->linesize[0];
        const size_t uv_ls = frame->linesize[1];
        const bool full = frame->full_range;
        constexpr float inv255 = 1.0f / 255.0f;
        const float uv_scale = full ? inv255 : (1.0f / 224.0f);
        for (int y = 0; y < out_h; ++y) {
            int sy = std::min(static_cast<int>((static_cast<float>(y) + 0.5f) * scale_y), max_y);
            if (frame->flip)
                sy = max_y - sy;
            const uint8_t *y_row = y_plane + static_cast<size_t>(sy) * y_ls;
            const uint8_t *uv_row = uv_plane + static_cast<size_t>(sy >> 1) * uv_ls;
            uint8_t *dst = out.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3;
            for (int x = 0; x < out_w; ++x) {
                const int sx = std::min(static_cast<int>((static_cast<float>(x) + 0.5f) * scale_x), max_x);
                const float yv = full ? (static_cast<float>(y_row[sx]) * inv255)
                                      : std::max(0.0f, (static_cast<float>(y_row[sx]) - 16.0f) / 219.0f);
                const size_t uv_x = static_cast<size_t>(sx & ~1);
                const float u = (static_cast<float>(uv_row[uv_x]) - 128.0f) * uv_scale;
                const float v = (static_cast<float>(uv_row[uv_x + 1]) - 128.0f) * uv_scale;
                const float r = std::clamp(yv + 1.5748f * v, 0.0f, 1.0f);
                const float g = std::clamp(yv - 0.1873f * u - 0.4681f * v, 0.0f, 1.0f);
                const float b = std::clamp(yv + 1.8556f * u, 0.0f, 1.0f);
                dst[static_cast<size_t>(x) * 3 + 0] = static_cast<uint8_t>(r * 255.0f + 0.5f);
                dst[static_cast<size_t>(x) * 3 + 1] = static_cast<uint8_t>(g * 255.0f + 0.5f);
                dst[static_cast<size_t>(x) * 3 + 2] = static_cast<uint8_t>(b * 255.0f + 0.5f);
            }
        }
        return;
    }

    for (int y = 0; y < out_h; ++y) {
        int sy = std::min(static_cast<int>((static_cast<float>(y) + 0.5f) * scale_y), max_y);
        if (frame->flip)
            sy = max_y - sy;
        uint8_t *dst = out.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3;
        for (int x = 0; x < out_w; ++x) {
            const int sx = std::min(static_cast<int>((static_cast<float>(x) + 0.5f) * scale_x), max_x);
            float r = 0.0f, g = 0.0f, b = 0.0f;
            sample_frame_rgb(frame, sx, sy, r, g, b);
            dst[static_cast<size_t>(x) * 3 + 0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
            dst[static_cast<size_t>(x) * 3 + 1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
            dst[static_cast<size_t>(x) * 3 + 2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }
}

static bool describe_frame_planes(enum video_format format, uint32_t w, uint32_t h,
                                  std::array<uint32_t, 3> &row_bytes, std::array<uint32_t, 3> &row_counts)
{
    row_bytes = {0, 0, 0};
    row_counts = {0, 0, 0};
    switch (format) {
    case VIDEO_FORMAT_NV12:
        row_bytes = {w, w, 0};
        row_counts = {h, (h + 1) / 2, 0};
        return true;
    case VIDEO_FORMAT_I420:
    case VIDEO_FORMAT_I40A:
        row_bytes = {w, (w + 1) / 2, (w + 1) / 2};
        row_counts = {h, (h + 1) / 2, (h + 1) / 2};
        return true;
    case VIDEO_FORMAT_I422:
        row_bytes = {w, (w + 1) / 2, (w + 1) / 2};
        row_counts = {h, h, h};
        return true;
    case VIDEO_FORMAT_YUY2:
    case VIDEO_FORMAT_UYVY:
    case VIDEO_FORMAT_YVYU:
        row_bytes = {w * 2, 0, 0};
        row_counts = {h, 0, 0};
        return true;
    case VIDEO_FORMAT_BGR3:
        row_bytes = {w * 3, 0, 0};
        row_counts = {h, 0, 0};
        return true;
    case VIDEO_FORMAT_RGBA:
    case VIDEO_FORMAT_BGRA:
    case VIDEO_FORMAT_BGRX:
        row_bytes = {w * 4, 0, 0};
        row_counts = {h, 0, 0};
        return true;
    default:
        return false;
    }
}

static bool capture_frame_sync_entry(const obs_source_frame *frame, uint64_t submit_id, FrameSyncEntry &entry)
{
    if (!describe_frame_planes(frame->format, frame->width, frame->height, entry.row_bytes, entry.row_counts))
        return false;
    entry.submit_id = submit_id;
    entry.format = frame->format;
    entry.width = frame->width;
    entry.height = frame->height;
    entry.flip = frame->flip;
    for (int p = 0; p < 3; ++p) {
        const uint32_t rb = entry.row_bytes[p];
        const uint32_t rc = entry.row_counts[p];
        if (rb == 0 || rc == 0) {
            entry.planes[p].clear();
            continue;
        }
        if (!frame->data[p] || frame->linesize[p] < rb)
            return false;
        entry.planes[p].resize(static_cast<size_t>(rb) * static_cast<size_t>(rc));
        if (frame->linesize[p] == rb) {
            std::memcpy(entry.planes[p].data(), frame->data[p], entry.planes[p].size());
        } else {
            for (uint32_t y = 0; y < rc; ++y)
                std::memcpy(entry.planes[p].data() + static_cast<size_t>(y) * rb,
                            frame->data[p] + static_cast<size_t>(y) * frame->linesize[p], rb);
        }
    }
    return true;
}

static void write_frame_sync_entry(obs_source_frame *frame, const FrameSyncEntry &entry)
{
    for (int p = 0; p < 3; ++p) {
        const uint32_t rb = entry.row_bytes[p];
        const uint32_t rc = entry.row_counts[p];
        if (rb == 0 || rc == 0 || !frame->data[p] || frame->linesize[p] < rb)
            continue;
        if (frame->linesize[p] == rb) {
            std::memcpy(frame->data[p], entry.planes[p].data(), entry.planes[p].size());
        } else {
            for (uint32_t y = 0; y < rc; ++y)
                std::memcpy(frame->data[p] + static_cast<size_t>(y) * frame->linesize[p],
                            entry.planes[p].data() + static_cast<size_t>(y) * rb, rb);
        }
    }
}

static obs_source_frame *filter_video(void *data, obs_source_frame *frame)
{
    auto *filter = static_cast<FrackgroundFilter *>(data);
    if (!filter || !frame || !filter->inference_worker)
        return frame;

    if (!filter->inference_worker->model_loaded()) {
        if (!filter->logged_filter_video_waiting) {
            blog(LOG_INFO, "[frackground] filter_video is receiving frames; waiting for model load");
            filter->logged_filter_video_waiting = true;
        }
        return frame;
    }

    if (!filter->logged_filter_video_ready) {
        blog(LOG_INFO, "[frackground] filter_video has model and frame: format=%d %ux%u flip=%s linesize=[%u,%u,%u]",
             static_cast<int>(frame->format), frame->width, frame->height, frame->flip ? "yes" : "no",
             frame->linesize[0], frame->linesize[1], frame->linesize[2]);
        filter->logged_filter_video_ready = true;
    }

    if (!frame_format_supported(frame->format) || !frame_planes_available(frame)) {
        if (!filter->logged_unsupported_source_frame) {
            blog(LOG_WARNING,
                 "[frackground] Raw frame format unsupported or incomplete: format=%d planes=%s %ux%u linesize=[%u,%u,%u]",
                 static_cast<int>(frame->format), frame_planes_available(frame) ? "yes" : "no", frame->width, frame->height,
                 frame->linesize[0], frame->linesize[1], frame->linesize[2]);
            filter->logged_unsupported_source_frame = true;
        }
        return frame;
    }

    const auto [output_width, output_height] = inference_size_for(frame, filter->model_config);
    if (output_width <= 0 || output_height <= 0)
        return frame;

    const float downsample_ratio = filter->model_config.model_type == ModelType::Rvm
                                       ? rvm_downsample_ratio_for(filter->model_config.quality_mode, output_width, output_height)
                                       : 1.0f;
    const RawPixelFormat raw_fmt =
        (filter->model_config.model_type == ModelType::Rvm) ? to_raw_pixel_format(frame->format) : RawPixelFormat::None;
    uint64_t submit_id = 0;
    if (raw_fmt != RawPixelFormat::None) {
        std::array<uint32_t, 3> row_bytes{0, 0, 0};
        std::array<uint32_t, 3> row_counts{0, 0, 0};
        if (describe_frame_planes(frame->format, frame->width, frame->height, row_bytes, row_counts)) {
            std::array<std::vector<uint8_t>, 3> planes;
            filter->inference_worker->acquire_raw_planes(planes);
            bool planes_ok = true;
            for (int p = 0; p < 3; ++p) {
                const uint32_t rb = row_bytes[p];
                const uint32_t rc = row_counts[p];
                if (rb == 0 || rc == 0) {
                    planes[p].clear();
                    continue;
                }
                if (!frame->data[p] || frame->linesize[p] < rb) {
                    planes_ok = false;
                    break;
                }
                planes[p].resize(static_cast<size_t>(rb) * static_cast<size_t>(rc));
                if (frame->linesize[p] == rb) {
                    std::memcpy(planes[p].data(), frame->data[p], planes[p].size());
                } else {
                    for (uint32_t y = 0; y < rc; ++y)
                        std::memcpy(planes[p].data() + static_cast<size_t>(y) * rb,
                                    frame->data[p] + static_cast<size_t>(y) * frame->linesize[p], rb);
                }
            }
            if (planes_ok) {
                submit_id = filter->inference_worker->submit_raw_planes(
                    raw_fmt, std::move(planes), row_bytes, static_cast<int>(frame->width),
                    static_cast<int>(frame->height), frame->full_range, frame_is_bt601(frame), frame->flip,
                    output_width, output_height, downsample_ratio);
            }
        }
    } else if (filter->model_config.model_type == ModelType::Rvm && frame->format == VIDEO_FORMAT_BGR3) {
        std::vector<uint8_t> packed(static_cast<size_t>(3 * output_width * output_height));
        downsample_bgr3_packed(frame->data[0], frame->linesize[0], static_cast<int>(frame->width),
                               static_cast<int>(frame->height), packed.data(), output_width, output_height,
                               frame->flip);
        submit_id = filter->inference_worker->submit_bgr3(std::move(packed), output_width, output_height,
                                                          downsample_ratio);
    } else {
        auto rgb = convert_frame_to_rgb_chw(frame, output_width, output_height);
        submit_id = filter->inference_worker->submit_frame(std::move(rgb), output_width, output_height,
                                                           downsample_ratio);
    }

    if (submit_id != 0) {
        if (!filter->logged_first_submit) {
            blog(LOG_INFO, "[frackground] Submitted raw frame for inference: %ux%u -> %dx%d", frame->width,
                 frame->height, output_width, output_height);
            filter->logged_first_submit = true;
        }
        // Never block inside filter_video: libobs holds source->filter_mutex
        // across filter_video, so blocking here stalls OBS's graphics thread.
        maybe_adapt_inference_size(filter);
        filter->raw_frame_grace = 120;

        // Feed compact 392x224 frame to the async 3D depth worker (~20 Hz) once
        // the primary RVM model is warmed up, reusing pre-allocated buffers (zero mmap!).
        if (filter->logged_first_matte && filter->depth_worker && filter->scene_match > 0.001f &&
            filter->depth_worker->ready_for_frame()) {
            std::vector<uint8_t> rgb_small;
            std::vector<uint8_t> matte_copy;
            filter->depth_worker->acquire_buffers(rgb_small, matte_copy);
            convert_frame_to_rgb_u8(frame, DepthWorker::kDepthWidth, DepthWorker::kDepthHeight, rgb_small);
            int mw = 0, mh = 0;
            bool is_rgba = false;
            if (filter->inference_worker->latest_matte_bytes(mw, mh, matte_copy, is_rgba)) {
                filter->depth_worker->submit_rgb_u8(std::move(rgb_small), DepthWorker::kDepthWidth,
                                                    DepthWorker::kDepthHeight, std::move(matte_copy), mw, mh);
            } else {
                matte_copy.clear();
                filter->depth_worker->submit_rgb_u8(std::move(rgb_small), DepthWorker::kDepthWidth,
                                                    DepthWorker::kDepthHeight, std::move(matte_copy), 0, 0);
            }
        }

        // Zero-blocking, zero-allocation frame-synchronized ring buffer:
        // reuses 4 pre-allocated frame slots (zero mmap/munmap page faults inside filter_mutex!)
        // to pair each displayed frame with its exact completed matte.
        if (filter->frame_ring_count > 0) {
            const auto &front = filter->frame_pool[filter->frame_ring_head];
            if (front.format != frame->format || front.width != frame->width || front.height != frame->height ||
                front.flip != frame->flip) {
                filter->frame_ring_head = 0;
                filter->frame_ring_count = 0;
                filter->displayed_submit_id.store(0, std::memory_order_release);
            }
        }

        // Cap buffered sync latency to 2 frames max so transient GPU spikes never cause noticeable lag.
        if (filter->frame_ring_count >= 2) {
            filter->frame_ring_head = (filter->frame_ring_head + 1) % FrackgroundFilter::kFramePoolSize;
            --filter->frame_ring_count;
        }
        const size_t tail_idx =
            (filter->frame_ring_head + filter->frame_ring_count) % FrackgroundFilter::kFramePoolSize;
        if (capture_frame_sync_entry(frame, submit_id, filter->frame_pool[tail_idx])) {
            ++filter->frame_ring_count;

            const uint64_t completed_id = filter->inference_worker->completed_submit_id();
            int match_offset = -1;
            for (int offset = static_cast<int>(filter->frame_ring_count) - 1; offset >= 0; --offset) {
                const size_t idx =
                    (filter->frame_ring_head + static_cast<size_t>(offset)) % FrackgroundFilter::kFramePoolSize;
                if (filter->frame_pool[idx].submit_id <= completed_id) {
                    match_offset = offset;
                    break;
                }
            }
            if (match_offset >= 0) {
                const size_t idx =
                    (filter->frame_ring_head + static_cast<size_t>(match_offset)) % FrackgroundFilter::kFramePoolSize;
                const auto &matched = filter->frame_pool[idx];
                write_frame_sync_entry(frame, matched);
                filter->displayed_submit_id.store(matched.submit_id, std::memory_order_release);
                const size_t pop_count = static_cast<size_t>(match_offset) + 1;
                filter->frame_ring_head =
                    (filter->frame_ring_head + pop_count) % FrackgroundFilter::kFramePoolSize;
                filter->frame_ring_count -= pop_count;
            }
        }
    } else if (!filter->logged_submit_dropped) {
        blog(LOG_WARNING, "[frackground] Raw frame submission dropped: model_loaded=%s expected=%zu",
             filter->inference_worker->model_loaded() ? "yes" : "no",
             static_cast<size_t>(3 * output_width * output_height));
        filter->logged_submit_dropped = true;
    }

    return frame;
}

static void update_matte_texture(FrackgroundFilter *filter)
{
    if (!filter->inference_worker)
        return;

    const uint64_t target_submit_id = filter->displayed_submit_id.load(std::memory_order_acquire);
    const uint64_t matte_sequence = filter->inference_worker->matte_sequence_for_submit(target_submit_id);
    if (matte_sequence == 0 || matte_sequence == filter->last_uploaded_matte_sequence)
        return;

    uint64_t matched_sequence = 0;
    int matte_width = 0;
    int matte_height = 0;
    bool is_rgba = false;
    if (!filter->inference_worker->matte_for_submit(target_submit_id, matched_sequence, matte_width, matte_height,
                                                    filter->matte_upload, is_rgba)) {
        if (filter->inference_worker->model_loaded() && !filter->logged_no_latest_matte) {
            blog(LOG_INFO, "[frackground] No latest matte available on render thread yet");
            filter->logged_no_latest_matte = true;
        }
        return;
    }

    const size_t expected_bytes =
        static_cast<size_t>(matte_width) * static_cast<size_t>(matte_height) * (is_rgba ? 4u : 1u);
    if (matte_width <= 0 || matte_height <= 0 || filter->matte_upload.size() != expected_bytes)
        return;

    const uint32_t width = static_cast<uint32_t>(matte_width);
    const uint32_t height = static_cast<uint32_t>(matte_height);
    const enum gs_color_format fmt = is_rgba ? GS_RGBA : GS_R8;
    const uint32_t linesize = is_rgba ? (width * 4u) : width;

    if (!filter->matte_texture || filter->matte_width != width || filter->matte_height != height ||
        filter->matte_is_rgba != is_rgba) {
        if (filter->matte_texture)
            gs_texture_destroy(filter->matte_texture);

        const uint8_t *data = filter->matte_upload.data();
        filter->matte_texture = gs_texture_create(width, height, fmt, 1, &data, GS_DYNAMIC);
        if (!filter->matte_texture && !filter->logged_matte_texture_failed) {
            blog(LOG_ERROR, "[frackground] Failed to create matte texture: %ux%u", width, height);
            filter->logged_matte_texture_failed = true;
        }
        filter->matte_width = width;
        filter->matte_height = height;
        filter->matte_is_rgba = is_rgba;
    } else {
        gs_texture_set_image(filter->matte_texture, filter->matte_upload.data(), linesize, false);
    }

    filter->last_uploaded_matte_sequence = matte_sequence;

    if (!filter->logged_first_matte) {
        blog(LOG_INFO, "[frackground] Uploaded first matte texture: %ux%u %s seq=%llu", width, height,
             is_rgba ? "RGBA" : "R8", static_cast<unsigned long long>(matte_sequence));
        filter->logged_first_matte = true;
    } else if (!filter->published_warm_status) {
        publish_runtime_status(filter);
        filter->published_warm_status = true;
    }
}

static void update_normal_ao_texture(FrackgroundFilter *filter)
{
    if (!filter->depth_worker || !filter->depth_worker->active())
        return;

    const uint64_t seq = filter->depth_worker->latest_sequence();
    if (seq == 0 || seq == filter->last_uploaded_depth_sequence)
        return;

    int w = 0, h = 0;
    if (!filter->depth_worker->latest_normal_ao(w, h, filter->normal_ao_upload, filter->orig_light_sh,
                                                filter->fg_tone_stats))
        return;

    if (w <= 0 || h <= 0 || filter->normal_ao_upload.size() != static_cast<size_t>(w) * static_cast<size_t>(h) * 4u)
        return;

    const uint32_t uw = static_cast<uint32_t>(w);
    const uint32_t uh = static_cast<uint32_t>(h);
    if (!filter->normal_ao_texture || filter->normal_ao_width != uw || filter->normal_ao_height != uh) {
        if (filter->normal_ao_texture)
            gs_texture_destroy(filter->normal_ao_texture);
        const uint8_t *data = filter->normal_ao_upload.data();
        filter->normal_ao_texture = gs_texture_create(uw, uh, GS_RGBA, 1, &data, GS_DYNAMIC);
        filter->normal_ao_width = uw;
        filter->normal_ao_height = uh;
    } else {
        gs_texture_set_image(filter->normal_ao_texture, filter->normal_ao_upload.data(), uw * 4u, false);
    }

    filter->last_uploaded_depth_sequence = seq;
}

static void reset_stage_surfaces(FrackgroundFilter *filter)
{
    for (auto *&surface : filter->stage_surfaces) {
        if (surface) {
            gs_stagesurface_destroy(surface);
            surface = nullptr;
        }
    }

    filter->stage_width = 0;
    filter->stage_height = 0;
    filter->stage_index = 0;
    filter->stage_valid[0] = false;
    filter->stage_valid[1] = false;
}

static void *filter_create(obs_data_t *settings, obs_source_t *source)
{
    auto filter = std::make_unique<FrackgroundFilter>();
    filter->source = source;
    filter->inference_worker = std::make_unique<InferenceWorker>();
    filter->depth_worker = std::make_unique<DepthWorker>();

    std::ostringstream provider_list;
    const auto &providers = filter->inference_worker->providers();
    for (size_t i = 0; i < providers.size(); ++i) {
        if (i > 0)
            provider_list << ", ";
        provider_list << providers[i];
    }
    blog(LOG_INFO, "[frackground] ONNX Runtime providers: %s", provider_list.str().c_str());
    blog(filter->inference_worker->gpu_available() ? LOG_INFO : LOG_WARNING,
         "[frackground] GPU execution provider %s",
         filter->inference_worker->gpu_available() ? "available" : "not available");
    blog(filter->inference_worker->migraphx_available() ? LOG_INFO : LOG_WARNING,
         "[frackground] MIGraphX execution provider %s",
         filter->inference_worker->migraphx_available() ? "available" : "not available");
    filter->inference_worker->start();
    filter->depth_worker->start();

    obs_enter_graphics();
    load_effect(filter.get());
    obs_leave_graphics();

    if (signal_handler_t *sh = obs_source_get_signal_handler(source))
        signal_handler_connect(sh, "enable", filter_enable_callback, filter.get());

    filter_update(filter.get(), settings);
    blog(LOG_INFO, "[frackground] Filter created");
    return filter.release();
}

static void filter_destroy(void *data)
{
    auto *filter = static_cast<FrackgroundFilter *>(data);
    if (!filter)
        return;

    if (filter->source) {
        if (signal_handler_t *sh = obs_source_get_signal_handler(filter->source))
            signal_handler_disconnect(sh, "enable", filter_enable_callback, filter);
    }

    if (filter->bg_weak_source) {
        obs_weak_source_release(filter->bg_weak_source);
        filter->bg_weak_source = nullptr;
    }

    obs_enter_graphics();
    if (filter->effect)
        gs_effect_destroy(filter->effect);
    if (filter->source_render)
        gs_texrender_destroy(filter->source_render);
    if (filter->bg_render)
        gs_texrender_destroy(filter->bg_render);
    for (auto *&rt : filter->bg_smooth) {
        if (rt) {
            gs_texrender_destroy(rt);
            rt = nullptr;
        }
    }
    for (auto *&rt : filter->bg_plate) {
        if (rt) {
            gs_texrender_destroy(rt);
            rt = nullptr;
        }
    }
    reset_stage_surfaces(filter);
    if (filter->matte_texture)
        gs_texture_destroy(filter->matte_texture);
    if (filter->normal_ao_texture)
        gs_texture_destroy(filter->normal_ao_texture);
    obs_leave_graphics();

    delete filter;
}

static void filter_defaults(obs_data_t *settings)
{
    obs_data_set_default_string(settings, "subject", "human");
    obs_data_set_default_string(settings, "quality", "high");
    obs_data_set_default_double(settings, "edge_softness", 0.08);
    obs_data_set_default_double(settings, "scene_match", 0.50);
    obs_data_set_default_bool(settings, "debug_view", false);
    obs_data_set_default_string(settings, "runtime_status", "Starting...");
    obs_data_set_default_string(settings, "runtime_status_tip", "Hover after the filter has run for a moment.");
}

struct AutoBgItemCtx {
    obs_source_t *parent = nullptr;
    obs_source_t *target = nullptr;
    obs_source_t *candidate = nullptr;
    bool found_self = false;
};

static bool enum_scene_items_for_bg(obs_scene_t *, obs_sceneitem_t *item, void *param)
{
    auto *ctx = static_cast<AutoBgItemCtx *>(param);
    if (!item || !obs_sceneitem_visible(item))
        return true;

    obs_source_t *src = obs_sceneitem_get_source(item);
    if (!src)
        return true;

    if (src == ctx->parent || src == ctx->target) {
        ctx->found_self = true;
        return false; // Stop: items are enumerated bottom-to-top, so candidate is directly behind us.
    }

    // Only consider real video inputs (images, media, captures, browsers) to avoid nested-scene cycles.
    if (obs_source_get_type(src) == OBS_SOURCE_TYPE_INPUT &&
        (obs_source_get_output_flags(src) & OBS_SOURCE_VIDEO) != 0 &&
        obs_source_get_width(src) > 0 && obs_source_get_height(src) > 0) {
        ctx->candidate = src;
    }
    return true;
}

struct AutoBgSceneCtx {
    obs_source_t *parent = nullptr;
    obs_source_t *target = nullptr;
    obs_weak_source_t *result = nullptr;
};

static bool enum_scenes_for_bg(void *param, obs_source_t *scene_src)
{
    auto *ctx = static_cast<AutoBgSceneCtx *>(param);
    if (!scene_src || !obs_source_showing(scene_src))
        return true;

    obs_scene_t *scene = obs_scene_from_source(scene_src);
    if (!scene)
        return true;

    AutoBgItemCtx item_ctx;
    item_ctx.parent = ctx->parent;
    item_ctx.target = ctx->target;
    obs_scene_enum_items(scene, enum_scene_items_for_bg, &item_ctx);
    if (item_ctx.found_self && item_ctx.candidate) {
        ctx->result = obs_source_get_weak_source(item_ctx.candidate);
        return false;
    }
    return true;
}

static void filter_tick(void *data, float seconds)
{
    auto *filter = static_cast<FrackgroundFilter *>(data);
    if (!filter || !filter->source)
        return;

    filter->last_tick_seconds = std::clamp(seconds, 0.002f, 0.25f);

    if (filter->scene_match <= 0.001f) {
        filter->bg_smooth_valid = false;
        if (filter->bg_weak_source) {
            obs_weak_source_release(filter->bg_weak_source);
            filter->bg_weak_source = nullptr;
        }
        return;
    }

    if (filter->bg_resolve_cooldown > 0 && filter->bg_weak_source) {
        --filter->bg_resolve_cooldown;
        return;
    }

    filter->bg_resolve_cooldown = 30;
    AutoBgSceneCtx scene_ctx;
    scene_ctx.parent = obs_filter_get_parent(filter->source);
    scene_ctx.target = obs_filter_get_target(filter->source);
    obs_enum_scenes(enum_scenes_for_bg, &scene_ctx);
    if (filter->bg_weak_source)
        obs_weak_source_release(filter->bg_weak_source);
    filter->bg_weak_source = scene_ctx.result;
}

static gs_texture_t *render_bg_for_relight(FrackgroundFilter *filter, obs_source_t *target)
{
    if (filter->scene_match <= 0.001f || filter->rendering_bg)
        return nullptr;

    obs_source_t *parent = obs_filter_get_parent(filter->source);
    obs_source_t *bg = filter->bg_weak_source ? obs_weak_source_get_source(filter->bg_weak_source) : nullptr;
    if (!bg)
        return nullptr;

    if (bg == target || bg == parent) {
        obs_source_release(bg);
        return nullptr;
    }

    const uint32_t bg_w = obs_source_get_width(bg);
    const uint32_t bg_h = obs_source_get_height(bg);
    if (!bg_w || !bg_h) {
        obs_source_release(bg);
        return nullptr;
    }

    constexpr uint32_t kBgW = 128;
    constexpr uint32_t kBgH = 72;
    if (!filter->bg_render)
        filter->bg_render = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
    if (!filter->bg_render) {
        obs_source_release(bg);
        return nullptr;
    }

    filter->rendering_bg = true;
    gs_texrender_reset(filter->bg_render);
    gs_texture_t *tex = nullptr;
    if (gs_texrender_begin(filter->bg_render, kBgW, kBgH)) {
        const vec4 clear_color = {0.0f, 0.0f, 0.0f, 0.0f};
        gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
        gs_ortho(0.0f, static_cast<float>(bg_w), 0.0f, static_cast<float>(bg_h), -100.0f, 100.0f);
        gs_matrix_push();
        gs_matrix_identity();
        gs_blend_state_push();
        gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
        obs_source_video_render(bg);
        gs_blend_state_pop();
        gs_matrix_pop();
        gs_texrender_end(filter->bg_render);
        tex = gs_texrender_get_texture(filter->bg_render);
    }
    filter->rendering_bg = false;

    // Update a 16-bit float temporal EMA of the 128x72 background (~0.85s time constant)
    // purely on the GPU so rapid oil-lamp flicker or falling snow never strobes front lighting.
    if (tex && filter->effect) {
        const int next_idx = 1 - filter->bg_smooth_idx;
        if (!filter->bg_smooth[next_idx])
            filter->bg_smooth[next_idx] = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
        gs_texrender_t *dst = filter->bg_smooth[next_idx];
        gs_texture_t *prev =
            (filter->bg_smooth_valid && filter->bg_smooth[filter->bg_smooth_idx])
                ? gs_texrender_get_texture(filter->bg_smooth[filter->bg_smooth_idx])
                : nullptr;
        if (dst) {
            const float alpha =
                prev ? std::clamp(1.0f - std::exp(-filter->last_tick_seconds / 0.85f), 0.005f, 0.25f) : 1.0f;
            gs_texrender_reset(dst);
            if (gs_texrender_begin(dst, kBgW, kBgH)) {
                gs_ortho(0.0f, static_cast<float>(kBgW), 0.0f, static_cast<float>(kBgH), -100.0f, 100.0f);
                gs_matrix_push();
                gs_matrix_identity();
                gs_blend_state_push();
                gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

                gs_eparam_t *p_cur = gs_effect_get_param_by_name(filter->effect, "image");
                gs_eparam_t *p_prev = gs_effect_get_param_by_name(filter->effect, "bg_image");
                gs_eparam_t *p_alpha = gs_effect_get_param_by_name(filter->effect, "bg_smooth_alpha");
                if (p_cur)
                    gs_effect_set_texture(p_cur, tex);
                if (p_prev)
                    gs_effect_set_texture(p_prev, prev ? prev : tex);
                if (p_alpha)
                    gs_effect_set_float(p_alpha, alpha);

                while (gs_effect_loop(filter->effect, "SmoothBg")) {
                    gs_draw_sprite(tex, 0, kBgW, kBgH);
                }

                gs_blend_state_pop();
                gs_matrix_pop();
                gs_texrender_end(dst);
                filter->bg_smooth_idx = next_idx;
                filter->bg_smooth_valid = true;
            }
        }
    }

    obs_source_release(bg);
    return tex;
}

static obs_properties_t *filter_properties(void *data)
{
    auto *filter = static_cast<FrackgroundFilter *>(data);
    obs_properties_t *props = obs_properties_create();

    obs_property_t *subject = obs_properties_add_list(props, "subject", obs_module_text("Subject"),
                                                      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(subject, obs_module_text("SubjectHuman"), "human");
    if (bundled_model_exists("MaskRCNN-12-int8.onnx"))
        obs_property_list_add_string(subject, obs_module_text("SubjectDog"), "dog");

    if (bundled_model_exists("rvm_resnet50_fp16.onnx")) {
        obs_property_t *quality = obs_properties_add_list(props, "quality", obs_module_text("Quality"),
                                                          OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(quality, obs_module_text("QualityHigh"), "high");
        obs_property_list_add_string(quality, obs_module_text("QualityFast"), "fast");
    }

    obs_properties_add_float_slider(props, "edge_softness", obs_module_text("EdgeSoftness"), 0.0, 1.0,
                                     0.01);
    obs_properties_add_float_slider(props, "scene_match", obs_module_text("SceneMatch"), 0.0, 1.0, 0.01);

    obs_property_t *status = obs_properties_add_text(props, "runtime_status", obs_module_text("Status"),
                                                     OBS_TEXT_INFO);
    if (filter) {
        publish_runtime_status(filter);
        std::string line;
        std::string tip;
        enum obs_text_info_type info = OBS_TEXT_INFO_NORMAL;
        fill_runtime_status(filter, line, tip, info);
        obs_property_set_long_description(status, tip.c_str());
        obs_property_text_set_info_type(status, info);
    }
    obs_properties_add_bool(props, "debug_view", obs_module_text("DebugView"));

    return props;
}

static gs_texture_t *update_bg_plate(FrackgroundFilter *filter, gs_texture_t *src_tex)
{
    if (!src_tex || !filter->matte_texture || !filter->effect)
        return nullptr;

    const bool do_update = !filter->bg_plate_valid || filter->bg_plate_warmup < 24 || (++filter->bg_plate_tick >= 4);
    if (!do_update) {
        return filter->bg_plate[filter->bg_plate_idx] ? gs_texrender_get_texture(filter->bg_plate[filter->bg_plate_idx])
                                                      : nullptr;
    }

    filter->bg_plate_tick = 0;
    if (filter->bg_plate_warmup < 24)
        ++filter->bg_plate_warmup;

    constexpr uint32_t kPlateW = 640;
    constexpr uint32_t kPlateH = 360;
    const int next_idx = 1 - filter->bg_plate_idx;
    if (!filter->bg_plate[next_idx])
        filter->bg_plate[next_idx] = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
    gs_texrender_t *dst = filter->bg_plate[next_idx];
    gs_texture_t *prev = (filter->bg_plate_valid && filter->bg_plate[filter->bg_plate_idx])
                             ? gs_texrender_get_texture(filter->bg_plate[filter->bg_plate_idx])
                             : nullptr;
    if (!dst)
        return prev;

    const bool prev_srgb = gs_framebuffer_srgb_enabled();
    gs_enable_framebuffer_srgb(false);
    gs_texrender_reset(dst);
    if (gs_texrender_begin(dst, kPlateW, kPlateH)) {
        gs_ortho(0.0f, static_cast<float>(kPlateW), 0.0f, static_cast<float>(kPlateH), -100.0f, 100.0f);
        gs_matrix_push();
        gs_matrix_identity();
        gs_blend_state_push();
        gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

        gs_eparam_t *p_img = gs_effect_get_param_by_name(filter->effect, "image");
        gs_eparam_t *p_matte = gs_effect_get_param_by_name(filter->effect, "matte");
        gs_eparam_t *p_plate = gs_effect_get_param_by_name(filter->effect, "bg_plate");
        gs_eparam_t *p_has_prev = gs_effect_get_param_by_name(filter->effect, "plate_has_prev");
        gs_eparam_t *p_rgba = gs_effect_get_param_by_name(filter->effect, "matte_is_rgba");
        gs_eparam_t *p_texel = gs_effect_get_param_by_name(filter->effect, "matte_texel");
        if (p_img)
            gs_effect_set_texture(p_img, src_tex);
        if (p_matte)
            gs_effect_set_texture(p_matte, filter->matte_texture);
        if (p_plate)
            gs_effect_set_texture(p_plate, prev ? prev : src_tex);
        if (p_has_prev)
            gs_effect_set_float(p_has_prev, prev ? 1.0f : 0.0f);
        if (p_rgba)
            gs_effect_set_float(p_rgba, filter->matte_is_rgba ? 1.0f : 0.0f);
        if (p_texel) {
            struct vec2 texel = {filter->matte_width > 0 ? 1.0f / static_cast<float>(filter->matte_width) : 0.0f,
                                 filter->matte_height > 0 ? 1.0f / static_cast<float>(filter->matte_height) : 0.0f};
            gs_effect_set_vec2(p_texel, &texel);
        }

        while (gs_effect_loop(filter->effect, "UpdatePlate")) {
            gs_draw_sprite(src_tex, 0, kPlateW, kPlateH);
        }

        gs_blend_state_pop();
        gs_matrix_pop();
        gs_texrender_end(dst);
        filter->bg_plate_idx = next_idx;
        filter->bg_plate_valid = true;
    }
    gs_enable_framebuffer_srgb(prev_srgb);

    return filter->bg_plate_valid ? gs_texrender_get_texture(filter->bg_plate[filter->bg_plate_idx]) : prev;
}

static void filter_render(void *data, gs_effect_t *)
{
    auto *filter = static_cast<FrackgroundFilter *>(data);
    obs_source_t *target = obs_filter_get_target(filter->source);
    if (!target) {
        obs_source_skip_video_filter(filter->source);
        return;
    }

    if (!filter->effect) {
        obs_source_skip_video_filter(filter->source);
        return;
    }

    const uint32_t width = obs_source_get_base_width(target);
    const uint32_t height = obs_source_get_base_height(target);
    if (!width || !height) {
        obs_source_skip_video_filter(filter->source);
        return;
    }

    update_matte_texture(filter);
    update_normal_ao_texture(filter);
    gs_texture_t *bg_tex = filter->matte_texture ? render_bg_for_relight(filter, target) : nullptr;

    // Pass 1: Capture the exact unmodified input image into source_render so we can
    // passively learn the studio wall plate on the GPU (~0.02 ms) without extra neural nets!
    if (!filter->source_render)
        filter->source_render = gs_texrender_create(GS_RGBA, GS_ZS_NONE);

    gs_texture_t *src_tex = nullptr;
    bool filter_began = false;
    if (filter->source_render) {
        const bool prev_srgb = gs_framebuffer_srgb_enabled();
        gs_enable_framebuffer_srgb(false);
        gs_texrender_reset(filter->source_render);
        if (gs_texrender_begin(filter->source_render, width, height)) {
            const vec4 clear_color = {0.0f, 0.0f, 0.0f, 0.0f};
            gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
            gs_ortho(0.0f, static_cast<float>(width), 0.0f, static_cast<float>(height), -100.0f, 100.0f);
            gs_matrix_push();
            gs_matrix_identity();
            gs_blend_state_push();
            gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

            if (obs_source_process_filter_begin(filter->source, GS_RGBA, OBS_NO_DIRECT_RENDERING)) {
                obs_source_process_filter_end(filter->source, obs_get_base_effect(OBS_EFFECT_DEFAULT), width, height);
                filter_began = true;
            }

            gs_blend_state_pop();
            gs_matrix_pop();
            gs_texrender_end(filter->source_render);
            if (filter_began)
                src_tex = gs_texrender_get_texture(filter->source_render);
        }
        gs_enable_framebuffer_srgb(prev_srgb);
    }

    if (!src_tex) {
        obs_source_skip_video_filter(filter->source);
        return;
    }

    // Pass 2 (7.5 Hz amortized ~0.01 ms): Update passive auto-learned background wall plate.
    gs_texture_t *plate_tex = update_bg_plate(filter, src_tex);

    gs_eparam_t *image_param = gs_effect_get_param_by_name(filter->effect, "image");
    if (image_param) {
        if (gs_framebuffer_srgb_enabled())
            gs_effect_set_texture_srgb(image_param, src_tex);
        else
            gs_effect_set_texture(image_param, src_tex);
    }

    gs_eparam_t *test_matte = gs_effect_get_param_by_name(filter->effect, "test_matte_strength");
    if (test_matte)
        gs_effect_set_float(test_matte, filter->test_matte_strength);

    gs_eparam_t *edge_softness = gs_effect_get_param_by_name(filter->effect, "edge_softness");
    if (edge_softness)
        gs_effect_set_float(edge_softness, filter->edge_softness);

    gs_eparam_t *scene_match = gs_effect_get_param_by_name(filter->effect, "scene_match");
    if (scene_match)
        gs_effect_set_float(scene_match, filter->scene_match);

    gs_eparam_t *debug_view = gs_effect_get_param_by_name(filter->effect, "debug_view");
    if (debug_view)
        gs_effect_set_float(debug_view, filter->debug_view ? 1.0f : 0.0f);

    gs_eparam_t *matte_texel = gs_effect_get_param_by_name(filter->effect, "matte_texel");
    if (matte_texel) {
        struct vec2 texel = {0.0f, 0.0f};
        if (filter->matte_width > 0 && filter->matte_height > 0) {
            texel.x = 1.0f / static_cast<float>(filter->matte_width);
            texel.y = 1.0f / static_cast<float>(filter->matte_height);
        }
        gs_effect_set_vec2(matte_texel, &texel);
    }

    gs_eparam_t *bg_texel = gs_effect_get_param_by_name(filter->effect, "bg_texel");
    if (bg_texel) {
        struct vec2 texel = {1.0f / 128.0f, 1.0f / 72.0f};
        gs_effect_set_vec2(bg_texel, &texel);
    }

    gs_eparam_t *use_model_matte = gs_effect_get_param_by_name(filter->effect, "use_model_matte");
    if (use_model_matte)
        gs_effect_set_float(use_model_matte, filter->matte_texture ? 1.0f : 0.0f);

    gs_eparam_t *matte_is_rgba = gs_effect_get_param_by_name(filter->effect, "matte_is_rgba");
    if (matte_is_rgba)
        gs_effect_set_float(matte_is_rgba, filter->matte_is_rgba ? 1.0f : 0.0f);

    gs_eparam_t *use_bg_plate = gs_effect_get_param_by_name(filter->effect, "use_bg_plate");
    if (use_bg_plate)
        gs_effect_set_float(use_bg_plate, plate_tex ? 1.0f : 0.0f);

    gs_eparam_t *use_bg_relight = gs_effect_get_param_by_name(filter->effect, "use_bg_relight");
    if (use_bg_relight)
        gs_effect_set_float(use_bg_relight, bg_tex ? 1.0f : 0.0f);

    const bool has_3d = filter->normal_ao_texture && filter->depth_worker && filter->depth_worker->active();
    gs_eparam_t *use_3d_normals = gs_effect_get_param_by_name(filter->effect, "use_3d_normals");
    if (use_3d_normals)
        gs_effect_set_float(use_3d_normals, has_3d ? 1.0f : 0.0f);

    gs_eparam_t *orig_sh_param = gs_effect_get_param_by_name(filter->effect, "orig_light_sh");
    if (orig_sh_param) {
        struct vec4 sh = {filter->orig_light_sh[0], filter->orig_light_sh[1], filter->orig_light_sh[2],
                          filter->orig_light_sh[3]};
        gs_effect_set_vec4(orig_sh_param, &sh);
    }

    gs_eparam_t *fg_tone_param = gs_effect_get_param_by_name(filter->effect, "fg_tone_stats");
    if (fg_tone_param) {
        struct vec4 tone = has_3d ? vec4{filter->fg_tone_stats[0], filter->fg_tone_stats[1],
                                         filter->fg_tone_stats[2], filter->fg_tone_stats[3]}
                                  : vec4{0.0f, 0.0f, 0.0f, 0.0f};
        gs_effect_set_vec4(fg_tone_param, &tone);
    }

    gs_eparam_t *matte_param = gs_effect_get_param_by_name(filter->effect, "matte");
    if (matte_param && filter->matte_texture)
        gs_effect_set_texture(matte_param, filter->matte_texture);

    gs_eparam_t *plate_param = gs_effect_get_param_by_name(filter->effect, "bg_plate");
    if (plate_param) {
        if (plate_tex)
            gs_effect_set_texture(plate_param, plate_tex);
        else if (filter->matte_texture)
            gs_effect_set_texture(plate_param, filter->matte_texture);
    }

    gs_eparam_t *normal_ao_param = gs_effect_get_param_by_name(filter->effect, "normal_ao");
    if (normal_ao_param) {
        if (has_3d)
            gs_effect_set_texture(normal_ao_param, filter->normal_ao_texture);
        else if (filter->matte_texture)
            gs_effect_set_texture(normal_ao_param, filter->matte_texture);
    }

    gs_eparam_t *bg_param = gs_effect_get_param_by_name(filter->effect, "bg_image");
    if (bg_param) {
        if (bg_tex)
            gs_effect_set_texture(bg_param, bg_tex);
        else if (filter->matte_texture)
            gs_effect_set_texture(bg_param, filter->matte_texture);
    }

    gs_texture_t *bg_smooth_tex =
        (bg_tex && filter->bg_smooth_valid && filter->bg_smooth[filter->bg_smooth_idx])
            ? gs_texrender_get_texture(filter->bg_smooth[filter->bg_smooth_idx])
            : bg_tex;
    gs_eparam_t *bg_smooth_param = gs_effect_get_param_by_name(filter->effect, "bg_smooth");
    if (bg_smooth_param) {
        if (bg_smooth_tex)
            gs_effect_set_texture(bg_smooth_param, bg_smooth_tex);
        else if (filter->matte_texture)
            gs_effect_set_texture(bg_smooth_param, filter->matte_texture);
    }

    while (gs_effect_loop(filter->effect, "Draw")) {
        gs_draw_sprite(src_tex, 0, width, height);
    }
}

} // namespace

bool obs_module_load(void)
{
    obs_source_info info = {};
    info.id = kFilterId;
    info.type = OBS_SOURCE_TYPE_FILTER;
    info.output_flags = OBS_SOURCE_ASYNC_VIDEO | OBS_SOURCE_SRGB;
    info.get_name = filter_name;
    info.create = filter_create;
    info.destroy = filter_destroy;
    info.update = filter_update;
    info.get_defaults = filter_defaults;
    info.get_properties = filter_properties;
    info.filter_video = filter_video;
    info.video_tick = filter_tick;
    info.video_render = filter_render;

    obs_register_source(&info);
    blog(LOG_INFO, "[frackground] Plugin loaded");
    return true;
}

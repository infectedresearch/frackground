/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Real end-to-end OBS Studio integration test:
 * Boots real libobs (D3D11 on Windows, Metal/OpenGL on macOS/Linux),
 * opens the actually-installed Frackground plugin binary + data directory,
 * creates an obs_frackground_filter source (compiling frackground.effect
 * through OBS's own graphics backend and loading the bundled ONNX models),
 * runs a real video render pass, and verifies zero effect/model load errors.
 */

#include <obs.h>
#include <util/base.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::mutex g_log_mutex;
std::atomic<bool> g_effect_failed{false};
std::atomic<bool> g_model_loaded{false};
std::atomic<bool> g_model_failed{false};
std::atomic<bool> g_depth_ready{false};
std::atomic<bool> g_filter_created{false};

void e2e_log_handler(int log_level, const char *msg, va_list args, void *)
{
    char buf[4096];
    vsnprintf(buf, sizeof(buf), msg, args);
    std::string line(buf);

    if (line.find("Failed to load frackground.effect") != std::string::npos ||
        line.find("Failed to parse effect") != std::string::npos ||
        line.find("gs_effect_create_from_file") != std::string::npos) {
        g_effect_failed.store(true);
    }
    if (line.find("[frackground] Model loaded with ONNX Runtime") != std::string::npos)
        g_model_loaded.store(true);
    if (line.find("[frackground] Failed to load model") != std::string::npos)
        g_model_failed.store(true);
    if (line.find("[frackground] 3D depth relighting ready") != std::string::npos)
        g_depth_ready.store(true);
    if (line.find("[frackground] Filter created") != std::string::npos)
        g_filter_created.store(true);

    std::lock_guard lock(g_log_mutex);
    const char *lvl = (log_level == LOG_ERROR) ? "ERROR"
                      : (log_level == LOG_WARNING) ? "WARN"
                      : (log_level == LOG_INFO) ? "INFO"
                                                : "DEBUG";
    if (log_level <= LOG_INFO || line.find("frackground") != std::string::npos)
        std::cout << "[" << lvl << "] " << line << std::endl;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::cerr << "Usage: frackground-e2e <plugin_bin_path> <plugin_data_path> [graphics_module]\n";
        return 2;
    }

    const std::string bin_path = argv[1];
    const std::string data_path = argv[2];
    std::string gfx_module = (argc >= 4) ? argv[3] :
#if defined(_WIN32)
        "libobs-d3d11";
#elif defined(__APPLE__)
        "libobs-metal";
#else
        "libobs-opengl";
#endif

    base_set_log_handler(e2e_log_handler, nullptr);

    std::cout << "=== Frackground Real libobs E2E Test ===" << std::endl;
    std::cout << "Plugin bin : " << bin_path << std::endl;
    std::cout << "Plugin data: " << data_path << std::endl;
    std::cout << "Graphics   : " << gfx_module << std::endl;

    if (!obs_startup("en-US", nullptr, nullptr)) {
        std::cerr << "FAIL: obs_startup() returned false\n";
        return 1;
    }

    struct obs_video_info ovi = {};
    ovi.graphics_module = gfx_module.c_str();
    ovi.fps_num = 30;
    ovi.fps_den = 1;
    ovi.base_width = 1280;
    ovi.base_height = 720;
    ovi.output_width = 1280;
    ovi.output_height = 720;
    ovi.output_format = VIDEO_FORMAT_NV12;
    ovi.adapter = 0;
    ovi.gpu_conversion = true;
    ovi.colorspace = VIDEO_CS_709;
    ovi.range = VIDEO_RANGE_PARTIAL;
    ovi.scale_type = OBS_SCALE_BILINEAR;

    int vr = obs_reset_video(&ovi);
    if (vr != OBS_VIDEO_SUCCESS) {
        std::cerr << "WARN: obs_reset_video(" << gfx_module << ") returned " << vr << std::endl;
#if defined(__APPLE__)
        if (gfx_module == "libobs-metal") {
            std::cout << "Retrying with libobs-opengl..." << std::endl;
            ovi.graphics_module = "libobs-opengl";
            vr = obs_reset_video(&ovi);
        }
#endif
        if (vr != OBS_VIDEO_SUCCESS) {
            std::cerr << "FAIL: obs_reset_video failed with code " << vr << std::endl;
            obs_shutdown();
            return 1;
        }
    }
    std::cout << "OK: Real OBS video/graphics context initialized (" << ovi.graphics_module << ")" << std::endl;

    obs_module_t *mod = nullptr;
    const int open_rc = obs_open_module(&mod, bin_path.c_str(), data_path.c_str());
    if (open_rc != MODULE_SUCCESS || !mod) {
        std::cerr << "FAIL: obs_open_module returned " << open_rc << " for " << bin_path << std::endl;
        obs_shutdown();
        return 1;
    }
    if (!obs_init_module(mod)) {
        std::cerr << "FAIL: obs_init_module returned false" << std::endl;
        obs_shutdown();
        return 1;
    }
    obs_post_load_modules();
    std::cout << "OK: Installed Frackground module loaded and initialized by libobs" << std::endl;

    // Register a minimal synthetic 1280x720 camera source so obs_source_filter_add works cleanly
    struct obs_source_info cam_info = {};
    cam_info.id = "e2e_dummy_cam";
    cam_info.type = OBS_SOURCE_TYPE_INPUT;
    cam_info.output_flags = OBS_SOURCE_VIDEO;
    cam_info.get_name = [](void *) -> const char * { return "E2E Dummy Cam"; };
    cam_info.create = [](obs_data_t *, obs_source_t *) -> void * { return reinterpret_cast<void *>(1); };
    cam_info.destroy = [](void *) {};
    cam_info.get_width = [](void *) -> uint32_t { return 1280; };
    cam_info.get_height = [](void *) -> uint32_t { return 720; };
    cam_info.video_render = [](void *, gs_effect_t *effect) {
        if (effect) {
            gs_draw_sprite(nullptr, 0, 1280, 720);
            return;
        }
        gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
        if (!solid)
            return;
        gs_eparam_t *color = gs_effect_get_param_by_name(solid, "color");
        struct vec4 v = {0.3f, 0.5f, 0.7f, 1.0f};
        gs_effect_set_vec4(color, &v);
        while (gs_effect_loop(solid, "Solid"))
            gs_draw_sprite(nullptr, 0, 1280, 720);
    };
    obs_register_source(&cam_info);

    obs_source_t *cam = obs_source_create_private("e2e_dummy_cam", "e2e_cam", nullptr);
    obs_data_t *settings = obs_data_create();
    obs_data_set_string(settings, "subject", "human");
    obs_data_set_string(settings, "quality", "high");
    obs_data_set_double(settings, "scene_match", 0.5);

    obs_source_t *filter = obs_source_create_private("obs_frackground_filter", "e2e_frackground", settings);
    obs_data_release(settings);
    if (!cam || !filter) {
        std::cerr << "FAIL: obs_source_create returned nullptr" << std::endl;
        if (filter)
            obs_source_release(filter);
        if (cam)
            obs_source_release(cam);
        obs_shutdown();
        return 1;
    }
    obs_source_filter_add(cam, filter);
    obs_source_set_enabled(filter, true);
    std::cout << "OK: obs_frackground_filter created, attached & enabled" << std::endl;

    // Wait up to 45s for background InferenceWorker to finish loading RVM model
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
    while (std::chrono::steady_clock::now() < deadline) {
        if (g_model_loaded.load() || g_model_failed.load())
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // Give depth worker a moment to finish loading too if GPU is available
    for (int i = 0; i < 30 && !g_depth_ready.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // Exercise real render passes through Frackground's full shader pipeline (PSDraw + UpdatePlate)
    for (int frame = 0; frame < 3; ++frame) {
        obs_enter_graphics();
        gs_texrender_t *rt = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        if (rt && gs_texrender_begin(rt, 1280, 720)) {
            struct vec4 clear_color = {};
            gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
            gs_ortho(0.0f, 1280.0f, 0.0f, 720.0f, -100.0f, 100.0f);
            obs_source_video_render(cam);
            gs_texrender_end(rt);
        }
        if (rt)
            gs_texrender_destroy(rt);
        obs_leave_graphics();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    obs_source_filter_remove(cam, filter);
    obs_source_release(filter);
    obs_source_release(cam);
    obs_shutdown();

    bool ok = true;
    if (!g_filter_created.load()) {
        std::cerr << "FAIL: Filter created log not observed\n";
        ok = false;
    }
    if (g_effect_failed.load()) {
        std::cerr << "FAIL: frackground.effect failed to compile/load in real OBS graphics backend!\n";
        ok = false;
    }
    if (g_model_failed.load() || !g_model_loaded.load()) {
        std::cerr << "FAIL: Bundled RVM model failed to load inside live OBS filter!\n";
        ok = false;
    }

    std::cout << "=== E2E Summary: filter=" << g_filter_created.load()
              << " effect_ok=" << (!g_effect_failed.load())
              << " rvm_loaded=" << g_model_loaded.load()
              << " depth_ready=" << g_depth_ready.load()
              << " ===" << std::endl;

    return ok ? 0 : 1;
}

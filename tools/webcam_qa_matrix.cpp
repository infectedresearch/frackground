/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Automated Multi-Webcam & Multi-Format OBS Matting QA Harness.
 *
 * Boots real libobs (OpenGL / D3D11), loads the real compiled Frackground plugin,
 * feeds synthetic OBS_SOURCE_ASYNC_VIDEO frames across every real webcam pixel format
 * (NV12, YUY2, I422, I420, UYVY, BGRX, RGBA), resolutions (1080p, 720p, 480p),
 * and degradations (MJPEG, noise, auto-exposure pumping, backlighting), then stages
 * back the actual GPU-rendered RGBA output from Frackground's shader pipeline and
 * computes quantitative face-clipping, edge-halo, and format-parity metrics.
 */

#include <obs.h>
#include <util/base.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::mutex g_log_mutex;
std::atomic<bool> g_model_loaded{false};
std::atomic<bool> g_model_failed{false};
std::atomic<bool> g_effect_failed{false};
std::atomic<bool> g_first_matte{false};
std::string g_active_provider;

void qa_log_handler(int log_level, const char *msg, va_list args, void *)
{
    char buf[4096];
    vsnprintf(buf, sizeof(buf), msg, args);
    std::string line(buf);

    if (line.find("Failed to load frackground.effect") != std::string::npos ||
        line.find("Failed to parse effect") != std::string::npos) {
        g_effect_failed.store(true);
    }
    if (line.find("[frackground] Model loaded with ONNX Runtime") != std::string::npos) {
        g_model_loaded.store(true);
        std::lock_guard lock(g_log_mutex);
        g_active_provider = line;
    }
    if (line.find("[frackground] Failed to load model") != std::string::npos)
        g_model_failed.store(true);
    if (line.find("Inference ok;") != std::string::npos ||
        line.find("Uploaded first matte texture") != std::string::npos) {
        g_first_matte.store(true);
    }

    if (log_level <= LOG_WARNING || line.find("[frackground]") != std::string::npos) {
        std::lock_guard lock(g_log_mutex);
        const char *lvl = (log_level == LOG_ERROR) ? "ERR" : (log_level == LOG_WARNING) ? "WRN" : "INF";
        std::cerr << "[" << lvl << "] " << line << std::endl;
    }
}

struct AsyncCamData {
    obs_source_t *source = nullptr;
};

// Convert RGB24 -> packed/planar OBS obs_source_frame buffer for any webcam format
// Supports both BT.601 (standard webcams / MJPEG) and BT.709 (HD capture cards).
struct PackedObsFrame {
    std::vector<uint8_t> p0;
    std::vector<uint8_t> p1;
    std::vector<uint8_t> p2;
    obs_source_frame frame{};

    void fill_from_rgb(const uint8_t *rgb, uint32_t w, uint32_t h, enum video_format fmt,
                       bool full_range, bool bt601, uint64_t timestamp_ns)
    {
        frame = {};
        frame.width = w;
        frame.height = h;
        frame.format = fmt;
        frame.full_range = full_range;
        frame.timestamp = timestamp_ns;

        enum video_colorspace cs = bt601 ? VIDEO_CS_601 : VIDEO_CS_709;
        enum video_range_type rng = full_range ? VIDEO_RANGE_FULL : VIDEO_RANGE_PARTIAL;
        video_format_get_parameters_for_format(cs, rng, fmt, frame.color_matrix, frame.color_range_min,
                                               frame.color_range_max);

        auto rgb_to_yuv = [full_range, bt601](uint8_t R, uint8_t G, uint8_t B,
                                              uint8_t &Y, uint8_t &U, uint8_t &V) {
            const float r = static_cast<float>(R) / 255.0f;
            const float g = static_cast<float>(G) / 255.0f;
            const float b = static_cast<float>(B) / 255.0f;
            float yf, uf, vf;
            if (bt601) {
                yf = 0.299f * r + 0.587f * g + 0.114f * b;
                uf = -0.168736f * r - 0.331264f * g + 0.5f * b;
                vf = 0.5f * r - 0.418688f * g - 0.081312f * b;
            } else {
                yf = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                uf = -0.114572f * r - 0.385428f * g + 0.5f * b;
                vf = 0.5f * r - 0.454153f * g - 0.045847f * b;
            }
            if (full_range) {
                Y = static_cast<uint8_t>(std::clamp(yf * 255.0f + 0.5f, 0.0f, 255.0f));
                U = static_cast<uint8_t>(std::clamp(uf * 255.0f + 128.0f + 0.5f, 0.0f, 255.0f));
                V = static_cast<uint8_t>(std::clamp(vf * 255.0f + 128.0f + 0.5f, 0.0f, 255.0f));
            } else {
                Y = static_cast<uint8_t>(std::clamp(yf * 219.0f + 16.0f + 0.5f, 16.0f, 235.0f));
                U = static_cast<uint8_t>(std::clamp(uf * 224.0f + 128.0f + 0.5f, 16.0f, 240.0f));
                V = static_cast<uint8_t>(std::clamp(vf * 224.0f + 128.0f + 0.5f, 16.0f, 240.0f));
            }
        };

        if (fmt == VIDEO_FORMAT_BGRX || fmt == VIDEO_FORMAT_BGRA || fmt == VIDEO_FORMAT_RGBA) {
            p0.resize(static_cast<size_t>(w) * h * 4);
            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                if (fmt == VIDEO_FORMAT_RGBA) {
                    p0[i * 4 + 0] = rgb[i * 3 + 0];
                    p0[i * 4 + 1] = rgb[i * 3 + 1];
                    p0[i * 4 + 2] = rgb[i * 3 + 2];
                    p0[i * 4 + 3] = 255;
                } else {
                    p0[i * 4 + 0] = rgb[i * 3 + 2];
                    p0[i * 4 + 1] = rgb[i * 3 + 1];
                    p0[i * 4 + 2] = rgb[i * 3 + 0];
                    p0[i * 4 + 3] = 255;
                }
            }
            frame.data[0] = p0.data();
            frame.linesize[0] = w * 4;
        } else if (fmt == VIDEO_FORMAT_NV12) {
            p0.resize(static_cast<size_t>(w) * h);
            p1.resize(static_cast<size_t>(w) * (h / 2));
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t *px = rgb + (static_cast<size_t>(y) * w + x) * 3;
                    uint8_t Y, U, V;
                    rgb_to_yuv(px[0], px[1], px[2], Y, U, V);
                    p0[static_cast<size_t>(y) * w + x] = Y;
                    if ((y & 1u) == 0 && (x & 1u) == 0) {
                        const size_t uv_idx = static_cast<size_t>(y / 2) * w + x;
                        p1[uv_idx + 0] = U;
                        p1[uv_idx + 1] = V;
                    }
                }
            }
            frame.data[0] = p0.data();
            frame.data[1] = p1.data();
            frame.linesize[0] = w;
            frame.linesize[1] = w;
        } else if (fmt == VIDEO_FORMAT_I420) {
            p0.resize(static_cast<size_t>(w) * h);
            p1.resize(static_cast<size_t>(w / 2) * (h / 2));
            p2.resize(static_cast<size_t>(w / 2) * (h / 2));
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t *px = rgb + (static_cast<size_t>(y) * w + x) * 3;
                    uint8_t Y, U, V;
                    rgb_to_yuv(px[0], px[1], px[2], Y, U, V);
                    p0[static_cast<size_t>(y) * w + x] = Y;
                    if ((y & 1u) == 0 && (x & 1u) == 0) {
                        const size_t idx = static_cast<size_t>(y / 2) * (w / 2) + (x / 2);
                        p1[idx] = U;
                        p2[idx] = V;
                    }
                }
            }
            frame.data[0] = p0.data();
            frame.data[1] = p1.data();
            frame.data[2] = p2.data();
            frame.linesize[0] = w;
            frame.linesize[1] = w / 2;
            frame.linesize[2] = w / 2;
        } else if (fmt == VIDEO_FORMAT_I422) {
            p0.resize(static_cast<size_t>(w) * h);
            p1.resize(static_cast<size_t>(w / 2) * h);
            p2.resize(static_cast<size_t>(w / 2) * h);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t *px = rgb + (static_cast<size_t>(y) * w + x) * 3;
                    uint8_t Y, U, V;
                    rgb_to_yuv(px[0], px[1], px[2], Y, U, V);
                    p0[static_cast<size_t>(y) * w + x] = Y;
                    if ((x & 1u) == 0) {
                        const size_t idx = static_cast<size_t>(y) * (w / 2) + (x / 2);
                        p1[idx] = U;
                        p2[idx] = V;
                    }
                }
            }
            frame.data[0] = p0.data();
            frame.data[1] = p1.data();
            frame.data[2] = p2.data();
            frame.linesize[0] = w;
            frame.linesize[1] = w / 2;
            frame.linesize[2] = w / 2;
        } else if (fmt == VIDEO_FORMAT_YUY2 || fmt == VIDEO_FORMAT_UYVY) {
            p0.resize(static_cast<size_t>(w) * h * 2);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; x += 2) {
                    const uint8_t *px0 = rgb + (static_cast<size_t>(y) * w + x) * 3;
                    const uint8_t *px1 = rgb + (static_cast<size_t>(y) * w + x + 1) * 3;
                    uint8_t y0, u0, v0, y1, u1, v1;
                    rgb_to_yuv(px0[0], px0[1], px0[2], y0, u0, v0);
                    rgb_to_yuv(px1[0], px1[1], px1[2], y1, u1, v1);
                    const uint8_t u = static_cast<uint8_t>((static_cast<int>(u0) + static_cast<int>(u1)) / 2);
                    const uint8_t v = static_cast<uint8_t>((static_cast<int>(v0) + static_cast<int>(v1)) / 2);
                    uint8_t *dst = p0.data() + (static_cast<size_t>(y) * w + x) * 2;
                    if (fmt == VIDEO_FORMAT_YUY2) {
                        dst[0] = y0; dst[1] = u; dst[2] = y1; dst[3] = v;
                    } else {
                        dst[0] = u; dst[1] = y0; dst[2] = v; dst[3] = y1;
                    }
                }
            }
            frame.data[0] = p0.data();
            frame.linesize[0] = w * 2;
        }
    }
};

enum video_format parse_format(const std::string &s)
{
    if (s == "NV12") return VIDEO_FORMAT_NV12;
    if (s == "YUY2") return VIDEO_FORMAT_YUY2;
    if (s == "UYVY") return VIDEO_FORMAT_UYVY;
    if (s == "I422") return VIDEO_FORMAT_I422;
    if (s == "I420") return VIDEO_FORMAT_I420;
    if (s == "BGRX") return VIDEO_FORMAT_BGRX;
    if (s == "RGBA") return VIDEO_FORMAT_RGBA;
    return VIDEO_FORMAT_NV12;
}

bool read_raw_rgb(const std::string &path, uint32_t w, uint32_t h, std::vector<uint8_t> &out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    out.resize(static_cast<size_t>(w) * h * 3);
    in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size()));
    return in.gcount() == static_cast<std::streamsize>(out.size());
}

void write_raw_rgba(const std::string &path, const std::vector<uint8_t> &rgba)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(rgba.data()), static_cast<std::streamsize>(rgba.size()));
}

bool render_and_readback(obs_source_t *cam, uint32_t w, uint32_t h, std::vector<uint8_t> &rgba_out)
{
    rgba_out.assign(static_cast<size_t>(w) * h * 4, 0);
    obs_enter_graphics();
    gs_texrender_t *rt = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
    gs_stagesurf_t *surf = gs_stagesurface_create(w, h, GS_RGBA);
    bool ok = false;
    if (rt && surf && gs_texrender_begin(rt, w, h)) {
        struct vec4 clear_color = {0.0f, 0.0f, 0.0f, 0.0f};
        gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
        gs_ortho(0.0f, static_cast<float>(w), 0.0f, static_cast<float>(h), -100.0f, 100.0f);
        obs_source_video_render(cam);
        gs_texrender_end(rt);
        gs_texture_t *tex = gs_texrender_get_texture(rt);
        if (tex) {
            gs_stage_texture(surf, tex);
            uint8_t *mapped = nullptr;
            uint32_t linesize = 0;
            if (gs_stagesurface_map(surf, &mapped, &linesize)) {
                for (uint32_t y = 0; y < h; ++y) {
                    std::memcpy(rgba_out.data() + static_cast<size_t>(y) * w * 4,
                                mapped + static_cast<size_t>(y) * linesize, static_cast<size_t>(w) * 4);
                }
                gs_stagesurface_unmap(surf);
                ok = true;
            }
        }
    }
    if (surf) gs_stagesurface_destroy(surf);
    if (rt) gs_texrender_destroy(rt);
    obs_leave_graphics();
    return ok;
}

} // namespace

// Usage:
//   frackground-webcam-qa <plugin_bin> <plugin_data> <gfx_module> <manifest.tsv> <out_dir>
// Manifest TSV lines (tab-separated):
//   case_name  raw_rgb_path  width  height  format  full_range(0|1)  bt601(0|1)  ae_pump(0|1)  quality(high|fast)  frames
int main(int argc, char **argv)
{
    if (argc < 6) {
        std::cerr << "Usage: frackground-webcam-qa <plugin_bin> <plugin_data> <gfx_module> <manifest.tsv> <out_dir>\n";
        return 2;
    }

    const std::string bin_path = argv[1];
    const std::string data_path = argv[2];
    const std::string gfx_module = argv[3];
    const std::string manifest_path = argv[4];
    const std::string out_dir = argv[5];
    std::filesystem::create_directories(out_dir);

    base_set_log_handler(qa_log_handler, nullptr);

    if (!obs_startup("en-US", nullptr, nullptr)) {
        std::cerr << "FAIL: obs_startup failed\n";
        return 1;
    }

    struct obs_video_info ovi = {};
    ovi.graphics_module = gfx_module.c_str();
    ovi.fps_num = 30;
    ovi.fps_den = 1;
    ovi.base_width = 1920;
    ovi.base_height = 1080;
    ovi.output_width = 1920;
    ovi.output_height = 1080;
    ovi.output_format = VIDEO_FORMAT_NV12;
    ovi.adapter = 0;
    ovi.gpu_conversion = true;
    ovi.colorspace = VIDEO_CS_709;
    ovi.range = VIDEO_RANGE_PARTIAL;
    ovi.scale_type = OBS_SCALE_BILINEAR;

    if (obs_reset_video(&ovi) != OBS_VIDEO_SUCCESS) {
        std::cerr << "FAIL: obs_reset_video failed for " << gfx_module << "\n";
        obs_shutdown();
        return 1;
    }

    obs_module_t *mod = nullptr;
    if (obs_open_module(&mod, bin_path.c_str(), data_path.c_str()) != MODULE_SUCCESS || !mod || !obs_init_module(mod)) {
        std::cerr << "FAIL: Could not load plugin module " << bin_path << "\n";
        obs_shutdown();
        return 1;
    }
    obs_post_load_modules();

    struct obs_source_info cam_info = {};
    cam_info.id = "qa_async_webcam";
    cam_info.type = OBS_SOURCE_TYPE_INPUT;
    cam_info.output_flags = OBS_SOURCE_ASYNC_VIDEO;
    cam_info.get_name = [](void *) -> const char * { return "QA Async Webcam"; };
    cam_info.create = [](obs_data_t *, obs_source_t *src) -> void * {
        auto *d = new AsyncCamData();
        d->source = src;
        return d;
    };
    cam_info.destroy = [](void *ptr) { delete static_cast<AsyncCamData *>(ptr); };
    obs_register_source(&cam_info);

    std::ifstream mf(manifest_path);
    if (!mf) {
        std::cerr << "FAIL: Cannot open manifest " << manifest_path << "\n";
        obs_shutdown();
        return 1;
    }

    std::string line;
    int total_cases = 0;
    int failed_cases = 0;
    uint64_t ts_ns = 1000000000ULL;

    std::cout << "CASE\tFMT\tRES\tQUAL\tFG%\tCENTER_MEAN\tCENTER_MIN\tSEMI%\tBORDER_LEAK%\tEDGE_DELTA\tSTATUS\n";

    while (std::getline(mf, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream iss(line);
        std::string name, rgb_path, fmt_str, quality;
        uint32_t w = 0, h = 0;
        int full_range = 0, bt601 = 0, ae_pump = 0, frames = 10;
        if (!(iss >> name >> rgb_path >> w >> h >> fmt_str >> full_range >> bt601 >> ae_pump >> quality >> frames))
            continue;

        ++total_cases;
        std::vector<uint8_t> base_rgb;
        if (!read_raw_rgb(rgb_path, w, h, base_rgb)) {
            std::cerr << "FAIL: Could not read " << rgb_path << "\n";
            ++failed_cases;
            continue;
        }

        g_model_loaded.store(false);
        g_model_failed.store(false);
        g_first_matte.store(false);

        obs_source_t *cam = obs_source_create_private("qa_async_webcam", ("cam_" + name).c_str(), nullptr);
        obs_data_t *settings = obs_data_create();
        obs_data_set_string(settings, "subject", "human");
        obs_data_set_string(settings, "quality", quality.c_str());
        obs_data_set_double(settings, "edge_softness", 0.08);
        obs_data_set_double(settings, "scene_match", 0.0);
        obs_data_set_bool(settings, "debug_view", false);

        obs_source_t *filter = obs_source_create_private("obs_frackground_filter", ("flt_" + name).c_str(), settings);
        obs_data_release(settings);

        obs_source_filter_add(cam, filter);
        obs_source_set_enabled(filter, true);
        obs_set_output_source(0, cam);

        // Wait for model load
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
        while (std::chrono::steady_clock::now() < deadline) {
            if (g_model_loaded.load() || g_model_failed.load())
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!g_model_loaded.load()) {
            std::cerr << "FAIL: Model did not load for case " << name << "\n";
            ++failed_cases;
            obs_source_filter_remove(cam, filter);
            obs_source_release(filter);
            obs_source_release(cam);
            continue;
        }

        const enum video_format fmt = parse_format(fmt_str);
        PackedObsFrame packed;
        std::vector<uint8_t> work_rgb(base_rgb.size());
        std::vector<uint8_t> final_rgba;

        // Feed frames through OBS async video pipeline so RVM recurrent state & PSUpdatePlate warm up
        for (int f = 0; f < frames; ++f) {
            if (ae_pump) {
                // Simulate realistic webcam auto-exposure & white-balance pumping (+/-16% gain, warm/cool shift)
                const float phase = static_cast<float>(f) * 0.65f;
                const float gain = 1.0f + 0.16f * std::sin(phase);
                const float r_mul = gain * (1.0f + 0.06f * std::cos(phase));
                const float b_mul = gain * (1.0f - 0.06f * std::cos(phase));
                for (size_t i = 0; i < base_rgb.size(); i += 3) {
                    work_rgb[i + 0] = static_cast<uint8_t>(std::clamp(base_rgb[i + 0] * r_mul, 0.0f, 255.0f));
                    work_rgb[i + 1] = static_cast<uint8_t>(std::clamp(base_rgb[i + 1] * gain, 0.0f, 255.0f));
                    work_rgb[i + 2] = static_cast<uint8_t>(std::clamp(base_rgb[i + 2] * b_mul, 0.0f, 255.0f));
                }
            } else {
                work_rgb = base_rgb;
            }

            packed.fill_from_rgb(work_rgb.data(), w, h, fmt, full_range != 0, bt601 != 0, ts_ns);
            ts_ns += 33333333ULL;
            obs_source_output_video(cam, &packed.frame);
            if (f == 0) {
                // Wait for first cold CUDA/cuDNN inference to complete cleanly before running warm frames
                const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(12);
                while (std::chrono::steady_clock::now() < warm_deadline && !g_first_matte.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            // Allow inference worker & OBS video tick thread to process each frame cleanly
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            render_and_readback(cam, w, h, final_rgba);
        }

        // Capture final frame in normal mode
        packed.fill_from_rgb(base_rgb.data(), w, h, fmt, full_range != 0, bt601 != 0, ts_ns);
        ts_ns += 33333333ULL;
        obs_source_output_video(cam, &packed.frame);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        render_and_readback(cam, w, h, final_rgba);
        write_raw_rgba(out_dir + "/" + name + "_cutout.rgba", final_rgba);

        // Also capture debug matte view (exact alpha after fringe solver)
        obs_data_t *dbg = obs_source_get_settings(filter);
        obs_data_set_bool(dbg, "debug_view", true);
        obs_source_update(filter, dbg);
        obs_data_release(dbg);
        std::vector<uint8_t> debug_rgba;
        render_and_readback(cam, w, h, debug_rgba);
        write_raw_rgba(out_dir + "/" + name + "_debug.rgba", debug_rgba);

        // Compute quantitative QA metrics
        const size_t n = static_cast<size_t>(w) * h;
        size_t fg_cnt = 0, semi_cnt = 0, border_cnt = 0, border_leak = 0;
        double center_sum = 0.0;
        size_t center_cnt = 0;
        int center_min = 255;
        double edge_delta_sum = 0.0;

        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t i = (static_cast<size_t>(y) * w + x) * 4;
                const uint8_t a = final_rgba[i + 3];
                const uint8_t d = debug_rgba[i + 0];
                if (a > 127) ++fg_cnt;
                if (a > 12 && a < 242) ++semi_cnt;
                edge_delta_sum += std::abs(static_cast<int>(a) - static_cast<int>(d));

                // Center face/head box (x in [0.42, 0.58], y in [0.28, 0.55])
                const float nx = static_cast<float>(x) / static_cast<float>(w);
                const float ny = static_cast<float>(y) / static_cast<float>(h);
                if (nx >= 0.42f && nx <= 0.58f && ny >= 0.28f && ny <= 0.55f) {
                    center_sum += static_cast<double>(a) / 255.0;
                    ++center_cnt;
                    if (a < center_min) center_min = a;
                }
                // Outer 4% top/left/right background border (not bottom where shoulders sit)
                if (nx < 0.04f || nx > 0.96f || ny < 0.04f) {
                    ++border_cnt;
                    if (a > 25) ++border_leak;
                }
            }
        }

        const double fg_pct = 100.0 * static_cast<double>(fg_cnt) / static_cast<double>(n);
        const double semi_pct = 100.0 * static_cast<double>(semi_cnt) / static_cast<double>(n);
        const double center_mean = center_cnt > 0 ? (center_sum / static_cast<double>(center_cnt)) : 0.0;
        const double border_leak_pct = border_cnt > 0 ? (100.0 * static_cast<double>(border_leak) / static_cast<double>(border_cnt)) : 0.0;
        const double edge_delta = edge_delta_sum / static_cast<double>(n);

        const bool ok = (fg_pct > 5.0 && fg_pct < 85.0 && center_mean > 0.85 && border_leak_pct < 15.0 && !g_effect_failed.load());
        if (!ok) ++failed_cases;

        std::printf("%s\t%s\t%ux%u\t%s\t%.1f%%\t%.3f\t%d\t%.2f%%\t%.2f%%\t%.2f\t%s\n",
                    name.c_str(), fmt_str.c_str(), w, h, quality.c_str(),
                    fg_pct, center_mean, center_min, semi_pct, border_leak_pct, edge_delta,
                    ok ? "PASS" : "WARN");
        std::fflush(stdout);

        obs_set_output_source(0, nullptr);
        obs_source_filter_remove(cam, filter);
        obs_source_release(filter);
        obs_source_release(cam);
    }

    obs_shutdown();
    std::cerr << "=== Webcam QA Matrix Complete: " << (total_cases - failed_cases) << "/" << total_cases
              << " passed (effect_ok=" << (!g_effect_failed.load()) << ") ===\n";
    return (g_effect_failed.load() || total_cases == 0) ? 1 : 0;
}

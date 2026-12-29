/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "depth_worker.hpp"

#include <obs-module.h>
#include <onnxruntime_cxx_api.h>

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
#if defined(FRACKGROUND_HAVE_DML)
#include <dml_provider_factory.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

#if defined(_WIN32)
std::wstring to_ort_depth_path(const std::string &utf8)
{
    if (utf8.empty())
        return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0)
        return std::wstring(utf8.begin(), utf8.end());
    std::wstring wide(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), needed);
    return wide;
}

std::filesystem::path depth_fs_path(const std::string &utf8)
{
    return std::filesystem::path(to_ort_depth_path(utf8));
}
#else
const std::string &to_ort_depth_path(const std::string &utf8)
{
    return utf8;
}

std::filesystem::path depth_fs_path(const std::string &utf8)
{
    return std::filesystem::path(utf8);
}
#endif

void preload_cudnn_for_depth()
{
#if defined(__linux__)
    static const bool loaded = [] {
        const char *candidates[] = {"libcudnn.so.9", "libcudnn.so", "libcudnn.so.8"};
        for (const char *name : candidates) {
            if (dlopen(name, RTLD_NOW | RTLD_GLOBAL))
                return true;
        }
        return false;
    }();
    (void)loaded;
#endif
}

void box_blur_separable(const std::vector<float> &src, int w, int h, int radius, std::vector<float> &dst,
                        std::vector<float> &tmp)
{
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    tmp.resize(n);
    dst.resize(n);
    if (radius <= 0) {
        dst = src;
        return;
    }

    const float inv_k = 1.0f / static_cast<float>(2 * radius + 1);
    for (int y = 0; y < h; ++y) {
        const float *row = src.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        float *out = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k)
            sum += row[std::clamp(k, 0, w - 1)];
        out[0] = sum * inv_k;
        for (int x = 1; x < w; ++x) {
            sum += row[std::min(x + radius, w - 1)] - row[std::max(x - radius - 1, 0)];
            out[x] = sum * inv_k;
        }
    }

    for (int x = 0; x < w; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k)
            sum += tmp[static_cast<size_t>(std::clamp(k, 0, h - 1)) * static_cast<size_t>(w) + static_cast<size_t>(x)];
        dst[static_cast<size_t>(x)] = sum * inv_k;
        for (int y = 1; y < h; ++y) {
            const int add_y = std::min(y + radius, h - 1);
            const int sub_y = std::max(y - radius - 1, 0);
            sum += tmp[static_cast<size_t>(add_y) * static_cast<size_t>(w) + static_cast<size_t>(x)] -
                   tmp[static_cast<size_t>(sub_y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            dst[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = sum * inv_k;
        }
    }
}

bool solve_4x4(double a[4][4], double b[4], double x[4])
{
    double m[4][5];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j)
            m[i][j] = a[i][j];
        m[i][4] = b[i];
    }

    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        double best = std::abs(m[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            if (std::abs(m[r][col]) > best) {
                best = std::abs(m[r][col]);
                pivot = r;
            }
        }
        if (best < 1e-9)
            return false;
        if (pivot != col) {
            for (int c = col; c < 5; ++c)
                std::swap(m[col][c], m[pivot][c]);
        }
        const double inv = 1.0 / m[col][col];
        for (int c = col; c < 5; ++c)
            m[col][c] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == col)
                continue;
            const double factor = m[r][col];
            for (int c = col; c < 5; ++c)
                m[r][c] -= factor * m[col][c];
        }
    }

    for (int i = 0; i < 4; ++i)
        x[i] = m[i][4];
    return true;
}

inline uint8_t to_u8(float v)
{
    if (v <= 0.0f)
        return 0;
    if (v >= 1.0f)
        return 255;
    return static_cast<uint8_t>(v * 255.0f + 0.5f);
}

} // namespace

class DepthWorker::SessionImpl {
public:
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "frackground-depth"};
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::string output_name;
    std::string active_provider;

    bool load_gpu(const std::string &path)
    {
        unload();
        std::error_code ec;
        if (path.empty() || !std::filesystem::is_regular_file(depth_fs_path(path), ec))
            return false;

        const auto providers = Ort::GetAvailableProviders();
        const bool has_cuda = std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end();
        const bool has_dml = std::find(providers.begin(), providers.end(), "DmlExecutionProvider") != providers.end();
        const bool has_coreml =
            std::find(providers.begin(), providers.end(), "CoreMLExecutionProvider") != providers.end();
        if (!has_cuda && !has_dml && !has_coreml)
            return false;

        const auto ort_path = to_ort_depth_path(path);
        std::vector<std::string> attempts;
        if (has_cuda)
            attempts.push_back("CUDA");
#if defined(_WIN32) && defined(FRACKGROUND_HAVE_DML)
        if (has_dml)
            attempts.push_back("DirectML");
#endif
#if defined(__APPLE__)
        if (has_coreml)
            attempts.push_back("CoreML");
#endif

        for (const auto &prov : attempts) {
            try {
                Ort::SessionOptions opts;
                opts.SetIntraOpNumThreads(1);
                opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
                if (prov == "CUDA") {
                    preload_cudnn_for_depth();
                    Ort::CUDAProviderOptions cuda_opts;
                    cuda_opts.Update({
                        {"device_id", "0"},
                        {"cudnn_conv_algo_search", "HEURISTIC"},
                        {"do_copy_in_default_stream", "0"},
                    });
                    opts.AppendExecutionProvider_CUDA_V2(*cuda_opts);
                }
#if defined(_WIN32) && defined(FRACKGROUND_HAVE_DML)
                else if (prov == "DirectML") {
                    opts.DisableMemPattern();
                    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                    Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(opts, 0));
                }
#endif
#if defined(__APPLE__)
                else if (prov == "CoreML") {
                    std::unordered_map<std::string, std::string> coreml_opts{
                        {"ModelFormat", "MLProgram"},
                        {"MLComputeUnits", "ALL"},
                        {"RequireStaticInputShapes", "1"},
                    };
                    opts.AppendExecutionProvider("CoreML", coreml_opts);
                }
#endif

                session = std::make_unique<Ort::Session>(env, ort_path.c_str(), opts);
                Ort::AllocatorWithDefaultOptions alloc;
                input_name = session->GetInputNameAllocated(0, alloc).get();
                output_name = session->GetOutputNameAllocated(0, alloc).get();
                active_provider = prov;
                return true;
            } catch (const std::exception &e) {
                blog(LOG_WARNING, "[frackground] 3D depth model failed to load on %s: %s", prov.c_str(), e.what());
                unload();
            }
        }
        return false;
    }

    void unload()
    {
        session.reset();
        input_name.clear();
        output_name.clear();
        active_provider.clear();
    }

    bool infer(const std::vector<float> &chw, int w, int h, std::vector<float> &depth_out)
    {
        if (!session)
            return false;
        try {
            Ort::MemoryInfo cpu_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            const std::array<int64_t, 4> shape{1, 3, h, w};
            Ort::Value input_val = Ort::Value::CreateTensor<float>(
                cpu_info, const_cast<float *>(chw.data()), chw.size(), shape.data(), shape.size());
            const char *in_names[] = {input_name.c_str()};
            const char *out_names[] = {output_name.c_str()};
            auto outputs = session->Run(Ort::RunOptions{nullptr}, in_names, &input_val, 1, out_names, 1);
            if (outputs.empty())
                return false;
            auto info = outputs[0].GetTensorTypeAndShapeInfo();
            const size_t count = info.GetElementCount();
            if (count != static_cast<size_t>(w) * static_cast<size_t>(h))
                return false;
            const float *data = outputs[0].GetTensorData<float>();
            depth_out.assign(data, data + count);
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }
};

DepthWorker::DepthWorker()
    : session_(std::make_unique<SessionImpl>())
{
}

DepthWorker::~DepthWorker()
{
    stop();
}

void DepthWorker::start()
{
    std::lock_guard lock(mutex_);
    if (running_)
        return;
    running_ = true;
    thread_ = std::thread(&DepthWorker::run, this);
}

void DepthWorker::stop()
{
    {
        std::lock_guard lock(mutex_);
        if (!running_)
            return;
        running_ = false;
        reconfigure_ = true;
    }
    cv_.notify_one();
    if (thread_.joinable())
        thread_.join();
}

void DepthWorker::configure(std::string model_path, bool enabled)
{
    {
        std::lock_guard lock(mutex_);
        if (model_path == model_path_ && enabled == enabled_)
            return;
        model_path_ = std::move(model_path);
        enabled_ = enabled;
        reconfigure_ = true;
        frame_pending_ = false;
    }
    cv_.notify_one();
}

bool DepthWorker::ready_for_frame() const
{
    std::lock_guard lock(mutex_);
    if (!running_ || !loaded_ || !enabled_)
        return false;
    const auto now = std::chrono::steady_clock::now();
    return (now - last_submit_time_) >= std::chrono::milliseconds(50);
}

void DepthWorker::acquire_buffers(std::vector<uint8_t> &rgb_u8, std::vector<uint8_t> &matte_u8)
{
    std::lock_guard lock(mutex_);
    if (!recycled_rgb_.empty())
        rgb_u8.swap(recycled_rgb_);
    if (!recycled_matte_.empty())
        matte_u8.swap(recycled_matte_);
}

bool DepthWorker::submit_rgb_u8(std::vector<uint8_t> rgb_u8, int width, int height, std::vector<uint8_t> matte_u8,
                                int matte_width, int matte_height)
{
    if (width <= 0 || height <= 0 || rgb_u8.size() != static_cast<size_t>(3 * width * height))
        return false;

    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_ || !enabled_)
            return false;
        if (!pending_rgb_.empty() && recycled_rgb_.capacity() < pending_rgb_.capacity())
            recycled_rgb_.swap(pending_rgb_);
        if (!pending_matte_.empty() && recycled_matte_.capacity() < pending_matte_.capacity())
            recycled_matte_.swap(pending_matte_);
        pending_rgb_ = std::move(rgb_u8);
        pending_w_ = width;
        pending_h_ = height;
        pending_matte_ = std::move(matte_u8);
        pending_matte_w_ = matte_width;
        pending_matte_h_ = matte_height;
        last_submit_time_ = std::chrono::steady_clock::now();
        frame_pending_ = true;
    }
    cv_.notify_one();
    return true;
}

bool DepthWorker::latest_normal_ao(int &width, int &height, std::vector<uint8_t> &rgba,
                                   std::array<float, 4> &orig_light_sh, std::array<float, 4> &fg_tone_stats) const
{
    std::lock_guard lock(mutex_);
    if (latest_rgba_.empty() || latest_w_ <= 0 || latest_h_ <= 0)
        return false;
    width = latest_w_;
    height = latest_h_;
    rgba.assign(latest_rgba_.begin(), latest_rgba_.end());
    orig_light_sh = latest_orig_sh_;
    fg_tone_stats = latest_fg_tone_;
    return true;
}

uint64_t DepthWorker::latest_sequence() const
{
    std::lock_guard lock(mutex_);
    return latest_sequence_;
}

bool DepthWorker::active() const
{
    std::lock_guard lock(mutex_);
    return loaded_ && enabled_;
}

void DepthWorker::run()
{
    std::vector<float> chw;
    std::vector<float> depth_raw;
    std::vector<float> depth_ema;
    std::vector<float> fg_samples;
    std::vector<float> alpha_d;
    std::vector<float> weight_d;
    std::vector<float> num_d;
    std::vector<float> num_blur;
    std::vector<float> den_blur;
    std::vector<float> tmp_blur;
    std::vector<float> d_smooth;
    std::vector<float> d_wide;
    std::vector<uint8_t> out_rgba;
    std::vector<uint8_t> fg_r_samples;
    std::vector<uint8_t> fg_g_samples;
    std::vector<uint8_t> fg_b_samples;
    std::vector<uint8_t> fg_l_samples;
    std::array<float, 4> sh_ema{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> tone_ema{0.0f, 0.0f, 0.0f, 0.0f};
    bool sh_initialized = false;
    bool tone_initialized = false;
    bool logged_ok = false;

    std::vector<uint8_t> rgb;
    std::vector<uint8_t> matte;

    while (true) {
        std::string model_path;
        bool enabled = false;
        bool do_reconf = false;
        bool do_frame = false;
        int w = 0, h = 0, mw = 0, mh = 0;

        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this] { return !running_ || reconfigure_ || frame_pending_; });
            if (!running_)
                break;

            if (reconfigure_) {
                model_path = model_path_;
                enabled = enabled_;
                reconfigure_ = false;
                do_reconf = true;
            } else if (frame_pending_) {
                rgb.swap(pending_rgb_);
                w = pending_w_;
                h = pending_h_;
                matte.swap(pending_matte_);
                mw = pending_matte_w_;
                mh = pending_matte_h_;
                frame_pending_ = false;
                do_frame = true;
            }
        }

        if (do_reconf) {
            bool ok = false;
            if (enabled && !model_path.empty()) {
                ok = session_->load_gpu(model_path);
                if (ok)
                    blog(LOG_INFO, "[frackground] 3D depth relighting ready on %s (%dx%d)",
                         session_->active_provider.c_str(), kDepthWidth, kDepthHeight);
            } else {
                session_->unload();
            }
            depth_ema.clear();
            sh_initialized = false;
            tone_initialized = false;
            logged_ok = false;
            std::lock_guard lock(mutex_);
            loaded_ = ok;
            if (!ok) {
                latest_rgba_.clear();
                latest_w_ = 0;
                latest_h_ = 0;
                latest_sequence_ = 0;
                latest_orig_sh_ = {1.0f, 0.0f, 0.0f, 0.0f};
                latest_fg_tone_ = {0.0f, 0.0f, 0.0f, 0.0f};
            }
            continue;
        }

        if (!do_frame)
            continue;

        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        chw.resize(n * 3);
        constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
        constexpr float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
        constexpr float inv255 = 1.0f / 255.0f;
        for (size_t i = 0; i < n; ++i) {
            chw[i] = (static_cast<float>(rgb[i * 3 + 0]) * inv255 - mean[0]) * inv_std[0];
            chw[n + i] = (static_cast<float>(rgb[i * 3 + 1]) * inv255 - mean[1]) * inv_std[1];
            chw[n * 2 + i] = (static_cast<float>(rgb[i * 3 + 2]) * inv255 - mean[2]) * inv_std[2];
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (!session_->infer(chw, w, h, depth_raw))
            continue;
        const auto t1 = std::chrono::steady_clock::now();

        // Resample matte (R8 or RGBA) to depth grid so normalization & smoothing stay strictly inside foreground.
        alpha_d.resize(n);
        weight_d.resize(n);
        const size_t matte_pixels = static_cast<size_t>(std::max(mw, 0)) * static_cast<size_t>(std::max(mh, 0));
        const bool matte_r8 = !matte.empty() && matte_pixels > 0 && matte.size() == matte_pixels;
        const bool matte_rgba = !matte.empty() && matte_pixels > 0 && matte.size() == matte_pixels * 4u;
        if (matte_r8 || matte_rgba) {
            const size_t stride = matte_rgba ? 4u : 1u;
            const size_t a_off = matte_rgba ? 3u : 0u;
            for (int y = 0; y < h; ++y) {
                const int my = std::min((y * mh) / h, mh - 1);
                const uint8_t *mrow = matte.data() + static_cast<size_t>(my) * static_cast<size_t>(mw) * stride;
                for (int x = 0; x < w; ++x) {
                    const int mx = std::min((x * mw) / w, mw - 1);
                    const float a = static_cast<float>(mrow[static_cast<size_t>(mx) * stride + a_off]) * inv255;
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    alpha_d[idx] = a;
                    weight_d[idx] = a > 0.35f ? 1.0f : 0.0f;
                }
            }
        } else {
            std::fill(alpha_d.begin(), alpha_d.end(), 1.0f);
            std::fill(weight_d.begin(), weight_d.end(), 1.0f);
        }

        // Foreground-only p2..p98 normalization + black-floor / highlight tone stats for auto matching
        fg_samples.clear();
        fg_samples.reserve(n / 4);
        fg_r_samples.clear();
        fg_g_samples.clear();
        fg_b_samples.clear();
        fg_l_samples.clear();
        fg_r_samples.reserve(n / 4);
        fg_g_samples.reserve(n / 4);
        fg_b_samples.reserve(n / 4);
        fg_l_samples.reserve(n / 4);
        for (size_t i = 0; i < n; i += 2) {
            if (alpha_d[i] > 0.70f)
                fg_samples.push_back(depth_raw[i]);
            if (alpha_d[i] > 0.85f) {
                const uint8_t r8 = rgb[i * 3 + 0];
                const uint8_t g8 = rgb[i * 3 + 1];
                const uint8_t b8 = rgb[i * 3 + 2];
                const uint8_t l8 = static_cast<uint8_t>((54u * r8 + 183u * g8 + 19u * b8) >> 8);
                fg_r_samples.push_back(r8);
                fg_g_samples.push_back(g8);
                fg_b_samples.push_back(b8);
                fg_l_samples.push_back(l8);
            }
        }
        if (fg_l_samples.size() >= 128) {
            const size_t p2_idx = fg_l_samples.size() * 2 / 100;
            const size_t p98_idx = std::min(fg_l_samples.size() - 1, fg_l_samples.size() * 98 / 100);
            std::nth_element(fg_r_samples.begin(), fg_r_samples.begin() + static_cast<ptrdiff_t>(p2_idx),
                             fg_r_samples.end());
            std::nth_element(fg_g_samples.begin(), fg_g_samples.begin() + static_cast<ptrdiff_t>(p2_idx),
                             fg_g_samples.end());
            std::nth_element(fg_b_samples.begin(), fg_b_samples.begin() + static_cast<ptrdiff_t>(p2_idx),
                             fg_b_samples.end());
            std::nth_element(fg_l_samples.begin(), fg_l_samples.begin() + static_cast<ptrdiff_t>(p98_idx),
                             fg_l_samples.end());
            const std::array<float, 4> cur_tone{
                static_cast<float>(fg_r_samples[p2_idx]) * inv255,
                static_cast<float>(fg_g_samples[p2_idx]) * inv255,
                static_cast<float>(fg_b_samples[p2_idx]) * inv255,
                std::max(static_cast<float>(fg_l_samples[p98_idx]) * inv255, 0.05f),
            };
            if (!tone_initialized) {
                tone_ema = cur_tone;
                tone_initialized = true;
            } else {
                for (int i = 0; i < 4; ++i)
                    tone_ema[i] = tone_ema[i] * 0.94f + cur_tone[i] * 0.06f;
            }
        }
        if (fg_samples.size() < 64) {
            fg_samples.clear();
            for (size_t i = 0; i < n; i += 4)
                fg_samples.push_back(depth_raw[i]);
        }
        const size_t i2 = fg_samples.size() * 2 / 100;
        const size_t i98 = std::min(fg_samples.size() - 1, fg_samples.size() * 98 / 100);
        std::nth_element(fg_samples.begin(), fg_samples.begin() + static_cast<ptrdiff_t>(i2), fg_samples.end());
        const float d_lo = fg_samples[i2];
        std::nth_element(fg_samples.begin() + static_cast<ptrdiff_t>(i2),
                         fg_samples.begin() + static_cast<ptrdiff_t>(i98), fg_samples.end());
        const float d_hi = fg_samples[i98];
        const float inv_range = 1.0f / std::max(d_hi - d_lo, 1e-4f);

        if (depth_ema.size() != n) {
            depth_ema.resize(n);
            for (size_t i = 0; i < n; ++i)
                depth_ema[i] = std::clamp((depth_raw[i] - d_lo) * inv_range, 0.0f, 1.15f);
        } else {
            // Fast motion-adaptive temporal smoothing: steady when still, snaps instantly on head turns!
            for (size_t i = 0; i < n; ++i) {
                const float cur = std::clamp((depth_raw[i] - d_lo) * inv_range, 0.0f, 1.15f);
                const float diff = std::abs(cur - depth_ema[i]);
                const float keep = diff > 0.03f ? 0.05f : 0.45f;
                depth_ema[i] = depth_ema[i] * keep + cur * (1.0f - keep);
            }
        }

        // Light 1px masked smoothing preserves fine facial & cloth fold geometry while preventing bg bleed.
        num_d.resize(n);
        for (size_t i = 0; i < n; ++i)
            num_d[i] = depth_ema[i] * weight_d[i];
        box_blur_separable(num_d, w, h, 1, num_blur, tmp_blur);
        box_blur_separable(weight_d, w, h, 1, den_blur, tmp_blur);
        d_smooth.resize(n);
        for (size_t i = 0; i < n; ++i)
            d_smooth[i] = den_blur[i] > 1e-4f ? (num_blur[i] / den_blur[i]) : depth_ema[i];

        // Wide 8px masked depth mean for 3D Depth Ambient Occlusion (cavities: eye sockets, under chin, folds).
        for (size_t i = 0; i < n; ++i)
            num_d[i] = d_smooth[i] * weight_d[i];
        box_blur_separable(num_d, w, h, 8, num_blur, tmp_blur);
        box_blur_separable(weight_d, w, h, 8, den_blur, tmp_blur);
        d_wide.resize(n);
        for (size_t i = 0; i < n; ++i)
            d_wide[i] = den_blur[i] > 1e-4f ? (num_blur[i] / den_blur[i]) : d_smooth[i];

        // Compute 3D normals + AO + accumulate 4x4 SH normal equations for camera room de-lighting.
        out_rgba.resize(n * 4);
        double ata[4][4] = {};
        double aty[4] = {};
        double l_sum = 0.0;
        int fit_count = 0;

        constexpr float kMaxSlope = 0.045f;
        constexpr float kScaleXY = 36.0f;

        for (int y = 0; y < h; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(h - 1, y + 1);
            for (int x = 0; x < w; ++x) {
                const int xm = std::max(0, x - 1);
                const int xp = std::min(w - 1, x + 1);
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);

                float dz_dx = 0.5f * (d_smooth[static_cast<size_t>(y) * w + xp] -
                                      d_smooth[static_cast<size_t>(y) * w + xm]);
                float dz_dy = 0.5f * (d_smooth[static_cast<size_t>(yp) * w + x] -
                                      d_smooth[static_cast<size_t>(ym) * w + x]);

                dz_dx = kMaxSlope * std::tanh(dz_dx / kMaxSlope);
                dz_dy = kMaxSlope * std::tanh(dz_dy / kMaxSlope);

                float nx = -dz_dx * kScaleXY;
                float ny = -dz_dy * kScaleXY;
                float nz = 1.0f;
                const float inv_len = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz + 1e-6f);
                nx *= inv_len;
                ny *= inv_len;
                nz *= inv_len;

                const float ao = 1.0f - std::clamp((d_wide[idx] - d_smooth[idx]) * 4.0f, 0.0f, 0.42f);

                // Pack (Nx, Ny, Depth, AO); Nz is reconstructed in HLSL as sqrt(1 - Nx^2 - Ny^2)
                // so the pixel shader has both full 3D normals and 3D depth for ray-marched shadows.
                out_rgba[idx * 4 + 0] = to_u8(nx * 0.5f + 0.5f);
                out_rgba[idx * 4 + 1] = to_u8(ny * 0.5f + 0.5f);
                out_rgba[idx * 4 + 2] = to_u8(std::clamp(d_smooth[idx], 0.0f, 1.0f));
                out_rgba[idx * 4 + 3] = to_u8(ao);

                // Accumulate SH fit on every 4th interior foreground pixel in linear light
                if (((x | y) & 1) == 0 && alpha_d[idx] > 0.85f) {
                    const float sr = static_cast<float>(rgb[idx * 3 + 0]) * inv255;
                    const float sg = static_cast<float>(rgb[idx * 3 + 1]) * inv255;
                    const float sb = static_cast<float>(rgb[idx * 3 + 2]) * inv255;
                    // Fast approximate sRGB->linear (gamma 2.0) for SH regression
                    const float l_lin = 0.2126f * (sr * sr) + 0.7152f * (sg * sg) + 0.0722f * (sb * sb);
                    if (l_lin > 0.015f) {
                        const double b[4] = {1.0, nx, ny, nz};
                        for (int r = 0; r < 4; ++r) {
                            aty[r] += b[r] * l_lin;
                            for (int c = r; c < 4; ++c)
                                ata[r][c] += b[r] * b[c];
                        }
                        l_sum += l_lin;
                        ++fit_count;
                    }
                }
            }
        }

        if (fit_count > 64) {
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < r; ++c)
                    ata[r][c] = ata[c][r];
                // Light Tikhonov regularization keeps SH well-conditioned even on flat poses
                ata[r][r] += (r == 0 ? 1e-3 : 2.0);
            }
            double sol[4] = {1.0, 0.0, 0.0, 0.0};
            if (solve_4x4(ata, aty, sol)) {
                const double mean_l = std::max(l_sum / static_cast<double>(fit_count), 0.03);
                std::array<float, 4> cur_sh{
                    static_cast<float>(sol[0] / mean_l),
                    static_cast<float>(sol[1] / mean_l),
                    static_cast<float>(sol[2] / mean_l),
                    static_cast<float>(sol[3] / mean_l),
                };
                if (!sh_initialized) {
                    sh_ema = cur_sh;
                    sh_initialized = true;
                } else {
                    for (int i = 0; i < 4; ++i)
                        sh_ema[i] = sh_ema[i] * 0.75f + cur_sh[i] * 0.25f;
                }
            }
        }

        if (!logged_ok) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            blog(LOG_INFO, "[frackground] 3D depth inference ok: %dx%d in %lld ms", w, h, static_cast<long long>(ms));
            logged_ok = true;
        }

        std::lock_guard lock(mutex_);
        latest_rgba_.swap(out_rgba);
        latest_w_ = w;
        latest_h_ = h;
        latest_orig_sh_ = sh_ema;
        latest_fg_tone_ = tone_initialized ? tone_ema : std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f};
        if (recycled_rgb_.capacity() < rgb.capacity())
            recycled_rgb_.swap(rgb);
        if (recycled_matte_.capacity() < matte.capacity())
            recycled_matte_.swap(matte);
        ++latest_sequence_;
    }
}

/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "inference_worker.hpp"
#include "fp16_convert.hpp"

#include <obs-module.h>

#include <chrono>
#include <algorithm>
#include <utility>
#include <vector>

namespace {

void protect_foreground(std::vector<float> &alpha)
{
    for (float &value : alpha) {
        if (value > 0.0f)
            value = value * 1.08f;
        if (value > 1.0f)
            value = 1.0f;
    }
}

void hold_foreground(std::vector<float> &alpha, const std::vector<float> &prev, float decay)
{
    const size_t n = std::min(alpha.size(), prev.size());
    for (size_t i = 0; i < n; ++i) {
        const float held = prev[i] * decay;
        if (alpha[i] < held)
            alpha[i] = held;
    }
}

void dilate_separable(std::vector<float> &alpha, int width, int height, int radius)
{
    if (alpha.empty() || width <= 0 || height <= 0 || radius <= 0)
        return;

    std::vector<float> tmp(alpha.size());
    for (int y = 0; y < height; ++y) {
        const float *row = alpha.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
        float *out = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int x = 0; x < width; ++x) {
            const int x0 = std::max(0, x - radius);
            const int x1 = std::min(width - 1, x + radius);
            float m = 0.0f;
            for (int xx = x0; xx <= x1; ++xx)
                m = std::max(m, row[xx]);
            out[x] = m;
        }
    }
    for (int y = 0; y < height; ++y) {
        float *out = alpha.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int x = 0; x < width; ++x) {
            const int y0 = std::max(0, y - radius);
            const int y1 = std::min(height - 1, y + radius);
            float m = 0.0f;
            for (int yy = y0; yy <= y1; ++yy)
                m = std::max(m, tmp[static_cast<size_t>(yy) * static_cast<size_t>(width) + static_cast<size_t>(x)]);
            out[x] = m;
        }
    }
}

void alpha_to_u8(const std::vector<float> &alpha, std::vector<uint8_t> &out)
{
    out.resize(alpha.size());
    for (size_t i = 0; i < alpha.size(); ++i) {
        float value = alpha[i];
        value = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
        out[i] = static_cast<uint8_t>(value * 255.0f + 0.5f);
    }
}

} // namespace

InferenceWorker::InferenceWorker()
    : status_(backend_.status())
{
}

InferenceWorker::~InferenceWorker()
{
    stop();
}

void InferenceWorker::start()
{
    std::lock_guard lock(mutex_);
    if (running_)
        return;

    running_ = true;
    thread_ = std::thread(&InferenceWorker::run, this);
}

void InferenceWorker::stop()
{
    {
        std::lock_guard lock(mutex_);
        if (!running_)
            return;
        running_ = false;
        reconfigure_ = true;
    }

    condition_.notify_one();
    if (thread_.joinable())
        thread_.join();
}

void InferenceWorker::configure(std::string model_path, bool prefer_cuda, ModelRuntimeConfig config)
{
    {
        std::lock_guard lock(mutex_);
        const bool model_reload_needed =
            model_path != model_path_ || prefer_cuda != prefer_cuda_ || config.model_type != config_.model_type ||
            config.quality_mode != config_.quality_mode || config.fcn_target_class != config_.fcn_target_class ||
            config.fcn_confidence_threshold != config_.fcn_confidence_threshold ||
            config.maskrcnn_target_class != config_.maskrcnn_target_class ||
            config.maskrcnn_score_threshold != config_.maskrcnn_score_threshold ||
            config.maskrcnn_mask_threshold != config_.maskrcnn_mask_threshold ||
            config.maskrcnn_expand_pixels != config_.maskrcnn_expand_pixels;

        if (!model_reload_needed) {
            config_.inference_width = config.inference_width;
            config_.inference_height = config.inference_height;
            config_.temporal_smoothing = config.temporal_smoothing;
            return;
        }

        model_path_ = std::move(model_path);
        prefer_cuda_ = prefer_cuda;
        config_ = config;
        reconfigure_ = true;
        frame_pending_ = false;
        logged_inference_ok_ = false;
        logged_inference_error_ = false;
        inference_ok_log_count_ = 0;
        status_ = model_path_.empty() ? "No model selected" : "Model load queued";
    }

    condition_.notify_one();
}

bool InferenceWorker::submit_frame(std::vector<float> rgb_chw, int width, int height, float downsample_ratio)
{
    if (width <= 0 || height <= 0 || rgb_chw.size() != static_cast<size_t>(3 * width * height))
        return false;

    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return false;

        pending_rgb_chw_ = std::move(rgb_chw);
        pending_rgb_fp16_.clear();
        pending_bgr3_.clear();
        pending_is_fp16_ = false;
        pending_is_bgr3_ = false;
        pending_width_ = width;
        pending_height_ = height;
        pending_downsample_ratio_ = downsample_ratio;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return true;
}

bool InferenceWorker::submit_frame_fp16(std::vector<uint16_t> rgb_chw_fp16, int width, int height,
                                        float downsample_ratio)
{
    if (width <= 0 || height <= 0 || rgb_chw_fp16.size() != static_cast<size_t>(3 * width * height))
        return false;

    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return false;

        pending_rgb_fp16_ = std::move(rgb_chw_fp16);
        pending_rgb_chw_.clear();
        pending_bgr3_.clear();
        pending_is_fp16_ = true;
        pending_is_bgr3_ = false;
        pending_width_ = width;
        pending_height_ = height;
        pending_downsample_ratio_ = downsample_ratio;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return true;
}

bool InferenceWorker::submit_bgr3(std::vector<uint8_t> packed_bgr, int width, int height, float downsample_ratio)
{
    if (width <= 0 || height <= 0 || packed_bgr.size() != static_cast<size_t>(3 * width * height))
        return false;

    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return false;

        pending_bgr3_ = std::move(packed_bgr);
        pending_rgb_chw_.clear();
        pending_rgb_fp16_.clear();
        pending_is_fp16_ = false;
        pending_is_bgr3_ = true;
        pending_width_ = width;
        pending_height_ = height;
        pending_downsample_ratio_ = downsample_ratio;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return true;
}

bool InferenceWorker::latest_matte(MatteFrameResult &result) const
{
    std::lock_guard lock(mutex_);
    if (latest_matte_.alpha.empty())
        return false;

    result = latest_matte_;
    return true;
}

bool InferenceWorker::latest_matte_u8(int &width, int &height, std::vector<uint8_t> &alpha) const
{
    std::lock_guard lock(mutex_);
    if (latest_matte_u8_.empty() || matte_u8_width_ <= 0 || matte_u8_height_ <= 0)
        return false;

    width = matte_u8_width_;
    height = matte_u8_height_;
    alpha.assign(latest_matte_u8_.begin(), latest_matte_u8_.end());
    return true;
}

uint64_t InferenceWorker::latest_matte_sequence() const
{
    std::lock_guard lock(mutex_);
    return latest_matte_sequence_;
}

std::string InferenceWorker::status() const
{
    std::lock_guard lock(mutex_);
    return status_;
}

bool InferenceWorker::model_loaded() const
{
    std::lock_guard lock(mutex_);
    return loaded_;
}

int InferenceWorker::last_inference_ms() const
{
    std::lock_guard lock(mutex_);
    return last_inference_ms_;
}

bool InferenceWorker::using_cuda() const
{
    std::lock_guard lock(mutex_);
    return using_cuda_;
}

void InferenceWorker::run()
{
    while (true) {
        std::string model_path;
        ModelRuntimeConfig config;
        std::vector<float> frame;
        std::vector<uint16_t> frame_fp16;
        std::vector<uint8_t> frame_bgr3;
        bool frame_is_fp16 = false;
        bool frame_is_bgr3 = false;
        int frame_width = 0;
        int frame_height = 0;
        float downsample_ratio = 1.0f;
        bool prefer_cuda = true;
        bool should_reconfigure = false;
        bool should_run_frame = false;

        {
            std::unique_lock lock(mutex_);
            condition_.wait(lock, [this] { return reconfigure_ || frame_pending_; });
            if (!running_)
                break;

            if (reconfigure_) {
                model_path = model_path_;
                config = config_;
                prefer_cuda = prefer_cuda_;
                reconfigure_ = false;
                should_reconfigure = true;
                status_ = model_path.empty() ? "No model selected" : "Loading model";
            } else if (frame_pending_) {
                config = config_;
                frame_is_fp16 = pending_is_fp16_;
                frame_is_bgr3 = pending_is_bgr3_;
                if (pending_is_bgr3_)
                    frame_bgr3 = std::move(pending_bgr3_);
                else if (pending_is_fp16_)
                    frame_fp16 = std::move(pending_rgb_fp16_);
                else
                    frame = std::move(pending_rgb_chw_);
                frame_width = pending_width_;
                frame_height = pending_height_;
                downsample_ratio = pending_downsample_ratio_;
                pending_is_fp16_ = false;
                pending_is_bgr3_ = false;
                frame_pending_ = false;
                should_run_frame = true;
            }
        }

        if (should_reconfigure) {
            bool loaded = false;
            if (model_path.empty()) {
                backend_.unload_model();
            } else if (backend_.load_model(model_path, prefer_cuda)) {
                if (config.model_type == ModelType::Rvm)
                    backend_.reset_rvm_state();
                std::string adapter_status;
                if (config.model_type == ModelType::MaskRcnn)
                    adapter_status = maskrcnn_adapter_.validate(backend_.metadata(), config);
                else if (config.model_type == ModelType::Fcn)
                    adapter_status = fcn_adapter_.validate(backend_.metadata(), config);
                else
                    adapter_status = rvm_adapter_.validate(backend_.metadata(), config);
                loaded = adapter_status.find("failed") == std::string::npos;
                blog(LOG_INFO, "[frackground] %s", backend_.status().c_str());
                std::lock_guard lock(mutex_);
                loaded_ = loaded;
                using_cuda_ = backend_.using_cuda();
                last_inference_ms_ = 0;
                status_ = backend_.status() + "; " + adapter_status;
                continue;
            }

            std::lock_guard lock(mutex_);
            loaded_ = loaded;
            using_cuda_ = false;
            last_inference_ms_ = 0;
            latest_matte_ = {};
            latest_matte_sequence_ = 0;
            status_ = backend_.status();
            continue;
        }

        if (should_run_frame) {
            MatteFrameResult result;
            std::string error;
            const auto start = std::chrono::steady_clock::now();
            bool ok = false;
            if (config.model_type == ModelType::MaskRcnn) {
                ok = backend_.run_maskrcnn_frame(frame, frame_width, frame_height, config.maskrcnn_target_class,
                                                 config.maskrcnn_score_threshold, config.maskrcnn_mask_threshold,
                                                 config.maskrcnn_expand_pixels, result, error);
            } else if (config.model_type == ModelType::Fcn) {
                ok = backend_.run_fcn_frame(frame, frame_width, frame_height, config.fcn_target_class,
                                           config.fcn_confidence_threshold, result, error);
            } else if (frame_is_bgr3) {
                frame_fp16.resize(static_cast<size_t>(3 * frame_width * frame_height));
                convert_bgr3_to_fp16_chw(frame_bgr3.data(), static_cast<uint32_t>(frame_width * 3), frame_width,
                                         frame_height, frame_fp16.data());
                ok = backend_.run_rvm_frame_fp16(frame_fp16, frame_width, frame_height, downsample_ratio, result,
                                                 error);
            } else if (frame_is_fp16) {
                ok = backend_.run_rvm_frame_fp16(frame_fp16, frame_width, frame_height, downsample_ratio, result,
                                                 error);
            } else {
                ok = backend_.run_rvm_frame(frame, frame_width, frame_height, downsample_ratio, result, error);
            }
            const auto end = std::chrono::steady_clock::now();
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

            std::lock_guard lock(mutex_);
            if (ok) {
                const auto [min_alpha, max_alpha] = std::ranges::minmax(result.alpha);
                if (config.model_type == ModelType::Rvm) {
                    protect_foreground(result.alpha);
                    if (!latest_matte_.alpha.empty() && latest_matte_.width == result.width &&
                        latest_matte_.height == result.height)
                        hold_foreground(result.alpha, latest_matte_.alpha, 0.82f);
                    dilate_separable(result.alpha, result.width, result.height, 2);
                }
                alpha_to_u8(result.alpha, latest_matte_u8_);
                latest_matte_ = std::move(result);
                matte_u8_width_ = latest_matte_.width;
                matte_u8_height_ = latest_matte_.height;
                last_inference_ms_ = static_cast<int>(elapsed_ms);
                ++latest_matte_sequence_;
                status_ = "Inference ok; last frame " + std::to_string(elapsed_ms) + " ms";
                if (!logged_inference_ok_) {
                    blog(LOG_INFO, "[frackground] %s; matte=%dx%d alpha=[%.3f, %.3f]", status_.c_str(),
                         latest_matte_.width, latest_matte_.height, min_alpha, max_alpha);
                    logged_inference_ok_ = true;
                } else if (++inference_ok_log_count_ % 10 == 0) {
                    blog(LOG_INFO, "[frackground] Inference ok seq=%llu; last frame %lld ms",
                         static_cast<unsigned long long>(latest_matte_sequence_), static_cast<long long>(elapsed_ms));
                }
            } else {
                status_ = "Inference failed: " + error;
                if (!logged_inference_error_) {
                    blog(LOG_ERROR, "[frackground] %s", status_.c_str());
                    logged_inference_error_ = true;
                }
            }
            continue;
        }
    }
}

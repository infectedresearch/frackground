/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "inference_worker.hpp"
#include "fp16_convert.hpp"

#include <obs-module.h>

#include <algorithm>
#include <chrono>
#include <utility>
#include <vector>

namespace {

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
    done_condition_.notify_all();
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
        status_ = model_path_.empty() ? "No model selected" : "Model load queued";
    }

    condition_.notify_one();
    done_condition_.notify_all();
}

uint64_t InferenceWorker::submit_frame(std::vector<float> rgb_chw, int width, int height, float downsample_ratio)
{
    if (width <= 0 || height <= 0 || rgb_chw.size() != static_cast<size_t>(3 * width * height))
        return 0;

    uint64_t submit_id = 0;
    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return 0;

        pending_rgb_chw_ = std::move(rgb_chw);
        pending_rgb_fp16_.clear();
        pending_bgr3_.clear();
        pending_nv12_y_.clear();
        pending_nv12_uv_.clear();
        pending_is_fp16_ = false;
        pending_is_bgr3_ = false;
        pending_is_nv12_ = false;
        pending_is_raw_ = false;
        pending_width_ = width;
        pending_height_ = height;
        pending_downsample_ratio_ = downsample_ratio;
        submit_id = ++next_submit_id_;
        pending_submit_id_ = submit_id;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return submit_id;
}

uint64_t InferenceWorker::submit_frame_fp16(std::vector<uint16_t> rgb_chw_fp16, int width, int height,
                                            float downsample_ratio)
{
    if (width <= 0 || height <= 0 || rgb_chw_fp16.size() != static_cast<size_t>(3 * width * height))
        return 0;

    uint64_t submit_id = 0;
    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return 0;

        pending_rgb_fp16_ = std::move(rgb_chw_fp16);
        pending_rgb_chw_.clear();
        pending_bgr3_.clear();
        pending_nv12_y_.clear();
        pending_nv12_uv_.clear();
        pending_is_fp16_ = true;
        pending_is_bgr3_ = false;
        pending_is_nv12_ = false;
        pending_is_raw_ = false;
        pending_width_ = width;
        pending_height_ = height;
        pending_downsample_ratio_ = downsample_ratio;
        submit_id = ++next_submit_id_;
        pending_submit_id_ = submit_id;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return submit_id;
}

uint64_t InferenceWorker::submit_bgr3(std::vector<uint8_t> packed_bgr, int width, int height, float downsample_ratio)
{
    if (width <= 0 || height <= 0 || packed_bgr.size() != static_cast<size_t>(3 * width * height))
        return 0;

    uint64_t submit_id = 0;
    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return 0;

        pending_bgr3_ = std::move(packed_bgr);
        pending_rgb_chw_.clear();
        pending_rgb_fp16_.clear();
        pending_nv12_y_.clear();
        pending_nv12_uv_.clear();
        pending_is_fp16_ = false;
        pending_is_bgr3_ = true;
        pending_is_nv12_ = false;
        pending_is_raw_ = false;
        pending_width_ = width;
        pending_height_ = height;
        pending_downsample_ratio_ = downsample_ratio;
        submit_id = ++next_submit_id_;
        pending_submit_id_ = submit_id;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return submit_id;
}

void InferenceWorker::acquire_nv12_buffers(std::vector<uint8_t> &y_plane, std::vector<uint8_t> &uv_plane)
{
    std::lock_guard lock(mutex_);
    if (!recycled_nv12_y_.empty())
        y_plane.swap(recycled_nv12_y_);
    if (!recycled_nv12_uv_.empty())
        uv_plane.swap(recycled_nv12_uv_);
}

void InferenceWorker::acquire_raw_planes(std::array<std::vector<uint8_t>, 3> &planes)
{
    std::lock_guard lock(mutex_);
    for (int i = 0; i < 3; ++i) {
        if (!recycled_raw_planes_[i].empty() || recycled_raw_planes_[i].capacity() > 0)
            planes[i].swap(recycled_raw_planes_[i]);
    }
}

uint64_t InferenceWorker::submit_raw_planes(RawPixelFormat format, std::array<std::vector<uint8_t>, 3> planes,
                                            std::array<uint32_t, 3> strides, int src_width, int src_height,
                                            bool full_range, bool bt601, bool flip, int dst_width, int dst_height,
                                            float downsample_ratio)
{
    if (format == RawPixelFormat::None || src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 ||
        planes[0].empty())
        return 0;

    uint64_t submit_id = 0;
    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return 0;

        for (int i = 0; i < 3; ++i) {
            if (pending_is_raw_ && !pending_raw_planes_[i].empty() &&
                recycled_raw_planes_[i].capacity() < pending_raw_planes_[i].capacity()) {
                recycled_raw_planes_[i].swap(pending_raw_planes_[i]);
            }
            pending_raw_planes_[i].swap(planes[i]);
        }
        pending_raw_strides_ = strides;
        pending_raw_format_ = format;
        pending_raw_src_width_ = src_width;
        pending_raw_src_height_ = src_height;
        pending_raw_full_range_ = full_range;
        pending_raw_bt601_ = bt601;
        pending_raw_flip_ = flip;
        pending_is_raw_ = true;
        pending_is_fp16_ = false;
        pending_is_bgr3_ = false;
        pending_is_nv12_ = false;
        pending_width_ = dst_width;
        pending_height_ = dst_height;
        pending_downsample_ratio_ = downsample_ratio;
        submit_id = ++next_submit_id_;
        pending_submit_id_ = submit_id;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return submit_id;
}

uint64_t InferenceWorker::submit_nv12(std::vector<uint8_t> y_plane, std::vector<uint8_t> uv_plane, int src_width,
                                      int src_height, bool full_range, bool flip, int dst_width, int dst_height,
                                      float downsample_ratio)
{
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0)
        return 0;
    const size_t expected_y = static_cast<size_t>(src_width) * static_cast<size_t>(src_height);
    const size_t expected_uv = static_cast<size_t>(src_width) * static_cast<size_t>((src_height + 1) / 2);
    if (y_plane.size() < expected_y || uv_plane.size() < expected_uv)
        return 0;

    uint64_t submit_id = 0;
    {
        std::lock_guard lock(mutex_);
        if (!running_ || !loaded_)
            return 0;

        // Recycle any overwritten pending NV12 buffers instead of unmapping them.
        if (!pending_nv12_y_.empty() && recycled_nv12_y_.capacity() < pending_nv12_y_.capacity())
            recycled_nv12_y_.swap(pending_nv12_y_);
        if (!pending_nv12_uv_.empty() && recycled_nv12_uv_.capacity() < pending_nv12_uv_.capacity())
            recycled_nv12_uv_.swap(pending_nv12_uv_);
        pending_nv12_y_ = std::move(y_plane);
        pending_nv12_uv_ = std::move(uv_plane);
        pending_nv12_src_width_ = src_width;
        pending_nv12_src_height_ = src_height;
        pending_nv12_full_range_ = full_range;
        pending_nv12_flip_ = flip;
        pending_rgb_chw_.clear();
        pending_rgb_fp16_.clear();
        pending_bgr3_.clear();
        pending_is_fp16_ = false;
        pending_is_bgr3_ = false;
        pending_is_nv12_ = true;
        pending_is_raw_ = false;
        pending_width_ = dst_width;
        pending_height_ = dst_height;
        pending_downsample_ratio_ = downsample_ratio;
        submit_id = ++next_submit_id_;
        pending_submit_id_ = submit_id;
        frame_pending_ = true;
    }

    condition_.notify_one();
    return submit_id;
}

bool InferenceWorker::wait_for_submit(uint64_t submit_id, int timeout_ms)
{
    if (submit_id == 0 || timeout_ms <= 0)
        return false;

    std::unique_lock lock(mutex_);
    return done_condition_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this, submit_id] {
        return !running_ || !loaded_ || reconfigure_ || completed_submit_id_ >= submit_id;
    });
}

bool InferenceWorker::latest_matte(MatteFrameResult &result) const
{
    std::lock_guard lock(mutex_);
    if (latest_matte_.alpha.empty() && latest_matte_.alpha_u8.empty())
        return false;

    result = latest_matte_;
    return true;
}

bool InferenceWorker::latest_matte_u8(int &width, int &height, std::vector<uint8_t> &alpha) const
{
    std::lock_guard lock(mutex_);
    if (latest_matte_u8_.empty() || matte_u8_width_ <= 0 || matte_u8_height_ <= 0 || matte_is_rgba_)
        return false;

    width = matte_u8_width_;
    height = matte_u8_height_;
    alpha.assign(latest_matte_u8_.begin(), latest_matte_u8_.end());
    return true;
}

bool InferenceWorker::latest_matte_bytes(int &width, int &height, std::vector<uint8_t> &bytes, bool &is_rgba) const
{
    std::lock_guard lock(mutex_);
    if (latest_matte_u8_.empty() || matte_u8_width_ <= 0 || matte_u8_height_ <= 0)
        return false;

    width = matte_u8_width_;
    height = matte_u8_height_;
    is_rgba = matte_is_rgba_;
    bytes.assign(latest_matte_u8_.begin(), latest_matte_u8_.end());
    return true;
}

uint64_t InferenceWorker::latest_matte_sequence() const
{
    std::lock_guard lock(mutex_);
    return latest_matte_sequence_;
}

uint64_t InferenceWorker::completed_submit_id() const
{
    std::lock_guard lock(mutex_);
    return completed_submit_id_;
}

uint64_t InferenceWorker::matte_sequence_for_submit(uint64_t target_submit_id) const
{
    std::lock_guard lock(mutex_);
    if (matte_history_count_ == 0)
        return latest_matte_sequence_;
    const size_t newest_idx = (matte_history_next_ + kMaxMatteHistory - 1) % kMaxMatteHistory;
    if (target_submit_id == 0)
        return matte_history_[newest_idx].sequence;
    for (size_t k = 0; k < matte_history_count_; ++k) {
        const size_t idx = (matte_history_next_ + kMaxMatteHistory - 1 - k) % kMaxMatteHistory;
        if (matte_history_[idx].submit_id <= target_submit_id)
            return matte_history_[idx].sequence;
    }
    const size_t oldest_idx = (matte_history_next_ + kMaxMatteHistory - matte_history_count_) % kMaxMatteHistory;
    return matte_history_[oldest_idx].sequence;
}

bool InferenceWorker::matte_for_submit(uint64_t target_submit_id, uint64_t &out_sequence, int &width, int &height,
                                       std::vector<uint8_t> &bytes, bool &is_rgba) const
{
    std::lock_guard lock(mutex_);
    if (matte_history_count_ == 0)
        return false;
    const size_t newest_idx = (matte_history_next_ + kMaxMatteHistory - 1) % kMaxMatteHistory;
    const MatteHistoryEntry *chosen = &matte_history_[newest_idx];
    if (target_submit_id != 0) {
        const size_t oldest_idx = (matte_history_next_ + kMaxMatteHistory - matte_history_count_) % kMaxMatteHistory;
        chosen = &matte_history_[oldest_idx];
        for (size_t k = 0; k < matte_history_count_; ++k) {
            const size_t idx = (matte_history_next_ + kMaxMatteHistory - 1 - k) % kMaxMatteHistory;
            if (matte_history_[idx].submit_id <= target_submit_id) {
                chosen = &matte_history_[idx];
                break;
            }
        }
    }
    if (chosen->bytes.empty() || chosen->width <= 0 || chosen->height <= 0)
        return false;
    out_sequence = chosen->sequence;
    width = chosen->width;
    height = chosen->height;
    is_rgba = chosen->is_rgba;
    bytes.assign(chosen->bytes.begin(), chosen->bytes.end());
    return true;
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

bool InferenceWorker::using_gpu() const
{
    std::lock_guard lock(mutex_);
    return using_gpu_;
}

std::string InferenceWorker::active_provider() const
{
    std::lock_guard lock(mutex_);
    return active_provider_;
}

void InferenceWorker::run()
{
    std::vector<uint16_t> fp16_scratch;
    MatteFrameResult result;
    std::vector<uint8_t> frame_nv12_y;
    std::vector<uint8_t> frame_nv12_uv;
    std::array<std::vector<uint8_t>, 3> frame_raw_planes;

    while (true) {
        std::string model_path;
        ModelRuntimeConfig config;
        std::vector<float> frame;
        std::vector<uint16_t> frame_fp16;
        std::vector<uint8_t> frame_bgr3;
        int nv12_src_width = 0;
        int nv12_src_height = 0;
        bool nv12_full_range = false;
        bool nv12_flip = false;
        RawPixelFormat raw_format = RawPixelFormat::None;
        std::array<uint32_t, 3> raw_strides{0, 0, 0};
        int raw_src_width = 0;
        int raw_src_height = 0;
        bool raw_full_range = false;
        bool raw_bt601 = false;
        bool raw_flip = false;
        bool frame_is_fp16 = false;
        bool frame_is_bgr3 = false;
        bool frame_is_nv12 = false;
        bool frame_is_raw = false;
        int frame_width = 0;
        int frame_height = 0;
        float downsample_ratio = 1.0f;
        uint64_t submit_id = 0;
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
                frame_is_nv12 = pending_is_nv12_;
                frame_is_raw = pending_is_raw_;
                if (pending_is_raw_) {
                    for (int i = 0; i < 3; ++i)
                        frame_raw_planes[i].swap(pending_raw_planes_[i]);
                    raw_format = pending_raw_format_;
                    raw_strides = pending_raw_strides_;
                    raw_src_width = pending_raw_src_width_;
                    raw_src_height = pending_raw_src_height_;
                    raw_full_range = pending_raw_full_range_;
                    raw_bt601 = pending_raw_bt601_;
                    raw_flip = pending_raw_flip_;
                } else if (pending_is_nv12_) {
                    frame_nv12_y.swap(pending_nv12_y_);
                    frame_nv12_uv.swap(pending_nv12_uv_);
                    nv12_src_width = pending_nv12_src_width_;
                    nv12_src_height = pending_nv12_src_height_;
                    nv12_full_range = pending_nv12_full_range_;
                    nv12_flip = pending_nv12_flip_;
                } else if (pending_is_bgr3_) {
                    frame_bgr3 = std::move(pending_bgr3_);
                } else if (pending_is_fp16_) {
                    frame_fp16 = std::move(pending_rgb_fp16_);
                } else {
                    frame = std::move(pending_rgb_chw_);
                }
                frame_width = pending_width_;
                frame_height = pending_height_;
                downsample_ratio = pending_downsample_ratio_;
                submit_id = pending_submit_id_;
                pending_is_fp16_ = false;
                pending_is_bgr3_ = false;
                pending_is_nv12_ = false;
                pending_is_raw_ = false;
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
                {
                    std::lock_guard lock(mutex_);
                    loaded_ = loaded;
                    using_cuda_ = backend_.using_cuda();
                    using_gpu_ = backend_.using_gpu();
                    active_provider_ = backend_.active_provider();
                    last_inference_ms_ = 0;
                    status_ = backend_.status() + "; " + adapter_status;
                }
                done_condition_.notify_all();
                continue;
            }

            {
                std::lock_guard lock(mutex_);
                loaded_ = loaded;
                using_cuda_ = false;
                using_gpu_ = false;
                active_provider_ = "CPU";
                last_inference_ms_ = 0;
                latest_matte_ = {};
                latest_matte_u8_.clear();
                matte_history_count_ = 0;
                matte_history_next_ = 0;
                completed_submit_id_ = 0;
                matte_u8_width_ = 0;
                matte_u8_height_ = 0;
                matte_is_rgba_ = false;
                latest_matte_sequence_ = 0;
                status_ = backend_.status();
            }
            done_condition_.notify_all();
            continue;
        }

        if (should_run_frame) {
            result.width = 0;
            result.height = 0;
            result.alpha.clear();
            result.alpha_u8.clear();
            result.is_rgba = false;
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
            } else if (frame_is_raw) {
                fp16_scratch.resize(static_cast<size_t>(3 * frame_width * frame_height));
                convert_raw_to_fp16_chw(raw_format, frame_raw_planes[0].data(), raw_strides[0],
                                        frame_raw_planes[1].empty() ? nullptr : frame_raw_planes[1].data(),
                                        raw_strides[1],
                                        frame_raw_planes[2].empty() ? nullptr : frame_raw_planes[2].data(),
                                        raw_strides[2], raw_src_width, raw_src_height, raw_full_range, raw_bt601,
                                        raw_flip, frame_width, frame_height, fp16_scratch.data());
                {
                    std::lock_guard lock(mutex_);
                    for (int i = 0; i < 3; ++i) {
                        if (recycled_raw_planes_[i].capacity() < frame_raw_planes[i].capacity())
                            recycled_raw_planes_[i].swap(frame_raw_planes[i]);
                    }
                }
                ok = backend_.run_rvm_frame_fp16(fp16_scratch, frame_width, frame_height, downsample_ratio, result,
                                                 error);
            } else if (frame_is_nv12) {
                fp16_scratch.resize(static_cast<size_t>(3 * frame_width * frame_height));
                convert_nv12_to_fp16_chw(frame_nv12_y.data(), static_cast<uint32_t>(nv12_src_width),
                                         frame_nv12_uv.data(), static_cast<uint32_t>(nv12_src_width), nv12_src_width,
                                         nv12_src_height, nv12_full_range, nv12_flip, frame_width, frame_height,
                                         fp16_scratch.data());
                // Recycle NV12 buffers immediately back to producer before running GPU inference!
                {
                    std::lock_guard lock(mutex_);
                    if (recycled_nv12_y_.capacity() < frame_nv12_y.capacity())
                        recycled_nv12_y_.swap(frame_nv12_y);
                    if (recycled_nv12_uv_.capacity() < frame_nv12_uv.capacity())
                        recycled_nv12_uv_.swap(frame_nv12_uv);
                }
                ok = backend_.run_rvm_frame_fp16(fp16_scratch, frame_width, frame_height, downsample_ratio, result,
                                                 error);
            } else if (frame_is_bgr3) {
                fp16_scratch.resize(static_cast<size_t>(3 * frame_width * frame_height));
                convert_bgr3_to_fp16_chw(frame_bgr3.data(), static_cast<uint32_t>(frame_width * 3), frame_width,
                                         frame_height, fp16_scratch.data());
                ok = backend_.run_rvm_frame_fp16(fp16_scratch, frame_width, frame_height, downsample_ratio, result,
                                                 error);
            } else if (frame_is_fp16) {
                ok = backend_.run_rvm_frame_fp16(frame_fp16, frame_width, frame_height, downsample_ratio, result,
                                                 error);
            } else {
                ok = backend_.run_rvm_frame(frame, frame_width, frame_height, downsample_ratio, result, error);
            }
            const auto end = std::chrono::steady_clock::now();
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

            {
                std::lock_guard lock(mutex_);
                if (ok) {
                    if (!result.alpha_u8.empty()) {
                        latest_matte_u8_.swap(result.alpha_u8);
                        matte_is_rgba_ = result.is_rgba;
                    } else {
                        alpha_to_u8(result.alpha, latest_matte_u8_);
                        matte_is_rgba_ = false;
                    }
                    matte_u8_width_ = result.width;
                    matte_u8_height_ = result.height;
                    latest_matte_.width = result.width;
                    latest_matte_.height = result.height;
                    latest_matte_.alpha.swap(result.alpha);
                    last_inference_ms_ = static_cast<int>(elapsed_ms);
                    ++latest_matte_sequence_;
                    if (submit_id > completed_submit_id_)
                        completed_submit_id_ = submit_id;
                    auto &slot = matte_history_[matte_history_next_];
                    slot.submit_id = submit_id;
                    slot.sequence = latest_matte_sequence_;
                    slot.width = matte_u8_width_;
                    slot.height = matte_u8_height_;
                    slot.is_rgba = matte_is_rgba_;
                    slot.bytes.assign(latest_matte_u8_.begin(), latest_matte_u8_.end());
                    matte_history_next_ = (matte_history_next_ + 1) % kMaxMatteHistory;
                    if (matte_history_count_ < kMaxMatteHistory)
                        ++matte_history_count_;
                    status_ = "Inference ok; last frame " + std::to_string(elapsed_ms) + " ms";
                    if (!logged_inference_ok_) {
                        blog(LOG_INFO, "[frackground] %s; matte=%dx%d", status_.c_str(), matte_u8_width_,
                             matte_u8_height_);
                        logged_inference_ok_ = true;
                    }
                } else {
                    if (submit_id > completed_submit_id_)
                        completed_submit_id_ = submit_id;
                    status_ = "Inference failed: " + error;
                    if (!logged_inference_error_) {
                        blog(LOG_ERROR, "[frackground] %s", status_.c_str());
                        logged_inference_error_ = true;
                    }
                }
            }
            done_condition_.notify_all();
            continue;
        }
    }
}

/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "onnx_backend.hpp"
#include "model_adapter.hpp"
#include "fp16_convert.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class InferenceWorker {
public:
    InferenceWorker();
    ~InferenceWorker();

    InferenceWorker(const InferenceWorker &) = delete;
    InferenceWorker &operator=(const InferenceWorker &) = delete;

    void start();
    void stop();
    void configure(std::string model_path, bool prefer_cuda, ModelRuntimeConfig config);
    uint64_t submit_frame(std::vector<float> rgb_chw, int width, int height, float downsample_ratio);
    uint64_t submit_frame_fp16(std::vector<uint16_t> rgb_chw_fp16, int width, int height, float downsample_ratio);
    uint64_t submit_bgr3(std::vector<uint8_t> packed_bgr, int width, int height, float downsample_ratio);
    uint64_t submit_nv12(std::vector<uint8_t> y_plane, std::vector<uint8_t> uv_plane, int src_width, int src_height,
                         bool full_range, bool flip, int dst_width, int dst_height, float downsample_ratio);
    void acquire_nv12_buffers(std::vector<uint8_t> &y_plane, std::vector<uint8_t> &uv_plane);
    void acquire_raw_planes(std::array<std::vector<uint8_t>, 3> &planes);
    uint64_t submit_raw_planes(RawPixelFormat format, std::array<std::vector<uint8_t>, 3> planes,
                               std::array<uint32_t, 3> strides, int src_width, int src_height, bool full_range,
                               bool bt601, bool flip, int dst_width, int dst_height, float downsample_ratio);
    bool wait_for_submit(uint64_t submit_id, int timeout_ms);
    bool latest_matte(MatteFrameResult &result) const;
    bool latest_matte_u8(int &width, int &height, std::vector<uint8_t> &alpha) const;
    bool latest_matte_bytes(int &width, int &height, std::vector<uint8_t> &bytes, bool &is_rgba) const;
    uint64_t latest_matte_sequence() const;
    uint64_t completed_submit_id() const;
    uint64_t matte_sequence_for_submit(uint64_t target_submit_id) const;
    bool matte_for_submit(uint64_t target_submit_id, uint64_t &out_sequence, int &width, int &height,
                          std::vector<uint8_t> &bytes, bool &is_rgba) const;

    [[nodiscard]] std::string status() const;
    [[nodiscard]] bool model_loaded() const;
    [[nodiscard]] int last_inference_ms() const;
    [[nodiscard]] bool using_cuda() const;
    [[nodiscard]] bool using_gpu() const;
    [[nodiscard]] std::string active_provider() const;
    [[nodiscard]] bool cuda_available() const noexcept { return backend_.cuda_available(); }
    [[nodiscard]] bool gpu_available() const noexcept { return backend_.gpu_available(); }
    [[nodiscard]] bool migraphx_available() const noexcept { return backend_.migraphx_available(); }
    [[nodiscard]] const std::vector<std::string> &providers() const noexcept { return backend_.providers(); }

private:
    void run();

    OnnxBackend backend_;
    RvmModelAdapter rvm_adapter_;
    FcnModelAdapter fcn_adapter_;
    MaskRcnnModelAdapter maskrcnn_adapter_;
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::condition_variable done_condition_;
    std::thread thread_;
    std::string model_path_;
    std::string status_;
    ModelRuntimeConfig config_;
    std::vector<float> pending_rgb_chw_;
    std::vector<uint16_t> pending_rgb_fp16_;
    std::vector<uint8_t> pending_bgr3_;
    std::vector<uint8_t> pending_nv12_y_;
    std::vector<uint8_t> pending_nv12_uv_;
    std::vector<uint8_t> recycled_nv12_y_;
    std::vector<uint8_t> recycled_nv12_uv_;
    std::array<std::vector<uint8_t>, 3> pending_raw_planes_;
    std::array<std::vector<uint8_t>, 3> recycled_raw_planes_;
    std::array<uint32_t, 3> pending_raw_strides_{0, 0, 0};
    RawPixelFormat pending_raw_format_ = RawPixelFormat::None;
    int pending_raw_src_width_ = 0;
    int pending_raw_src_height_ = 0;
    bool pending_raw_full_range_ = false;
    bool pending_raw_bt601_ = false;
    bool pending_raw_flip_ = false;
    bool pending_is_raw_ = false;
    int pending_nv12_src_width_ = 0;
    int pending_nv12_src_height_ = 0;
    bool pending_nv12_full_range_ = false;
    bool pending_nv12_flip_ = false;
    bool pending_is_fp16_ = false;
    bool pending_is_bgr3_ = false;
    bool pending_is_nv12_ = false;
    uint64_t next_submit_id_ = 0;
    uint64_t pending_submit_id_ = 0;
    uint64_t completed_submit_id_ = 0;
    struct MatteHistoryEntry {
        uint64_t submit_id = 0;
        uint64_t sequence = 0;
        int width = 0;
        int height = 0;
        bool is_rgba = false;
        std::vector<uint8_t> bytes;
    };
    static constexpr size_t kMaxMatteHistory = 4;

    MatteFrameResult latest_matte_;
    std::vector<uint8_t> latest_matte_u8_;
    std::array<MatteHistoryEntry, kMaxMatteHistory> matte_history_;
    size_t matte_history_count_ = 0;
    size_t matte_history_next_ = 0;
    int matte_u8_width_ = 0;
    int matte_u8_height_ = 0;
    bool matte_is_rgba_ = false;
    uint64_t latest_matte_sequence_ = 0;
    int pending_width_ = 0;
    int pending_height_ = 0;
    float pending_downsample_ratio_ = 1.0f;
    bool prefer_cuda_ = true;
    bool loaded_ = false;
    bool running_ = false;
    bool reconfigure_ = false;
    bool frame_pending_ = false;
    bool logged_inference_ok_ = false;
    bool logged_inference_error_ = false;
    int last_inference_ms_ = 0;
    bool using_cuda_ = false;
    bool using_gpu_ = false;
    std::string active_provider_ = "CPU";
};

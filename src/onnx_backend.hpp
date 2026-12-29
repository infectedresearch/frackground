/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct OnnxTensorInfo {
    std::string name;
    std::vector<int64_t> shape;
    int element_type = 0;
};

struct OnnxModelMetadata {
    std::vector<OnnxTensorInfo> inputs;
    std::vector<OnnxTensorInfo> outputs;
};

struct MatteFrameResult {
    int width = 0;
    int height = 0;
    std::vector<float> alpha;
    // When non-empty, packed R8 alpha (is_rgba == false) or RGBA fgr+pha (is_rgba == true).
    std::vector<uint8_t> alpha_u8;
    bool is_rgba = false;
};

using RvmFrameResult = MatteFrameResult;

class OnnxBackend {
public:
    OnnxBackend();
    ~OnnxBackend();

    OnnxBackend(const OnnxBackend &) = delete;
    OnnxBackend &operator=(const OnnxBackend &) = delete;

    bool load_model(const std::string &model_path, bool prefer_cuda);
    bool run_rvm_smoke_test(int width, int height, float downsample_ratio, std::string &error);
    bool run_rvm_frame(const std::vector<float> &rgb_chw, int width, int height, float downsample_ratio,
                       MatteFrameResult &result, std::string &error);
    bool run_rvm_frame_fp16(const std::vector<uint16_t> &rgb_chw_fp16, int width, int height, float downsample_ratio,
                            MatteFrameResult &result, std::string &error);
    bool run_fcn_smoke_test(int width, int height, int target_class, float confidence_threshold, std::string &error);
    bool run_fcn_frame(const std::vector<float> &rgb_chw, int width, int height, int target_class,
                       float confidence_threshold, MatteFrameResult &result, std::string &error);
    bool run_maskrcnn_smoke_test(int width, int height, int target_class, float score_threshold, float mask_threshold,
                                 int expand_pixels, std::string &error);
    bool run_maskrcnn_frame(const std::vector<float> &rgb_chw, int width, int height, int target_class,
                            float score_threshold, float mask_threshold, int expand_pixels, MatteFrameResult &result,
                            std::string &error);
    bool run_depth_smoke_test(int width, int height, std::string &error);
    void reset_rvm_state();
    void unload_model();

    [[nodiscard]] bool cuda_available() const noexcept { return cuda_available_; }
    [[nodiscard]] bool dml_available() const noexcept { return dml_available_; }
    [[nodiscard]] bool coreml_available() const noexcept { return coreml_available_; }
    [[nodiscard]] bool gpu_available() const noexcept { return cuda_available_ || dml_available_ || coreml_available_; }
    [[nodiscard]] bool using_cuda() const noexcept;
    [[nodiscard]] bool using_gpu() const noexcept;
    [[nodiscard]] const std::string &active_provider() const noexcept;
    [[nodiscard]] bool migraphx_available() const noexcept { return migraphx_available_; }
    [[nodiscard]] bool model_loaded() const noexcept { return model_loaded_; }
    [[nodiscard]] const std::string &status() const noexcept { return status_; }
    [[nodiscard]] const OnnxModelMetadata &metadata() const noexcept { return metadata_; }
    [[nodiscard]] const std::vector<std::string> &providers() const noexcept { return providers_; }

private:
    class Impl;

    std::unique_ptr<Impl> impl_;
    std::vector<std::string> providers_;
    OnnxModelMetadata metadata_;
    bool cuda_available_ = false;
    bool dml_available_ = false;
    bool coreml_available_ = false;
    bool migraphx_available_ = false;
    bool model_loaded_ = false;
    std::string status_;
};

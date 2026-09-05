/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "onnx_backend.hpp"

#include <string>

enum class QualityMode {
    Performance,
    Balanced,
    Quality,
};

enum class ModelType {
    Rvm,
    Fcn,
    MaskRcnn,
};

struct ModelRuntimeConfig {
    ModelType model_type = ModelType::Rvm;
    QualityMode quality_mode = QualityMode::Balanced;
    int inference_width = 512;
    int inference_height = 512;
    float temporal_smoothing = 0.13f;
    int fcn_target_class = 12;
    float fcn_confidence_threshold = 0.0f;
    int maskrcnn_target_class = 17;
    float maskrcnn_score_threshold = 0.5f;
    float maskrcnn_mask_threshold = 0.35f;
    int maskrcnn_expand_pixels = 2;
};

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;

    [[nodiscard]] virtual const char *name() const noexcept = 0;
    [[nodiscard]] virtual std::string validate(const OnnxModelMetadata &metadata,
                                               const ModelRuntimeConfig &config) const = 0;
};

class RvmModelAdapter final : public ModelAdapter {
public:
    [[nodiscard]] const char *name() const noexcept override { return "Robust Video Matting"; }
    [[nodiscard]] std::string validate(const OnnxModelMetadata &metadata,
                                        const ModelRuntimeConfig &config) const override;
};

class FcnModelAdapter final : public ModelAdapter {
public:
    [[nodiscard]] const char *name() const noexcept override { return "FCN semantic segmentation"; }
    [[nodiscard]] std::string validate(const OnnxModelMetadata &metadata,
                                        const ModelRuntimeConfig &config) const override;
};

class MaskRcnnModelAdapter final : public ModelAdapter {
public:
    [[nodiscard]] const char *name() const noexcept override { return "Mask R-CNN instance segmentation"; }
    [[nodiscard]] std::string validate(const OnnxModelMetadata &metadata,
                                        const ModelRuntimeConfig &config) const override;
};

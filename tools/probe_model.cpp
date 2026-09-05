/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "model_adapter.hpp"
#include "onnx_backend.hpp"

#include <iostream>
#include <string>

int main(int argc, char **argv)
{
    if (argc < 2) {
        std::cerr << "usage: frackground-probe <model.onnx> [rvm|fcn|maskrcnn] [cpu]\n";
        return 2;
    }

    const std::string model_path = argv[1];
    std::string model_type = "rvm";
    bool prefer_cuda = true;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "cpu") {
            prefer_cuda = false;
        } else if (arg == "rvm" || arg == "fcn" || arg == "maskrcnn") {
            model_type = arg;
        } else {
            std::cerr << "unknown argument: " << arg << '\n';
            return 2;
        }
    }

    OnnxBackend backend;
    std::cout << backend.status() << '\n';

    if (!backend.load_model(model_path, prefer_cuda)) {
        std::cerr << backend.status() << '\n';
        return 1;
    }

    ModelRuntimeConfig config;
    if (model_type == "maskrcnn")
        config.model_type = ModelType::MaskRcnn;
    else if (model_type == "fcn")
        config.model_type = ModelType::Fcn;
    else
        config.model_type = ModelType::Rvm;
    std::cout << backend.status() << '\n';

    std::string error;
    if (config.model_type == ModelType::MaskRcnn) {
        MaskRcnnModelAdapter adapter;
        std::cout << adapter.validate(backend.metadata(), config) << '\n';
        if (!backend.run_maskrcnn_smoke_test(640, 384, config.maskrcnn_target_class,
                                             config.maskrcnn_score_threshold, config.maskrcnn_mask_threshold,
                                             config.maskrcnn_expand_pixels, error)) {
            std::cerr << "Mask R-CNN smoke inference failed: " << error << '\n';
            return 1;
        }
        std::cout << "Mask R-CNN smoke inference passed\n";
    } else if (config.model_type == ModelType::Fcn) {
        FcnModelAdapter adapter;
        std::cout << adapter.validate(backend.metadata(), config) << '\n';
        if (!backend.run_fcn_smoke_test(256, 256, config.fcn_target_class, config.fcn_confidence_threshold, error)) {
            std::cerr << "FCN smoke inference failed: " << error << '\n';
            return 1;
        }
        std::cout << "FCN smoke inference passed\n";
    } else {
        RvmModelAdapter adapter;
        std::cout << adapter.validate(backend.metadata(), config) << '\n';
        if (!backend.run_rvm_smoke_test(256, 256, 1.0f, error)) {
            std::cerr << "RVM smoke inference failed: " << error << '\n';
            return 1;
        }
        std::cout << "RVM smoke inference passed\n";
    }

    return 0;
}
